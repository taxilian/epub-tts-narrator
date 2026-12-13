"""Cast F: an entry becomes another book's character in that book's voice, or a voice takes a recording (book_voice_copy.py)."""

from epub_tts_narrator.renderer import stored_audio as kept_audio
import contextlib
import json
from pathlib import Path
import unittest

from epub_tts_narrator.analysis_directory import continuation_registry, publish_directory
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.series import link_analysis

from epub_tts_narrator.renderer.book_context import resolve_book_config
from epub_tts_narrator.renderer.book_voice_copy import series_books
from epub_tts_narrator.renderer.common import file_hash
from epub_tts_narrator.renderer.speech_traits import (accent_cues, accent_overrides, save_accent,
                                                      save_speech_traits, speech_trait_overrides)
import test_book_voice_workflow as book_fixtures
from test_series import fixture, propose


@unittest.skipUnless(book_fixtures.FFMPEG, "FFmpeg is required for fixture voice normalization")
class BookVoiceCopyTests(book_fixtures.BookFixture):
    def setUp(self):
        super().setUp()
        self.first, self.second, self.third, self.sibling = self.lineage()
        self.character = self.first["cast"]["characters"][0]["voice_id"]
        self.narrator = next(role["voice_id"] for role in self.first["cast"]["roles"] if role["id"] == "narrator_main")
        with contextlib.closing(self.session(self.first)) as session:
            session.generate_missing()
            self.original = session.store.load(self.narrator)
        # The later book records the character again, with its own accent and traits.
        with contextlib.closing(self.session(self.second)) as session:
            session.update_prompt(self.character, "A low, dry contralto with a harsh rasp.",
                                  "We have reached the harbor safely and will begin the next journey at dawn.")
            self.later = session.regenerate(self.character)
        config = resolve_book_config(self.second, self.config)
        save_accent(self.second, config, self.character, "Russian accent")
        save_speech_traits(self.second, config, self.character, "Harsh rasp, slow deliberate delivery.")

    def test_series_books_lists_earlier_and_later_books_in_order(self):
        names = [(path.name, position) for path, position in series_books(self.third["directory"])]
        self.assertEqual(names, [("book-01", -2), ("book-02", -1), ("book-03", 0)])
        names = [(path.name, position) for path, position in series_books(self.first["directory"])]
        self.assertEqual(names[0], ("book-01", 0))
        self.assertEqual(sorted(name for name, _ in names[1:]), ["book-02", "book-03", "book-04"])
        self.assertEqual(dict(names)["book-03"], 3, "a book continuing a later book comes after it")

    def test_a_voice_takes_a_later_books_recording_with_its_accent_traits_and_description(self):
        analysis = {name: (Path(self.first["directory"]) / name).read_bytes()
                    for name in ("analysis.json", "cast.json", "manifest.json")}
        others = {name: self.snapshot(Path(book["directory"]))
                  for name, book in (("second", self.second), ("third", self.third), ("sibling", self.sibling))}
        with contextlib.closing(self.session(self.first)) as session:
            options = session.book_voice_options(self.narrator)
            # Only recordings a book chose itself: book 2's own take, never a copy book 3 or 4 inherits.
            self.assertEqual([(Path(option["directory"]).name, option["voice_id"]) for option in options],
                             [("book-02", self.character)])
            self.assertEqual(options[0]["book"], "Journey 2")
            self.assertIsNone(session.join_plan(self.narrator, options[0]).merge,
                              "narration is no character: its recording is only copied")
            result = session.copy_book_voice(self.narrator, options[0]["directory"], self.character)
            row = next(row for row in session.rows() if row["voice_id"] == self.narrator)
        selected = row["selected"]
        self.assertFalse(selected["inherited"])
        self.assertTrue(Path(selected["reference_audio"]).is_relative_to(Path(self.first["directory"]) / "voices"))
        # Byte for byte the later book's recording, with its transcript and verification.
        self.assertEqual(kept_audio.audio_hash(selected["reference_audio"]), kept_audio.audio_hash(self.later["reference_audio"]))
        self.assertEqual(selected["reference_text"], self.later["reference_text"])
        self.assertEqual(selected["verification"], self.later["verification"])
        copied = selected["creation"]["copied_from_book"]
        self.assertEqual((copied["book"], copied["voice_id"], copied["asset_hash"]),
                         ("Journey 2", self.character, self.later["asset_hash"]))
        # The old take stays a candidate to accept again.
        self.assertIn(self.original["asset_hash"], [candidate["asset_hash"] for candidate in row["candidates"]])
        config = resolve_book_config(self.first, self.config)
        self.assertEqual(accent_overrides(self.first, config)[self.narrator], "Russian accent")
        self.assertEqual(accent_cues(self.first, config)[self.narrator], "Russian accent")
        self.assertEqual(speech_trait_overrides(self.first, config)[self.narrator],
                         "Harsh rasp, slow deliberate delivery.")
        self.assertEqual(row["prompt"], "A low, dry contralto with a harsh rasp.")
        self.assertEqual((result["book"], result["accent"]), ("Journey 2", "Russian accent"))
        # Nothing changes in the other books, and the analysis keeps who speaks which line.
        self.assertEqual({name: self.snapshot(Path(book["directory"]))
                          for name, book in (("second", self.second), ("third", self.third),
                                             ("sibling", self.sibling))}, others)
        self.assertEqual({name: (Path(self.first["directory"]) / name).read_bytes() for name in analysis}, analysis)
        with contextlib.closing(self.session(self.first)) as session:
            self.assertEqual(session.store.load(self.narrator)["asset_hash"], selected["asset_hash"])
            self.assertEqual(session.book_voice_options(self.narrator), [], "it already uses that recording")
            with self.assertRaisesRegex(ValueError, "already uses that recording"):
                session.copy_book_voice(self.narrator, self.second["directory"], self.character)
            with self.assertRaisesRegex(ValueError, "another book"):
                session.copy_book_voice(self.character, self.first["directory"], self.narrator)

    def test_an_inherited_recording_is_copied_from_the_book_that_chose_it(self):
        with contextlib.closing(self.session(self.first)) as session:
            with self.assertRaisesRegex(ValueError, "inherits"):
                session.copy_book_voice(self.narrator, self.third["directory"], self.character)
            self.assertEqual(session.store.load(self.narrator)["asset_hash"], self.original["asset_hash"])

    def test_a_shared_voice_is_refused(self):
        with contextlib.closing(self.session(self.first)) as session:
            session.share_voice(self.narrator, self.character)
            with self.assertRaisesRegex(ValueError, "stop sharing"):
                session.book_voice_options(self.narrator)


@unittest.skipUnless(book_fixtures.FFMPEG, "FFmpeg is required for fixture voice normalization")
class LaterCharacterTests(book_fixtures.BookFixture):
    """Book 1's Mara is Zara, whom book 2 casts as a new character and book 3 brings back."""

    def stranger(self, number, parent, returning=None):
        directory = self.root / f"book-{number:02}"
        document = json.loads(json.dumps(fixture()).replace("Mara", "Zara"))
        document["source"]["book"].update(id=f"book-{number}", title=f"Journey {number}")
        document["source"]["blocks"][1]["text"] = f"They left Journey {number}."
        for segment in document["segments"]:
            if segment["block_id"] == "b2":
                segment.update(text=document["source"]["blocks"][1]["text"],
                               end=len(document["source"]["blocks"][1]["text"]))
        if returning is not None:
            propose(document, returning)
        registry = continuation_registry(parent["directory"], document["source"])
        publish_directory(link_analysis(document, registry), registry, directory, export_bundle,
                          continue_from=parent["directory"])
        return load_bundle(directory)

    def setUp(self):
        super().setUp()
        self.first = self.publish(1)
        self.second = self.stranger(2, self.first)
        self.third = self.stranger(3, self.second, returning=self.second["cast"]["characters"][0]["id"])
        self.mara = self.first["cast"]["characters"][0]
        self.zara = self.second["cast"]["characters"][0]
        self.assertNotEqual(self.mara["id"], self.zara["id"])
        self.assertEqual(self.third["cast"]["characters"][0]["id"], self.zara["id"])
        with contextlib.closing(self.session(self.first)) as session:
            session.generate_missing()
        with contextlib.closing(self.session(self.second)) as session:
            session.generate_missing()
            self.recording = session.store.load(self.zara["voice_id"])
        config = resolve_book_config(self.second, self.config)
        save_accent(self.second, config, self.zara["voice_id"], "Russian accent")
        save_speech_traits(self.second, config, self.zara["voice_id"], "Harsh rasp, slow deliberate delivery.")

    def speakers(self, directory):
        document = json.loads((Path(directory) / "analysis.json").read_text(encoding="utf-8"))
        return document, [(segment["id"], segment.get("role_id"), segment.get("voice_id"))
                          for segment in document["segments"]]

    def test_an_entry_becomes_a_later_books_character_whose_voice_moves_to_this_book(self):
        later = {book["directory"]: self.speakers(book["directory"]) for book in (self.second, self.third)}
        with contextlib.closing(self.session(self.first)) as session:
            option = next(option for option in session.book_voice_options(self.mara["voice_id"])
                          if option["voice_id"] == self.zara["voice_id"])
            self.assertEqual((option["book"], option["character_id"]), ("Journey 2", self.zara["id"]))
            plan = session.join_plan(self.mara["voice_id"], option)
            self.assertTrue(plan.move)
            self.assertIn("Mara becomes Zara from Journey 2", plan.text)
            self.assertIn("takes are reused", plan.text)
            self.assertTrue(session.join(plan))
        merged = load_bundle(self.first["directory"])
        # One series character: Zara's character and voice IDs, under this book's name for her.
        (character,) = merged["cast"]["characters"]
        self.assertEqual((character["id"], character["voice_id"], character["name"]),
                         (self.zara["id"], self.zara["voice_id"], "Mara"))
        self.assertIn("Zara", character["aliases"])
        self.assertIn(("s2", "mara", self.zara["voice_id"]), self.speakers(self.first["directory"])[1])
        # The later books' lines keep their speaker and voice.
        for directory, (document, speakers) in later.items():
            self.assertEqual(self.speakers(directory)[1], speakers)
            self.assertEqual(self.speakers(directory)[0]["cast"], document["cast"])
        # The recording now belongs to book 1; book 2 and book 3 inherit the very same recording from it.
        own = self.store(merged).load(self.zara["voice_id"])
        self.assertFalse(own["inherited"])
        self.assertEqual(own["reference_sha256"], self.recording["reference_sha256"])
        self.assertTrue(Path(own["reference_audio"]).is_relative_to(Path(self.first["directory"]) / "voices"))
        for book in (self.second, self.third):
            inherited = self.store(book).load(self.zara["voice_id"])
            self.assertTrue(inherited["inherited"])
            self.assertEqual(inherited["asset_hash"], own["asset_hash"])
        # Book 2's own take stays a candidate to choose again there.
        self.assertIn(self.recording["candidate_id"],
                      [item["candidate_id"] for item in self.store(self.second).list_candidates(self.zara["voice_id"])])
        config = resolve_book_config(merged, self.config)
        self.assertEqual(accent_overrides(merged, config)[self.zara["voice_id"]], "Russian accent")
        self.assertEqual(speech_trait_overrides(merged, config)[self.zara["voice_id"]],
                         "Harsh rasp, slow deliberate delivery.")

    def test_an_entry_becomes_an_earlier_books_character_in_its_inherited_voice(self):
        with contextlib.closing(self.session(self.second)) as session:
            option = next(option for option in session.book_voice_options(self.zara["voice_id"])
                          if option["character_id"] == self.mara["id"])
            plan = session.join_plan(self.zara["voice_id"], option)
        # The earlier character is kept, as merge-characters keeps one; its recording already reaches book 2.
        self.assertFalse(plan.move)
        self.assertEqual((plan.merge.kept["id"], plan.merge.absorbed["id"]), (self.mara["id"], self.zara["id"]))
        self.assertIn("already reaches this book", plan.text)

if __name__ == "__main__":
    unittest.main()
