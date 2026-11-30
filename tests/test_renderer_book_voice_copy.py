"""Cast F: a voice takes the recording another book of the series chose, copied in (book_voice_copy.py)."""

import contextlib
from pathlib import Path
import unittest

from epub_tts_narrator.renderer.book_context import resolve_book_config
from epub_tts_narrator.renderer.book_voice_copy import series_books
from epub_tts_narrator.renderer.common import file_hash
from epub_tts_narrator.renderer.speech_traits import (accent_cues, accent_overrides, save_accent,
                                                      save_speech_traits, speech_trait_overrides)
import test_book_voice_workflow as book_fixtures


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
            result = session.copy_book_voice(self.narrator, options[0]["directory"], self.character)
            row = next(row for row in session.rows() if row["voice_id"] == self.narrator)
        selected = row["selected"]
        self.assertFalse(selected["inherited"])
        self.assertTrue(Path(selected["reference_audio"]).is_relative_to(Path(self.first["directory"]) / "voices"))
        # Byte for byte the later book's recording, with its transcript and verification.
        self.assertEqual(file_hash(selected["reference_audio"]), file_hash(self.later["reference_audio"]))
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


if __name__ == "__main__":
    unittest.main()
