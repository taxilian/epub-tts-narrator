"""A person says two cast entries are one character: the merge is published across the series."""

from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from epub_tts_narrator.analysis_directory import (_completed_directory, continuation_directories,
                                                  continuation_registry, fresh_registry, publish_directory)
from epub_tts_narrator.analysis_progress import analysis_cache_directory
from epub_tts_narrator.analysis_revision import revise_directories
from epub_tts_narrator.audition_scripts import FILENAME as AUDITIONS
from epub_tts_narrator.character_merge import (merge_document, receipt, remap_decisions, resolve_character,
                                               revoiced_segment_ids)
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
from epub_tts_narrator.renderer.character_merge_command import apply_merge, plan_merge, run_merge_command
from epub_tts_narrator.series import link_analysis, validate_registry
from epub_tts_narrator.speaker_decisions import (_load_decision_checkpoint, _save_decision_checkpoint,
                                                 decision_checkpoint_key, prompt_speaker_decisions)
from shared_fixtures import Terminal, renderer_config


AUDITION = {"text": ("The tide is turning already, and we should reach the far light before it fails. "
                     "Keep the lantern low and tell me what you see along the water."),
            "basis": "casting", "reason": "A source-independent character audition."}


def build(book_id, title, characters, paragraphs):
    """A valid local analysis: ``characters`` are (local id, name, aliases); ``paragraphs`` are lists of
    (text, speaker) pieces where speaker is None (narration), a character id, a tuple (said together),
    or ``"?"`` (unresolved, with every character as a candidate)."""
    blocks, segments = [], []
    for number, pieces in enumerate(paragraphs, 1):
        block_id = f"b{number}"
        text = "".join(piece for piece, _ in pieces)
        blocks.append({"id": block_id, "chapter_id": "ch1", "text": text,
                       "source": {"href": "text/ch1.xhtml", "element_id": None, "tag": "p"}})
        start = 0
        for index, (piece, speaker) in enumerate(pieces):
            end = start + len(piece)
            segment = {"id": f"{block_id}:{index}", "block_id": block_id, "start": start, "end": end,
                       "text": piece, "kind": "narration" if speaker is None else "dialogue",
                       "delivery": {"direction": "", "evidence": []},
                       "attribution": {"basis": "explicit", "reason": "Named in the text.", "evidence": [],
                                       "candidates": [], "review_required": False}}
            if speaker is None:
                segment.update(role_id="narrator_main", voice_id="vn")
            elif speaker == "?":
                segment.update(role_id=None, voice_id=None)
                segment["attribution"].update(basis="unresolved", review_required=True, reason="Unclear speaker.",
                                              candidates=[f"{local}_talk" for local, _, _ in characters])
            elif isinstance(speaker, tuple):
                segment.update(role_id=None, voice_id=None, simultaneous_speakers=[
                    {"role_id": f"{local}_talk", "voice_id": f"v_{local}"} for local in speaker])
                segment["attribution"]["evidence"] = [{"block_id": block_id, "quote": piece}]
            else:
                segment.update(role_id=f"{speaker}_talk", voice_id=f"v_{speaker}")
            segments.append(segment)
            start = end
    return {
        "format": "epub-audiobook-analysis", "version": 1,
        "source": {"book": {"id": book_id, "title": title, "authors": ["A. Writer"], "language": "en"},
                   "chapters": [{"id": "ch1", "title": "Chapter One", "source_href": "text/ch1.xhtml",
                                 "block_ids": [block["id"] for block in blocks]}],
                   "blocks": blocks, "exclusions": [], "warnings": [],
                   "extraction_policy": "Read spine text; omit navigation."},
        "cast": {
            "characters": [{"id": local, "name": name, "aliases": list(aliases), "description": f"{name} speaking.",
                            "evidence": [{"block_id": "b1", "quote": blocks[0]["text"][:4]}],
                            "voice_id": f"v_{local}"} for local, name, aliases in characters],
            "roles": [{"id": "narrator_main", "kind": "narration", "character_id": None, "voice_id": "vn",
                       "description": "The book's narrator."}] + [
                      {"id": f"{local}_talk", "kind": "dialogue", "character_id": local, "voice_id": f"v_{local}",
                       "description": f"{name} speaking."} for local, name, _ in characters],
            "voices": [{"id": "vn", "description": "A measured reading voice.", "traits": []}] + [
                       {"id": f"v_{local}", "description": f"{name}'s voice.", "traits": []}
                       for local, name, _ in characters],
        },
        "segments": segments, "issues": [], "provenance": {"tool_version": "test"},
    }


FIRST = [
    [("Mara waved. ", None), ("“Hello,” ", "mara"), ("she said.", None)],
    [("The keeper called, ", None), ("“Come in.”", "keeper")],
    [("“Together!” ", ("mara", "keeper")), ("they cried.", None)],
    [("Someone asked, ", None), ("“Who is there?”", "?")],
    [("Mara laughed. ", None), ("“Only me.”", "mara")],
]
SECOND = [
    [("The keeper returned. ", None), ("“Back again,”", "keeper")],
    [("Rain fell.", None)],
]


class CharacterMergeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def publish(self, later_characters=(("keeper", "The keeper", ()),), later=SECOND):
        first = build("merge-book-1", "The Lantern", [("mara", "Mara", ()), ("keeper", "The keeper", ("Keeper",))],
                      FIRST)
        self.paths = [self.root / "book-1", self.root / "book-2"]
        one = link_analysis(first, fresh_registry(self.paths[0]))
        one["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(one["source"]),
            "cast_fingerprint": fingerprint(one["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in one["cast"]["voices"]}, "samples": {}}
        publish_directory(one, fresh_registry(self.paths[0]), self.paths[0], export_bundle)
        self.ids = {row["name"]: row for row in one["cast"]["characters"]}
        second = build("merge-book-2", "The Return", list(later_characters), later)
        registry = continuation_registry(self.paths[0], second["source"])
        for character in second["cast"]["characters"]:
            prior = self.ids.get(character["name"])
            if prior is None:
                continue
            character["series_identity"] = {
                "character_id": prior["id"], "basis": "context", "review_required": False,
                "reason": "The same lighthouse character returns.",
                "evidence": [{"block_id": "b1", "quote": second["source"]["blocks"][0]["text"]}]}
        two = link_analysis(second, registry)
        for character in two["cast"]["characters"]:
            if character["name"] in self.ids:
                self.assertEqual(character["id"], self.ids[character["name"]]["id"], "fixture identity must carry over")
        publish_directory(two, registry, self.paths[1], export_bundle, continue_from=self.paths[0])
        self.mara, self.keeper = self.ids["Mara"], self.ids["The keeper"]
        self.narrator_voice = next(role["voice_id"] for role in one["cast"]["roles"] if role["id"] == "narrator_main")
        return one, two

    def write(self, path, name, record):
        (path / name).write_text(json.dumps(record), encoding="utf-8")

    def read(self, path, name):
        return json.loads((path / name).read_text(encoding="utf-8"))

    def setting(self, path, name, field, values, series_id):
        self.write(path, name, {"format": {"voice-accents.json": "audiobook-book-voice-accents",
                                           "voice-traits.json": "audiobook-book-voice-traits"}[name],
                                "version": 1, "series_id": series_id,
                                "book_id": self.read(path, "manifest.json")["book"]["id"], field: values})

    def test_merge_moves_every_line_drops_the_entry_and_carries_it_through_a_later_book(self):
        one, two = self.publish()
        series_id = one["provenance"]["series"]["series_id"]
        mara_voice, keeper_voice = self.mara["voice_id"], self.keeper["voice_id"]
        self.setting(self.paths[0], "voice-accents.json", "accents",
                     {mara_voice: "light Welsh accent", keeper_voice: "broad Scots accent"}, series_id)
        self.setting(self.paths[1], "voice-traits.json", "speech_traits", {keeper_voice: "Slow and gravelly."},
                     series_id)
        self.write(self.paths[0], "voice-aliases.json", {
            "format": "audiobook-book-voice-aliases", "version": 1, "series_id": series_id,
            "book_id": "merge-book-1", "aliases": {self.narrator_voice: keeper_voice}})
        self.write(self.paths[0], AUDITIONS, {
            "version": 1, "source_fingerprint": fingerprint(one["source"]),
            "cast_fingerprint": fingerprint(one["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in one["cast"]["voices"]}})
        before_plan = make_plan(load_bundle(self.paths[0]), renderer_config())
        before_chunks = {chunk["segment"]["id"]: chunk["chunk_id"]
                         for chapter in before_plan["chapters"] for chunk in chapter["chunks"]}

        plan = plan_merge(load_bundle(self.paths[0]), None, "Keeper", "Mara")
        self.assertEqual(plan.kept["id"], self.mara["id"], "Mara has more lines and survives by default")
        self.assertIn("it has more lines", plan.text)
        self.assertIn("Later book The Return (gains Mara in place of The keeper)", plan.text)
        self.assertIn("accent cue", plan.text)
        result = apply_merge(plan, progress=lambda _: None)
        self.assertTrue(Path(result["backup_directory"]).is_dir())

        merged, registry, _ = _completed_directory(self.paths[0])
        self.assertEqual([row["name"] for row in merged["cast"]["characters"]], ["Mara"])
        mara = merged["cast"]["characters"][0]
        self.assertEqual(mara["aliases"], ["The keeper", "Keeper"])
        self.assertNotIn(keeper_voice, {voice["id"] for voice in merged["cast"]["voices"]})
        self.assertEqual({role["id"] for role in merged["cast"]["roles"]}, {"narrator_main", "mara_talk"})
        by_id = {segment["id"]: segment for segment in merged["segments"]}
        self.assertEqual((by_id["b2:1"]["role_id"], by_id["b2:1"]["voice_id"]), ("mara_talk", mara_voice))
        self.assertNotIn("simultaneous_speakers", by_id["b3:0"])
        self.assertEqual(by_id["b3:0"]["voice_id"], mara_voice)
        self.assertEqual(by_id["b4:1"]["attribution"]["candidates"], ["mara_talk"])
        record = merged["provenance"]["character_merges"][-1]
        self.assertEqual(record["role_map"], {"keeper_talk": "mara_talk"})
        self.assertEqual(sorted(record["revoiced_segments"]), ["b2:1", "b3:0"])
        narrator_voice = self.narrator_voice
        self.assertEqual(set(merged["provenance"]["voice_samples"]["scripts"]), {narrator_voice, mara_voice})
        self.assertEqual(merged["provenance"]["voice_samples"]["cast_fingerprint"], fingerprint(merged["cast"]))
        self.assertEqual(registry["books"][-1]["cast"], merged["cast"])

        later, later_registry, _ = _completed_directory(self.paths[1])
        validate_registry(later_registry)
        continuation_directories(self.paths[1])
        self.assertEqual(later_registry["books"][0]["cast"], merged["cast"])
        self.assertEqual([(row["id"], row["name"], row["voice_id"]) for row in later["cast"]["characters"]],
                         [(self.mara["id"], "Mara", mara_voice)])
        self.assertEqual(later["cast"]["characters"][0]["evidence"],
                         two["cast"]["characters"][0]["evidence"])
        carried = next(voice for voice in later["cast"]["voices"] if voice["id"] == mara_voice)
        self.assertEqual(carried["series_origin"]["kind"], "series_casting_reuse")
        self.assertEqual(next(row for row in later["segments"] if row["id"] == "b1:1")["voice_id"], mara_voice)

        self.assertEqual(self.read(self.paths[0], "voice-accents.json")["accents"],
                         {mara_voice: "light Welsh accent"})
        self.assertEqual(self.read(self.paths[1], "voice-traits.json")["speech_traits"], {})
        self.assertEqual(self.read(self.paths[0], "voice-aliases.json")["aliases"], {self.narrator_voice: mara_voice})
        auditions = self.read(self.paths[0], AUDITIONS)
        self.assertEqual(auditions["cast_fingerprint"], fingerprint(merged["cast"]))
        self.assertEqual(set(auditions["scripts"]), {narrator_voice, mara_voice})

        after_plan = make_plan(load_bundle(self.paths[0]), renderer_config())
        after_chunks = {chunk["segment"]["id"]: chunk["chunk_id"]
                        for chapter in after_plan["chapters"] for chunk in chapter["chunks"]}
        changed = {segment for segment in before_chunks if before_chunks[segment] != after_chunks[segment]}
        self.assertEqual(changed, {"b2:1", "b3:0"}, "only moved lines get new chunk identities")
        self.assertEqual(revoiced_segment_ids(merged["provenance"]), {"b2:1", "b3:0"})

    def test_a_later_book_with_both_entries_is_merged_too_and_earlier_books_are_left_apart(self):
        self.publish(later_characters=(("mara", "Mara", ()), ("keeper", "The keeper", ())),
                     later=[[("Mara and the keeper returned. ", None), ("“Back,”", "keeper"), (" ", None),
                             ("“Again,”", "mara")], [("Rain fell.", None)]])
        plan = plan_merge(load_bundle(self.paths[1]), None, self.mara["id"], self.keeper["voice_id"],
                          keep="The keeper", name="Mara")
        self.assertEqual([book.path for book in plan.books], [self.paths[1]])
        self.assertEqual(plan.earlier, ["The Lantern"])
        self.assertIn("Earlier book(s) keep Mara as a separate entry: The Lantern", plan.text)
        apply_merge(plan, progress=lambda _: None)
        later, registry, _ = _completed_directory(self.paths[1])
        self.assertEqual([(row["id"], row["name"], row["aliases"]) for row in later["cast"]["characters"]],
                         [(self.keeper["id"], "Mara", ["The keeper"])])
        self.assertEqual({row["voice_id"] for row in later["segments"] if row["kind"] == "dialogue"},
                         {self.keeper["voice_id"]})
        earlier, _, _ = _completed_directory(self.paths[0])
        self.assertEqual(len(earlier["cast"]["characters"]), 2)
        self.assertEqual(registry["books"][0]["cast"], earlier["cast"])

    def test_a_character_from_an_earlier_book_is_always_kept_and_the_new_entry_merges_into_it(self):
        _, two = self.publish(
            later_characters=(("keeper", "The keeper", ()), ("stranger", "The stranger", ())),
            later=[[("The keeper returned. ", None), ("“Back,”", "keeper")],
                   [("A stranger spoke. ", None), ("“Hello,”", "stranger"), (" ", None), ("“Again,”", "stranger")],
                   [("“Still here,”", "stranger")]])
        stranger = next(row for row in two["cast"]["characters"] if row["name"] == "The stranger")
        bundle = load_bundle(self.paths[1])
        owned = {stranger["voice_id"]}
        store = SimpleNamespace(canonical_id=lambda voice: voice,
                                load=lambda voice: {"inherited": False} if voice in owned else None)
        plan = plan_merge(bundle, None, "The stranger", "The keeper", store=store)
        self.assertEqual((plan.kept["id"], plan.fixed), (self.keeper["id"], "The Lantern"),
                         "inherited beats more lines and an accepted voice")
        self.assertIn("it comes from an earlier book (The Lantern), so it must be kept", plan.text)
        with self.assertRaisesRegex(ValueError, "comes from an earlier book .* so it must be kept"):
            plan_merge(bundle, None, "The stranger", "The keeper", keep="The stranger", store=store)
        candidate = merge_document(two, receipt(stranger["id"], self.keeper["id"], "The stranger"))
        with self.assertRaisesRegex(ValueError, "a character from an earlier book must be kept"):
            revise_directories({self.paths[1]: candidate}, directories=[self.paths[1]], scope="character-merge",
                               progress=lambda _: None)
        output = StringIO()
        args = SimpleNamespace(first="The stranger", second="The keeper", keep=None, name="The stranger", yes=False,
                               dry_run=False)
        self.assertEqual(run_merge_command(bundle, None, args, input_stream=Terminal("s\ny\n"),
                                           output_stream=output), 0)
        self.assertIn("so it is the one kept", output.getvalue())
        self.assertNotIn("[s]wap", output.getvalue())
        merged, registry, _ = _completed_directory(self.paths[1])
        self.assertEqual([(row["id"], row["name"], row["aliases"]) for row in merged["cast"]["characters"]],
                         [(self.keeper["id"], "The stranger", ["The keeper"])])
        validate_registry(registry)

    def test_an_entry_may_be_merged_into_a_character_only_an_earlier_book_has(self):
        # Book 1's Mara returns in book 2 under another name, and the series check never compared them.
        self.publish(later_characters=(("stranger", "The stranger", ()),),
                     later=[[("A stranger spoke. ", None), ("“Hello,”", "stranger")],
                            [("“Still here,”", "stranger")]])
        bundle = load_bundle(self.paths[1])
        store = SimpleNamespace(canonical_id=lambda voice: voice,
                                load=lambda voice: {"inherited": True} if voice == self.mara["voice_id"] else None)
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        session = SimpleNamespace(bundle=bundle, config=None, store=store, rows=lambda: [
            {"voice_id": row["voice_id"], "label": row["name"], "characters": [row["name"]], "candidates": [],
             "selected": None} for row in bundle["cast"]["characters"]])
        controller = CastController(session, SimpleNamespace(stop=lambda: None), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        stranger = next(row for row in bundle["cast"]["characters"] if row["name"] == "The stranger")
        options = dict(controller.merge_options(controller.row(stranger["voice_id"])))
        self.assertIn("Mara — from The Lantern, not in this book", options[self.mara["id"]])
        self.assertEqual(set(options), {self.mara["id"], self.keeper["id"]},
                         "both earlier characters this book lacks, never the entry itself")
        plan = controller.merge_plan(controller.row(stranger["voice_id"]), self.mara["id"])
        self.assertEqual((plan.kept["id"], plan.fixed, plan.books[0].took_in), (self.mara["id"], "The Lantern", True))
        self.assertIn("from The Lantern, not in this book yet", plan.text)
        self.assertIn("2 line(s) move to Mara's voice", plan.text)
        self.assertEqual(plan_merge(bundle, None, "The stranger", "Mara", store=store).kept["id"], self.mara["id"],
                         "the command names it the same way")
        apply_merge(plan, progress=lambda _: None)
        merged, registry, _ = _completed_directory(self.paths[1])
        mara = next(row for row in merged["cast"]["characters"] if row["id"] == self.mara["id"])
        self.assertEqual((mara["name"], mara["voice_id"], mara["aliases"]), ("Mara", self.mara["voice_id"], ["The stranger"]))
        self.assertNotIn(stranger["id"], {row["id"] for row in merged["cast"]["characters"]})
        spoken = {segment["voice_id"] for segment in merged["segments"] if segment["kind"] != "narration"}
        self.assertEqual(spoken, {self.mara["voice_id"]})
        voice = next(row for row in merged["cast"]["voices"] if row["id"] == self.mara["voice_id"])
        self.assertEqual(voice["series_origin"]["kind"], "series_casting_reuse")
        validate_registry(registry)
        with self.assertRaisesRegex(ValueError, "merge them in an earlier book that has both"):
            plan_merge(load_bundle(self.paths[1]), None, "The keeper", "Mara", store=store)

    def test_rerun_cast_review_compares_characters_only_an_earlier_book_has_with_a_persons_notes(self):
        import contextlib
        from unittest.mock import patch
        from epub_tts_narrator import cast_review
        from epub_tts_narrator.config import DEFAULTS
        from test_cast_review import ReviewClient, Store
        self.publish(later_characters=(("stranger", "The stranger", ()),),
                     later=[[("A stranger spoke. ", None), ("“Hello,”", "stranger")],
                            [("“Still here,”", "stranger")]])
        client = ReviewClient(verdict="?")
        notes = {self.mara["voice_id"]: {"names": ["The stranger"]}}
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        output = StringIO()
        with (patch.object(cast_review, "_renderer_context",
                           return_value={"notes": notes, "store": Store({self.mara["voice_id"]})}),
              patch("sys.stdin", StringIO("m\n")), contextlib.redirect_stdout(output),
              contextlib.redirect_stderr(StringIO())):
            changed = cast_review.review_cast(self.paths[1], config, None, lambda settings: client,
                                              lambda message: None, interactive=True)
        nominate = next(call for call in client.calls if call["mode"] == "cast_review_nominate")
        self.assertIn("Mara||", nominate["cast"])
        self.assertIn("from an earlier book (The Lantern), not in this book's cast", nominate["cast"])
        self.assertIn("The stranger", nominate["notes"])
        self.assertTrue(changed, output.getvalue())
        self.assertIn("your notes say Mara is also called The stranger", output.getvalue())
        merged, _, _ = _completed_directory(self.paths[1])
        self.assertEqual([(row["id"], row["name"]) for row in merged["cast"]["characters"]],
                         [(self.mara["id"], "Mara")])

    def test_a_group_in_a_book_a_later_book_continues_gets_its_own_voices(self):
        # Saving a group's voices rewrites the later book's history too; that once refused every such book.
        from epub_tts_narrator.renderer.ensemble_command import apply as save_ensemble, plan_ensemble
        self.publish()
        plan = plan_ensemble(load_bundle(self.paths[0]), self.keeper["voice_id"], voices=4, mode="alternate")
        save_ensemble(plan, progress=lambda _: None)
        first, _, _ = _completed_directory(self.paths[0])
        lead = next(voice for voice in first["cast"]["voices"] if voice["id"] == self.keeper["voice_id"])
        self.assertEqual((lead["ensemble"]["mode"], len(lead["ensemble"]["members"])), ("alternate", 3))
        self.assertEqual(sum(1 for voice in first["cast"]["voices"] if voice.get("member_of") == lead["id"]), 3)
        _completed_directory(self.paths[1])  # the later book is re-linked and still loads

    def test_the_entry_with_an_accepted_voice_survives_by_default_and_the_person_may_choose(self):
        self.publish()
        bundle = load_bundle(self.paths[0])
        owned = {self.keeper["voice_id"]}
        store = SimpleNamespace(canonical_id=lambda voice: voice,
                                load=lambda voice: {"inherited": False} if voice in owned else None)
        plan = plan_merge(bundle, None, "Mara", "Keeper", store=store)
        self.assertEqual(plan.kept["id"], self.keeper["id"])
        self.assertIn("it already has an accepted voice", plan.text)
        chosen = plan_merge(bundle, None, "Mara", "Keeper", keep="Mara", store=store)
        self.assertEqual((chosen.kept["id"], chosen.reason), (self.mara["id"], "you chose it"))
        self.assertIn("The keeper's accepted recording will no longer be used.", chosen.text)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            plan_merge(bundle, None, "Mara", "Keeper", name="Somebody Else")
        with self.assertRaisesRegex(ValueError, "same cast entry"):
            plan_merge(bundle, None, "Keeper", "The keeper")

    def test_command_shows_the_change_and_saves_only_after_confirmation(self):
        self.publish()
        bundle = load_bundle(self.paths[0])
        original = (self.paths[0] / "analysis.json").read_bytes()
        args = SimpleNamespace(first="Mara", second="Keeper", keep=None, name=None, yes=False, dry_run=False)
        output = StringIO()
        self.assertEqual(run_merge_command(bundle, None, args, input_stream=StringIO("y\n"), output_stream=output), 0)
        self.assertIn("Nothing was changed", output.getvalue())
        self.assertEqual(run_merge_command(bundle, None, args, input_stream=Terminal("n\n"),
                                           output_stream=StringIO()), 0)
        self.assertEqual((self.paths[0] / "analysis.json").read_bytes(), original)
        output = StringIO()
        self.assertEqual(run_merge_command(bundle, None, args, input_stream=Terminal("s\nc\n2\ny\n"),
                                           output_stream=output), 0)
        self.assertIn("Merged Mara into Keeper", output.getvalue())
        merged, _, _ = _completed_directory(self.paths[0])
        self.assertEqual([(row["id"], row["name"]) for row in merged["cast"]["characters"]],
                         [(self.keeper["id"], "Keeper")])
        self.assertEqual(merged["cast"]["characters"][0]["aliases"], ["The keeper", "Mara"])

    def test_two_entries_with_the_same_name_are_told_apart_and_merged_by_id(self):
        document = build("same-name", "Twins", [("mara", "Mara", ()), ("mara2", "Mara", ())],
                         [[("Mara waved. ", None), ("“Hello there,”", "mara")],
                          [("Mara frowned. ", None), ("“Not you again,”", "mara2")],
                          [("“Again,”", "mara2")]])
        document["cast"]["characters"][1]["description"] = "The lighthouse keeper's sister."
        path = self.root / "twins"
        linked = link_analysis(document, fresh_registry(path))
        publish_directory(linked, fresh_registry(path), path, export_bundle)
        first, second = linked["cast"]["characters"]
        bundle = load_bundle(path)
        with self.assertRaisesRegex(ValueError, "names several characters"):
            plan_merge(bundle, None, "Mara", first["id"])
        plan = plan_merge(bundle, None, first["voice_id"], second["id"])
        self.assertEqual(plan.kept["id"], second["id"], "the entry with more lines is kept")
        self.assertIn("The lighthouse keeper's sister.", plan.text)
        self.assertIn("first line: “Not you again,”", plan.text)
        self.assertIn("first line: “Hello there,”", plan.text)
        apply_merge(plan, progress=lambda _: None)
        merged, _, _ = _completed_directory(path)
        self.assertEqual([(row["id"], row["name"], row["aliases"]) for row in merged["cast"]["characters"]],
                         [(second["id"], "Mara", [])])
        self.assertEqual({row["voice_id"] for row in merged["segments"] if row["kind"] == "dialogue"},
                         {second["voice_id"]})

    def test_renderer_cli_dry_run_shows_the_merge_and_changes_nothing(self):
        from contextlib import redirect_stdout
        from epub_tts_narrator.renderer.cli import main
        self.publish()
        config = self.root / "settings.toml"
        config.write_text("", encoding="utf-8")
        before = (self.paths[0] / "analysis.json").read_bytes()
        output = StringIO()
        with redirect_stdout(output):
            status = main(["merge-characters", str(self.paths[0]), "Mara", "Keeper", "--dry-run",
                           "--config", str(config)])
        self.assertEqual(status, 0)
        self.assertIn("Absorb: The keeper", output.getvalue())
        self.assertIn("Dry run: nothing was changed.", output.getvalue())
        self.assertEqual((self.paths[0] / "analysis.json").read_bytes(), before)

    def test_publication_refuses_a_candidate_that_differs_from_its_recorded_merge(self):
        one, _ = self.publish()
        candidate = merge_document(one, receipt(self.mara["id"], self.keeper["id"], "Mara"))
        candidate["segments"][0]["delivery"]["direction"] = "Sneaked in."
        before = (self.paths[0] / "analysis.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "differs from its recorded merge: segments"):
            revise_directories({self.paths[0]: candidate}, directories=self.paths, scope="character-merge",
                               progress=lambda _: None)
        with self.assertRaisesRegex(ValueError, "exactly one merge record"):
            revise_directories({self.paths[0]: deepcopy(one)}, directories=self.paths, scope="character-merge",
                               progress=lambda _: None)
        self.assertEqual((self.paths[0] / "analysis.json").read_bytes(), before)

    def test_unfinished_speaker_decisions_are_restated_for_the_merged_cast(self):
        one, _ = self.publish()
        cache = analysis_cache_directory(self.paths[0])
        segment = next(row for row in one["segments"] if row["id"] == "b4:1")
        decision = {"segment_id": "b4:1", "block_id": "b4", "start": segment["start"], "end": segment["end"],
                    "text_fingerprint": fingerprint(segment["text"]), "selected_roles": ["keeper_talk"],
                    "selected_voices": [self.keeper["voice_id"]],
                    "previous_attribution": deepcopy(segment["attribution"]), "previous_kind": "dialogue",
                    "kind": "dialogue", "simultaneous": False}
        _save_decision_checkpoint(cache, one, [decision], "interrupted")
        apply_merge(plan_merge(load_bundle(self.paths[0]), None, "Mara", "Keeper"), progress=lambda _: None)
        merged, _, _ = _completed_directory(self.paths[0])
        journal = _load_decision_checkpoint(cache, decision_checkpoint_key(merged))
        self.assertEqual(journal["decisions"][0]["selected_roles"], ["mara_talk"])
        self.assertEqual(journal["decisions"][0]["previous_attribution"]["candidates"], ["mara_talk"])
        resumed = prompt_speaker_decisions(merged, input_stream=Terminal(""), output_stream=StringIO(),
                                           decisions_cache=cache)
        replayed = next(row for row in resumed["segments"] if row["id"] == "b4:1")
        self.assertEqual((replayed["role_id"], replayed["attribution"]["basis"]), ("mara_talk", "user"))

    def test_the_narration_a_merged_entry_told_or_followed_is_the_kept_ones(self):
        document = build("solo", "Solo", [("a", "Ann", ()), ("b", "Bea", ())],
                         [[("I walked.", None)], [("She ran.", None)]])
        document["provenance"]["narrator_review"] = {"version": "spans-4", "kind": "tellers", "notes": "", "checked": {},
                                                     "spans": [{"start": "b1", "narrator": "b", "evidence": [], "basis": "analysis"},
                                                               {"start": "b2", "narrator": None, "view": "b", "evidence": [],
                                                                "basis": "analysis"}]}
        merged = merge_document(document, receipt("a", "b", "Ann"))
        self.assertEqual([(span["narrator"], span.get("view")) for span in merged["provenance"]["narrator_review"]["spans"]],
                         [("a", None), (None, "a")])

    def test_merge_maps_simultaneous_groups_changed_voices_and_issue_targets(self):
        document = build("solo", "Solo", [("a", "Ann", ()), ("b", "Bea", ()), ("c", "Cy", ())],
                         [[("“All three!”", ("a", "b", "c"))], [("“Both!”", ("a", "b"))], [("Calm.", None)]])
        document["cast"]["voices"].append({"id": "v_b_young", "description": "Bea, young.", "traits": [],
                                           "derived_from": {"voice_id": "v_b", "kind": "age",
                                                            "instruction": "Younger and brighter.",
                                                            "evidence": [{"block_id": "b3", "quote": "Calm"}]}})
        document["cast"]["roles"].append({"id": "b_young", "kind": "dialogue", "character_id": "b",
                                          "voice_id": "v_b_young", "description": "Bea as a child."})
        document["issues"].append({"id": "i1", "kind": "casting", "target": "v_b", "reason": "Check.",
                                   "resolved": False})
        self.assertEqual(validate_document(document), [])
        merged = merge_document(document, receipt("a", "b", "Bea"))
        self.assertEqual(merged["segments"][0]["simultaneous_speakers"],
                         [{"role_id": "a_talk", "voice_id": "v_a"}, {"role_id": "c_talk", "voice_id": "v_c"}])
        self.assertEqual((merged["segments"][1]["role_id"], merged["segments"][1]["voice_id"]), ("a_talk", "v_a"))
        young = next(voice for voice in merged["cast"]["voices"] if voice["id"] == "v_b_young")
        self.assertEqual(young["derived_from"]["voice_id"], "v_a")
        self.assertEqual(next(role for role in merged["cast"]["roles"] if role["id"] == "b_young")["character_id"], "a")
        self.assertEqual(merged["issues"][0]["target"], "v_a")
        self.assertEqual((merged["cast"]["characters"][0]["name"], merged["cast"]["characters"][0]["aliases"]),
                         ("Bea", ["Ann"]))
        self.assertEqual(resolve_character(merged, "ann")["id"], "a")
        decisions = remap_decisions([{"selected_roles": ["b_talk", "a_talk"], "selected_voices": ["v_b", "v_a"],
                                      "simultaneous": True, "previous_attribution": {"candidates": ["b_talk"]}}],
                                    merged)
        self.assertEqual((decisions[0]["selected_roles"], decisions[0]["simultaneous"]), (["a_talk"], False))
        with self.assertRaisesRegex(ValueError, "names several characters"):
            resolve_character(build("x", "X", [("a", "Sam", ()), ("b", "Sam", ())], [[("Hi.", None)]]), "Sam")


class MergeIntoChangedVoiceTests(unittest.TestCase):
    """Teeth, the dragon inside Wes, merged into Wesley's dragon-man voice: its lines go to that voice."""

    def document(self):
        document = build("solo", "Solo", [("a", "Ann", ()), ("b", "Bea", ()), ("c", "Cy", ())],
                         [[("“Rawr.”", "c")], [("“Both!”", ("a", "b"))], [("Calm.", None)]])
        document["cast"]["voices"].append({"id": "v_b_beast", "description": "Bea, changed.", "traits": [],
                                           "derived_from": {"voice_id": "v_b", "kind": "condition",
                                                            "instruction": "growly, deep",
                                                            "evidence": [{"block_id": "b3", "quote": "Calm"}]}})
        document["cast"]["roles"].append({"id": "b_beast", "kind": "dialogue", "character_id": "b",
                                          "voice_id": "v_b_beast", "description": "Bea, changed."})
        self.assertEqual(validate_document(document), [])
        return document

    def test_the_absorbed_lines_go_to_the_changed_voice_and_publication_recomputes_it(self):
        from epub_tts_narrator.character_merge import changed_voices, validate_character_merge
        document = self.document()
        self.assertEqual(list(changed_voices(document, "b")), ["v_b_beast"])
        merged = merge_document(document, receipt("b", "c", "Bea", into_voice_id="v_b_beast"))
        self.assertEqual((merged["segments"][0]["role_id"], merged["segments"][0]["voice_id"]),
                         ("b_beast", "v_b_beast"))
        self.assertEqual((merged["segments"][1]["simultaneous_speakers"]),
                         [{"role_id": "a_talk", "voice_id": "v_a"}, {"role_id": "b_talk", "voice_id": "v_b"}],
                         "the kept entry's own lines stay on its main voice")
        self.assertNotIn("c", {row["id"] for row in merged["cast"]["characters"]})
        # The absorbed entry's names are the changed voice's own, not the kept character's (changed_voices).
        self.assertNotIn("Cy", next(row for row in merged["cast"]["characters"] if row["id"] == "b")["aliases"])
        beast = next(voice for voice in merged["cast"]["voices"] if voice["id"] == "v_b_beast")
        self.assertEqual(beast["derived_from"]["name"], "Cy")
        self.assertEqual(merged["provenance"]["character_merges"][-1]["into_voice_id"], "v_b_beast")
        validate_character_merge(document, merged)
        plain = merge_document(document, receipt("b", "c", "Bea"))
        self.assertEqual(plain["segments"][0]["voice_id"], "v_b", "without it, the main voice as before")

    def test_only_a_changed_voice_of_the_kept_character_is_accepted(self):
        with self.assertRaisesRegex(ValueError, "not one of Ann's changed voices"):
            merge_document(self.document(), receipt("a", "c", "Ann", into_voice_id="v_b_beast"))


class NamedChangedVoiceTests(MergeIntoChangedVoiceTests):
    """A changed voice the book names (Teeth, Wes's inner dragon) is renamed, repaired and labelled by its name."""

    def test_a_changed_voice_is_named_and_takes_the_name_from_its_characters_aliases(self):
        from epub_tts_narrator.character_rename import rename_changed_voice, validate_character_rename
        document = self.document()
        next(row for row in document["cast"]["characters"] if row["id"] == "b")["aliases"] = ["Fangs", "B"]
        named = rename_changed_voice(document, "v_b_beast", "Fangs")
        beast = next(voice for voice in named["cast"]["voices"] if voice["id"] == "v_b_beast")
        self.assertEqual((beast["derived_from"]["name"], "aliases" in beast["derived_from"]), ("Fangs", False))
        self.assertEqual(next(row for row in named["cast"]["characters"] if row["id"] == "b")["aliases"], ["B"],
                         "a name the character went by moves to its changed voice")
        self.assertEqual(named["provenance"]["character_renames"][-1],
                         {"version": 1, "voice_id": "v_b_beast", "from": None, "to": "Fangs",
                          "old_name_kept_as_alias": False})
        self.assertEqual(validate_document(named), [])
        validate_character_rename(document, named)
        renamed = rename_changed_voice(named, "v_b_beast", "Cy the Beast")
        self.assertEqual(next(voice for voice in renamed["cast"]["voices"] if voice["id"] == "v_b_beast")
                         ["derived_from"]["name"], "Cy the Beast")
        validate_character_rename(document, renamed)
        for name, reason in (("Bea", "own name"), ("Ann", "another cast entry"), ("Cy", "another cast entry")):
            with self.assertRaisesRegex(ValueError, reason):
                rename_changed_voice(document, "v_b_beast", name)
        with self.assertRaisesRegex(ValueError, "No changed voice"):
            rename_changed_voice(document, "v_b", "Fangs")
        with self.assertRaisesRegex(ValueError, "changed voice"):
            from epub_tts_narrator.character_rename import rename_document
            rename_document(named, "a", "Fangs")
        tampered = deepcopy(named)
        tampered["cast"]["characters"][0]["description"] = "Changed too."
        with self.assertRaisesRegex(ValueError, "may change only"):
            validate_character_rename(document, tampered)

    def test_speaker_lists_and_merge_plans_show_a_named_changed_voice_by_its_name(self):
        from epub_tts_narrator.speaker_decisions import _role_label
        named = merge_document(self.document(), receipt("b", "c", "Bea", into_voice_id="v_b_beast"))
        characters = {row["id"]: row for row in named["cast"]["characters"]}
        role = next(role for role in named["cast"]["roles"] if role["id"] == "b_beast")
        self.assertEqual(_role_label(role, characters, named["source"]["book"], named["cast"]["voices"]),
                         "Cy (Bea's changed voice)")
        unnamed = self.document()
        self.assertEqual(_role_label(role, characters, unnamed["source"]["book"], unnamed["cast"]["voices"]),
                         "Bea (condition: growly, deep)")

    def test_merges_made_before_voices_had_names_name_the_voice_without_a_model(self):
        from epub_tts_narrator.changed_voices import merged_names, repair_merged_names
        from epub_tts_narrator.character_rename import validate_character_rename
        merged = merge_document(self.document(), receipt("b", "c", "Bea", into_voice_id="v_b_beast"))
        # As such a merge was saved before: the absorbed names went to the kept character's aliases.
        old = deepcopy(merged)
        beast = next(voice for voice in old["cast"]["voices"] if voice["id"] == "v_b_beast")
        beast["derived_from"].pop("name")
        next(row for row in old["cast"]["characters"] if row["id"] == "b")["aliases"] = ["Cy"]
        self.assertEqual(merged_names(old), {"v_b_beast": ["Cy"]})
        repaired = repair_merged_names(old)
        self.assertEqual(next(voice for voice in repaired["cast"]["voices"] if voice["id"] == "v_b_beast")
                         ["derived_from"]["name"], "Cy")
        self.assertEqual(next(row for row in repaired["cast"]["characters"] if row["id"] == "b")["aliases"], [])
        self.assertEqual(repaired["provenance"]["character_renames"][-1]["basis"], "analysis")
        validate_character_rename(old, repaired)
        self.assertIsNone(repair_merged_names(repaired), "a named voice is never repaired again")
        self.assertIsNone(repair_merged_names(merged))

    def test_the_contract_checks_a_changed_voices_names(self):
        document = self.document()
        beast = next(voice for voice in document["cast"]["voices"] if voice["id"] == "v_b_beast")
        beast["derived_from"].update(name="Teeth", aliases=["FNG", "teeth"])
        self.assertTrue(any("distinct" in error for error in validate_document(document)))
        beast["derived_from"].update(aliases=["FNG"])
        self.assertEqual(validate_document(document), [])
        beast["derived_from"].pop("name")
        self.assertTrue(any("needs a name" in error for error in validate_document(document)))


class EarlierChangedVoiceTests(unittest.TestCase):
    """Book 1 merged Fang (the beast inside Mara) into Mara's changed voice; book 2's read made its own Fang."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.paths = [root / "book-1", root / "book-2"]
        first = build("beast-book-1", "The Lantern", [("mara", "Mara", ()), ("fang", "Fang", ())],
                      [[("Mara waved. ", None), ("“Hello,”", "mara")], [("Fang growled, ", None), ("“Rawr.”", "fang")],
                       [("Her voice deepened.", None)]])
        first["cast"]["voices"].append({"id": "v_mara_beast", "description": "Mara, changed.", "traits": [],
                                        "derived_from": {"voice_id": "v_mara", "kind": "condition",
                                                         "instruction": "growly, deep",
                                                         "evidence": [{"block_id": "b3", "quote": "voice deepened"}]}})
        first["cast"]["roles"].append({"id": "mara_beast", "kind": "dialogue", "character_id": "mara",
                                       "voice_id": "v_mara_beast", "description": "Mara, changed."})
        one = link_analysis(first, fresh_registry(self.paths[0]))
        publish_directory(one, fresh_registry(self.paths[0]), self.paths[0], export_bundle)
        self.mara = next(row for row in one["cast"]["characters"] if row["name"] == "Mara")
        self.changed = next(voice["id"] for voice in one["cast"]["voices"] if "derived_from" in voice)
        second = build("beast-book-2", "The Return", [("mara", "Mara", ()), ("fang", "Fang", ())],
                       [[("Mara smiled. ", None), ("“Back,”", "mara")], [("Fang snarled, ", None), ("“Mine.”", "fang")],
                        [("“Grr,”", "fang")]])
        registry = continuation_registry(self.paths[0], second["source"])
        second["cast"]["characters"][0]["series_identity"] = {
            "character_id": self.mara["id"], "basis": "context", "review_required": False,
            "reason": "Mara returns.", "evidence": [{"block_id": "b1", "quote": "Mara smiled."}]}
        two = link_analysis(second, registry)
        publish_directory(two, registry, self.paths[1], export_bundle, continue_from=self.paths[0])
        self.store = SimpleNamespace(canonical_id=lambda voice: voice, load=lambda voice: None)
        plan = plan_merge(load_bundle(self.paths[0]), None, "Fang", "Mara", store=self.store,
                          into_voice=self.changed)
        apply_merge(plan, progress=lambda _: None)
        book_two = _completed_directory(self.paths[1])[0]
        self.fang = next(row for row in book_two["cast"]["characters"] if row["name"] == "Fang")
        self.assertNotIn(self.changed, {voice["id"] for voice in book_two["cast"]["voices"]},
                         "book 2 has no line in Mara's changed voice of its own")

    def assert_fang_speaks_in_maras_changed_voice(self):
        merged, registry, _ = _completed_directory(self.paths[1])
        self.assertEqual([row["id"] for row in merged["cast"]["characters"]], [self.mara["id"]])
        self.assertNotIn("Fang", merged["cast"]["characters"][0]["aliases"])
        voice = next(voice for voice in merged["cast"]["voices"] if voice["id"] == self.changed)
        self.assertEqual(voice["derived_from"]["name"], "Fang", "the merges named the changed voice")
        self.assertEqual((voice["derived_from"]["voice_id"], voice["derived_from"]["evidence"]),
                         (self.mara["voice_id"], []), "taken in from book 1, citing none of its text")
        self.assertEqual(voice["series_origin"]["kind"], "series_casting_reuse")
        spoken = [segment["voice_id"] for segment in merged["segments"] if segment["kind"] != "narration"]
        self.assertEqual(spoken, [self.mara["voice_id"], self.changed, self.changed])
        self.assertEqual(merged["provenance"]["character_merges"][-1]["into_voice_id"], self.changed)
        self.assertEqual(validate_document(merged), [])
        validate_registry(registry)
        plan = make_plan(load_bundle(self.paths[1]), renderer_config())
        self.assertIn(self.changed, {chunk["segment"].get("voice_id") for chapter in plan["chapters"] for chunk in chapter["chunks"]},
                      "the render speaks Fang's lines in the changed voice")

    def test_while_the_book_renders_a_merge_is_refused_before_anything_is_asked(self):
        import contextlib
        from unittest.mock import patch
        from epub_tts_narrator import cast_review
        from epub_tts_narrator.analysis_revision import BookBusy
        from epub_tts_narrator.config import DEFAULTS
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from test_cast_review import ReviewClient, Store
        from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
        self.addCleanup(acquire_directory_lock(self.paths[1] / ".audio-render.lock").rmdir)
        bundle = load_bundle(self.paths[1])
        session = SimpleNamespace(bundle=bundle, config=None, store=self.store, rows=lambda: [])
        controller = CastController(session, SimpleNamespace(stop=lambda: None), describe_error=str)
        self.addCleanup(controller.close)
        self.assertRegex(controller.blocked("merge"), "^Book-2 is being rendered, and merging characters changes it")
        self.assertIsNone(controller.blocked("rename"), "a rename is saved during a render")
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        with (patch.object(cast_review, "_renderer_context",
                           return_value={"notes": {}, "store": Store({self.fang["voice_id"]})}),
              patch.object(cast_review, "_decide", side_effect=AssertionError("asked while it could not be saved")),
              contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(StringIO())):
            with self.assertRaisesRegex(BookBusy, "is being rendered, and merging Fang into Mara changes it"):
                cast_review.review_cast(self.paths[1], config, None, lambda settings: ReviewClient(verdict="y"),
                                        lambda message: None, interactive=True)

    def test_cast_j_offers_an_earlier_books_changed_voice_and_brings_it_in(self):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        bundle = load_bundle(self.paths[1])
        session = SimpleNamespace(bundle=bundle, config=None, store=self.store, rows=lambda: [
            {"voice_id": row["voice_id"], "label": row["name"], "characters": [row["name"]], "candidates": [],
             "selected": None} for row in bundle["cast"]["characters"]])
        controller = CastController(session, SimpleNamespace(stop=lambda: None), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        options = dict(controller.merge_options(controller.row(self.fang["voice_id"])))
        self.assertIn("Fang (Mara's changed voice) — from The Lantern", options[self.changed])
        plan = controller.merge_plan(controller.row(self.fang["voice_id"]), self.changed)
        self.assertEqual(plan.kept["id"], self.mara["id"])
        self.assertIn("2 line(s) move to Fang (Mara's changed voice)", plan.text)
        apply_merge(plan, progress=lambda _: None)
        self.assert_fang_speaks_in_maras_changed_voice()

    def test_cast_n_names_a_changed_voice_and_cast_notes_are_its_own(self):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        bundle = load_bundle(self.paths[0])
        voices = {voice["id"]: voice for voice in bundle["cast"]["voices"]}
        session = SimpleNamespace(bundle=bundle, config=None, store=self.store, rows=lambda: [
            {"voice_id": self.mara["voice_id"], "label": "Mara", "characters": ["Mara"], "candidates": [],
             "selected": None},
            {"voice_id": self.changed, "label": "Fang (Mara's changed voice)", "characters": [], "candidates": [],
             "selected": None, "derived_from": deepcopy(voices[self.changed]["derived_from"])}])
        controller = CastController(session, SimpleNamespace(stop=lambda: None), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        row = controller.row(self.changed)
        self.assertEqual(controller.rename_value(row), "Fang", "book 1's merge named it")
        with self.assertRaisesRegex(ValueError, "Mara's own name"):
            controller.rename_plan(row, "Mara")
        plan = controller.rename_plan(row, "The Beast")
        self.assertIn("Call Fang (Mara's changed voice)", plan.text)
        self.assertIn("stays as another name", plan.text)
        controller.rename(plan)
        controller.jobs.wait_idle(10)
        voice = next(voice for voice in _completed_directory(self.paths[0])[0]["cast"]["voices"]
                     if voice["id"] == self.changed)
        self.assertEqual((voice["derived_from"]["name"], voice["derived_from"]["aliases"]), ("The Beast", ["Fang"]))

    def test_rerun_cast_review_pairs_a_name_an_earlier_book_gave_a_character_and_reuses_its_changed_voice(self):
        import contextlib
        from unittest.mock import patch
        from epub_tts_narrator import cast_review
        from epub_tts_narrator.config import DEFAULTS
        from test_cast_review import ReviewClient, Store
        own = next(row for row in _completed_directory(self.paths[1])[0]["cast"]["characters"]
                   if row["id"] == self.mara["id"])
        self.assertNotIn("Fang", own["aliases"], "book 2's Mara never had the name; book 1's merge gave it")
        client = ReviewClient(verdict="y")
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        output = StringIO()
        with (patch.object(cast_review, "_renderer_context", return_value={"notes": {}, "store": Store()}),
              contextlib.redirect_stdout(output), contextlib.redirect_stderr(StringIO())):
            changed = cast_review.review_cast(self.paths[1], config, None, lambda settings: client,
                                              lambda message: None, interactive=False)
        self.assertTrue(changed, output.getvalue())
        check = next(call for call in client.calls if call["mode"] == "cast_review_same_person")
        self.assertIn("Fang", check["items"][0]["a"] + check["items"][0]["b"])
        self.assert_fang_speaks_in_maras_changed_voice()


class CastMergeActionTests(unittest.TestCase):
    def controller(self, *, active=False):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        bundle = {"cast": {"characters": [{"id": "c1", "name": "Ann", "voice_id": "v1", "description": "A sailor."},
                                          {"id": "c2", "name": "Ann", "voice_id": "v2",
                                           "description": "The innkeeper's daughter."}]},
                  "chapters": [{"rows": [{"voice_id": "v2"}, {"voice_id": "vn"},
                                         {"voice_id": None, "simultaneous_speakers": [{"voice_id": "v1"},
                                                                                      {"voice_id": "v2"}]}]}]}
        session = SimpleNamespace(bundle=bundle, config={}, store=None, rows=lambda: [
            {"voice_id": "vn", "label": "Narrator", "characters": [], "candidates": [], "selected": None},
            {"voice_id": "v1", "label": "Ann", "characters": ["Ann"], "candidates": [], "selected": None},
            {"voice_id": "v2", "label": "Ann", "characters": ["Ann"], "candidates": [], "selected": None}])
        controller = CastController(session, SimpleNamespace(stop=lambda: None),
                                    describe_error=lambda error: str(error))
        self.addCleanup(controller.close)
        controller.refresh()
        return controller

    def test_another_characters_changed_voice_is_offered_and_its_own_row_offers_the_characters(self):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        bundle = {"cast": {"characters": [{"id": "c1", "name": "Wesley", "voice_id": "v1", "description": ""},
                                          {"id": "c2", "name": "Teeth", "voice_id": "v2", "description": ""}],
                           "voices": [{"id": "v1"}, {"id": "v2"},
                                      {"id": "v1_x2", "derived_from": {"voice_id": "v1", "kind": "condition",
                                                                       "instruction": "dragon-man"}}],
                           "roles": [{"id": "r1", "character_id": "c1", "voice_id": "v1", "kind": "dialogue"},
                                     {"id": "r1x", "character_id": "c1", "voice_id": "v1_x2", "kind": "dialogue"},
                                     {"id": "r2", "character_id": "c2", "voice_id": "v2", "kind": "dialogue"}]},
                  "chapters": [{"rows": [{"voice_id": "v2"}, {"voice_id": "v1_x2"}]}]}
        derived = {"voice_id": "v1", "kind": "condition", "instruction": "dragon-man"}
        session = SimpleNamespace(bundle=bundle, config={}, store=None, rows=lambda: [
            {"voice_id": "v1", "label": "Wesley", "characters": ["Wesley"], "candidates": [], "selected": None},
            {"voice_id": "v2", "label": "Teeth", "characters": ["Teeth"], "candidates": [], "selected": None},
            {"voice_id": "v1_x2", "label": "Wesley (condition)", "characters": [], "candidates": [],
             "selected": None, "derived_from": derived}])
        controller = CastController(session, SimpleNamespace(stop=lambda: None), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        offered = dict(controller.merge_options(controller.row("v2")))
        self.assertIn("v1_x2", offered)
        self.assertIn("Wesley's changed voice (condition: dragon-man) — Teeth becomes Wesley", offered["v1_x2"])
        self.assertEqual([value for value, _ in controller.merge_options(controller.row("v1_x2"))], ["v2"])

    def test_only_characters_own_voices_are_offered_and_a_merge_waits_for_jobs(self):
        controller = self.controller()
        self.assertEqual(controller.merge_options(controller.row("v1")),
                         [("v2", "Ann — missing, 2 line(s) · The innkeeper's daughter.  (v2)")])
        with self.assertRaisesRegex(ValueError, "not a character's own voice"):
            controller.merge_options(controller.row("vn"))
        import threading
        release = threading.Event()
        controller.jobs.submit("Busy", release.wait)
        self.addCleanup(release.set)
        with self.assertRaisesRegex(ValueError, "Wait for the running and queued jobs"):
            controller.merge(SimpleNamespace(absorbed={"name": "Bea", "voice_id": "v2"}, name="Ann",
                                             kept={"voice_id": "v1"}, books=[]))
        self.assertIn("Wait for the running and queued jobs", controller.blocked("rename"),
                      "said before any dialog opens")


def highlighted(table):
    from epub_tts_narrator.tui_widgets import highlighted_key
    return highlighted_key(table)


class CastColumnFitTests(unittest.TestCase):
    def test_columns_take_what_they_need_when_it_fits_and_share_the_room_when_it_does_not(self):
        from epub_tts_narrator.renderer.cast_tui import MIN_COLUMN, fit_columns
        self.assertEqual(fit_columns(120, ["Ann", "Belgarath"], ["accepted"], ["", "uses v-ann"]), (9, 10))
        voice, note = fit_columns(60, ["x" * 80], ["accepted"], ["y" * 50])
        self.assertEqual(voice + note, 60 - 8 - len("accepted"))
        self.assertGreater(voice, note, "the name keeps most of the room")
        self.assertEqual(fit_columns(60, ["x" * 80], ["accepted"], [""]), (40, 4),
                         "an empty note column leaves the name the rest")
        self.assertEqual(fit_columns(10, ["x" * 80], ["needs regeneration"], ["y" * 50]), (MIN_COLUMN, MIN_COLUMN))


class CastScreenMergeTests(unittest.IsolatedAsyncioTestCase):
    async def test_cast_table_columns_fit_the_screen_width_and_refit_when_it_changes(self):
        import asyncio
        from cast_tui_fixtures import FakePlayer, FakeSession, voice_row
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        long_name = "Belgarath (condition: Weakened, rushed, unfocused from exhaustion, barely awake)"
        session = FakeSession([voice_row("v-bel", "Belgarath"), voice_row("v-ann", "Ann"),
                               voice_row("v-bel-tired", long_name,
                                         derived={"voice_id": "v-bel", "kind": "condition", "instruction": "x"})])
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        app = CastApp(controller, title="Fixture Book", startup=False)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            table = app.query_one("#voices", DataTable)
            table.focus()
            table.move_cursor(row=2)
            await pilot.pause()
            shown = str(table.get_row("v-bel-tired")[0])
            self.assertTrue(shown.endswith("…") and long_name.startswith(shown[:-1]))
            self.assertLessEqual(sum(column.get_render_width(table) for column in table.ordered_columns),
                                 table.size.width, "the columns fit inside the table")
            self.assertIn(long_name, str(app.query_one("#detail").render()))
            await pilot.resize_terminal(300, 40)
            await pilot.pause(0.7)
            self.assertEqual(str(table.get_row("v-bel-tired")[0]), long_name, "a wide screen shows the name whole")
            self.assertEqual(highlighted(table), "v-bel-tired", "refitting keeps the highlighted row")
            await pilot.resize_terminal(100, 40)
            await pilot.pause(0.7)
            self.assertTrue(str(table.get_row("v-bel-tired")[0]).endswith("…"))
            self.assertLessEqual(sum(column.get_render_width(table) for column in table.ordered_columns),
                                 table.size.width)

    async def test_shift_j_picks_the_same_character_and_its_survivor_confirms_and_reopens_the_cast(self):
        plans, apply = await self.merge_in_cast_screen(fixed="")
        self.assertEqual(plans, [("v-ava", "v-ben", None), ("v-ava", "v-ben", "v-ben")])
        self.assertEqual(apply.call_args.args[0].kept["name"], "Ben")

    async def test_a_character_from_an_earlier_book_is_kept_without_offering_a_choice(self):
        plans, apply = await self.merge_in_cast_screen(fixed="Book One")
        self.assertEqual(plans, [("v-ava", "v-ben", None)])
        self.assertEqual(apply.call_args.args[0].kept["name"], "Ava")

    async def test_a_merge_rename_or_revision_that_cannot_be_saved_now_opens_no_dialog(self):
        import asyncio
        from cast_tui_fixtures import FakePlayer, FakeSession
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        session = FakeSession()
        session.store = None
        session.bundle = {"cast": {"characters": [{"id": "c-ava", "name": "Ava", "voice_id": "v-ava"},
                                                  {"id": "c-ben", "name": "Ben", "voice_id": "v-ben"}]}}
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        asked = []
        controller.blocked = lambda action, directories=None: asked.append(action) or "book is being rendered"
        app = CastApp(controller, title="Fixture Book", startup=False)
        async with app.run_test(size=(160, 45)) as pilot:
            app.query_one("#voices", DataTable).focus()
            await pilot.pause()
            base = app.screen
            for key in ("J", "N", "i"):
                await pilot.press(key)
                await pilot.pause()
                self.assertIs(app.screen, base, f"{key} opened a dialog it could not save")
        self.assertEqual(asked, ["merge", "rename", "revise"])

    async def merge_in_cast_screen(self, *, fixed):
        import asyncio
        from unittest.mock import patch
        from cast_tui_fixtures import FakePlayer, FakeSession
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        session = FakeSession()
        session.store = None
        session.bundle = {"cast": {"characters": [{"id": "c-ava", "name": "Ava", "voice_id": "v-ava"},
                                                  {"id": "c-ben", "name": "Ben", "voice_id": "v-ben"}]}}
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        plans = []

        def merge_plan(row, other, keep=None):
            plans.append((row["voice_id"], other["voice_id"], keep and keep["voice_id"]))
            kept, absorbed = ({"voice_id": "v-ben", "name": "Ben"}, {"voice_id": "v-ava", "name": "Ava"}) \
                if keep else ({"voice_id": "v-ava", "name": "Ava"}, {"voice_id": "v-ben", "name": "Ben"})
            return SimpleNamespace(kept=kept, absorbed=absorbed, name=kept["name"], reason="it has more lines",
                                   kept_voice="accepted voice", absorbed_voice="no accepted voice yet",
                                   kept_lines=3, absorbed_lines=1, fixed=fixed, books=[],
                                   text=f"Keep {kept['name']}, absorb {absorbed['name']}.")
        controller.merge_plan = merge_plan
        app = CastApp(controller, title="Fixture Book", startup=False)
        with patch("epub_tts_narrator.renderer.character_merge_command.apply_merge") as apply:
            async with app.run_test(size=(160, 45)) as pilot:
                table = app.query_one("#voices", DataTable)
                table.focus()
                await pilot.pause()
                await pilot.press("J")
                self.assertIsInstance(app.screen, ChoiceScreen)
                await pilot.press("B", "e", "n", "enter")
                if not fixed:
                    self.assertIsInstance(app.screen, ChoiceScreen)
                    await pilot.press("down", "enter")
                self.assertIsInstance(app.screen, ConfirmScreen)
                await pilot.press("y")
                controller.jobs.wait_idle(5)
                await pilot.pause(1)
        self.assertTrue(controller.reopen)
        return plans, apply


if __name__ == "__main__":
    unittest.main()
