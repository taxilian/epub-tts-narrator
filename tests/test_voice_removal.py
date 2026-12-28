"""Voices no line of the book is said in are deleted from its cast; everything the book needs stays."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from epub_tts_narrator import ui_flows
from epub_tts_narrator.analysis_directory import (_completed_directory, continuation_registry, fresh_registry,
                                                  publish_directory)
from epub_tts_narrator.analysis_revision import read_for_revision, revise_directories
from epub_tts_narrator.audition_scripts import FILENAME as AUDITIONS
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.renderer import cast_flows
from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.renderer.voice_removal_command import Removals, apply_removal, plan_removal, prune_command
from epub_tts_narrator.series import link_analysis, validate_registry
from epub_tts_narrator.voice_removal import Uses, remove_voices
from cast_tui_fixtures import FakePlayer, voice_row
from shared_fixtures import renderer_config
from test_character_merge import AUDITION, build


LINES = [[("Mara waved to Jon and Old Tam. ", None), ("“Hello,” ", "mara"), ("she said.", None)],
         [("Rain fell.", None)]]


def quiet(_):
    pass


class Books:
    """Mara speaks in book 1; Jon and Old Tam are only named there. Jon speaks in book 2."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.first, self.second = root / "book-1", root / "book-2"
        document = build("removal-1", "The Lantern", [("mara", "Mara", ()), ("jon", "Jon", ()), ("tam", "Old Tam", ())],
                         LINES)
        one = link_analysis(document, fresh_registry(self.first))
        publish_directory(one, fresh_registry(self.first), self.first, export_bundle)
        self.voice = {row["name"]: row["voice_id"] for row in one["cast"]["characters"]}
        self.ids = {row["name"]: row["id"] for row in one["cast"]["characters"]}
        self.series = one["provenance"]["series"]["series_id"]

    def later_book(self, *, jon_speaks=True):
        document = build("removal-2", "The Return", [("jon", "Jon", ()), ("ada", "Ada", ()), ("bo", "Bo", ())],
                         [[("Jon came back. ", None), ("“Again,”", "jon" if jon_speaks else "ada")]])
        document["cast"]["characters"][0]["series_identity"] = {
            "character_id": self.ids["Jon"], "basis": "context", "review_required": False,
            "reason": "The same man.", "evidence": [{"block_id": "b1", "quote": "Jon came back."}]}
        registry = continuation_registry(self.first, document["source"])
        publish_directory(link_analysis(document, registry), registry, self.second, export_bundle,
                          continue_from=self.first)

    def write(self, path, name, record):
        (path / name).write_text(json.dumps(record), encoding="utf-8")

    def read(self, path, name):
        return json.loads((path / name).read_text(encoding="utf-8"))

    def delete(self, *names):
        plan = plan_removal(load_bundle(self.first), None, [self.voice[name] for name in names])
        return plan, apply_removal(plan, progress=quiet)

    def unused(self, path):
        found, kept = Removals(load_bundle(path), None).unused()
        return [name for _, name, _ in found], kept

    def names(self, path=None):
        return [row["name"] for row in _completed_directory(path or self.first)[0]["cast"]["characters"]]


class VoiceRemovalTests(Books, unittest.TestCase):
    def test_only_voices_nothing_needs_are_offered(self):
        self.assertEqual(self.unused(self.first), (["Jon", "Old Tam"], []))

    def test_deleting_takes_the_character_its_role_and_settings_and_changes_no_audio(self):
        before = make_plan(load_bundle(self.first), renderer_config())
        cast = _completed_directory(self.first)[0]["cast"]
        source = fingerprint(_completed_directory(self.first)[0]["source"])
        book = self.read(self.first, "manifest.json")["book"]["id"]

        def setting(name, form, field, values):
            self.write(self.first, name, {"format": form, "version": 1, "series_id": self.series, "book_id": book,
                                          field: values})
        setting("voice-accents.json", "audiobook-book-voice-accents", "accents",
                {self.voice["Mara"]: "light Welsh accent", self.voice["Old Tam"]: "broad Scots accent"})
        setting("voice-effects.json", "audiobook-book-voice-effects", "effects", {self.voice["Old Tam"]: {}})
        self.write(self.first, "voice-aliases.json", {
            "format": "audiobook-book-voice-aliases", "version": 2, "series_id": self.series, "book_id": book,
            "aliases": {}, "own_voices": [self.voice["Old Tam"]]})
        self.write(self.first, AUDITIONS, {
            "version": 1, "source_fingerprint": source, "cast_fingerprint": fingerprint(cast),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in cast["voices"]}})
        plan, result = self.delete("Old Tam")
        self.assertIn("Delete Old Tam from the cast of The Lantern?", plan.text)
        self.assertIn("Also deleted: what was set for it (accent cue, voice effect, audition script).", plan.text)
        self.assertTrue(Path(result["backup_directory"]).is_dir())
        document, registry, _ = _completed_directory(self.first)
        self.assertEqual(validate_document(document), [])
        validate_registry(registry)
        self.assertEqual(self.names(), ["Mara", "Jon"])
        self.assertNotIn(self.voice["Old Tam"], [voice["id"] for voice in document["cast"]["voices"]])
        self.assertNotIn(self.ids["Old Tam"], [role.get("character_id") for role in document["cast"]["roles"]])
        self.assertEqual(self.read(self.first, "voice-accents.json")["accents"],
                         {self.voice["Mara"]: "light Welsh accent"})
        self.assertEqual(self.read(self.first, "voice-effects.json")["effects"], {})
        aliases = self.read(self.first, "voice-aliases.json")
        self.assertEqual((aliases["version"], "own_voices" in aliases), (1, False))
        scripts = self.read(self.first, AUDITIONS)
        self.assertEqual(scripts["cast_fingerprint"], fingerprint(document["cast"]))
        self.assertNotIn(self.voice["Old Tam"], scripts["scripts"])
        after = make_plan(load_bundle(self.first), renderer_config())
        self.assertEqual([[chunk["chunk_id"] for chunk in chapter["chunks"]] for chapter in after["chapters"]],
                         [[chunk["chunk_id"] for chunk in chapter["chunks"]] for chapter in before["chapters"]])

    def test_a_voice_a_later_book_uses_stays_with_the_settings_it_takes_from_here(self):
        self.later_book()
        found, kept = self.unused(self.first)
        self.assertEqual(found, ["Old Tam"])
        self.assertEqual(kept, [("Jon", "used in The Return, which takes its voice and settings from this book")])
        with self.assertRaisesRegex(ValueError, "Jon is used in The Return"):
            self.delete("Jon", "Old Tam")
        self.assertEqual(self.names(), ["Mara", "Jon", "Old Tam"])

    def test_a_voice_from_an_earlier_book_is_not_this_books_to_delete(self):
        self.later_book(jon_speaks=False)
        self.assertEqual(self.unused(self.second), (["Bo"], []), "Jon has no line here either, but came from book 1")
        with self.assertRaisesRegex(ValueError, "Jon is from The Lantern, an earlier book"):
            plan_removal(load_bundle(self.second), None, [self.voice["Jon"]])

    def prune(self, path):
        said = io.StringIO()
        with redirect_stdout(said):
            self.assertEqual(prune_command(load_bundle(path), self.config(path)), 0)
        return said.getvalue()

    def config(self, path):
        from epub_tts_narrator.renderer.book_context import resolve_book_config
        config = renderer_config()
        for section, key in (("voices", "directory"), ("render", "work_dir"), ("render", "output_dir")):
            config.get(section, {}).pop(key, None)
        return resolve_book_config(load_bundle(path), config)

    def test_prune_deletes_them_all_without_asking_and_says_what_stays(self):
        self.later_book()
        said = self.prune(self.first)
        self.assertIn("Deleting 1 unused voice from the cast of The Lantern: Old Tam.", said)
        self.assertIn("Kept, used in The Return, which takes its voice and settings from this book: Jon.", said)
        self.assertEqual(self.names(), ["Mara", "Jon"])
        self.assertIn("No unused voices to delete", self.prune(self.first))
        self.assertIn(": Ada, Bo.", self.prune(self.second))
        self.assertEqual(self.names(self.second), ["Jon"])

    def test_the_prune_option_is_an_action_of_cast(self):
        from epub_tts_narrator.renderer.cli import parser, shell_spec
        argv = ["cast", str(self.first), "--prune"]
        args = parser().parse_args(argv)
        self.assertEqual(args.action, "prune")
        self.assertEqual(parser().parse_args(argv[:2]).action, "interactive")
        spec = shell_spec(args, argv)
        self.assertEqual((spec.layout, spec.loads_model), ("task", False), "no screen of its own, no speech model")

    def test_a_later_book_that_does_not_use_the_character_keeps_it(self):
        self.later_book(jon_speaks=False)
        later = _completed_directory(self.second)[0]
        plan, _ = self.delete("Jon", "Old Tam")
        self.assertIn("Still in The Return: Jon.", plan.text)
        self.assertEqual(self.names(), ["Mara"])
        document, registry, _ = _completed_directory(self.second)
        self.assertEqual((document["cast"], document["segments"]), (later["cast"], later["segments"]))
        validate_registry(registry)
        self.assertEqual([row["name"] for row in registry["books"][0]["cast"]["characters"]], ["Mara"])

    def test_a_later_books_shared_recording_keeps_the_voice(self):
        self.later_book()
        self.write(self.second, "voice-aliases.json", {
            "format": "audiobook-book-voice-aliases", "version": 1, "series_id": self.series, "book_id": "removal-2",
            "aliases": {self.voice["Jon"]: self.voice["Old Tam"]}})
        with self.assertRaisesRegex(ValueError, "Old Tam is used in The Return"):
            self.delete("Old Tam")
        self.assertEqual(self.names(), ["Mara", "Jon", "Old Tam"])

    def test_a_voice_with_lines_and_the_narrator_stay(self):
        document = _completed_directory(self.first)[0]
        with self.assertRaisesRegex(ValueError, "Mara is heard in 1 passage of this book"):
            remove_voices(document, [self.voice["Mara"]])
        narrator = next(role["voice_id"] for role in document["cast"]["roles"] if role["id"] == "narrator_main")
        for segment in document["segments"]:
            if segment["role_id"] == "narrator_main":
                segment.update(kind="dialogue", role_id="mara_talk", voice_id=self.voice["Mara"])
        with self.assertRaisesRegex(ValueError, "the book's narrator, who also says its opening and ending"):
            remove_voices(document, [narrator])

    def test_another_voice_using_its_recording_keeps_it_unless_both_go(self):
        store = SimpleNamespace(load=lambda _: None, canonical_id=lambda voice: (
            self.voice["Old Tam"] if voice == self.voice["Jon"] else voice))
        bundle = load_bundle(self.first)
        with self.assertRaisesRegex(ValueError, "Old Tam is the voice Jon uses: delete both"):
            plan_removal(bundle, None, [self.voice["Old Tam"]], store=store)
        plan_removal(bundle, None, [self.voice["Old Tam"], self.voice["Jon"]], store=store)

    def test_a_save_that_changes_more_is_refused(self):
        document, _, receipt = read_for_revision(self.first)
        candidate = remove_voices(document, [self.voice["Old Tam"]])
        candidate["cast"]["characters"][0]["name"] = "Mary"
        with self.assertRaisesRegex(ValueError, "changes more than the voices it records"):
            revise_directories({self.first: candidate}, expected_manifest_hashes=receipt, scope="voice-removal",
                               progress=quiet)


class NeededVoicesTests(unittest.TestCase):
    def document(self, **options):
        return build("needed", "The Lantern", [("mara", "Mara", ()), ("jon", "Jon", ()), ("tam", "Old Tam", ())],
                     options.get("lines", LINES))

    def test_a_character_heard_only_in_a_changed_voice_stays(self):
        document = self.document()
        cast = document["cast"]
        cast["voices"].append({"id": "v_old", "description": "Jon, older.", "traits": [], "derived_from": {
            "voice_id": "v_jon", "kind": "aging", "instruction": "older", "evidence": [
                {"block_id": "b1", "quote": "Jon"}]}})
        cast["roles"].append({"id": "jon_old", "kind": "dialogue", "character_id": "jon", "voice_id": "v_old",
                              "description": "Jon, older."})
        self.assertIn("v_old", Uses(document).removable())
        self.assertEqual([row["id"] for row in remove_voices(document, ["v_old"])["cast"]["characters"]],
                         ["mara", "jon", "tam"], "the character keeps its main voice")
        gone = remove_voices(document, ["v_jon"])
        self.assertNotIn("v_old", [voice["id"] for voice in gone["cast"]["voices"]], "made from the voice deleted")
        line = next(segment for segment in document["segments"] if segment["role_id"] == "mara_talk")
        line.update(role_id="jon_old", voice_id="v_old")
        self.assertRegex(Uses(document).reason(["v_jon"]), r"^Jon stays: Jon \(aging: older\) is heard in 1 passage")

    def test_a_possible_speaker_of_an_unassigned_passage_stays(self):
        document = self.document(lines=[*LINES, [("“Who is there?”", "?")]])
        self.assertIn("without a speaker", Uses(document).reason(["v_jon"]))
        self.assertEqual(Uses(document).removable(), [])

    def test_a_groups_named_voice_stays_until_the_group_goes(self):
        document = self.document()
        voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
        voices["v_jon"]["ensemble"] = {"mode": "unison", "members": ["v_tam", "v_pool"], "basis": "user"}
        document["cast"]["voices"].append({"id": "v_pool", "description": "Another.", "traits": [],
                                           "member_of": "v_jon"})
        self.assertEqual(validate_document(document), [])
        self.assertIn("is one of the voices Jon is heard as", Uses(document).reason(["v_tam"]))
        self.assertIn("is one of the voices Jon is heard as", Uses(document).reason(["v_pool"]))
        gone = remove_voices(document, ["v_jon"])
        self.assertEqual([voice["id"] for voice in gone["cast"]["voices"]], ["vn", "v_mara", "v_tam"])

    def test_a_narrators_leftover_voice_goes_and_the_character_stays(self):
        document = self.document()
        document["cast"]["voices"].append({"id": "v_left", "description": "A narrator.", "traits": []})
        self.assertIn("v_left", Uses(document).removable())
        document["cast"]["roles"].append({"id": "narrator_mara", "kind": "narration", "character_id": "mara",
                                          "voice_id": "v_left", "description": "Mara tells it."})
        gone = remove_voices(document, ["v_left"])
        self.assertEqual(len(gone["cast"]["characters"]), 3)
        self.assertNotIn("narrator_mara", [role["id"] for role in gone["cast"]["roles"]])

    def test_open_questions_about_it_go_and_settled_ones_stay(self):
        document = self.document()
        document["issues"] = [
            {"id": "i1", "kind": "casting", "target": "tam", "reason": "Unsure.", "resolved": False},
            {"id": "i2", "kind": "casting", "target": "v_tam", "reason": "Settled.", "resolved": True},
            {"id": "i3", "kind": "casting", "target": "mara", "reason": "Unsure.", "resolved": False}]
        self.assertEqual([issue["id"] for issue in remove_voices(document, ["v_tam"])["issues"]], ["i2", "i3"])


class CastActionTests(Books, unittest.TestCase):
    """The same deletion from the cast screen's actions, which the terminal and the web page share."""

    def controller(self):
        bundle = load_bundle(self.first)
        unused = [dict(voice_row(self.voice[name], name), unused=True) for name in ("Jon", "Old Tam")]
        session = SimpleNamespace(bundle=bundle, config=None, rows=lambda: [voice_row(self.voice["Mara"], "Mara")],
                                  unused_rows=lambda: deepcopy(unused),
                                  store=SimpleNamespace(canonical_id=lambda voice: voice, load=lambda _: None))
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        controller.toggle_all()
        return controller

    def begin(self, controller, flow_id, name=None):
        return ui_flows.begin(cast_flows.FLOWS[flow_id].flow, controller, {
            "voice_id": self.voice[name] if name else None, "take": None, "job": None})

    def waited(self, flow, item):
        """The flow's next question or ending, once what it waits for is worked out."""
        while getattr(item, "kind", None) == "wait":
            item = flow.answer(item.compute())
        return item

    def test_a_voice_from_an_earlier_book_has_no_delete_action(self):
        controller = self.controller()
        controller._earlier_voices = {self.voice["Jon"]: "The First Lantern"}
        available = cast_flows.FLOWS["remove_voice"].available
        self.assertEqual([available(controller, {"voice_id": self.voice[name]}) for name in ("Jon", "Old Tam")],
                         [False, True])

    def test_deleting_the_highlighted_voice_asks_then_saves_and_reopens(self):
        controller = self.controller()
        available = cast_flows.FLOWS["remove_voice"].available
        self.assertTrue(available(controller, {"voice_id": self.voice["Old Tam"]}))
        self.assertFalse(available(controller, {"voice_id": self.voice["Mara"]}), "Mara has a line")
        flow, wait = self.begin(controller, "remove_voice", "Old Tam")
        self.assertEqual(wait.kind, "wait", "a long series takes seconds to check: the screen stays usable")
        ask = self.waited(flow, wait)
        self.assertEqual((ask.kind, ask.yes, ask.danger), ("confirm", "Delete", True))
        self.assertEqual(self.names(), ["Mara", "Jon", "Old Tam"], "nothing changes before the answer")
        flow.answer(True).work()
        self.assertTrue(controller.jobs.wait_idle(20))
        self.assertEqual(self.names(), ["Mara", "Jon"])
        self.assertTrue(controller.reopen)

    def test_all_the_unused_ones_at_once(self):
        controller = self.controller()
        flow, item = self.begin(controller, "remove_unused")
        self.waited(flow, item)
        ask = self.waited(flow, flow.answer("all"))
        self.assertIn("Jon, Old Tam.", ask.message)
        flow.answer(True).work()
        self.assertTrue(controller.jobs.wait_idle(20))
        self.assertEqual(self.names(), ["Mara"])

    def test_the_keys_on_the_full_screen(self):
        import asyncio
        from textual.widgets import DataTable
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.tui_widgets import ConfirmScreen
        controller = self.controller()
        app = CastApp(controller, title="The Lantern", startup=False)

        async def until(pilot, condition):
            for _ in range(200):
                if condition():
                    return
                await pilot.pause(0.02)
            self.fail("the screen did not get there")

        async def run():
            async with app.run_test(size=(140, 45)) as pilot:
                await pilot.pause()
                voices = app.query_one("#voices", DataTable)
                voices.move_cursor(row=voices.get_row_index(self.voice["Old Tam"]))
                await pilot.press("backspace")
                await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                self.assertEqual(self.names(), ["Mara", "Jon", "Old Tam"])
                await pilot.press("y")
                await until(pilot, lambda: self.names() == ["Mara", "Jon"])
        asyncio.run(run())

    def test_a_voice_with_a_line_is_refused_with_the_reason(self):
        flow, wait = self.begin(self.controller(), "remove_voice", "Mara")
        ending = self.waited(flow, wait)
        self.assertIsInstance(ending, ui_flows.Refused)
        self.assertIn("Mara is heard in 1 passage of this book", ending.reason)

    def test_several_are_chosen_from_the_unused_ones(self):
        controller = self.controller()
        flow, ask = self.begin(controller, "remove_unused", "Jon")
        ask = self.waited(flow, ask)
        self.assertEqual([option.value for option in ask.choices], ["chosen", "all"])
        ask = flow.answer("chosen")
        self.assertEqual([option.label for option in ask.choices], ["Jon", "Old Tam"])
        self.assertEqual(ask.selected, [self.voice["Jon"]], "the highlighted one is marked")
        ask = self.waited(flow, flow.answer([self.voice["Jon"], self.voice["Old Tam"]]))
        self.assertIn("these 2 voices", ask.message)
        flow.answer(True).work()
        self.assertTrue(controller.jobs.wait_idle(20))
        self.assertEqual(self.names(), ["Mara"])
        ending = self.waited(*self.begin(self.controller(), "remove_unused"))
        self.assertIn("no unused voices that started in this book", ending.reason)


if __name__ == "__main__":
    unittest.main()
