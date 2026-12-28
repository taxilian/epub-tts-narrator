"""Book-local line ignores: sidecar binding, render plan, render/assemble, and both review-ui views."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest

from epub_tts_narrator import chapter_ignores, line_ignores
from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
from epub_tts_narrator.renderer.common import file_hash, read_json, write_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
from epub_tts_narrator.renderer.workflow import RenderBlocked, assemble
from shared_fixtures import render_after_casting as render
from epub_tts_narrator.review_tui import ReviewApp
from audition_fixtures import prepare_document
from shared_fixtures import renderer_config
from test_chapter_ignores import exported_book, multi_chapter_document
from test_contracts import valid_document
from tests.test_review_tui import FakeScreen, RevisionStub, publish_book
import test_renderer_workflow as fixtures


def notify_noop(_):
    return None


def chunk_ids(chapter):
    return [chunk["chunk_id"] for chunk in chapter["chunks"]]


class ResolveTests(unittest.TestCase):
    """Entries bind segment ID, block ID and the words; they never move to other words."""

    def setUp(self):
        self.document = valid_document()  # b1: s1 "Mara said softly, " + s2 "“Hello.”"; b2: s3

    def entry(self, segment_id):
        segment = next(s for s in self.document["segments"] if s["id"] == segment_id)
        return line_ignores.entry_for(segment)

    def test_an_unchanged_segment_resolves_to_itself(self):
        self.assertEqual(line_ignores.resolve([self.entry("s2")], self.document), (frozenset({"s2"}), []))

    def test_a_resplit_paragraph_keeps_the_choice_on_the_same_words_under_a_new_id(self):
        entry = self.entry("s2")
        self.document["segments"][1]["id"] = "b1:18:26"
        self.assertEqual(line_ignores.resolve([entry], self.document), (frozenset({"b1:18:26"}), []))

    def test_changed_words_make_the_choice_stale_instead_of_ignoring_other_words(self):
        entry = self.entry("s2")
        self.document["segments"][1]["text"] = "“Goodbye.”"
        self.assertEqual(line_ignores.resolve([entry], self.document), (frozenset(), [entry]))

    def test_the_same_words_twice_in_one_paragraph_are_ambiguous_and_stale(self):
        entry = dict(self.entry("s2"), segment_id="gone")
        copy = dict(deepcopy(self.document["segments"][1]), id="s2b")
        self.document["segments"].insert(2, copy)
        self.assertEqual(line_ignores.resolve([entry], self.document), (frozenset(), [entry]))

    def test_a_segment_moved_to_another_paragraph_is_stale(self):
        entry = dict(self.entry("s3"), block_id="b1")
        self.assertEqual(line_ignores.resolve([entry], self.document), (frozenset(), [entry]))


class SidecarTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = exported_book(multi_chapter_document(mara_in_every_chapter=True), self.temp)
        self.bundle = load_bundle(self.directory)
        self.view = chapter_ignores.bundle_document(self.bundle)
        self.hash = self.bundle["bundle_hash"]

    def save(self, **kwargs):
        return line_ignores.save(self.directory, self.view, expected_manifest_hash=self.hash, **kwargs)

    def sidecar(self):
        return read_json(self.directory / line_ignores.FILENAME)

    def test_no_sidecar_means_nothing_ignored(self):
        self.assertEqual(line_ignores.state(self.directory, self.view), (frozenset(), []))
        self.assertEqual(line_ignores.ignored_segments(self.directory, self.view), frozenset())

    def test_ignore_and_restore_save_exact_locators_in_reading_order(self):
        self.save(ignore=["s3_2"])
        self.assertEqual(self.save(ignore=["s1_2"]), (frozenset({"s1_2", "s3_2"}), []))
        record = self.sidecar()
        self.assertEqual(record["format"], "epub-audiobook-line-ignores")
        self.assertEqual(record["book_id"], self.bundle["source"]["book"]["id"])
        self.assertEqual([entry["segment_id"] for entry in record["ignored"]], ["s1_2", "s3_2"])
        self.assertEqual(set(record["ignored"][0]), {"segment_id", "block_id", "text_sha256"})
        self.assertEqual(self.save(restore=["s1_2"]), (frozenset({"s3_2"}), []))
        self.assertEqual(line_ignores.ignored_segments(self.directory, self.view), frozenset({"s3_2"}))

    def test_a_stale_view_of_the_book_writes_nothing(self):
        with self.assertRaisesRegex(ValueError, "changed after it was loaded"):
            line_ignores.save(self.directory, self.view, ignore=["s1_2"], expected_manifest_hash="0" * 64)
        self.assertFalse((self.directory / line_ignores.FILENAME).exists())
        with self.assertRaisesRegex(ValueError, "Unknown passage"):
            self.save(ignore=["nope"])

    def test_a_running_analysis_revision_refuses_the_save(self):
        from unittest.mock import patch
        from epub_tts_narrator.analysis_revision import BookBusy
        lock = acquire_directory_lock(self.directory / line_ignores.UPDATE_LOCK)
        try:
            with (patch("epub_tts_narrator.analysis_revision.LOCK_WAIT_SECONDS", 0.2),
                  self.assertRaisesRegex(BookBusy, "Another running program is saving this book")):
                self.save(ignore=["s1_2"])
        finally:
            lock.rmdir()
        self.assertFalse((self.directory / line_ignores.FILENAME).exists())

    def test_foreign_or_malformed_sidecars_are_refused(self):
        self.save(ignore=["s1_2"])
        record = self.sidecar()
        write_json(self.directory / line_ignores.FILENAME, dict(record, book_id="another"))
        with self.assertRaisesRegex(ValueError, "never inherited"):
            line_ignores.state(self.directory, self.view)
        write_json(self.directory / line_ignores.FILENAME,
                   dict(record, ignored=[dict(record["ignored"][0], text_sha256="nothex")]))
        with self.assertRaisesRegex(ValueError, "text_sha256"):
            line_ignores.state(self.directory, self.view)

    def test_stale_choices_refuse_the_render_naming_paragraphs_only_and_are_kept_until_dropped(self):
        self.save(ignore=["s1_2"])
        record = self.sidecar()
        stale = dict(record["ignored"][0], text_sha256="f" * 64)
        write_json(self.directory / line_ignores.FILENAME, dict(record, ignored=[stale]))
        with self.assertRaises(ValueError) as raised:
            line_ignores.ignored_segments(self.directory, self.view)
        self.assertIn("b1_2", str(raised.exception))
        self.assertNotIn("tide", str(raised.exception))  # never book text
        with self.assertRaisesRegex(ValueError, "no longer match"):
            make_plan(self.bundle, deepcopy(DEFAULTS))
        # Another change keeps the stale choice; only an explicit drop removes it.
        self.assertEqual(self.save(ignore=["s2_2"]), (frozenset({"s2_2"}), [stale]))
        self.assertEqual(self.save(drop_stale=True), (frozenset({"s2_2"}), []))
        self.assertEqual(line_ignores.ignored_segments(self.directory, self.view), frozenset({"s2_2"}))


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = exported_book(multi_chapter_document(mara_in_every_chapter=True), self.temp)
        self.bundle = load_bundle(self.directory)
        self.view = chapter_ignores.bundle_document(self.bundle)

    def ignore(self, *segment_ids, restore=()):
        line_ignores.save(self.directory, self.view, ignore=segment_ids, restore=restore,
                          expected_manifest_hash=self.bundle["bundle_hash"])

    def plan(self, config=None):
        return make_plan(self.bundle, config or deepcopy(DEFAULTS))

    def test_an_ignored_line_makes_no_chunk_and_every_other_chunk_keeps_its_id(self):
        pristine = self.plan()
        self.ignore("s2_2")
        planned = self.plan()
        segments = [chunk["segment"]["id"] for chunk in planned["chapters"][1]["chunks"]]
        self.assertEqual(segments, ["s2_1"])
        self.assertEqual(chunk_ids(planned["chapters"][1]), chunk_ids(pristine["chapters"][1])[:1])
        for index in (0, 2):
            self.assertEqual(planned["chapters"][index], pristine["chapters"][index])
        self.assertTrue(all("ignored" not in chapter for chapter in planned["chapters"]))
        self.ignore(restore=["s2_2"])
        self.assertEqual(self.plan(), pristine)

    def test_a_chapter_whose_every_line_is_ignored_is_planned_like_an_ignored_chapter(self):
        self.ignore("s2_1", "s2_2")
        chapter = self.plan()["chapters"][1]
        self.assertEqual(chapter, {"number": 2, "id": "chapter-0002", "title": "Chapter 2",
                                   "script_path": "scripts/chapter-0002.jsonl", "chunks": [], "ignored": True})

    def test_ignored_lines_need_no_speaker_and_their_only_voice_is_not_needed(self):
        for chapter in self.bundle["chapters"]:
            for row in chapter["rows"]:
                if row["id"] == "s1_2":
                    row["voice_id"] = None
        self.assertTrue(any("s1_2" in error for error in self.plan()["errors"]))
        self.ignore("s1_2", "s2_2", "s3_2")
        planned = self.plan()
        self.assertEqual(planned["errors"], [])
        self.assertEqual(planned["voice_ids"], ["vn"])

    def test_a_frozen_snapshot_wins_over_live_changes_within_one_invocation(self):
        self.ignore("s2_2")
        frozen = deepcopy(DEFAULTS)
        frozen[line_ignores.SNAPSHOT_KEY] = frozenset()
        self.assertEqual(len(self.plan(frozen)["chapters"][1]["chunks"]), 2)
        self.assertEqual(line_ignores.freeze(self.bundle, frozen), frozenset({"s2_2"}))
        self.ignore(restore=["s2_2"])
        self.assertEqual(len(self.plan(frozen)["chapters"][1]["chunks"]), 1)

    def test_readiness_skips_only_the_ignored_lines(self):
        included = line_ignores.included_bundle(self.bundle, frozenset({2}), frozenset({"s1_2"}))
        self.assertEqual([[row["id"] for row in chapter["rows"]] for chapter in included["chapters"]],
                         [["s1_1"], ["s2_1", "s2_2"]])
        ranges = line_ignores.skipped_ranges(self.bundle, frozenset({"s1_2"}))
        self.assertEqual(list(ranges), ["b1_2"])
        self.assertEqual(line_ignores.whole_blocks(self.bundle, frozenset({"s1_2"})), frozenset({"b1_2"}))

    def test_name_uses_inside_ignored_lines_need_no_tags(self):
        from epub_tts_narrator.name_pronunciations import save_definition
        from epub_tts_narrator.renderer.name_pronunciation_tags import named_pronunciation_snapshot
        save_definition(self.directory, "tide", "T AY1 D", status="confirmed", source="manual",
                        parts_of_speech=["common_noun"])
        with self.assertRaisesRegex(ValueError, "tagged"):
            named_pronunciation_snapshot(self.bundle)
        ignored = frozenset({"s1_2", "s2_2", "s3_2"})
        self.assertEqual(named_pronunciation_snapshot(self.bundle, lines=ignored), {"spans": {}})
        self.ignore(*ignored)
        self.assertEqual(self.plan()["errors"], [])

    def test_murmur_spans_move_off_ignored_lines(self):
        rows = [{"id": name} for name in ("a", "b", "c", "d")]
        spans = [{"start": "a", "until": "c"}, {"start": "d", "until": "d"}]
        self.assertEqual(line_ignores.anchor_murmurs(spans, rows, frozenset({"a", "d"})),
                         [{"start": "b", "until": "c"}])


class RenderFixture(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp).resolve()
        self.config = renderer_config(self.root, series_id="fixture-series",
                                      checkpoint="unused-tts-model", asr_model="unused-asr-model")
        self.directory = Path(exported_book(prepare_document(multi_chapter_document()), self.root))
        self.bundle = load_bundle(self.directory)
        self.fixtures = {}
        self.engine = fixtures.FixtureEngine(self.fixtures)
        self.verifier = fixtures.FixtureVerifier(self.fixtures)

    def ignore(self, segment_id, ignored=True):
        line_ignores.save(self.directory, chapter_ignores.bundle_document(self.bundle),
                          ignore=[segment_id] if ignored else [], restore=[] if ignored else [segment_id],
                          expected_manifest_hash=self.bundle["bundle_hash"])

    def render_chapters(self):
        return render(self.bundle, deepcopy(self.config), self.engine, self.verifier,
                      notify=notify_noop, chapters_only=True)

    def checkpoint(self, number):
        return Path(self.config["render"]["work_dir"]) / "completed-chapters" / f"chapter-{number:04d}.json"

    def spoken(self):
        return " ".join(call["text"] for call in self.engine.speech_calls)


@unittest.skipUnless(fixtures.FFMPEG and fixtures.FFPROBE, "FFmpeg and ffprobe are required for workflow integration")
class RenderTests(RenderFixture):
    def test_an_ignored_line_is_never_synthesized_and_the_book_assembles_without_it(self):
        self.ignore("s2_2")  # Chapter 2's only dialogue: Mara's line.
        self.render_chapters()
        self.assertNotIn("tide is turning", self.spoken())
        self.assertIn("part 2", self.spoken())
        assemble(self.bundle, deepcopy(self.config), notify=notify_noop)
        records = read_json(Path(self.config["render"]["output_dir"]) / "audio-manifest.json")["chapters"]
        self.assertFalse(any(record["skipped"] for record in records))

    def test_ignoring_after_a_render_recomposes_only_its_chapter_from_saved_takes(self):
        self.render_chapters()
        calls = len(self.engine.speech_calls)
        saved = {number: file_hash(self.checkpoint(number)) for number in (1, 2, 3)}
        self.ignore("s2_2")
        self.render_chapters()
        self.assertEqual(len(self.engine.speech_calls), calls)  # no new synthesis
        self.assertEqual(file_hash(self.checkpoint(1)), saved[1])
        self.assertEqual(file_hash(self.checkpoint(3)), saved[3])
        self.assertNotEqual(file_hash(self.checkpoint(2)), saved[2])
        heard = [clip["report"]["expected_text"] for clip in read_json(self.checkpoint(2))["acceptance"]]
        self.assertEqual(len(heard), 1)
        self.assertNotIn("tide is turning", " ".join(heard))
        # Restoring brings the line back from its saved take, again without synthesis.
        self.ignore("s2_2", False)
        self.render_chapters()
        self.assertEqual(len(self.engine.speech_calls), calls)
        self.assertEqual(file_hash(self.checkpoint(1)), saved[1])

    def test_assemble_alone_asks_for_the_chapter_to_be_rendered_again(self):
        self.render_chapters()
        self.ignore("s2_2")
        with self.assertRaisesRegex(RenderBlocked, "chapter-0002 is stale"):
            assemble(self.bundle, deepcopy(self.config), notify=notify_noop)

    def test_a_stale_choice_blocks_the_render_before_any_synthesis(self):
        self.ignore("s2_2")
        path = self.directory / line_ignores.FILENAME
        record = read_json(path)
        write_json(path, dict(record, ignored=[dict(record["ignored"][0], text_sha256="0" * 64)]))
        with self.assertRaisesRegex(RenderBlocked, "no longer match"):
            self.render_chapters()
        self.assertEqual(self.engine.speech_calls, [])


class ReviewUiTests(unittest.TestCase):
    """The curses review (``--plain``): ``i`` on a passage, ``I`` the chapter, ``H`` shows ignored lines."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def app(self):
        directory, document = publish_book(self.root)
        self.revision = RevisionStub(directory)
        return ReviewApp(directory, document, revise_directories=self.revision,
                         related_directories=lambda directories: [directory])

    def to_mara(self, app):
        app.handle_key("ENTER")
        app.handle_key("DOWN")
        self.assertEqual(app._current_passage_id(), "s2")

    def test_i_ignores_the_line_at_once_hides_it_and_h_shows_it_marked_for_restoring(self):
        app = self.app()
        self.to_mara(app)
        app.handle_key("i")
        self.assertEqual(app.ignored_lines, frozenset({"s2"}))
        self.assertIn("Line ignored", app.notice)
        self.assertEqual(self.revision.calls, [])  # saved at once, apart from attribution edits
        sidecar = json.loads((app.directory / line_ignores.FILENAME).read_text())
        self.assertEqual([entry["segment_id"] for entry in sidecar["ignored"]], ["s2"])
        self.assertEqual([row["segment_id"] for row in app.passage_rows()], ["s1", "s3"])
        self.assertEqual(app._current_passage_id(), "s3")
        self.assertEqual(app.chapter_rows()[0]["ignored_lines"], 1)
        app.handle_key("H")
        rows = app.passage_rows()
        self.assertEqual([row["segment_id"] for row in rows], ["s1", "s2", "s3"])
        self.assertEqual([row["ignored"] for row in rows], [False, True, False])
        self.assertEqual(app._current_passage_id(), "s3")  # the cursor stays on its passage
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("[ignored]", screen.text)
        app.handle_key("UP")
        app.handle_key("i")
        self.assertEqual(app.ignored_lines, frozenset())
        self.assertIn("Line restored", app.notice)

    def test_the_details_show_the_choice_and_i_there_toggles_it(self):
        app = self.app()
        self.to_mara(app)
        app.handle_key("ENTER")
        self.assertIn(("ignored", "Ignored: no"), app.detail_rows())
        app.handle_key("i")
        self.assertIn(("ignored", "Ignored: yes, left out of the audiobook"), app.detail_rows())

    def test_capital_i_in_the_passage_list_still_ignores_the_chapter(self):
        app = self.app()
        self.to_mara(app)
        app.handle_key("I")
        self.assertEqual(app.view, "confirm_ignore")
        app.handle_key("y")
        self.assertEqual(app.ignored_chapters, frozenset({0}))
        self.assertEqual(app.ignored_lines, frozenset())

    def test_stale_choices_are_offered_for_dropping_when_the_book_opens(self):
        app = self.app()
        self.to_mara(app)
        app.handle_key("i")
        path = app.directory / line_ignores.FILENAME
        record = json.loads(path.read_text())
        path.write_text(json.dumps(dict(record, ignored=[dict(record["ignored"][0], text_sha256="0" * 64)])))
        reopened = ReviewApp(app.directory, app.document, revise_directories=self.revision,
                             related_directories=lambda directories: [app.directory])
        self.assertEqual(reopened.view, "confirm_stale_lines")
        screen = FakeScreen()
        reopened.draw(screen)
        self.assertIn("no longer match", screen.text)
        reopened.handle_key("n")
        self.assertEqual((reopened.view, len(reopened.stale_lines)), ("toc", 1))
        again = ReviewApp(app.directory, app.document, revise_directories=self.revision,
                          related_directories=lambda directories: [app.directory])
        again.handle_key("y")
        self.assertEqual((again.view, again.stale_lines), ("toc", []))
        self.assertEqual(json.loads(path.read_text())["ignored"], [])


class ReviewTuiAppTests(unittest.IsolatedAsyncioTestCase):
    """The full-screen review: ``i`` follows the focus (passages: the line; chapters: the chapter)."""

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def make(self):
        from epub_tts_narrator.review_tui_app import ReviewTuiApp
        directory, document = publish_book(self.root, two_chapters=True)
        self.controller = ReviewApp(directory, document, revise_directories=RevisionStub(directory),
                                    related_directories=lambda directories: [directory])
        self.app = ReviewTuiApp(self.controller)
        return self.app

    async def wait_for(self, pilot, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("Timed out waiting for the review screen")
            await pilot.pause(0.05)

    async def test_i_in_the_passage_list_ignores_the_line_and_in_the_chapter_list_the_chapter(self):
        from epub_tts_narrator.tui_widgets import ConfirmScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await pilot.press("enter", "down")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s2")
            await pilot.press("i")
            await pilot.pause()
            self.assertEqual(self.controller.ignored_lines, frozenset({"s2"}))
            self.assertEqual(app._passage_keys, ["s1", "s3"])
            self.assertIn("1 ignored", str(app.query_one("#chapters").get_row_at(0)[3]))
            await pilot.press("H")
            await pilot.pause()
            self.assertEqual(app._passage_keys, ["s1", "s2", "s3"])
            self.assertIn("IGNORED", str(app.query_one("#passages").get_row_at(1)[0]))
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s2")
            self.assertIn("left out of the audiobook", str(app.query_one("#detail").render()))
            await pilot.press("i")
            await pilot.pause()
            self.assertEqual(self.controller.ignored_lines, frozenset())
            await pilot.press("escape", "i")
            await self.wait_for(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            await pilot.press("escape")
            self.assertEqual(self.controller.ignored_chapters, frozenset())

    async def test_stale_choices_are_asked_about_on_opening(self):
        from epub_tts_narrator.tui_widgets import ConfirmScreen
        directory, document = publish_book(self.root)
        line_ignores.save(directory, document, ignore=["s2"],
                          expected_manifest_hash=ReviewApp(directory, document, revise_directories=RevisionStub(
                              directory), related_directories=lambda d: [directory]).canonical_manifest_hash)
        path = directory / line_ignores.FILENAME
        record = json.loads(path.read_text())
        path.write_text(json.dumps(dict(record, ignored=[dict(record["ignored"][0], text_sha256="0" * 64)])))
        from epub_tts_narrator.review_tui_app import ReviewTuiApp
        controller = ReviewApp(directory, document, revise_directories=RevisionStub(directory),
                               related_directories=lambda directories: [directory])
        app = ReviewTuiApp(controller)
        async with app.run_test(size=(150, 45)) as pilot:
            await self.wait_for(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            self.assertEqual(controller.view, "toc")
            await pilot.press("y")
            await self.wait_for(pilot, lambda: not controller.stale_lines)
        self.assertEqual(json.loads(path.read_text())["ignored"], [])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(fixtures.FFMPEG and fixtures.FFPROBE, "FFmpeg and ffprobe are required for workflow integration")
class ChangedReadingTests(RenderFixture):
    """A person's new reading of a word is heard on the next render: every line saying it is made again."""

    def setUp(self):
        super().setUp()
        from epub_tts_narrator.renderer.engines import prepare_synthesis
        from shared_fixtures import HISTORY_CAPABILITY, fixture_codes

        class PronouncingEngine(fixtures.FixtureEngine):
            identity = {"engine": "drama3_mlx", "model": "fishaudio/drama-3", "fixture": "changed-reading-v1"}
            capabilities = {"reference_voice": True, "voice_design": True, "structured_performance": True,
                            **HISTORY_CAPABILITY}

            def synthesize(self, text, voice, path, *, seed, direction="", performance=None, traits=""):
                _, compiled, metadata = prepare_synthesis(text, direction, performance=performance, traits=traits)
                self.speech_calls.append({"text": text, "compiled": compiled, "voice_hash": voice["asset_hash"]})
                return {**self._write(text, path, seed), **metadata, **fixture_codes(text, [voice])}

        self.engine = PronouncingEngine(self.fixtures)

    def choose(self, phonemes=None, say_as=None):
        from epub_tts_narrator.name_pronunciations import book_occurrences, save_decisions, save_definition
        save_definition(self.directory, "tide", phonemes, say_as=say_as, status="confirmed", source="manual",
                        parts_of_speech=["common_noun"])
        save_decisions(self.directory, self.bundle["source"], "tide", [
            {key: item[key] for key in ("block_id", "start", "end", "word", "block_sha256")} | {"use": True, "basis": "user"}
            for item in book_occurrences(self.bundle["source"], "tide")])

    def sent_for_tide(self, calls):
        return [call["compiled"] for call in calls if "turning tonight" in call["text"]]

    def test_every_change_of_reading_makes_the_lines_saying_the_word_again_and_nothing_else(self):
        self.choose(phonemes="T AY1 D")
        self.render_chapters()
        saved = {number: file_hash(self.checkpoint(number)) for number in (1, 3)}
        for reading in ({"say_as": "Teed"}, {"phonemes": "T IY1 D"}, {"say_as": "Tighed"}):
            with self.subTest(reading):
                before = len(self.engine.speech_calls)
                self.render_chapters()
                self.assertEqual(len(self.engine.speech_calls), before, "an unchanged reading makes nothing again")
                self.choose(**reading)
                self.render_chapters()
                made = self.engine.speech_calls[before:]
                self.assertTrue(made, "a changed reading must make its lines again")
                self.assertEqual(len(self.sent_for_tide(made)), len(made), "only lines saying the word are made again")
                if "say_as" in reading:
                    self.assertIn(reading["say_as"], self.sent_for_tide(made)[-1])
                self.assertEqual({number: file_hash(self.checkpoint(number)) for number in (1, 3)}, saved)
