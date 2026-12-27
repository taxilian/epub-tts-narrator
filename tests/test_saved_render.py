"""A book's render page while nothing renders: what is saved, in the run view's own shapes (offline)."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.saved_render import saved_render
from epub_tts_narrator.run_saved import SavedRunModel
from epub_tts_narrator.run_views import _brief
from epub_tts_narrator.web.audio import AudioTokens
from epub_tts_narrator.web.flows import FlowSessions, Lanes
from epub_tts_narrator.web.render_surface import RenderSurface
from epub_tts_narrator.web.surfaces import SurfaceRegistry
from epub_tts_narrator.web.words_surface import WordsSurface
from shared_fixtures import render_after_casting
from test_renderer_workflow import FixtureEngine, FixtureVerifier
from tests.audition_fixtures import prepare_document
from tests.test_review_tui import review_document
from tests.test_web_jobs import wait_for


class _Hub:
    def publish(self, kind, data):
        pass


class SavedRenderCase(unittest.TestCase):
    def setUp(self):
        from epub_tts_narrator.analysis_directory import fresh_registry, publish_directory
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.renderer.config import DEFAULTS
        from epub_tts_narrator.series import link_analysis
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.book = self.root / "runs" / "review-book"
        registry = fresh_registry(self.book)
        self.document = prepare_document(link_analysis(review_document(two_chapters=True), registry))
        publish_directory(self.document, registry, self.book, export_bundle)
        self.config = deepcopy(DEFAULTS)
        self.config["render"]["require_cover"] = False

    def render(self, wrong=(), **options):
        engine = FixtureEngine({})
        verifier = FixtureVerifier(engine.fixture_transcripts)
        verifier.wrong_texts = set(wrong)
        try:
            render_after_casting(load_bundle(self.book), deepcopy(self.config), engine, verifier,
                                 notify=lambda *_a, **_k: None, **options)
        except Exception as error:  # noqa: BLE001 - a failed chapter is what some tests are about
            return error
        return None

    def saved(self):
        return saved_render(self.book, self.config)

    def states(self):
        return [chapter["state"] for chapter in self.saved()["chapters"]]

    def files(self):
        return {str(path.relative_to(self.root)): path.stat().st_mtime_ns for path in self.root.rglob("*")
                if path.is_file()}


class SavedRenderTests(SavedRenderCase):
    def test_a_book_never_rendered_says_so_and_what_comes_first(self):
        saved = self.saved()
        self.assertEqual(set(self.states()), {"not rendered"})
        self.assertTrue(saved["unmade"])
        self.assertIsNone(saved["audiobook"])
        model = SavedRunModel("The Book", saved)
        self.assertEqual(model.health()[1], "Not rendered yet.")
        self.assertIn("Make them in Cast first", model.notes()[0])

    def test_looking_changes_nothing(self):
        self.render()
        before = self.files()
        self.saved()
        self.assertEqual(self.files(), before)

    def test_a_finished_book_and_a_voice_changed_since(self):
        self.assertIsNone(self.render())
        saved = self.saved()
        self.assertEqual(set(self.states()), {"saved"})
        self.assertTrue(saved["audiobook"]["path"].is_file())
        self.assertGreater(saved["audiobook"]["seconds"], 0)
        from epub_tts_narrator.renderer.speech_traits import save_accent
        bundle = load_bundle(self.book)
        from epub_tts_narrator.renderer.book_context import resolve_book_config
        narrator = next(role["voice_id"] for role in bundle["cast"]["roles"] if role["kind"] == "narration")
        save_accent(bundle, resolve_book_config(bundle, deepcopy(self.config)), narrator, "Welsh accent")
        changed = [chapter for chapter in self.saved()["chapters"] if chapter["state"] == "changed"]
        self.assertTrue(changed)
        self.assertTrue(all(chapter["why"] for chapter in changed))

    def test_a_failed_chapter_keeps_its_passage_and_error(self):
        self.assertIsNotNone(self.render(wrong=["Later, Lena waited."]))
        saved = self.saved()
        failure, = saved["failures"]
        self.assertEqual(failure["record"]["number"], 2)
        self.assertIn("Later, Lena waited.", failure["passage"])
        model = SavedRunModel("The Book", saved)
        self.assertEqual(model.tally().get("failed"), 1)
        self.assertEqual(model.health()[0], "error")

    def test_words_whose_uses_are_not_labelled_are_named_plainly(self):
        from epub_tts_narrator.name_pronunciations import save_definition
        self.assertIsNone(self.render())
        save_definition(self.book, "Lena", "L EH1 N AH0", status="confirmed", source="manual")
        saved = self.saved()
        self.assertEqual((saved["unlabelled"], saved["problem"]), (["Lena"], None))
        self.assertEqual(set(self.states()), {"saved"}, "what was rendered is still shown")
        note, = SavedRunModel("The Book", saved).notes()
        self.assertIn("The uses of Lena are not labelled yet", note)
        self.assertNotIn("audiobook-render", note)

    def test_an_error_in_a_table_ends_at_a_sentence(self):
        self.assertEqual(_brief("Short."), "Short.")
        self.assertEqual(_brief("It failed. Inspect /" + "a" * 200), "It failed.")
        self.assertEqual(_brief("word " * 60, 12), "word word…")


class RenderSurfaceTests(SavedRenderCase):
    def surface(self):
        self.started = []
        surface = RenderSurface("render-1", "epoch", book_id="0:review-book", directory=self.book, config=self.config,
                                start=lambda: self.started.append("render") or {"job_id": "j1"},
                                audio=AudioTokens(), surfaces=SurfaceRegistry("epoch"))
        surface.lanes = Lanes()
        self.addCleanup(surface.lanes.shutdown)
        self.sessions = FlowSessions(_Hub(), surface.audio, surface.surfaces)
        return surface

    def test_the_page_offers_to_render_and_starts_nothing_by_itself(self):
        self.render()
        surface = self.surface()
        snapshot = surface.snapshot()
        self.assertEqual(self.started, [])
        self.assertTrue(snapshot["saved"]["audiobook"]["audio"])
        self.assertNotIn(str(self.root), json.dumps(snapshot["saved"]))
        asked = self.sessions.start(surface, "resume", None, surface.version())
        self.assertEqual((asked["ask"]["kind"], self.started), ("confirm", []))
        self.sessions.answer(asked["flow_id"], asked["ask"]["ask_id"], True)
        self.assertTrue(wait_for(lambda: self.started))
        self.assertEqual(self.started, ["render"])

    def test_it_is_read_again_when_the_book_changes(self):
        surface = self.surface()
        self.assertEqual(surface.snapshot()["saved"]["audiobook"], None)
        surface.check_files()
        version = surface.version()
        self.render()
        surface.check_files()
        self.assertNotEqual(surface.version(), version)
        self.assertIsNotNone(surface.snapshot()["saved"]["audiobook"])

    def test_a_failed_passages_takes_open_without_a_render(self):
        self.render(wrong=["Later, Lena waited."])
        surface = self.surface()
        number, = [item["id"] for item in surface.ctl.model.failures]
        self.assertIn("Later, Lena waited.", json.dumps(surface.failure(number), ensure_ascii=False))
        opened = self.sessions.start(surface, "takes", {"scope": "failure", "failure": number}, surface.version())
        self.assertEqual(opened["ask"]["kind"], "open", opened)


class WordsSurfaceTests(SavedRenderCase):
    def setUp(self):
        super().setUp()
        self.started = []
        self.words = WordsSurface("words-1", "epoch", directory=self.book, older=lambda: None,
                                  start=lambda word: self.started.append(word) or {"job_id": "j"})
        self.words.lanes = Lanes()
        self.addCleanup(self.words.lanes.shutdown)
        self.sessions = FlowSessions(_Hub(), AudioTokens(), SurfaceRegistry("epoch"))

    def test_an_empty_list_says_what_that_means(self):
        snapshot = self.words.snapshot()
        self.assertEqual(snapshot["words"], [])
        self.assertIn("The voices read every name their own way", snapshot["empty"])

    def test_a_word_chosen_elsewhere_appears_with_what_is_left_to_do(self):
        from epub_tts_narrator.name_pronunciations import save_definition
        save_definition(self.book, "Lena", "L EH1 N AH0", status="confirmed", source="manual")
        self.words.check_files()
        row, = self.words.snapshot()["words"]
        self.assertEqual((row["word"], row["ready"]), ("Lena", False))
        self.assertRegex(row["status"], r"^\d+ uses? to label$")
        asked = self.sessions.start(self.words, "remove", {"scope": "word", "word": "Lena"}, self.words.version())
        self.sessions.answer(asked["flow_id"], asked["ask"]["ask_id"], True)
        self.words.changed()
        self.assertEqual(self.words.snapshot()["words"], [])

    def test_choosing_a_word_asks_only_which_word(self):
        asked = self.sessions.start(self.words, "choose", None, self.words.version())
        refused = self.sessions.answer(asked["flow_id"], asked["ask"]["ask_id"], "Zandramas")
        self.assertIn("not in this book", refused["ask"]["error"])
        self.assertEqual(self.started, [])
        opened = self.sessions.answer(asked["flow_id"], refused["ask"]["ask_id"], "Lena")
        self.assertIsNone(opened.get("ask"))
        self.assertEqual(self.started, ["Lena"])

    def test_a_saved_word_opens_for_editing_without_a_question(self):
        from epub_tts_narrator.name_pronunciations import save_definition
        save_definition(self.book, "Lena", "L EH1 N AH0", status="confirmed", source="manual")
        self.words.check_files()
        opened = self.sessions.start(self.words, "change", {"scope": "word", "word": "Lena"}, self.words.version())
        self.assertIsNone(opened.get("ask"))
        # Typing a word that already has a reading opens that reading too, however it is capitalized.
        asked = self.sessions.start(self.words, "choose", None, self.words.version())
        self.sessions.answer(asked["flow_id"], asked["ask"]["ask_id"], "lena")
        self.assertEqual(self.started, ["Lena", "Lena"])


if __name__ == "__main__":
    unittest.main()
