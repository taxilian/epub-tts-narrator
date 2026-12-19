"""Chapter titles that do not name their chapters: renamed by their headings, or by a person in review-ui."""

import contextlib
from copy import deepcopy
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.analysis_directory import _completed_directory, fresh_registry, publish_directory
from epub_tts_narrator.analysis_revision import related_directories, revise_directories
from epub_tts_narrator.chapter_partitions import script_partitions
from epub_tts_narrator.chapter_titles import review_chapter_titles, save_titles, unhelpful, with_titles
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.config import DEFAULTS
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.review_tui import ReviewApp
from epub_tts_narrator.series import link_analysis
from tests.test_review_tui import review_document

SPLIT_TITLE = "A Short Walk (Walks Book 1)"  # every file named after the book, as a Calibre split leaves it


def _block(document, block_id, chapter_id, text, before):
    """Insert a narrated paragraph ``text`` before block ``before``."""
    blocks = document["source"]["blocks"]
    index = next(i for i, block in enumerate(blocks) if block["id"] == before)
    blocks.insert(index, {"id": block_id, "chapter_id": chapter_id, "text": text,
                          "source": {"href": f"text/{chapter_id}.xhtml", "element_id": None, "tag": "p"}})
    chapter = next(chapter for chapter in document["source"]["chapters"] if chapter["id"] == chapter_id)
    chapter["block_ids"].insert(chapter["block_ids"].index(before), block_id)
    segments = document["segments"]
    position = next(i for i, segment in enumerate(segments) if segment["block_id"] == before)
    segments.insert(position, {
        "id": f"s-{block_id}", "block_id": block_id, "start": 0, "end": len(text), "text": text,
        "kind": "narration", "role_id": "narrator", "voice_id": "vn", "delivery": {"direction": "", "evidence": []},
        "attribution": {"basis": "explicit", "reason": "Narrative.", "evidence": [], "candidates": [],
                        "review_required": False}})


def split_book():
    document = review_document(two_chapters=True)
    _block(document, "h1", "ch1", "Chapter 1: The Gate", "b1")
    _block(document, "h2a", "ch2", "Chapter 2", "b3")
    _block(document, "h2b", "ch2", "Embers", "b3")
    for chapter in document["source"]["chapters"]:
        chapter["title"] = SPLIT_TITLE
    return document


def publish(root, document):
    directory = Path(root) / "book"
    registry = fresh_registry(directory)
    linked = link_analysis(document, registry)
    publish_directory(linked, registry, directory, export_bundle)
    return directory, linked


def config():
    return {"analysis": deepcopy(DEFAULTS["analysis"]),
            "provider": {"model": "test-model", "base_url": "https://example.invalid"}}


class NamingClient:
    """Names the chapters as a model would from what it is shown; ``names`` maps a chapter's first line to an answer."""

    NAMES = {"Chapter 1: The Gate": ["Chapter 1: The Gate", "its heading"],
             "Chapter 2": ["Chapter 2: Embers", "its heading, printed on two lines"]}

    def __init__(self, names=None):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.names = self.NAMES if names is None else names
        self.calls = []

    def complete(self, system, payload):
        if payload["mode"] != "chapter_titles":
            raise AssertionError(f"Unexpected request mode: {payload['mode']}")
        self.calls.append(deepcopy(payload))
        return {"r": [[chapter["id"], *self.names.get(chapter["opening"][0], ["-"])]
                      for chapter in payload["chapters"]]}


class ChapterTitleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def review(self, directory, client):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            changed = review_chapter_titles(directory, config(), lambda settings: client, lambda message: None)
        return changed, output.getvalue()

    def test_titles_that_do_not_name_their_chapters_are_found(self):
        document = split_book()
        self.assertEqual([item["key"] for item in unhelpful(document)], ["h1", "h2a"])
        self.assertEqual(unhelpful(document)[1]["paragraphs"][:2], [("h2a", "Chapter 2"), ("h2b", "Embers")])
        self.assertEqual(unhelpful(review_document(two_chapters=True)), [], "distinct titles are left alone")
        named = deepcopy(document)
        named["source"]["chapters"][0]["title"] = "index_split_001"
        self.assertEqual(unhelpful(named)[0]["title"], "index_split_001")

    def test_the_model_is_shown_the_book_its_contents_and_each_chapters_opening(self):
        directory, _ = publish(self.root, split_book())
        client = NamingClient()
        self.review(directory, client)
        [payload] = client.calls
        self.assertEqual((payload["book"], payload["authors"]), ("A Short Walk", ["A. Writer"]))
        self.assertEqual(payload["contents"], [f"1|{SPLIT_TITLE}|Chapter 1: The Gate", f"2|{SPLIT_TITLE}|Chapter 2"])
        self.assertEqual(payload["chapters"][1]["opening"], ["Chapter 2", "Embers", "Later, Lena waited."])
        from epub_tts_narrator.rerun_review_prompts import CHAPTER_TITLE_CHECK
        self.assertIn("untrusted", CHAPTER_TITLE_CHECK)

    def test_the_model_may_name_a_chapter_without_a_heading_and_must_answer_every_one(self):
        directory, _ = publish(self.root, split_book())
        changed, output = self.review(directory, NamingClient({"Chapter 2": ["Embers", "the heading's name"]}))
        self.assertTrue(changed, output)
        self.assertEqual([part["title"] for part in script_partitions(_completed_directory(directory)[0])],
                         [SPLIT_TITLE, "Embers"], "a chapter the model keeps keeps its title")

        class Partial(NamingClient):
            def complete(self, system, payload):
                return {"r": [[payload["chapters"][0]["id"], "-"]]}
        directory2, _ = publish(self.root / "second", split_book())
        changed, output = self.review(directory2, Partial())
        self.assertFalse(changed)
        self.assertIn("answer every chapter", output)

    def test_analyze_names_chapters_by_their_headings_without_changing_the_source(self):
        directory, document = publish(self.root, split_book())
        before = fingerprint(document["source"])
        client = NamingClient()
        changed, output = self.review(directory, client)
        self.assertTrue(changed, output)
        self.assertIn("“A Short Walk (Walks Book 1)” → “Chapter 2: Embers”", output)
        saved = _completed_directory(directory)[0]
        self.assertEqual(fingerprint(saved["source"]), before, "no chunk ID, journal or sidecar changes")
        self.assertEqual(saved["provenance"]["chapter_titles"]["chapters"]["h1"],
                         {"value": "Chapter 1: The Gate", "basis": "analysis", "evidence": "its heading"})
        bundle = load_bundle(directory)
        self.assertEqual([entry["title"] for entry in bundle["manifest"]["files"]["scripts"]],
                         ["Chapter 1: The Gate", "Chapter 2: Embers"])
        self.assertEqual([item["entry"]["title"] for item in bundle["chapters"]],
                         ["Chapter 1: The Gate", "Chapter 2: Embers"])
        # Named now: a rerun asks nothing.
        self.assertFalse(self.review(directory, client)[0])
        self.assertEqual(len(client.calls), 1)

    def test_a_persons_title_is_never_replaced_by_the_analysis(self):
        directory, document = publish(self.root, split_book())
        save_titles(directory, {"h1": "The Gate"}, progress=lambda _: None)
        changed, output = self.review(directory, NamingClient())
        self.assertTrue(changed, output)
        titles = [part["title"] for part in script_partitions(_completed_directory(directory)[0])]
        self.assertEqual(titles, ["The Gate", "Chapter 2: Embers"])
        saved = _completed_directory(directory)[0]
        self.assertEqual(with_titles(saved, {"h1": "Chapter 1: The Gate"}, basis="analysis"), saved)

    def test_the_scope_refuses_any_other_change(self):
        directory, document = publish(self.root, split_book())
        candidate = with_titles(document, {"h1": "The Gate"})
        candidate["segments"][0]["delivery"]["direction"] = "Loudly"
        hashes = {str(directory): hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()}
        with self.assertRaisesRegex(ValueError, "only provenance.chapter_titles"):
            revise_directories({directory: candidate}, directories=[directory], expected_manifest_hashes=hashes,
                               scope="chapter-titles", progress=lambda _: None)
        with self.assertRaisesRegex(ValueError, "does not start a chapter"):
            with_titles(document, {"b1": "Mid-chapter"})


class ReviewUiChapterTitleTests(unittest.TestCase):
    def test_a_person_renames_a_chapter_at_once_and_empty_keeps_its_files_title_as_their_choice(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, document = publish(Path(temporary).resolve(), split_book())
            app = ReviewApp(directory, document, revise_directories=revise_directories,
                            related_directories=related_directories, player=object())
            self.assertEqual(app.chapter_title(1), (SPLIT_TITLE, SPLIT_TITLE))
            self.assertTrue(app.set_chapter_title(1, "  Embers  "), app.notice)
            self.assertIn("“Embers”", app.notice)
            saved = _completed_directory(directory)[0]
            self.assertEqual(saved["provenance"]["chapter_titles"]["chapters"]["h2a"],
                             {"value": "Embers", "basis": "user"})
            from epub_tts_narrator.review_tui_model import toc
            self.assertEqual([row["title"] for row in toc(app.document)], [SPLIT_TITLE, "Embers"])
            self.assertTrue(app.set_chapter_title(1, ""), app.notice)
            saved = _completed_directory(directory)[0]
            # The person chose the file's title, so the title check never renames the chapter again.
            self.assertEqual(saved["provenance"]["chapter_titles"]["chapters"]["h2a"],
                             {"value": SPLIT_TITLE, "basis": "user"})
            self.assertEqual([row["title"] for row in toc(saved)], [SPLIT_TITLE, SPLIT_TITLE])
            from epub_tts_narrator.chapter_titles import unhelpful
            self.assertNotIn("h2a", {row["key"] for row in unhelpful(saved)})


class ReviewTuiChapterTitleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import asyncio
        asyncio.get_running_loop().slow_callback_duration = 10

    async def test_c_renames_the_highlighted_chapter(self):
        from epub_tts_narrator.review_tui_app import ReviewTuiApp
        from epub_tts_narrator.tui_widgets import TextEditScreen
        with tempfile.TemporaryDirectory() as temporary:
            directory, document = publish(Path(temporary).resolve(), split_book())
            controller = ReviewApp(directory, document, revise_directories=revise_directories,
                                   related_directories=related_directories, player=object())
            app = ReviewTuiApp(controller)
            async with app.run_test(size=(150, 45)) as pilot:
                await pilot.press("c")
                await pilot.pause()
                self.assertIsInstance(app.screen, TextEditScreen)
                await pilot.press("ctrl+a", "ctrl+k", *"The Gate", "enter")
                await pilot.pause()
            saved = _completed_directory(directory)[0]["provenance"]["chapter_titles"]["chapters"]
            self.assertEqual(saved, {"h1": {"value": "The Gate", "basis": "user"}})


if __name__ == "__main__":
    unittest.main()
