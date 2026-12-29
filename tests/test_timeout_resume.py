"""Transport failures retain validated work through analysis and publication."""

import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from threading import Event, Lock
import unittest
from unittest.mock import patch

from epub_tts_narrator import pipeline
from epub_tts_narrator.analysis_directory import continuation_directories
from epub_tts_narrator.analysis_progress import CACHE_DIRNAME, inspect_pending
from epub_tts_narrator.cli import main
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.provider import ProviderError
from narrator_fixtures import FakeClient, analyze, result_of
from shared_fixtures import skip_rerun_reviews
from test_contracts import valid_document

GROUPS = 6
SETTINGS = {"markup_chars": 200, "repair_attempts": 0}    # one paragraph a labeling request


def source_fixture(number=1):
    """Six chapters, each its own labeling request."""
    source = deepcopy(valid_document()["source"])
    source["book"].update(id=f"book{number}", title=f"A Short Walk {number}")
    block, chapter = source["blocks"][0], source["chapters"][0]
    source["blocks"] = [dict(deepcopy(block), id=f"b{index}", chapter_id=f"ch{index}",
                             text=f"Mara said softly, “Hello {index}.” " + "The path led toward the lighthouse. " * 5)
                        for index in range(1, GROUPS + 1)]
    source["chapters"] = [dict(chapter, id=f"ch{index}", title=f"Chapter {index}", block_ids=[f"b{index}"])
                          for index in range(1, GROUPS + 1)]
    return source


class TimeoutClient(FakeClient):
    """Times out on the fifth labeling request, once four others are saved on disk."""

    model = "fixture-model"
    base_url = "http://offline.invalid/v1"
    context = {"Mara": "Mara said softly"}

    def __init__(self, *, durable=None):
        super().__init__()
        self.durable, self.lock, self.markups, self.failed = durable, Lock(), 0, None

    def answer_narrator_markup(self, payload):
        with self.lock:
            self.markups += 1
            fail = self.durable is not None and self.markups == 5
        if fail:
            if not self.durable.ready.wait(5):
                raise AssertionError("The completed peer responses were not saved before the timeout")
            self.failed = payload["text"]
            raise ProviderError("API request timed out.", retryable=True)
        return super().answer_narrator_markup(payload)

    def markup_texts(self):
        return [payload["text"] for _, payload in self.calls if payload["mode"] == "narrator_markup"]


class DurableReplies:
    """Counts the labeling answers saved on disk."""

    def __init__(self):
        self.ready, self.lock, self.saved, self.write_json = Event(), Lock(), 0, pipeline.write_json

    def write(self, path, response, **kwargs):
        self.write_json(path, response, **kwargs)
        if isinstance(response, dict) and "q" in response:
            with self.lock:
                self.saved += 1
                if self.saved >= 4:
                    self.ready.set()


class TimeoutResumeTests(unittest.TestCase):
    def setUp(self):
        skip_rerun_reviews(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cached(self, cache):
        return {path.stem: path.read_bytes() for path in cache.glob("*.json")}

    def test_late_labeling_timeout_resumes_serial_and_five_worker_runs(self):
        source = source_fixture()
        for workers in (1, 5):
            with self.subTest(workers=workers):
                cache, durable = self.root / str(workers), DurableReplies()
                first = TimeoutClient(durable=durable)
                with patch("epub_tts_narrator.pipeline.write_json", side_effect=durable.write), \
                        self.assertRaises(ProviderError) as raised:
                    analyze(source, first, cache, workers=workers, **SETTINGS)
                self.assertTrue(raised.exception.retryable)
                saved = self.cached(cache)
                resumed = TimeoutClient()
                result = analyze(source, resumed, cache, workers=workers, **SETTINGS)
                self.assertNotIn("narrator_prep", resumed.modes())
                self.assertIn(first.failed, resumed.markup_texts())
                self.assertLessEqual(len(resumed.markup_texts()), GROUPS - 4)
                self.assertEqual({key: self.cached(cache)[key] for key in saved}, saved)
                self.assertEqual(validate_document(result), [])
                self.assertEqual(result["source"], source)
                offline = TimeoutClient()
                again = analyze(source, offline, cache, workers=workers, **SETTINGS)
                self.assertEqual(result_of(again), result_of(result))
                self.assertEqual(offline.calls, [])

    def test_identical_continued_cli_command_resumes_without_partial_publication(self):
        config = self.root / "settings.toml"
        config.write_text('[provider]\nmodel = "fixture-model"\nbase_url = "http://offline.invalid/v1"\n'
                          '[analysis]\nrepair_attempts = 0\nattribution_workers = 5\n', encoding="utf-8")
        sources = []
        for number in (1, 2):
            path = self.root / f"source-{number}.json"
            path.write_text(json.dumps({"format": "epub-audiobook-source", "version": 1,
                                        "source": source_fixture(number)}), encoding="utf-8")
            sources.append(path)

        def command(client, arguments):
            stderr = io.StringIO()
            with patch("epub_tts_narrator.cli.OpenAICompatibleClient", return_value=client), \
                    patch("epub_tts_narrator.narrator_read.narrated_analyze.__kwdefaults__",
                          {**analyze_defaults(), "markup_chars": SETTINGS["markup_chars"]}), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                return main([str(value) for value in arguments]), stderr.getvalue()

        first_book, second_book = self.root / "book-one", self.root / "book-two"
        status, error = command(TimeoutClient(), ["analyze", sources[0], "-o", first_book, "--config", config])
        self.assertEqual(status, 0, error)

        def book_files():
            return {str(path.relative_to(first_book)): path.read_bytes()
                    for path in first_book.rglob("*") if path.is_file()}

        original_parent = book_files()
        arguments = ["analyze", sources[1], "-o", second_book, "--continue-from", first_book, "--config", config]
        durable = DurableReplies()
        first = TimeoutClient(durable=durable)
        with patch("epub_tts_narrator.pipeline.write_json", side_effect=durable.write):
            status, error = command(first, arguments)
        self.assertNotEqual(status, 0, error)
        # Nothing was published: the interrupted run leaves only pending
        # checkpoint state, never a completed-looking directory.
        self.assertEqual(inspect_pending(second_book)["status"], "failed")
        saved = self.cached(second_book / CACHE_DIRNAME)
        resumed = TimeoutClient()
        status, error = command(resumed, arguments)
        self.assertEqual(status, 0, error)
        self.assertNotIn("narrator_prep", resumed.modes())
        self.assertIn(first.failed, resumed.markup_texts())
        now = self.cached(second_book / CACHE_DIRNAME)
        self.assertEqual({key: now[key] for key in saved}, saved)
        self.assertEqual(continuation_directories(second_book), [first_book.resolve()])
        self.assertTrue((second_book / "manifest.json").is_file())
        self.assertEqual(validate_document(json.loads((second_book / "analysis.json").read_text())), [])
        self.assertEqual(book_files(), original_parent)


def analyze_defaults():
    from epub_tts_narrator.narrator_read import narrated_analyze
    return narrated_analyze.__kwdefaults__


if __name__ == "__main__":
    unittest.main()
