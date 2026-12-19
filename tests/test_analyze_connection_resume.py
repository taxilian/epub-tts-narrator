"""A run stopped while its connection is lost continues where it stopped when the printed command is run again.

Fake models only (``cli.OpenAICompatibleClient`` patched); no network.
"""

import contextlib
import io
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile
import time
import unittest
from unittest.mock import patch

from epub_tts_narrator import provider
from epub_tts_narrator.cli import _stop_waits_on_interrupt, main
from epub_tts_narrator.provider import UNATTENDED_CONNECTION_WAIT_SECONDS, ProviderError, allow_connection_waits
from shared_fixtures import make_serial_epub, skip_rerun_reviews
import test_direction_refresh as direction_fixtures   # (a module: its tests are not collected here again)
from test_narrator_read import NarratorClient

STOPPED = "Stopped while waiting for the connection to the API."
CHAPTERS = [("One", ['"You never listen," Jon said.', '"I heard you," Mara said.',
                     'Elsie laughed. "Both of you, stop."']),
            ("Two", ['"Come here," Mara said.', '"No," Jon said.'])]


class Recorder:
    """Builds fake narrator clients, records how they were built, and stops the run at one call."""

    def __init__(self, stop_at=None, stop=None):
        self.stop_at, self.stop = stop_at, stop
        self.options, self.modes = [], []

    def __call__(self, *args, **kwargs):
        self.options.append(kwargs)
        client = NarratorClient(*args, **kwargs)
        answer = client.complete

        def complete(system, payload):
            self.modes.append(payload.get("mode"))
            if len(self.modes) == self.stop_at:
                raise self.stop
            return answer(system, payload)
        client.complete = complete
        return client


class FreshReadConnectionTests(unittest.TestCase):
    def setUp(self):
        skip_rerun_reviews(self)
        allow_connection_waits()
        self.addCleanup(allow_connection_waits)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "epub-tts-narrator.toml").write_text(
            '[provider]\nmodel = "fixture-model"\nbase_url = "http://offline.invalid/v1"\n'
            '[analysis]\nrepair_attempts = 0\nattribution_workers = 2\n', encoding="utf-8")
        self.epub = make_serial_epub(self.root / "book.epub", "Fixture", "fixture-book", CHAPTERS)
        self.output = self.root / "book"

    def analyze(self, recorder, *, terminal=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        previous = Path.cwd()
        os.chdir(self.root)
        try:
            with patch("epub_tts_narrator.cli.OpenAICompatibleClient", side_effect=recorder), \
                    patch("epub_tts_narrator.speaker_decisions.open", side_effect=OSError), \
                    patch("epub_tts_narrator.busy_retry.interactive", return_value=terminal), \
                    contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), \
                    patch("sys.stdin", io.StringIO()):
                status = main(["analyze", str(self.epub), "-o", str(self.output)])
        finally:
            os.chdir(previous)
        return status, stdout.getvalue() + stderr.getvalue()

    def test_a_terminal_waits_for_the_connection_as_long_as_it_takes_and_an_unattended_run_a_bounded_time(self):
        for terminal, expected in ((True, None), (False, UNATTENDED_CONNECTION_WAIT_SECONDS)):
            with self.subTest(terminal=terminal):
                recorder = Recorder()
                self.analyze(recorder, terminal=terminal)
                self.assertTrue(recorder.options)
                self.assertEqual({options["connection_wait"] for options in recorder.options}, {expected})
                self.assertTrue(all(callable(options["connection_notice"]) for options in recorder.options))
                shutil.rmtree(self.output)

    def test_a_read_stopped_while_waiting_for_the_connection_continues_from_its_saved_requests(self):
        baseline = Recorder()
        expected, output = self.analyze(baseline)
        self.assertEqual(expected, 0, output)
        shutil.rmtree(self.output)
        for stop, code in ((ProviderError(STOPPED), 1), (KeyboardInterrupt(), 130)):
            for stop_at in (2, 3):   # the quotation markup, then the verification after it
                with self.subTest(stop=type(stop).__name__, stop_at=stop_at):
                    first = Recorder(stop_at=stop_at, stop=stop)
                    status, output = self.analyze(first)
                    self.assertEqual(status, code, output)
                    self.assertFalse((self.output / "manifest.json").exists(), "nothing partial is published")
                    self.assertIn("rerun the same command", output)
                    second = Recorder()
                    status, output = self.analyze(second)
                    self.assertEqual(status, expected, output)
                    self.assertTrue((self.output / "manifest.json").is_file())
                    # Only the stopped request and the ones after it are asked again.
                    self.assertEqual(second.modes, baseline.modes[stop_at - 1:])
                    shutil.rmtree(self.output)


class RunIdResumeHintTests(unittest.TestCase):
    """refresh-directions (and verify-attribution) runs continue only with their own --resume RUN_ID."""

    setUp = direction_fixtures.DirectionRefreshCLITests.setUp   # a published book; not its tests
    invoke = direction_fixtures.DirectionRefreshCLITests.invoke

    def failing(self, stop):
        client = direction_fixtures.DirectorClient()
        answer = client.complete

        def complete(system, payload):
            if payload["mode"] == "direction_refresh":
                raise stop
            return answer(system, payload)
        client.complete = complete
        return client

    def test_a_stopped_run_names_its_run_id_and_resuming_it_finishes_that_run(self):
        for stop, code in ((KeyboardInterrupt(), 130), (ProviderError(STOPPED), 1)):
            with self.subTest(stop=type(stop).__name__):
                status, _, errors, client = self.invoke("--apply", client=self.failing(stop))
                self.assertEqual(status, code, errors)
                run_id = re.search(r"Fresh direction run: ([0-9a-f]{32})", errors).group(1)
                self.assertIn(f"rerun this command with --resume {run_id}", errors)
                self.assertNotIn("rerun the same command to resume", errors)
                status, _, errors, replay = self.invoke("--apply", "--resume", run_id)
                self.assertEqual(status, 0, errors)
                self.assertEqual([call["mode"] for call in replay.calls], ["direction_refresh"])
                self.assertIn(f"Resuming direction run: {run_id}", errors)
                # Its answer is now saved in that run: finishing it again asks nothing.
                status, _, errors, again = self.invoke("--resume", run_id)
                self.assertEqual((status, again.calls), (0, []), errors)


class InterruptStopsWaitsTests(unittest.TestCase):
    def setUp(self):
        allow_connection_waits()
        self.addCleanup(allow_connection_waits)

    def test_ctrl_c_ends_every_connection_wait_and_still_interrupts(self):
        previous = signal.getsignal(signal.SIGINT)
        self.assertIs(previous, signal.default_int_handler)
        restore = _stop_waits_on_interrupt()
        try:
            handler = signal.getsignal(signal.SIGINT)
            self.assertIsNot(handler, signal.default_int_handler)
            with self.assertRaises(KeyboardInterrupt):
                handler(signal.SIGINT, None)
            self.assertTrue(provider._waits_stopped.is_set())
        finally:
            signal.signal(signal.SIGINT, restore)

    def test_a_command_puts_the_interrupt_handler_back(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main(["validate", "/nonexistent/analysis.json"])
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_a_run_shell_stop_ends_connection_waits_too(self):
        from epub_tts_narrator.run_shell import raise_interrupts
        with self.assertRaises(KeyboardInterrupt):
            with raise_interrupts() as request:
                request()
                for _ in range(200):
                    time.sleep(0.01)
        self.assertTrue(provider._waits_stopped.is_set())


if __name__ == "__main__":
    unittest.main()
