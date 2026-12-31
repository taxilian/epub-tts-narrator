"""A render running in a terminal, followed by the web interface (``web.render_link``, ``Jobs.follow_renders``)."""

import os
import pty
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from epub_tts_narrator.renderer.progress import BusBoard
from epub_tts_narrator.run_events import EventBus
from epub_tts_narrator.run_shell_model import TERMINAL_KEYS, WEB_KEYS, RunModel, RunModelView
from epub_tts_narrator.web import render_link
from epub_tts_narrator.web.audio import AudioTokens
from epub_tts_narrator.web.wire import Connection
from tests.test_review_tui import publish_book
from tests.test_web import settings_for
from tests.test_web_jobs import Hub, wait_for

ROOT = Path(__file__).resolve().parent.parent


class SharedModelTests(unittest.TestCase):
    def test_a_view_shares_the_run_and_keeps_its_own_words_filters_and_redraw_signal(self):
        model = RunModel("render")
        view = RunModelView(model, keys=WEB_KEYS)
        self.assertEqual((model.keys["again"], view.keys["again"]), (TERMINAL_KEYS["again"], WEB_KEYS["again"]))
        model.changed.clear()
        view.changed.clear()
        view.set_paused(True)
        self.assertTrue(model.paused, "an action on the page is the terminal's too")
        self.assertTrue(model.changed.is_set() and view.changed.is_set(), "both screens are drawn again")
        view.changed.clear()
        self.assertTrue(model.changed.is_set(), "one screen drawing does not take the change from the other")
        view.filter.book = "book-a"
        view.collapse_completed = False
        self.assertIsNone(model.filter.book)
        self.assertTrue(model.collapse_completed)
        model.restart()
        self.assertEqual(view.attempt, 2)
        view.close()
        view.changed.clear()
        model.changed.set()
        self.assertFalse(view.changed.is_set())


class LinkCase(unittest.TestCase):
    """A run model fed as a render feeds it, offered, and a web server's jobs beside it."""

    def setUp(self):
        from epub_tts_narrator.web.jobs import Jobs
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.book = publish_book(self.root / "runs")[0]
        (self.root / "epub-tts-narrator.toml").write_text('[web]\nlibrary = ["runs"]\n[provider]\napi_key = "k-DO-NOT-ECHO"\n',
                                                          encoding="utf-8")
        self.settings = settings_for(self.root)
        self.make_jobs = lambda: Jobs(hub=Hub(), settings=self.settings, audio=AudioTokens())
        self.jobs = self.make_jobs()
        self.model, self.bus = RunModel("render — my-book"), EventBus()
        self.bus.subscribe(self.model.on_event)
        self.board = BusBoard(self.bus)
        self.asked, self.resumed = [], []
        self.link = None

    def tearDown(self):
        self.jobs.shutdown()
        if self.link is not None:
            self.link.close(0)
        self.temporary.cleanup()

    def offer(self, **options):
        self.link = render_link.offer(self.model, self.bus, **{
            "books": [self.book], "config": self.root / "epub-tts-narrator.toml", "resume": self.resumed.append,
            "stop": lambda: lambda: self.asked.append("stop"), **options})
        self.assertIsNotNone(self.link, [event.text for event in self.bus.history])
        return self.link

    def render_something(self):
        """A render under way: one chapter done, one with an accepted take, one failed."""
        board, key = self.board, str(self.book)
        board.book_state(key, "rendering")
        board.chapter_plan(key, [{"number": number, "title": f"T{number}", "blocks": 2, "saved": False}
                                 for number in (1, 2, 3)])
        board.chapter_state(key, 1, "done")
        board.chapter_state(key, 2, "rendering")
        audio = self.book / "render-work" / "a-take-of-the-first-line.flac"
        audio.parent.mkdir(exist_ok=True)
        audio.write_bytes(b"fLaC")
        board.take_accepted({"work": str(self.book / "render-work"), "chapter": 2, "chunk_id": "c1",
                             "segment_ids": ["s1"], "audio": str(audio)}, book=self.book.name)
        board.log("before the page was opened, k-DO-NOT-ECHO")

    def followed(self, jobs=None):
        jobs = jobs or self.jobs
        jobs._looked = 0.0
        jobs.list()
        self.assertTrue(wait_for(lambda: any(job.outside and job.running and any(
            item["kind"] == "run" for item in job.surfaces) and job.logs for job in jobs.jobs.values())))
        return next(job for job in jobs.jobs.values() if job.outside and job.running)

    def run_view(self, job, jobs=None):
        return (jobs or self.jobs).surface(next(item["surface_id"] for item in job.surfaces if item["kind"] == "run"))


class FollowTests(LinkCase):
    def test_a_page_opened_partway_has_everything_so_far_and_goes_on(self):
        self.offer()
        self.render_something()
        job = self.followed()
        self.assertEqual((job.summary()["outside"], job.summary()["view_kind"], job.state), (True, "render", "running"))
        self.assertTrue(all(book for book, _ in job.books))
        snapshot = self.run_view(job).snapshot()
        states = {row["chapter"]: row["state"] for row in snapshot["chapters"]["rows"]}
        self.assertEqual((states[1], states[2]), ("done", "rendering"))
        self.assertTrue(wait_for(lambda: (self.jobs.live_for(self.book) or {}).get("takes")))
        live = self.jobs.live_for(self.book)
        self.assertEqual(set(live["takes"]), {"s1"})
        self.assertTrue(live["takes"]["s1"]["audio"].startswith("/"), "the take can be played")
        self.assertEqual(live["chapters"]["2"], "rendering")
        texts = " ".join(line["text"] for line in job.logs)
        self.assertIn("before the page was opened", texts)
        self.assertNotIn("DO-NOT-ECHO", texts)
        self.board.chapter_state(str(self.book), 2, "done")
        self.board.log("a line made while watching")
        self.assertTrue(wait_for(lambda: (self.jobs.live_for(self.book) or {}).get("chapters", {}).get("2") == "done"))
        self.assertTrue(wait_for(lambda: any("while watching" in line["text"] for line in job.logs)))

    def test_what_is_done_on_the_page_is_done_in_the_terminal(self):
        self.offer()
        self.render_something()
        retried = []
        self.board.chapter_failure({"number": 3, "error": "no take passed", "error_type": "SpeechVerificationFailed"},
                                   book=self.book.name, retry=lambda: retried.append(3) or True)
        job = self.followed()
        surface = self.run_view(job)
        failure = self.model.current_failures()[0]["id"]
        self.assertIn("no take passed", surface.call("failure", id=failure)["text"])
        surface.call("start", flow="retry", target={"failure": failure}, version=surface.snapshot()["version"],
                     request_id="r1")
        self.assertTrue(wait_for(lambda: retried == [3]))
        self.assertEqual(self.model.failure_by_id(failure)["state"], "retrying", "the terminal shows it too")

    def test_stop_is_the_terminals_own_stop_and_names_who_asked(self):
        self.offer()
        self.render_something()
        job = self.followed()
        self.jobs.stop(job.id)
        self.assertTrue(wait_for(lambda: self.asked == ["stop"]))
        self.assertTrue(self.model.stopping)
        self.assertTrue(any("Asked on the web page" in event.text for event in self.bus.history))
        self.model.finish(130, None, interrupted=True)
        self.assertTrue(wait_for(lambda: job.held), "it has ended, and stays open in its terminal")
        with self.assertRaisesRegex(ValueError, "its terminal closes it"):
            self.jobs.stop(job.id)

    def test_a_stop_in_the_terminal_shows_on_the_page(self):
        self.offer()
        self.render_something()
        job = self.followed()
        self.model.stopping = True
        self.model.changed.set()
        self.assertTrue(wait_for(lambda: job.state == "stopping"))

    def test_the_end_is_said_and_nothing_is_left(self):
        link = self.offer()
        self.render_something()
        job = self.followed()
        self.model.finish(0, None)
        link.close(0)
        self.assertTrue(wait_for(lambda: job.state == "finished"))
        self.assertFalse(job.summary()["can_run_again"])
        self.assertIsNone(self.jobs.live_for(self.book))
        self.assertEqual(list(render_link.directory().iterdir()), [])

    def test_a_render_of_no_book_here_is_not_shown(self):
        self.offer(books=[self.root / "elsewhere"])
        self.jobs.list()
        self.assertEqual(self.jobs.jobs, {})

    def test_it_holds_nothing_back_here(self):
        """A terminal's render never refuses a job: the locks on the book decide, as beside any program."""
        self.offer()
        self.render_something()
        job = self.followed()
        self.assertFalse(job.has_model or job.writes)
        self.assertEqual(self.jobs.busy(), [])
        self.assertFalse(job.resumable)

    def test_a_paid_render_is_not_run_again_from_the_page(self):
        self.offer(remote=True)
        self.render_something()
        job = self.followed()
        self.model.finish(1, "it stopped")
        surface = self.run_view(job)
        surface.call("start", flow="resume", target=None, version=surface.call("snapshot")["version"], request_id="r1")
        self.assertEqual(self.resumed, [])

    def test_the_web_server_going_leaves_the_render_as_it_was_and_the_next_one_finds_it(self):
        self.offer()
        self.render_something()
        self.followed()
        self.jobs.shutdown()
        self.assertTrue(wait_for(lambda: not self.link.viewers))
        self.assertEqual((self.asked, self.model.stopping, self.model.running), ([], False, True))
        self.assertEqual(len(self.bus._subscribers), 1, "nothing of the page stays in the render")
        self.jobs = self.make_jobs()
        self.render_something()
        self.assertEqual(self.followed().state, "running")

    def test_two_web_servers_can_follow_one_render(self):
        self.offer()
        self.render_something()
        other = self.make_jobs()
        try:
            self.followed()
            self.followed(other)
            other.shutdown()
            self.assertTrue(wait_for(lambda: len(self.link.viewers) == 1))
            self.assertEqual(self.jobs.live_for(self.book)["state"], "running")
        finally:
            other.shutdown()


class NeverInTheWayTests(LinkCase):
    def test_a_page_that_stops_reading_is_cut_off_and_never_slows_the_render(self):
        self.offer()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(sock.close)
        sock.connect(str(render_link.directory() / f"{self.link.id}.sock"))
        self.assertTrue(wait_for(lambda: self.link.viewers and self.link.viewers[0].run_surface is not None
                                 and len(self.bus._subscribers) == 2))
        viewer = self.link.viewers[0]
        viewer.conn.queue.maxsize = 5     # falls behind in seconds here, not minutes
        slowest, end = 0.0, time.monotonic() + 30
        while not viewer.conn.closed.is_set() and time.monotonic() < end:
            for _ in range(20):
                began = time.monotonic()
                self.board.log("x" * 5000)
                slowest = max(slowest, time.monotonic() - began)
            time.sleep(0.01)
        self.assertTrue(viewer.conn.closed.is_set(), "it was cut off")
        self.assertLess(slowest, 0.25)
        self.assertTrue(wait_for(lambda: len(self.bus._subscribers) == 1))

    def test_a_connection_that_does_not_wait_is_cut_when_full(self):
        left, right = socket.socketpair()
        self.addCleanup(right.close)
        conn = Connection(left, limit=2, wait=False)
        end = time.monotonic() + 10
        while conn.send({"type": "surface", "text": "x" * 100_000}) and time.monotonic() < end:
            pass
        self.assertTrue(conn.closed.is_set())
        conn.close()

    def test_a_fault_in_the_view_ends_the_view_and_is_said_once(self):
        self.offer()
        self.render_something()
        job = self.followed()
        self.link.viewers[0].view = lambda: 1 / 0
        self.model.changed.set()
        self.assertTrue(wait_for(lambda: not job.running))
        self.assertEqual(job.words, "no longer followed")
        said = [event.text for event in self.bus.history if "stopped following" in event.text]
        self.assertEqual(len(said), 1)
        self.assertIn("not affected", said[0])

    def test_a_render_that_cannot_be_offered_goes_on(self):
        long = self.root / ("a" * 120)
        saved, render_link.directory = render_link.directory, lambda: long
        try:
            self.assertIsNone(render_link.offer(self.model, self.bus, books=[self.book],
                                                config=self.root / "epub-tts-narrator.toml"))
        finally:
            render_link.directory = saved
        self.assertTrue(any("cannot show this render" in event.text for event in self.bus.history))


CHILD = '''
import sys, threading, time
from pathlib import Path
from epub_tts_narrator.web import render_link
folder = Path(sys.argv[1]); render_link.directory = lambda: folder
from epub_tts_narrator.renderer import progress
from epub_tts_narrator.renderer.interrupts import stop_requested
from epub_tts_narrator.run_shell import run_in_shell
from epub_tts_narrator.shell_spec import RENDERER_EXITS
book = sys.argv[2]

def command():
    with progress.live_board(print) as notify:
        board = progress._SHELL_BOARD
        board.book_state(book, "rendering")
        board.chapter_plan(book, [{"number": 1, "title": "One", "blocks": 2, "saved": False}])
        board.chapter_state(book, 1, "rendering")
        notify("the terminal's render says hello")
        while not stop_requested():
            time.sleep(0.02)
    return 130

print("ended", run_in_shell(command, title="render", layout="render", graceful_render_stop=True, books=[book],
                            config=sys.argv[3], exit_meanings=RENDERER_EXITS), flush=True)
'''


class SeparateProcessTests(LinkCase):
    """The run shell in a terminal of its own, in its own process."""

    def start(self):
        script = self.root / "child.py"
        script.write_text(CHILD, encoding="utf-8")
        self.screen, terminal = pty.openpty()
        self.addCleanup(os.close, self.screen)
        environment = {**os.environ, "PYTHONPATH": str(ROOT), "TERM": "xterm-256color", "COLUMNS": "120", "LINES": "40"}
        process = subprocess.Popen([sys.executable, str(script), str(render_link.directory()), str(self.book),
                                    str(self.root / "epub-tts-narrator.toml")], stdin=terminal, stdout=terminal,
                                   stderr=terminal, env=environment, start_new_session=True, cwd=str(self.root))
        os.close(terminal)
        self.shown = b""

        def read():
            while process.poll() is None:
                if select.select([self.screen], [], [], 0.2)[0]:
                    try:
                        self.shown += os.read(self.screen, 65536)
                    except OSError:
                        return
        threading.Thread(target=read, daemon=True).start()
        self.addCleanup(lambda: process.poll() is None and (process.kill(), process.wait()))
        return process

    def test_a_render_in_a_terminal_is_followed_stopped_from_the_page_and_closed_in_its_terminal(self):
        process = self.start()
        self.assertTrue(wait_for(render_link.running, 30), self.shown[-2000:])
        job = self.followed()
        self.assertEqual(job.pid, process.pid)
        self.assertTrue(wait_for(lambda: any("says hello" in line["text"] for line in job.logs)))
        self.assertTrue(wait_for(lambda: (self.jobs.live_for(self.book) or {}).get("chapters") == {"1": "rendering"}))
        self.jobs.stop(job.id)
        self.assertTrue(wait_for(lambda: job.held, 20), self.shown[-2000:])
        self.assertIsNone(process.poll(), "the terminal stays open")
        os.write(self.screen, b"q")
        self.assertEqual(process.wait(20), 0, self.shown[-2000:])
        self.assertTrue(wait_for(lambda: job.state == "stopped"))
        self.assertEqual(render_link.running(), [])

    def test_a_killed_render_is_no_longer_shown_and_leaves_nothing(self):
        process = self.start()
        self.assertTrue(wait_for(render_link.running, 30), self.shown[-2000:])
        job = self.followed()
        process.send_signal(signal.SIGKILL)
        process.wait(10)
        self.assertTrue(wait_for(lambda: not job.running))
        self.assertEqual(job.words, "no longer followed")
        self.assertTrue(list(render_link.directory().iterdir()), "a killed one leaves its files")
        self.assertEqual(render_link.running(), [])
        self.assertEqual(list(render_link.directory().iterdir()), [])


if __name__ == "__main__":
    unittest.main()
