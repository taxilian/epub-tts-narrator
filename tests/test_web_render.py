"""A render in the browser: the run view's rows, failures and repairs, takes, and the live book view."""

import socket
import tempfile
import threading
import unittest
from pathlib import Path

from epub_tts_narrator.run_events import Event
from epub_tts_narrator.run_shell_model import WEB_KEYS, RunModel
from epub_tts_narrator.web.wire import Connection
from tests.test_review_tui import publish_book
from tests.test_web import settings_for
from tests.test_web_jobs import FakeWorker, Hub, wait_for


class FakeReview:
    """A failed passage's takes (``renderer.take_review.TakeReview``'s surface)."""

    def __init__(self, work, audio):
        self.work, self.audio = work, audio
        self.request_hash = "req1"
        self.book = None
        self.used = []
        self.fresh = 0

    def takes(self):
        return [{"attempt": 1, "accepted": False, "passed": False, "eligible": True, "ineligible_reason": "",
                 "duration_seconds": 2.0, "reasons": ["text_mismatch"], "verdict": None, "learnable": False,
                 "transcript": "", "expected_text": "Hello there.", "audio_path": str(self.audio)}]

    def attempts(self):
        return [{"attempt": 1, "passed": False, "pending": False, "reasons": ["text_mismatch"], "audio": True,
                 "echo": False, "error": ""}]

    def passage(self):
        return {"text": "Hello there.", "directions": [""], "segment_ids": ["s1"]}

    def accept(self, attempt, learn=False):
        self.used.append(attempt)
        return {"attempt": attempt, "learned": [], "basis": "manual"}

    def reset_for_fresh_takes(self):
        self.fresh += 1
        return []


def event(kind, *, scope=None, data=None, text=""):
    return Event(kind, 0.0, text=text, scope=dict(scope or {}), data=data)


class RunViewTests(unittest.TestCase):
    """The run surface over a model fed the events a render publishes."""

    def setUp(self):
        from epub_tts_narrator.run_controller import RunController
        from epub_tts_narrator.web.run_surface import RunSurface
        self.temporary = tempfile.TemporaryDirectory()
        self.audio = Path(self.temporary.name) / "take-1.flac"
        self.audio.write_bytes(b"fLaC")
        self.model = RunModel("render", keys=WEB_KEYS)
        self.said = []
        self.resumed = []
        self.ctl = RunController(self.model, _Bus(self.model), say=lambda text, *rest: self.said.append(text),
                                 resume=self.resumed.append, stop=lambda: None)
        self.review = FakeReview(Path(self.temporary.name), self.audio)
        self.retried = []
        model = self.model
        model.on_event(event("book", scope={"book": "book-a"}, data={"key": "/books/book-a", "state": "rendering"}))
        model.on_event(event("chapters", scope={"book": "book-a"},
                             data={"chapters": [{"number": 1, "title": "One", "blocks": 2, "saved": False},
                                                {"number": 2, "title": "Two", "blocks": 1, "saved": False}]}))
        model.on_event(event("chapter", scope={"book": "book-a", "chapter": 1}, data={"state": "done"}))
        model.on_event(event("failure", scope={"book": "book-a", "chapter": 2}, text="no take passed",
                             data={"record": {"number": 2, "error_type": "SpeechVerificationFailed",
                                              "error": "no take passed", "request_hash": "req1", "block": 1},
                                   "retry": lambda: self.retried.append(2) or True, "repair": self.review,
                                   "passage": None}))
        self.opened = []
        self.surface = RunSurface("run1", "epoch", self.ctl, books=[("0:book-b", "Book B — book-b", "/books/book-b")],
                                  open_takes=self._open_takes)
        from epub_tts_narrator.web.flows import FlowSessions, Lanes
        self.surface.lanes = Lanes()
        self.sessions = FlowSessions(Hub(), None, _Drops())

    def tearDown(self):
        self.surface.lanes.shutdown()
        self.temporary.cleanup()

    def _open_takes(self, ask, sessions, web_flow):
        from epub_tts_narrator.web.takes_surface import TakesSurface
        surface = TakesSurface("takes1", "epoch", review=ask.args["review"], retired=ask.args["retired"],
                               title=ask.title, audio=_Audio(), safe=str, opener=(sessions, web_flow))
        self.opened.append(surface)
        return surface

    def failure_id(self):
        return self.model.current_failures()[0]["id"]

    def test_the_snapshot_has_the_run_shells_rows_in_words_and_tones(self):
        snapshot = self.surface.snapshot()
        self.assertEqual(snapshot["books"]["rows"][0]["book"], "book-a")
        states = {row["chapter"]: row["state"] for row in snapshot["chapters"]["rows"] if not row["summary"]}
        self.assertEqual(states.get(2), "failed")
        failed = next(row for row in snapshot["chapters"]["rows"] if row["chapter"] == 2)
        self.assertEqual(failed["failure"], self.failure_id())
        state_cell = failed["cells"][3]
        self.assertEqual(state_cell, {"text": "failed", "tone": "bad"})
        self.assertEqual(snapshot["errors"]["rows"][0]["id"], self.failure_id())
        self.assertTrue({"retry", "takes", "add_book", "stop"} <= {row["id"] for row in snapshot["flows"]})
        # The page names its own buttons, never the terminal's keys.
        self.assertNotIn(" R ", snapshot["health"]["text"])

    def test_a_failure_opens_in_full_with_its_repairs(self):
        failure = self.surface.failure(self.failure_id())
        self.assertIn("no take passed", failure["text"])
        self.assertIn("Hello there.", failure["text"])
        ids = [action["id"] for action in failure["actions"]]
        self.assertIn("retry", ids)
        self.assertIn("takes", ids)
        self.assertNotIn("(t)", failure["text"], "the suggestion names the page's buttons")
        with self.assertRaises(LookupError):
            self.surface.failure(999)

    def test_retry_is_the_run_shells_retry(self):
        response = self.sessions.start(self.surface, "retry", {"failure": self.failure_id()},
                                       self.surface.version(), "r1")
        self.assertEqual(response["result"]["kind"], "run")
        self.assertEqual(self.retried, [2])
        self.assertEqual(self.review.fresh, 1, "a retry sets the used-up recovery aside for fresh takes")
        self.assertTrue(any("Retrying" in text for text in self.said))

    def test_a_take_chosen_in_the_takes_view_is_used_and_its_chapter_retried(self):
        response = self.sessions.start(self.surface, "takes", {"failure": self.failure_id()},
                                       self.surface.version(), "t1")
        self.assertEqual(response["ask"]["kind"], "open")
        takes = self.opened[0]
        self.assertTrue(takes.snapshot()["rows"][0]["audio"].startswith("audio:"))
        self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], {"attempt": 1, "learn": False}, "t2")
        self.assertTrue(wait_for(lambda: self.review.used == [1]))
        self.assertTrue(wait_for(lambda: self.retried == [2]))

    def test_add_book_offers_library_books_never_a_typed_path(self):
        self.model.add_book = lambda path: (True, f"Added {path}")
        self.model.add_books = lambda paths: [(path, True, f"Added {path}") for path in paths]
        response = self.sessions.start(self.surface, "add_book", {}, self.surface.version(), "a1")
        self.assertEqual(response["ask"]["kind"], "multi")
        option = response["ask"]["options"][0]
        self.assertEqual(option["label"], "Book B — book-b")
        self.assertNotIn("/books/", str(response["ask"]), "never a folder")
        self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], [option["id"]], "a2")
        self.assertTrue(wait_for(lambda: "Added /books/book-b" in self.said))

    def test_cancelling_a_book_asks_first_and_a_finished_render_refuses(self):
        response = self.sessions.start(self.surface, "cancel_book", {"book": "book-a"}, self.surface.version(), "c1")
        self.assertEqual(response["result"]["kind"], "refused")  # this render takes no book changes
        with self.assertRaises(LookupError):
            self.sessions.start(self.surface, "cancel_book", {"book": "nope"}, self.surface.version(), "c2")

    def test_the_passages_being_made_say_what_happens_to_them_and_failed_ones_name_their_failure(self):
        def passage(chapter, block, segment, **more):
            self.model.on_event(event("passage", scope={"chapter": chapter}, data={
                "work": "/work", "chapter": chapter, "block": block, "segment_ids": [segment], "book": "book-a",
                "done": False, **more}))
        for chapter, block, segment in ((2, 4, "s9"), (1, 2, "s2"), (1, 1, "s1")):
            passage(chapter, block, segment)
        nodes = [{"name": "mac", "role": "speech", "jobs": [{"book": "book-a", "chapter": 1, "block": 2}]},
                 {"name": "ears", "role": "verify", "jobs": [{"book": "book-a", "chapter": 2, "block": 4},
                                                             {"book": "book-b", "chapter": 1, "block": 1}]}]
        self.model.on_event(event("rejected", scope={"book": "book-a", "chapter": 2, "block": 4},
                                  data={"request_hash": "r", "attempt": 1, "reasons": ["text_mismatch"]}))
        self.assertEqual([(item["segment_ids"], item["stage"], item["node"], item["rejected"])
                          for item in self.model.working_passages(nodes)],
                         [(["s1"], "next", None, 0), (["s2"], "speaking", "mac", 0), (["s9"], "checking", "ears", 1)])
        passage(1, 2, "s2", done=True)
        self.assertEqual([item["segment_ids"] for item in self.model.working_passages(nodes)], [["s1"], ["s9"]])
        self.model.finish(1)
        self.assertEqual(self.model.working_passages(nodes), [], "nothing is being made once the run ended")
        self.model.failures[0]["record"]["segment_ids"] = ["s9"]
        self.assertEqual(self.model.failed_passages("book-a"), {"s9": self.model.failures[0]["id"]})
        self.assertEqual(self.model.failed_passages("book-b"), {})

    def test_a_chapter_detail_and_a_completed_group(self):
        key = next(row["key"] for row in self.surface.snapshot()["chapters"]["rows"] if row["chapter"] == 2)
        detail = self.surface.chapter(key)
        self.assertEqual(detail["failure"], self.failure_id())
        with self.assertRaises(LookupError):
            self.surface.chapter("nope")


class _Bus:
    def __init__(self, model):
        self.model = model

    def log(self, text, **_):
        pass


class _Drops:
    def drop(self, surface_id):
        pass


class _Audio:
    @staticmethod
    def url(path):
        return "audio:" + Path(path).name


class LiveTests(unittest.TestCase):
    """A web render's accepted takes reach the book's Read page."""

    def setUp(self):
        from epub_tts_narrator.web.audio import AudioTokens
        from epub_tts_narrator.web.jobs import Jobs
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        publish_book(root / "runs")
        self.book = root / "runs" / "review-book"
        (root / "epub-tts-narrator.toml").write_text("[web]\nlibrary = [\"runs\"]\n", encoding="utf-8")
        self.fake = FakeWorker()
        self.jobs = Jobs(hub=Hub(), settings=settings_for(root), spawn=self.fake.spawn, audio=AudioTokens())

    def tearDown(self):
        self.jobs.shutdown()
        self.temporary.cleanup()

    def test_takes_and_chapter_states_reach_the_book_and_paths_never_leave(self):
        from epub_tts_narrator.web.worker import AUDIO
        job = self.jobs.get(self.jobs.start("renderer:render", {"bundle": ["0:review-book"]})["job_id"])
        self.assertEqual(job.layout, "render")
        self.assertIn("library_books", self.fake.started)
        work = self.book / "render-work"
        clip = work / "clips" / "take-1.flac"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"fLaC")
        outside = Path(self.temporary.name) / "elsewhere.flac"
        outside.write_bytes(b"fLaC")
        self.fake.conn.send({"type": "live", "books": {"review-book": {"key": str(self.book), "state": "rendering",
                                                                       "chapters": {"1": "rendering"},
                                                                       "failed": {"s9": 4}}},
                             "working": [{"work": str(work), "chapter": 1, "segment_ids": ["s3"], "stage": "speaking",
                                          "node": "mac", "rejected": 1},
                                         {"work": "/another/book", "chapter": 1, "segment_ids": ["x"],
                                          "stage": "speaking", "node": "mac", "rejected": 0}],
                             "takes": [{"work": str(work), "segment_id": "s1", "chapter": 1, "seq": 1,
                                        "audio": AUDIO + str(clip)},
                                       {"work": str(work), "segment_id": "s2", "chapter": 1, "seq": 2,
                                        "audio": AUDIO + str(outside)}]})
        self.assertTrue(wait_for(lambda: (self.jobs.live_for(self.book) or {}).get("takes")))
        live = self.jobs.live_for(self.book)
        self.assertEqual(live["chapters"], {"1": "rendering"})
        self.assertTrue(live["takes"]["s1"]["audio"].startswith("/api/audio/"))
        self.assertIsNone(live["takes"]["s2"]["audio"], "audio outside the library is never served")
        self.assertNotIn(str(self.book), str(live))
        self.assertEqual(live["working"], [{"chapter": 1, "segment_ids": ["s3"], "stage": "speaking", "node": "mac",
                                            "rejected": 1}], "only this book's passages")
        self.assertEqual(live["failed"], {"s9": 4})
        # A page that follows this render gets only the takes it has not seen, a passage's newer take included.
        self.assertEqual(set(self.jobs.live_for(self.book, job_id=job.id, after=1)["takes"]), {"s2"})
        self.assertEqual(self.jobs.live_for(self.book, job_id=job.id, after=live["seq"])["takes"], {})
        self.assertEqual(set(self.jobs.live_for(self.book, job_id="an earlier job", after=99)["takes"]), {"s1", "s2"})
        gone = clip.with_name("take-gone.flac")
        self.fake.conn.send({"type": "live", "books": {}, "takes": [
            {"work": str(work), "segment_id": "s1", "chapter": 1, "seq": 3, "audio": AUDIO + str(gone)}]})
        self.assertTrue(wait_for(lambda: self.jobs.live_for(self.book)["seq"] == 3))
        self.assertIsNone(self.jobs.live_for(self.book, job_id=job.id, after=2)["takes"]["s1"]["audio"],
                          "a take set aside meanwhile has nothing to hear, and the job goes on")
        both = self.jobs.audio_urls({"audio": [AUDIO + str(clip), AUDIO + str(clip)], "title": "a voice's clips"})
        self.assertEqual([url.startswith("/api/audio/") for url in both["audio"]], [True, True])
        self.assertEqual(self.jobs.audio_urls([AUDIO + str(clip), AUDIO + str(outside)]), [],
                         "a voice's clips play together or not at all")
        self.fake.conn.send({"type": "notice", "text": "Retrying chapter 2 first", "severity": "info"})
        self.assertTrue(wait_for(lambda: job.snapshot()["notices"]))
        # No folder of this machine reaches the page: not the library's, not this program's, not the home.
        import epub_tts_narrator
        source = Path(epub_tts_narrator.__file__).resolve().parent
        self.fake.conn.send({"type": "logs", "items": [
            {"seq": 1, "text": f"Backed up {self.book}/analysis.json", "severity": "info"},
            {"seq": 2, "text": f"  at _main ({source}/renderer/cli.py:648)", "severity": "error"},
            {"seq": 3, "text": f"wrote {Path.home()}/elsewhere.txt", "severity": "info"}]})
        self.assertTrue(wait_for(lambda: len(job.snapshot()["logs"]) == 3))
        texts = [line["text"] for line in job.snapshot()["logs"]]
        self.assertEqual(texts[0], "Backed up runs/review-book/analysis.json")
        self.assertEqual(texts[1], "  at _main (epub_tts_narrator/renderer/cli.py:648)")
        self.assertEqual(texts[2], "wrote ~/elsewhere.txt")
        self.fake.conn.send({"type": "result", "status": 0, "words": "finished", "closing": []})
        self.fake.conn.close()
        self.assertTrue(wait_for(lambda: not job.running))
        self.assertIsNone(self.jobs.live_for(self.book))


    def test_a_stopped_render_waits_for_the_person_and_can_be_closed(self):
        job = self.jobs.get(self.jobs.start("renderer:render", {"bundle": ["0:review-book"]})["job_id"])
        self.jobs.stop(job.id)
        self.assertEqual(job.state, "stopping")
        self.fake.conn.send({"type": "view", "view": {"state": "interrupted", "running": False, "stopping": True}})
        self.assertTrue(wait_for(lambda: job.held), "not \"stopping\" for ever")
        self.jobs.stop(job.id)
        self.assertEqual([self.fake.conn.receive()["type"] for _ in range(2)], ["stop", "stop"],
                         "Close reaches the held render")


class WorkerRunTests(unittest.TestCase):
    """The worker's run view: hosted, its notices sent, and Stop closing a held render."""

    def test_a_held_render_closes_on_stop(self):
        from epub_tts_narrator.web.worker import Worker
        left, right = socket.socketpair()
        server = Connection(right)
        worker = Worker(Connection(left), {"job_id": "job1", "config": None})

        class Spec:
            remote = False
            resumable = True

        from epub_tts_narrator.run_host import RunHost
        from epub_tts_narrator.shell_spec import ShellSpec
        worker.host = RunHost(ShellSpec(title="render", layout="render"), ask=worker.ask, keys=WEB_KEYS)
        worker._open_run(Spec())
        kinds = []
        threading.Thread(target=lambda: kinds.extend(iter(lambda: (server.receive() or {}).get("type"), None)),
                         daemon=True).start()
        threading.Thread(target=worker.listen, daemon=True).start()
        ended = {}

        def finish():
            ended["value"] = worker._render_ended(1, None)
        thread = threading.Thread(target=finish, daemon=True)
        thread.start()
        self.assertTrue(wait_for(lambda: "notice" in kinds))
        self.assertTrue(thread.is_alive(), "a failed render stays open for its repairs")
        server.send({"type": "stop"})
        thread.join(5)
        self.assertEqual(ended["value"], (1, None))
        self.assertIn("surface", kinds)
        server.close()
        worker.conn.close()


if __name__ == "__main__":
    unittest.main()
