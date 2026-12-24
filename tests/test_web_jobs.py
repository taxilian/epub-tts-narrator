"""Commands run from the web: forms, the worker's wire, questions, and jobs in real worker processes."""

import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from epub_tts_narrator.question_channel import HostGone, Question, QuestionChannel, question_host
from epub_tts_narrator.web import catalog as forms
from epub_tts_narrator.web.wire import Connection
from tests.test_review_tui import publish_book
from tests.test_web import settings_for


def resolver(paths):
    def resolve(kind, value):
        if value not in paths:
            raise forms.FormError("Choose a book from the library")
        return paths[value]
    return resolve


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = forms.catalog()

    def test_every_command_has_words_and_every_path_is_classified(self):
        # catalog() raises when a Path field has no kind, so a new option never reaches the page unchecked.
        self.assertIn("analyzer:analyze", self.catalog)
        self.assertIn("renderer:cast", self.catalog)
        for key, spec in self.catalog.items():
            self.assertTrue(spec.help, key)
            for item in spec.fields:
                self.assertNotIn(item.dest, forms.NEVER, key)
                if item.kind == "path":
                    self.assertIn(item.path, {"book", "book_or_epub", "book_analysis", "upload", "new_book", "output"},
                                  f"{key} {item.dest}")
        for name in ("serve", "web"):
            self.assertNotIn(f"renderer:{name}", self.catalog)

    def test_values_never_become_options_and_the_config_is_the_servers(self):
        spec = self.catalog["analyzer:verify-attribution"]
        resolve = resolver({"0:book": Path("/books/book")})
        argv, expected = forms.build_argv(spec, {"directory": "0:book", "instructions": "--yes"}, resolve, "/cfg.toml")
        args = forms.round_trip(spec, argv, expected, "/cfg.toml")
        self.assertEqual(args.instructions, "--yes")
        self.assertFalse(getattr(args, "yes", False))
        self.assertEqual(str(args.config), "/cfg.toml")
        with self.assertRaisesRegex(forms.FormError, "Unknown field"):
            forms.build_argv(spec, {"directory": "0:book", "config": "/elsewhere.toml"}, resolve, "/cfg.toml")
        with self.assertRaisesRegex(forms.FormError, "library"):
            forms.build_argv(spec, {"directory": "/etc"}, resolve, "/cfg.toml")

    def test_a_book_name_that_looks_like_an_option_stays_a_book(self):
        spec = self.catalog["analyzer:validate"]
        resolve = resolver({"0:-x": Path("/books/--ready/analysis.json")})
        argv, expected = forms.build_argv(spec, {"input": "0:-x"}, resolve, "/cfg.toml")
        args = forms.round_trip(spec, argv, expected, "/cfg.toml")
        self.assertEqual(args.input, Path("/books/--ready/analysis.json"))
        self.assertFalse(args.ready)

    def test_paid_runpod_commands_are_marked(self):
        self.assertTrue(self.catalog["renderer:runpod bootstrap"].paid)
        self.assertFalse(self.catalog["renderer:runpod status"].paid)


class WireTests(unittest.TestCase):
    def test_messages_cross_and_a_closed_side_reads_as_gone(self):
        left, right = socket.socketpair()
        a, b = Connection(left), Connection(right)
        a.send({"type": "hello", "text": "ü\nline"})
        self.assertEqual(b.receive(), {"type": "hello", "text": "ü\nline"})
        a.close()
        self.assertIsNone(b.receive())
        b.close()

    def test_a_full_queue_drops_views_and_says_so(self):
        import io
        import json

        class HeldSocket:
            """A socket whose sends wait until released, so the queue fills."""
            def __init__(self):
                self.release = threading.Event()
                self.sent = []

            def makefile(self, *args, **kwargs):
                return io.StringIO("")

            def sendall(self, data):
                self.release.wait(5)
                self.sent.append(json.loads(data))

            def shutdown(self, how):
                pass

            def close(self):
                pass
        held = HeldSocket()
        connection = Connection(held)
        connection.send({"type": "result", "n": 0})          # taken by the writer, which then waits
        self.assertTrue(wait_for(lambda: connection.queue.empty()))
        for number in range(1, connection.queue.maxsize + 1):
            connection.send({"type": "logs", "n": number})
        self.assertFalse(connection.send({"type": "view"}))
        self.assertTrue(connection.gap)
        held.release.set()
        connection.close()
        self.assertEqual(held.sent[0], {"type": "result", "n": 0})
        self.assertTrue(held.sent[1]["gap"])
        self.assertNotIn({"type": "view"}, held.sent)


class QuestionChannelTests(unittest.TestCase):
    def test_a_printed_question_and_its_line_are_one_prompt(self):
        asked = []
        channel = QuestionChannel(lambda question: asked.append(question) or "k")
        channel.output.write("Two entries look alike.\nMerge them? [M] merge / [K] keep: ")
        self.assertEqual(channel.input.readline(), "k\n")
        self.assertEqual(asked[0].kind, "prompt")
        self.assertIn("Two entries look alike.", asked[0].view["text"])
        self.assertEqual([letter for letter, _ in asked[0].view["choices"]], ["M", "K"])

    def test_a_gone_front_end_is_an_interrupt_never_end_of_input(self):
        channel = QuestionChannel(lambda question: None)
        channel.end()
        with self.assertRaises(HostGone):
            channel.input.readline()
        self.assertTrue(issubclass(HostGone, KeyboardInterrupt))


class WorkerQuestionTests(unittest.TestCase):
    """The worker side of a question, with the test standing in for the server."""

    def setUp(self):
        from epub_tts_narrator.web.worker import Worker
        left, right = socket.socketpair()
        self.server = Connection(right)
        self.worker = Worker(Connection(left), {"job_id": "job1", "config": None})
        threading.Thread(target=self.worker.listen, daemon=True).start()

    def tearDown(self):
        self.server.close()
        self.worker.conn.close()

    def ask_in_thread(self, question):
        outcome = {}

        def run():
            try:
                with question_host(self.worker.ask):
                    from epub_tts_narrator.question_channel import active_host
                    outcome["answer"] = active_host()(question)
            except BaseException as error:  # noqa: BLE001 - checked by the test
                outcome["error"] = error
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, outcome

    def test_the_answer_comes_back_to_the_asking_thread(self):
        thread, outcome = self.ask_in_thread(Question("gender", {"title": "Is it right?"}))
        message = self.server.receive()
        self.assertEqual((message["type"], message["kind"]), ("question", "gender"))
        self.server.send({"type": "answer", "id": message["id"], "answer": "f"})
        thread.join(5)
        self.assertEqual(outcome, {"answer": "f"})

    def test_a_server_that_goes_ends_the_question_as_an_interrupt(self):
        thread, outcome = self.ask_in_thread(Question("speaker", {"segment_id": "s1"}))
        self.assertEqual(self.server.receive()["type"], "question")
        self.server.close()
        thread.join(5)
        self.assertIsInstance(outcome.get("error"), HostGone)


class FakeWorker:
    """A worker process's side of the socket, driven by the test."""

    def __init__(self):
        self.started = None
        self.conn = None
        self.process = None

    def spawn(self, start, folder):
        left, right = socket.socketpair()
        self.started = start
        self.conn = Connection(right)
        return Connection(left), None


class Hub:
    def __init__(self):
        self.events = []

    def publish(self, kind, data):
        self.events.append((kind, data))


def wait_for(check, seconds=10):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


class JobTests(unittest.TestCase):
    def setUp(self):
        from epub_tts_narrator.web.jobs import Jobs
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        publish_book(root / "runs")
        (root / "epub-tts-narrator.toml").write_text("[web]\nlibrary = [\"runs\"]\n", encoding="utf-8")
        self.settings = settings_for(root)
        self.fake = FakeWorker()
        self.hub = Hub()
        self.jobs = Jobs(hub=self.hub, settings=self.settings, spawn=self.fake.spawn)

    def tearDown(self):
        self.jobs.shutdown()
        self.temporary.cleanup()

    def test_a_form_becomes_the_commands_own_argv_and_its_questions_wait_for_answers(self):
        summary = self.jobs.start("analyzer:verify-attribution", {"directory": "0:review-book", "instructions": "--yes"})
        argv = self.fake.started["argv"]
        self.assertEqual(argv[0], "verify-attribution")
        self.assertIn("--instructions=--yes", argv)
        self.assertEqual(argv[-1], str(self.settings.roots[0] / "review-book"))
        job = self.jobs.get(summary["job_id"])
        self.fake.conn.send({"type": "question", "id": "q1", "kind": "merge", "view": {
            "title": "Same?", "why": "w", "entries": [], "summary": "s", "afterwards": "a", "notes": [], "details": "d"}})
        self.assertTrue(wait_for(lambda: "q1" in job.questions))
        question = job.questions["q1"]
        self.assertEqual([choice["letter"] for choice in question["choices"]], ["m", "k", "l"])
        with self.assertRaisesRegex(ValueError, "Choose one"):
            self.jobs.answer(job.id, "q1", "x")
        self.jobs.answer(job.id, "q1", "k", request_id="r1")
        self.assertEqual(self.jobs.answer(job.id, "q1", "k", request_id="r1"), {"ok": True})
        self.assertEqual(self.fake.conn.receive(), {"type": "answer", "id": "q1", "answer": "k"})
        self.fake.conn.send({"type": "result", "status": 0, "words": "finished", "closing": []})
        self.fake.conn.close()
        self.assertTrue(wait_for(lambda: not job.running))
        self.assertEqual(job.state, "finished")

    def test_a_choice_question_is_a_flows_choice_list_and_only_what_can_be_chosen_answers_it(self):
        from epub_tts_narrator.chapter_range import chapter_view
        job = self.jobs.get(self.jobs.start("analyzer:verify-attribution", {"directory": "0:review-book"})["job_id"])
        chapters = [{"title": title, "block_ids": ["b"]} for title in ("Interlude", "Arrival", "Interlude")]
        self.fake.conn.send({"type": "question", "id": "q2", "kind": "choice",
                             "view": chapter_view(chapters, "--first-chapter", "arr")})
        self.assertTrue(wait_for(lambda: "q2" in job.questions))
        ask = job.questions["q2"]["ask"]
        self.assertEqual((ask["kind"], ask["filter"], ask["filterable"]), ("choice", "arr", True))
        self.assertEqual([(option["id"], option["label"], option["disabled"]) for option in ask["options"]],
                         [("0", "1. Interlude", True), ("1", "2. Arrival", False), ("2", "3. Interlude", True)])
        for wrong in ("0", 1, "9"):
            with self.assertRaisesRegex(ValueError, "Choose one of the options"):
                self.jobs.answer(job.id, "q2", wrong)
        self.jobs.answer(job.id, "q2", "1")
        self.assertEqual(self.fake.conn.receive(), {"type": "answer", "id": "q2", "answer": "1"})

    def end(self, job, **result):
        self.fake.conn.send({"type": "result", "status": 1, "words": "failed", "closing": [], **result})
        self.fake.conn.close()
        self.assertTrue(wait_for(lambda: not job.running))

    def test_run_again_resumes_with_the_commands_own_resume_option_and_nothing_else(self):
        job = self.jobs.get(self.jobs.start("analyzer:verify-attribution", {"directory": "0:review-book"})["job_id"])
        first = list(self.fake.started["argv"])
        end = first.index("--")
        self.end(job, again=[*first[:end], "--resume=20261220-abc", *first[end:]])
        again = self.jobs.again(job.id)
        self.assertIn("--resume=20261220-abc", self.fake.started["argv"])
        self.assertNotEqual(again["job_id"], job.id)
        second = self.jobs.get(again["job_id"])
        self.end(second, again=[*first[:end], "--apply", *first[end:]])
        with self.assertRaisesRegex(forms.FormError, "change the command"):
            self.jobs.again(second.id)

    def test_one_writer_per_series_and_no_paid_pods(self):
        self.jobs.start("analyzer:verify-attribution", {"directory": "0:review-book"})
        with self.assertRaisesRegex(forms.FormError, "already changing this series"):
            self.jobs.start("analyzer:refresh-directions", {"directory": "0:review-book"})
        # Reading beside a writer is fine.
        self.jobs.start("analyzer:validate", {"input": "0:review-book"})
        with self.assertRaisesRegex(forms.FormError, "paid"):
            self.jobs.start("renderer:runpod bootstrap", {})

    def test_paths_outside_the_library_are_refused(self):
        with self.assertRaisesRegex(forms.FormError, "library"):
            self.jobs.start("analyzer:verify-attribution", {"directory": "/etc"})
        with self.assertRaisesRegex(forms.FormError, "library"):
            self.jobs.start("analyzer:verify-attribution", {"directory": "0:../.."})

    def test_review_ui_is_a_page_not_a_job(self):
        result = self.jobs.start("analyzer:review-ui", {"directory": "0:review-book"})
        self.assertEqual(result["route"]["page"], "read")
        self.assertEqual(result["route"]["book"], "0:review-book")
        self.assertIsNone(self.fake.started)


class RealWorkerTests(unittest.TestCase):
    def test_a_command_runs_in_its_own_process_and_its_output_comes_back(self):
        from epub_tts_narrator.web.jobs import Jobs
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            publish_book(root / "runs")
            (root / "epub-tts-narrator.toml").write_text("[web]\nlibrary = [\"runs\"]\n", encoding="utf-8")
            jobs = Jobs(hub=Hub(), settings=settings_for(root))
            job = jobs.get(jobs.start("analyzer:validate", {"input": "0:review-book"})["job_id"])
            self.assertTrue(wait_for(lambda: not job.running, 60), job.snapshot())
            snapshot = job.snapshot()
            self.assertEqual((snapshot["state"], snapshot["status"]), ("finished", 0), snapshot)
            self.assertIn('  "ready": true,', [item["text"] for item in snapshot["logs"]])
            self.assertEqual(snapshot["title"], "validate — review-book")
            self.assertTrue((root / ".web-state" / "jobs" / job.id / "result.json").is_file())
            self.assertEqual((root / ".web-state" / "jobs").stat().st_mode & 0o777, 0o700)


if __name__ == "__main__":
    unittest.main()


class JobRouteTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from epub_tts_narrator.web.app import WebServer, create_app
        from tests.test_web import BASE, render_config
        self.base = BASE
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        publish_book(root / "runs")
        (root / "epub-tts-narrator.toml").write_text("[web]\nlibrary = [\"runs\"]\n", encoding="utf-8")
        static = root / "static"
        static.mkdir()
        (static / "index.html").write_text("<!doctype html>", encoding="utf-8")
        self.fake = FakeWorker()
        self.server = WebServer(settings_for(root), render_config(), static=static, spawn=self.fake.spawn)
        self.client = TestClient(create_app(self.server), base_url=BASE, follow_redirects=False)
        response = self.client.get("/login", params={"token": self.server.guard.login_token})
        from epub_tts_narrator.web.auth import COOKIE
        self.client.cookies.set(COOKIE, response.cookies[COOKIE])

    def tearDown(self):
        self.server.shutdown()
        self.temporary.cleanup()

    def post(self, path, body=None, **kwargs):
        return self.client.post(path, json=body, headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"},
                                **kwargs)

    def test_the_catalog_and_a_job_and_its_question(self):
        commands = self.client.get("/api/catalog").json()["commands"]
        self.assertIn("analyzer:analyze", {command["key"] for command in commands})
        refused = self.post("/api/jobs", {"key": "analyzer:verify-attribution", "fields": {"directory": "/etc"}})
        self.assertEqual(refused.status_code, 400)
        started = self.post("/api/jobs", {"key": "analyzer:verify-attribution",
                                          "fields": {"directory": "0:review-book"}, "request_id": "a"}).json()
        again = self.post("/api/jobs", {"key": "analyzer:verify-attribution",
                                        "fields": {"directory": "0:review-book"}, "request_id": "a"}).json()
        self.assertEqual(started["job_id"], again["job_id"], "a repeated request starts nothing new")
        job_id = started["job_id"]
        self.fake.conn.send({"type": "question", "id": "q1", "kind": "prompt",
                             "view": {"text": "Save? [y/N]", "question": "Save? [y/N]", "context": "", "choices": []}})
        self.assertTrue(wait_for(lambda: self.client.get(f"/api/jobs/{job_id}").json()["questions"]))
        answered = self.post(f"/api/jobs/{job_id}/questions/q1", {"answer": "y"})
        self.assertEqual(answered.json(), {"ok": True})
        self.assertEqual(self.fake.conn.receive(), {"type": "answer", "id": "q1", "answer": "y"})
        self.post(f"/api/jobs/{job_id}/stop")
        self.assertEqual(self.fake.conn.receive(), {"type": "stop"})
        self.fake.conn.send({"type": "result", "status": 130, "words": "stopped", "closing": []})
        self.fake.conn.close()
        self.assertTrue(wait_for(lambda: self.client.get(f"/api/jobs/{job_id}").json()["state"] == "stopped"))

    def test_an_upload_is_private_and_only_its_id_reaches_a_form(self):
        response = self.client.post("/api/uploads", params={"name": "edits.json"}, content=b"{}",
                                    headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(response.status_code, 200, response.text)
        upload = response.json()
        self.assertTrue(upload["upload_id"].startswith("upload:"))
        path = self.server.jobs.uploads.path(upload["upload_id"])
        self.assertEqual(path.read_bytes(), b"{}")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        # A path is cut to its own name; a hidden or option-like name is refused.
        moved = self.client.post("/api/uploads", params={"name": "../../x.json"}, content=b"{}",
                                 headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"}).json()
        self.assertEqual(self.server.jobs.uploads.path(moved["upload_id"]).name, "x.json")
        for name in (".env", "-rf"):
            bad = self.client.post("/api/uploads", params={"name": name}, content=b"{}",
                                   headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"})
            self.assertEqual(bad.status_code, 400, name)
