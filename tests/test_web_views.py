"""A book's views opened by address (``Jobs.open_view``), beside each other and beside its commands (offline)."""

import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from epub_tts_narrator.web import catalog as forms
from epub_tts_narrator.web import library
from epub_tts_narrator.web.jobs import InTheWay, Jobs
from epub_tts_narrator.web.wire import Connection
from tests.test_review_tui import publish_book
from tests.test_web import ServerCase, settings_for
from tests.test_web_jobs import Hub, wait_for


class ViewWorker:
    """A command's process, answering the server as ``web/worker.py`` does for an open screen."""

    def __init__(self, start, conn):
        self.start, self.conn = start, conn
        self.running, self.unsaved, self.claims = [], False, []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while (message := self.conn.receive()) is not None:
            if message["type"] == "claimed":
                self.claims.append((message["ok"], message["error"]))
            if message["type"] != "call":
                continue
            result = {"running": list(self.running), "unsaved": self.unsaved, "open": True}
            if message["operation"] == "close_idle":
                result["closed"] = not self.running and not self.unsaved
            self.conn.send({"type": "reply", "call": message["call"], "ok": True, "result": result})
            if result.get("closed"):
                self.end()

    def claim(self):
        """Its work is about to load a speech model: the server's answer."""
        before = len(self.claims)
        self.conn.send({"type": "claim", "id": f"c{before}"})
        if not wait_for(lambda: len(self.claims) > before):
            raise AssertionError("the claim was not answered")
        return self.claims[-1]

    def end(self, status=0):
        self.conn.send({"type": "result", "status": status, "words": "finished", "closing": []})
        self.conn.close()


class ViewCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.book, _ = publish_book(root / "runs")
        (root / "epub-tts-narrator.toml").write_text("[web]\nlibrary = [\"runs\"]\n", encoding="utf-8")
        self.workers = []
        self.jobs = Jobs(hub=Hub(), settings=settings_for(root), spawn=self.spawn)
        self.addCleanup(self.jobs.shutdown)

    def spawn(self, start, _folder):
        left, right = socket.socketpair()
        self.workers.append(ViewWorker(start, Connection(right)))
        return Connection(left), None

    def open(self, view="cast"):
        job = self.jobs.get(self.jobs.open_view(view, "0:review-book")["job_id"])
        return job, self.workers[[item.start["job_id"] for item in self.workers].index(job.id)]

    def command(self, key="analyzer:verify-attribution", field="directory"):
        value = ["0:review-book"] if key == "renderer:render" else "0:review-book"
        return self.jobs.get(self.jobs.start(key, {field: value})["job_id"])


class OpenViewTests(ViewCase):
    def test_a_view_is_the_same_one_however_often_its_address_is_opened(self):
        first, worker = self.open()
        self.assertEqual((worker.start["argv"][0], first.view_kind), ("cast", "cast"))
        self.assertIs(self.open()[0], first)
        self.assertEqual(self.jobs.start("renderer:cast", {"bundle": "0:review-book"})["job_id"], first.id,
                         "asked for as a command it is the open one too")

    def test_visitors_at_the_same_moment_get_one_cast(self):
        found = []
        threads = [threading.Thread(target=lambda: found.append(self.open()[0].id)) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual((len(found), len(set(found)), len(self.workers)), (6, 1, 1))

    def test_accents_are_the_open_casts_unless_accents_itself_runs(self):
        cast, _ = self.open()
        self.assertIs(self.open("accents")[0], cast)
        accents = self.command("renderer:accents", "bundle")
        self.assertIs(self.open("accents")[0], accents)
        self.assertIs(self.open()[0], cast)

    def test_a_cast_of_a_book_saved_since_opens_again_unless_something_would_be_lost(self):
        cast, worker = self.open()
        manifest = self.book / "manifest.json"
        manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        worker.unsaved = True
        self.assertIs(self.open()[0], cast)
        worker.unsaved = False
        again, _ = self.open()
        self.assertIsNot(again, cast)
        self.assertTrue(again.running)
        self.assertFalse(cast.running)

    def test_only_a_books_own_views_open(self):
        with self.assertRaises(LookupError):
            self.jobs.open_view("render-everything", "0:review-book")
        with self.assertRaisesRegex(forms.FormError, "from the library"):
            self.jobs.open_view("cast", "0:../elsewhere")
        self.assertEqual(self.workers, [])

    def test_a_view_nobody_looks_at_closes_only_when_idle(self):
        job, worker = self.open()
        job.seen = time.monotonic() - 100
        self.jobs.close_unseen(200)
        self.assertTrue(job.running, "looked at recently enough")
        worker.running = ["Generate Mara"]
        self.jobs.close_unseen(50)
        self.assertTrue(job.running, "it still works")
        worker.running = []
        self.jobs.close_unseen(50)
        self.assertFalse(job.running)


class BesideTests(ViewCase):
    """An open view holds no lock and no model: only its work is in anyone's way."""

    def test_an_idle_cast_is_in_nobodys_way(self):
        cast, _ = self.open()
        self.assertTrue(self.open("notes")[0].running)
        render = self.command("renderer:render", "bundle")
        self.assertTrue(render.running and cast.running)

    def test_a_view_opens_beside_a_command_that_changes_the_series(self):
        self.command()
        self.assertTrue(self.open()[0].running)

    def test_a_command_waits_for_a_casts_work_and_says_where_it_is(self):
        cast, worker = self.open()
        worker.running = ["Generate Mara"]
        with self.assertRaisesRegex(InTheWay, r"still working \(Generate Mara\)") as refused:
            self.command()
        self.assertEqual(refused.exception.blocker,
                         {"job_id": cast.id, "title": cast.title, "view": "cast", "book": "0:review-book"})

    def test_a_casts_idle_model_is_given_up_to_a_render_and_a_busy_one_is_not(self):
        cast, worker = self.open()
        self.assertEqual(worker.claim(), (True, None))
        worker.running = ["Generate Mara"]
        with self.assertRaisesRegex(InTheWay, "speech model loaded.*still working"):
            self.command("renderer:render", "bundle")
        worker.running, worker.unsaved = [], True
        with self.assertRaisesRegex(InTheWay, "not finished"):
            self.command("renderer:render", "bundle")
        self.assertTrue(cast.running)
        worker.unsaved = False
        self.assertTrue(self.command("renderer:render", "bundle").running)
        self.assertFalse(cast.running, "one model at a time: the cast ended before the render started")

    def test_a_cast_gets_no_model_while_a_render_uses_one(self):
        render = self.command("renderer:render", "bundle")
        cast, worker = self.open()
        allowed, why = worker.claim()
        self.assertFalse(allowed)
        self.assertIn(f"{render.title} is using a Drama 3 model", why)
        self.workers[0].end()
        self.assertTrue(wait_for(lambda: not render.running))
        self.assertEqual(worker.claim(), (True, None))

    def test_a_held_render_is_in_nobodys_way_and_asks_again_before_it_goes_on(self):
        render = self.command("renderer:render", "bundle")
        held = self.workers[0]
        held.conn.send({"type": "started"})
        held.conn.send({"type": "view", "view": {"running": False}})
        self.assertTrue(wait_for(lambda: render.view.get("running") is False))
        if not render.held:
            self.assertTrue(wait_for(lambda: render.held), render.state)
        checking = self.command()
        self.assertTrue(checking.running)
        allowed, why = held.claim()
        self.assertFalse(allowed)
        self.assertIn("already changing this series", why)
        self.workers[1].end()
        self.assertTrue(wait_for(lambda: not checking.running))
        self.assertEqual(held.claim(), (True, None))
        self.assertFalse(render.held)
        with self.assertRaises(InTheWay):
            self.command()

    def test_a_second_word_waits_for_the_first(self):
        self.command("renderer:pronounce", "bundle")
        with self.assertRaisesRegex(InTheWay, "finish the word there") as refused:
            self.command("renderer:pronounce", "bundle")
        self.assertEqual(refused.exception.blocker["view"], "pronunciations")


class AddressTests(unittest.TestCase):
    @staticmethod
    def slugs(*books):
        found = [{"name": path.rsplit("/", 1)[-1], "root": root, "book_id": f"{index}:{path}"}
                 for index, root, path in books]
        library.add_slugs(found)
        return [book["slug"] for book in found]

    def test_a_book_is_its_folders_name(self):
        self.assertEqual(self.slugs((0, "runs", "malachi-youngdragonlord"), (0, "runs", "series/worm")),
                         ["malachi-youngdragonlord", "worm"])
        self.assertEqual(self.slugs((0, "runs", "The Lamps & Me")), ["The-Lamps-Me"])

    def test_an_address_never_means_two_books_or_a_page_of_the_studio(self):
        slugs = self.slugs((0, "runs", "a/one"), (0, "runs", "b/One"), (0, "runs", "commands"), (1, "old", "commands"),
                           (0, "runs", "x/activity"))
        self.assertEqual(slugs[:2], ["a-one", "b-One"])
        self.assertEqual(len({slug.casefold() for slug in slugs}), 5)
        self.assertFalse({slug.casefold() for slug in slugs} & library.RESERVED)


class AddressRouteTests(ServerCase):
    def test_every_page_of_a_book_is_the_app_itself(self):
        for path in ("/", "/review-book", "/review-book/cast", "/review-book/cast/mara", "/review-book/render", "/books"):
            answer = self.client.get(path)
            self.assertEqual((answer.status_code, answer.text), (200, "<!doctype html><title>page</title>"), path)

    def test_a_link_logs_in_and_opens_its_page_without_the_token_in_the_address(self):
        token = self.server.guard.login_token
        answer = self.client.get(f"/review-book/cast/old%20hob?login={token}")
        self.assertEqual((answer.status_code, answer.headers["location"]), (303, "/review-book/cast/old%20hob"))
        self.assertIn("HttpOnly", answer.headers["set-cookie"])
        self.assertEqual(self.client.get("/review-book/cast?login=wrong").status_code, 403)

    def test_a_link_to_send_is_only_given_to_someone_let_in(self):
        self.assertEqual(self.client.get("/api/link").status_code, 401)
        self.login()
        self.assertEqual(self.client.get("/api/link").json(),
                         {"origin": "http://127.0.0.1:8765", "login": self.server.guard.login_token, "shared": False})
        self.server.guard.share("https://a-b-c.trycloudflare.com")
        self.assertEqual(self.client.get("/api/link").json()["origin"], "https://a-b-c.trycloudflare.com")

    def test_what_is_in_the_way_reaches_the_page(self):
        self.login()
        blocker = {"job_id": "j", "title": "render", "view": "render", "book": "0:review-book"}
        refusal = forms.FormError("a render runs")
        refusal.blocker = blocker

        def refuse(*_args, **_named):
            raise refusal
        self.server.jobs.open_view = refuse
        answer = self.post("/api/views", {"view": "cast", "book": "0:review-book"})
        self.assertEqual((answer.status_code, answer.json()), (409, {"error": "a render runs", "blocker": blocker}))
        self.assertEqual(self.post("/api/views", {"view": "cast"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
