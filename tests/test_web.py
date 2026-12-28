"""The web interface's server: library, login checks, the review surface and its routes (offline)."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.web import library
from epub_tts_narrator.web.auth import COOKIE, Guard
from epub_tts_narrator.web.settings import WebSettings, web_settings
from tests.test_review_tui import add_render_work, publish_book

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"


def settings_for(root: Path, **changes) -> WebSettings:
    values = {"config_path": root / "epub-tts-narrator.toml", "roots": (root / "runs",),
              "state_dir": root / ".web-state", "port": PORT, "idle_render_minutes": 10.0}
    values.update(changes)
    return WebSettings(**values)


def render_config() -> dict:
    from epub_tts_narrator.renderer.config import DEFAULTS
    return deepcopy(DEFAULTS)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "runs"
        self.root.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def test_finds_saved_and_pending_books_but_never_follows_links_or_hidden_folders(self):
        book, _ = publish_book(self.root)
        pending = self.root / "series" / "next-book" / ".analysis-pending"
        pending.mkdir(parents=True)
        (pending / "state.json").write_text(json.dumps({"stage": "attribution"}), encoding="utf-8")
        hidden = self.root / ".trash" / "old"
        hidden.mkdir(parents=True)
        (hidden / "manifest.json").write_text("{}", encoding="utf-8")
        os.symlink(book, self.root / "linked-book")

        found = library.scan([self.root])

        rows = {row["name"]: row for row in found["books"]}
        self.assertEqual(set(rows), {"review-book", "next-book"})
        self.assertEqual(rows["review-book"]["state"], "published")
        self.assertEqual(rows["review-book"]["book_id"], "0:review-book")
        self.assertEqual(rows["next-book"], rows["next-book"] | {"state": "pending", "stage": "attribution",
                                                                 "book_id": "0:series/next-book"})
        self.assertEqual(found["roots"], [{"index": 0, "name": "runs", "exists": True}])

    def test_a_book_id_names_only_a_book_inside_its_root(self):
        book, _ = publish_book(self.root)
        self.assertEqual(library.resolve_book([self.root], "0:review-book"), book)
        os.symlink(book, self.root / "linked-book")
        for identifier in ("0:../runs/review-book", "1:review-book", "0:", "review-book", "0:/etc",
                           "0:linked-book", "0:review-book/render-work", "x:review-book"):
            with self.subTest(identifier=identifier), self.assertRaises(LookupError):
                library.resolve_book([self.root], identifier)

    def test_a_book_shows_as_in_use_only_while_a_running_program_holds_it(self):
        book, _ = publish_book(self.root)
        lock = book / ".analysis-update.lock"
        lock.mkdir()
        (lock / "owner.json").write_text("{}", encoding="utf-8")  # a killed program's
        self.assertEqual(library.scan([self.root])["books"][0]["in_use"], [])
        from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
        held = acquire_directory_lock(lock)
        self.assertEqual(library.scan([self.root])["books"][0]["in_use"], ["saving"])
        held.rmdir()
        self.assertEqual(library.scan([self.root])["books"][0]["in_use"], [])

    def test_a_continued_book_joins_its_first_books_chain(self):
        first, _ = publish_book(self.root / "one")
        second = self.root / "two" / "review-book"
        second.mkdir(parents=True)
        manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
        manifest["continuation"] = {"path": "../../one/review-book"}
        (second / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = {row["book_id"]: row for row in library.scan([self.root])["books"]}
        self.assertEqual(rows["0:two/review-book"]["continues"], "0:one/review-book")
        self.assertEqual(rows["0:two/review-book"]["chain"], "0:one/review-book")


class SettingsTests(unittest.TestCase):
    def test_paths_are_relative_to_the_config_file(self):
        settings = web_settings({"web": {"library": ["runs", "more"], "state_dir": ".state"}}, "/tmp/x/config.toml")
        self.assertEqual(settings.roots, (Path("/tmp/x/runs").resolve(), Path("/tmp/x/more").resolve()))
        self.assertEqual(settings.state_dir, Path("/tmp/x/.state").resolve())

    def test_bad_values_are_named(self):
        for web, field in (({"library": []}, "web.library"), ({"port": 0}, "web.port"),
                           ({"idle_render_minutes": -1}, "web.idle_render_minutes")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                web_settings({"web": web}, "/tmp/config.toml")


class GuardTests(unittest.TestCase):
    def test_the_launch_token_gives_a_cookie_only_this_server_accepts(self):
        guard, other = Guard(PORT), Guard(PORT)
        self.assertIsNone(guard.exchange("wrong"))
        cookie = guard.exchange(guard.login_token)
        self.assertTrue(guard.session_ok(cookie))
        self.assertFalse(other.session_ok(cookie))
        self.assertFalse(guard.session_ok(cookie + "0"))

    def test_an_expired_cookie_is_refused(self):
        now = [1000.0]
        guard = Guard(PORT, clock=lambda: now[0])
        cookie = guard.exchange(guard.login_token)
        now[0] += 8 * 24 * 3600
        self.assertFalse(guard.session_ok(cookie))

    def test_changes_must_come_from_this_page(self):
        guard = Guard(PORT)
        self.assertTrue(guard.origin_ok("POST", BASE, "same-origin"))
        self.assertFalse(guard.origin_ok("POST", "http://evil.example", None))
        self.assertFalse(guard.origin_ok("POST", None, None))
        self.assertFalse(guard.origin_ok("POST", BASE, "cross-site"))
        self.assertTrue(guard.origin_ok("GET", None, None))
        self.assertFalse(guard.origin_ok("GET", None, "cross-site"))
        self.assertTrue(guard.host_ok(f"localhost:{PORT}"))
        self.assertFalse(guard.host_ok("evil.example"))
        self.assertFalse(guard.host_ok(f"127.0.0.1:{PORT + 1}"))


class GeneratedTypesTests(unittest.TestCase):
    def test_the_browser_types_match_the_server_shapes(self):
        from epub_tts_narrator.web.typescript import main
        self.assertEqual(main(["--check"]), 0, "run python -m epub_tts_narrator.web.typescript")


class ServerCase(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from epub_tts_narrator.web.app import WebServer, create_app
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.book, _ = publish_book(root / "runs", two_chapters=True)
        self.static = root / "static"
        self.static.mkdir()
        (self.static / "index.html").write_text("<!doctype html><title>page</title>", encoding="utf-8")
        self.server = WebServer(settings_for(root), render_config(), static=self.static)
        self.client = TestClient(create_app(self.server), base_url=BASE, follow_redirects=False)

    def tearDown(self):
        self.temporary.cleanup()

    def login(self):
        response = self.client.get("/login", params={"token": self.server.guard.login_token})
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/")
        cookie = response.headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=strict", cookie)
        self.client.cookies.set(COOKIE, response.cookies[COOKIE])

    def post(self, path, body):
        return self.client.post(path, json=body, headers={"Origin": BASE, "Sec-Fetch-Site": "same-origin"})

    def open_review(self):
        response = self.post("/api/surfaces", {"kind": "review", "book": "0:review-book"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["surface_id"]

    def delete(self, path):
        return self.client.delete(path, headers={"Origin": BASE, "Sec-Fetch-Site": "same-origin"})


class ServerTests(ServerCase):
    def test_requests_need_the_login_cookie_the_right_host_and_this_page(self):
        self.assertEqual(self.client.get("/api/library").status_code, 401)
        self.assertEqual(self.client.get("/login", params={"token": "nope"}).status_code, 403)
        self.login()
        self.assertEqual(self.client.get("/api/library").status_code, 200)
        self.assertEqual(self.client.get("/api/library", headers={"Host": "evil.example"}).status_code, 421)
        refused = self.client.post("/api/surfaces", json={"kind": "review", "book": "0:review-book"},
                                   headers={"Origin": "http://evil.example"})
        self.assertEqual(refused.status_code, 403)
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("default-src 'self'", page.headers["content-security-policy"])
        self.assertEqual(self.client.get("/docs").text, page.text, "no runtime API docs: the page is served")

    def test_the_library_lists_the_book(self):
        self.login()
        books = self.client.get("/api/library").json()["books"]
        self.assertEqual([(book["book_id"], book["chapters"]) for book in books], [("0:review-book", 2)])

    def test_the_book_view_has_chapters_and_a_legend_coloured_as_the_terminal_colours_it(self):
        from epub_tts_narrator.review_tui import open_review
        self.login()
        surface = self.open_review()
        view = self.client.get(f"/api/surfaces/{surface}/book").json()
        self.assertEqual([chapter["title"] for chapter in view["chapters"]], ["Chapter One", "Chapter Two"])
        terminal = open_review(self.book, player=object())
        slots = terminal.role_slots()
        self.assertEqual({role["role_id"]: role["colour_slot"] for role in view["legend"]},
                         {role["role_id"]: slots.get(role["role_id"]) for role in view["legend"]})
        from epub_tts_narrator.review_tui_model import _PALETTE, XTERM_RGB
        self.assertEqual(view["palette"][:len(_PALETTE)],
                         ["#%02x%02x%02x" % XTERM_RGB[index] for index in _PALETTE])
        self.assertEqual(self.open_review(), surface, "tabs share one surface per book")

    def test_a_chapter_page_carries_each_passage_with_its_speaker_and_paragraph(self):
        self.login()
        surface = self.open_review()
        page = self.client.get(f"/api/surfaces/{surface}/chapters/0").json()
        rows = page["rows"]
        self.assertEqual([row["segment_id"] for row in rows], ["s1", "s2", "s3"])
        spoken = next(row for row in rows if row["kind"] == "dialogue")
        self.assertEqual(spoken["speaker"], "Mara")
        self.assertIsNone(spoken["reader"])
        narration = next(row for row in rows if row["kind"] == "narration")
        self.assertEqual(narration["reader"], "main")
        self.assertEqual([row["paragraph_start"] for row in rows], [True, False, True])
        self.assertEqual(page["state"], "not rendered")
        self.assertEqual(self.client.get(f"/api/surfaces/{surface}/chapters/9").status_code, 404)

    def test_rendered_passages_say_they_have_a_take(self):
        add_render_work(self.book)
        self.login()
        surface = self.open_review()
        page = self.client.get(f"/api/surfaces/{surface}/chapters/0").json()
        self.assertEqual(page["state"], "rendered")
        self.assertTrue(any(row["render"]["state"] == "accepted" for row in page["rows"]))

    def test_search_covers_the_whole_book_and_marks_the_words(self):
        self.login()
        surface = self.open_review()
        found = self.client.get(f"/api/surfaces/{surface}/search", params={"q": "lena"}).json()
        self.assertEqual([(match["chapter"], match["segment_id"]) for match in found["matches"]], [(1, "s4")])
        page = self.client.get(f"/api/surfaces/{surface}/chapters/1", params={"q": "lena"}).json()
        row = page["rows"][0]
        start, end = row["matches"][0]
        self.assertEqual(row["text"][start:end], "Lena")
        empty = self.client.get(f"/api/surfaces/{surface}/search", params={"q": "zzzz"}).json()
        self.assertEqual(empty["matches"], [])
        self.assertIn("Not found", empty["notice"])

    def test_an_unknown_book_or_view_is_refused_without_a_path(self):
        self.login()
        missing = self.post("/api/surfaces", {"kind": "review", "book": "0:../secret"})
        self.assertEqual(missing.status_code, 404)
        self.assertNotIn(self.temporary.name, missing.text)
        self.assertEqual(self.post("/api/surfaces", {"kind": "shell", "book": "0:review-book"}).status_code, 400)
        self.assertEqual(self.client.get("/api/surfaces/review-0000/book").status_code, 404)

    def test_the_server_never_plays_audio_on_this_machine(self):
        from epub_tts_narrator.web.review_surface import BrowserPlayback
        with self.assertRaisesRegex(ValueError, "browser"):
            BrowserPlayback().start("take.flac")


class FlowProtocolTests(ServerCase):
    """Every action of the page through one protocol: start, answer, cancel (WEB_DESIGN.md §3)."""

    def setUp(self):
        super().setUp()
        self.login()
        self.surface = self.open_review()

    def version(self):
        return self.client.get(f"/api/surfaces/{self.surface}/book").json()["version"]

    def start(self, flow, target=None, **extra):
        body = {"flow": flow, "target": target, "version": self.version(), **extra}
        return self.post(f"/api/surfaces/{self.surface}/flows", body)

    def answer(self, started, answer, **extra):
        return self.post(f"/api/flows/{started['flow_id']}", {"ask_id": started["ask"]["ask_id"], "answer": answer,
                                                             **extra})

    def wait_for_lanes(self):
        import time
        for _ in range(200):
            if not self.server.lanes.busy():
                return
            time.sleep(0.02)
        self.fail("the lane never finished")

    def test_a_passage_lists_its_actions_with_the_review_uis_words(self):
        flows = self.client.get(f"/api/surfaces/{self.surface}/flows", params={"segment_id": "s2"}).json()["flows"]
        labels = {flow["id"]: flow["label"] for flow in flows}
        self.assertEqual(labels["direction"], "Edit the delivery direction")
        self.assertNotIn("save", labels, "a book's actions are not a passage's")
        book = self.client.get(f"/api/surfaces/{self.surface}/book").json()
        self.assertIn("save", {flow["id"] for flow in book["flows"]})

    def test_a_direction_is_asked_checked_staged_and_kept_across_a_restart(self):
        from epub_tts_narrator.attribution_edits import DIRECTION_LIMIT
        started = self.start("direction", {"segment_id": "s2"}).json()
        ask = started["ask"]
        self.assertEqual((ask["kind"], ask["limit"]), ("text", DIRECTION_LIMIT))
        too_long = self.answer(started, "x" * (DIRECTION_LIMIT + 1)).json()
        self.assertIn(str(DIRECTION_LIMIT), too_long["ask"]["error"], "the same question again, with why")
        done = self.answer(started, "warmly").json()
        self.assertEqual(done["result"]["kind"], "run")
        self.assertTrue(done["result"]["ok"])
        page = self.client.get(f"/api/surfaces/{self.surface}/chapters/0").json()
        row = next(row for row in page["rows"] if row["segment_id"] == "s2")
        self.assertEqual((row["direction"], row["pending"]), ("warmly", True))

        # A new server (a restart) offers the unsaved edit back; it is never applied by itself.
        from fastapi.testclient import TestClient
        from epub_tts_narrator.web.app import WebServer, create_app
        server = WebServer(self.server.settings, render_config(), static=self.static)
        client = TestClient(create_app(server), base_url=BASE, follow_redirects=False)
        client.cookies.set(COOKIE, server.guard.exchange(server.guard.login_token))
        headers = {"Origin": BASE, "Sec-Fetch-Site": "same-origin"}
        surface = client.post("/api/surfaces", json={"kind": "review", "book": "0:review-book"},
                              headers=headers).json()["surface_id"]
        book = client.get(f"/api/surfaces/{surface}/book").json()
        self.assertEqual((book["journal"], book["pending"]), (1, 0))
        restored = client.post(f"/api/surfaces/{surface}/journal", json={"action": "restore"}, headers=headers)
        self.assertIn("1 unsaved edit(s) restored", restored.json()["notice"])
        self.assertEqual(client.get(f"/api/surfaces/{surface}/book").json()["pending"], 1)

    def test_saving_runs_on_its_lane_and_ends_with_an_event(self):
        events = []
        self.server.hub.subscribe(lambda event_id, kind, data: events.append((kind, data)))
        self.answer(self.start("direction", {"segment_id": "s2"}).json(), "warmly")
        saved = self.start("save").json()
        self.assertEqual(saved["waiting"], "save")
        self.wait_for_lanes()
        results = [data for kind, data in events if kind == "flow_result" and data["flow_id"] == saved["flow_id"]]
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["result"]["ok"], results[0])
        self.assertTrue(any(kind == "surface_changed" for kind, _ in events))
        book = self.client.get(f"/api/surfaces/{self.surface}/book").json()
        self.assertEqual((book["pending"], book["journal"]), (0, 0))
        from epub_tts_narrator.review_tui import open_review
        saved_app = open_review(self.book, player=object())
        saved_app.info_segment_id = "s2"
        self.assertEqual(saved_app.direction(), "warmly")

    def test_a_choice_is_answered_by_the_servers_own_option_ids(self):
        started = self.start("discard").json()
        self.assertEqual(started["result"]["kind"], "refused", "nothing to discard yet")
        self.answer(self.start("direction", {"segment_id": "s2"}).json(), "warmly")
        started = self.start("discard").json()
        self.assertEqual(started["ask"]["kind"], "confirm")
        self.assertTrue(started["ask"]["danger"])
        ended = self.answer(started, True).json()
        self.assertEqual(ended["result"]["kind"], "run")
        self.assertEqual(self.client.get(f"/api/surfaces/{self.surface}/book").json()["pending"], 0)

        started = self.start("space", {"segment_id": "s2"}).json()
        options = started["ask"]["options"]
        self.assertTrue(all(option["id"].startswith("o") for option in options))
        refused = self.answer(started, "cathedral").json()
        self.assertEqual(refused["ask"]["error"], "Choose one of the options")
        self.assertEqual(self.answer(started, options[0]["id"]).json()["result"]["kind"], "run")

    def test_an_answer_after_the_book_changed_changes_nothing(self):
        started = self.start("direction", {"segment_id": "s2"}).json()
        self.server.surfaces.get(self.surface).changed()
        refreshed = self.answer(started, "warmly")
        self.assertEqual(refreshed.status_code, 409)
        self.assertTrue(refreshed.json()["refresh"])
        self.assertEqual(self.client.get(f"/api/surfaces/{self.surface}/book").json()["pending"], 0)
        old = self.post(f"/api/surfaces/{self.surface}/flows",
                        {"flow": "direction", "target": {"segment_id": "s2"},
                         "version": {"epoch": "old", "counter": 1}})
        self.assertEqual(old.status_code, 409)

    def test_a_repeated_request_gets_the_first_answer_and_cancel_ends_the_flow(self):
        first = self.start("direction", {"segment_id": "s2"}, request_id="r1").json()
        again = self.start("direction", {"segment_id": "s2"}, request_id="r1").json()
        self.assertEqual(again["flow_id"], first["flow_id"])
        answered = self.answer(first, "warmly", request_id="a1").json()
        self.assertEqual(self.answer(first, "loudly", request_id="a1").json(), answered)
        self.assertEqual(self.client.get(f"/api/surfaces/{self.surface}/book").json()["pending"], 1)
        other = self.start("direction", {"segment_id": "s1"}).json()
        self.assertEqual(self.delete(f"/api/flows/{other['flow_id']}").json()["result"]["kind"], "cancelled")
        self.assertEqual(self.answer(other, "x").status_code, 404)

    def test_an_unknown_target_or_action_is_refused(self):
        self.assertEqual(self.start("direction", {"segment_id": "nope"}).status_code, 404)
        self.assertEqual(self.start("rm-rf").status_code, 404)

    def rendered(self):
        """The book with rendered takes, its takes listed as review-ui's tests list them (``TakeSelectionStub``)."""
        from fastapi.testclient import TestClient
        from epub_tts_narrator.review_tui import ReviewApp
        from epub_tts_narrator.analysis_revision import read_for_revision, revise_directories
        from epub_tts_narrator.web.app import WebServer, create_app
        from tests.test_review_tui import TakeSelectionStub
        self.takes = TakeSelectionStub(add_render_work(self.book))

        def opener(directory, *, player, render_config):
            document, _, receipt = read_for_revision(directory)
            return ReviewApp(directory, document, revise_directories=revise_directories,
                             related_directories=lambda directories: [directory], player=player, receipt=receipt,
                             list_takes=self.takes.list, select_take=self.takes.select, render_config=render_config)
        config = render_config()
        config["render"]["max_chunk_chars"] = 40
        self.server = WebServer(self.server.settings, config, static=self.static, review_opener=opener)
        self.client = TestClient(create_app(self.server), base_url=BASE, follow_redirects=False)
        self.login()
        self.surface = self.open_review()
        page = self.client.get(f"/api/surfaces/{self.surface}/chapters/0").json()
        return next(row for row in page["rows"] if row["render"]["state"] == "accepted")

    def test_a_rendered_take_plays_in_the_browser_by_token(self):
        rendered = self.rendered()
        started = self.start("play", {"segment_id": rendered["segment_id"]}).json()
        self.assertEqual((started["ask"] or {}).get("kind"), "play", started)
        [url] = started["ask"]["audio"]
        self.assertTrue(url.startswith("/api/audio/"))
        self.assertNotIn(self.temporary.name, json.dumps(started))
        audio = self.client.get(url)
        self.assertEqual(audio.status_code, 200)
        self.assertTrue(audio.headers["content-type"].startswith("audio/"))
        self.assertEqual(self.client.get("/api/audio/unknown").status_code, 404)
        self.assertEqual(self.answer(started, "ended").json()["result"]["kind"], "done")
        listen = self.client.get(f"/api/surfaces/{self.surface}/chapters/0/listen").json()
        self.assertTrue(listen["items"] and all(item["audio"].startswith("/api/audio/") for item in listen["items"]))

    def test_the_takes_screen_opens_a_takes_view_whose_choice_answers_it(self):
        rendered = self.rendered()
        started = self.start("takes", {"segment_id": rendered["segment_id"]}).json()
        ask = started["ask"] or {}
        if ask.get("kind") == "choice":
            started = self.answer(started, ask["options"][0]["id"]).json()
            ask = started["ask"]
        self.assertEqual(ask["kind"], "open")
        takes = self.client.get(f"/api/surfaces/{ask['surface_id']}/takes").json()
        self.assertTrue(takes.get("rows"), takes)
        self.assertTrue(all(row["verification"] for row in takes["rows"]))
        closed = self.answer(started, None).json()
        self.assertEqual(closed["result"]["kind"], "cancelled")
        self.assertEqual(self.client.get(f"/api/surfaces/{ask['surface_id']}/takes").status_code, 404)

        # Choosing a take in the takes view answers the passage's own flow, which switches the take on its lane.
        events = []
        self.server.hub.subscribe(lambda event_id, kind, data: events.append((kind, data)))
        started = self.start("takes", {"segment_id": rendered["segment_id"]}).json()
        if started["ask"]["kind"] == "choice":
            started = self.answer(started, started["ask"]["options"][0]["id"]).json()
        takes_surface = started["ask"]["surface_id"]
        rows = self.client.get(f"/api/surfaces/{takes_surface}/takes").json()["rows"]
        unused = next(row for row in rows if not row["used"])
        use = self.post(f"/api/surfaces/{takes_surface}/flows",
                        {"flow": "use", "target": {"attempt": unused["attempt"]}}).json()
        self.assertEqual(use["ask"]["kind"], "choice")
        chosen = self.answer(use, use["ask"]["options"][-1]["id"]).json()
        self.assertEqual(chosen["result"]["value"], {"attempt": unused["attempt"], "learn": False})
        self.wait_for_lanes()
        self.assertEqual([call[2] for call in self.takes.select_calls], [unused["attempt"]])
        ended = [data for kind, data in events if kind == "flow_result" and data["flow_id"] == started["flow_id"]]
        self.assertEqual(len(ended), 1, events)
        self.assertEqual(ended[0]["result"]["kind"], "run")
        used = self.post(f"/api/surfaces/{takes_surface}/flows", {"flow": "use", "target": {"attempt": 99}})
        self.assertEqual(used.status_code, 404, "the takes view closed with its flow")

        # The changed chapter waits in the Re-render bar; the notice names the bar, never a command with a folder.
        self.assertNotIn(self.temporary.name, json.dumps(ended))
        book = self.client.get(f"/api/surfaces/{self.surface}/book").json()
        bar = next(banner for banner in book["banners"] if banner["id"] == "rerender")
        self.assertIn("1 chapter(s) changed", bar["text"])
        # One click starts one job: the chapters rendered again, then the book packaged once that finishes.
        from tests.test_web_jobs import FakeWorker, wait_for
        fake = FakeWorker()
        self.server.jobs.spawn = fake.spawn
        job = self.post(f"/api/surfaces/{self.surface}/rerender", {}).json()
        argv = fake.started["argv"]
        self.assertEqual(argv[:1], ["render"])
        self.assertIn("--chapters=1", argv)
        self.assertIn("--chapters-only", argv)
        self.assertEqual(job["then"], "assemble")
        book = self.client.get(f"/api/surfaces/{self.surface}/book").json()
        self.assertNotIn("rerender", {banner["id"] for banner in book["banners"]})
        first = fake.conn
        first.send({"type": "result", "status": 0, "words": "finished", "closing": []})
        first.close()
        self.assertTrue(wait_for(lambda: fake.conn is not first))
        self.assertEqual(fake.started["argv"][:1], ["assemble"])
        self.assertTrue(wait_for(lambda: self.server.jobs.get(job["job_id"]).next_job is not None))
        fake.conn.close()

    def test_a_book_changed_elsewhere_is_read_again_and_said(self):
        events = []
        self.server.hub.subscribe(lambda event_id, kind, data: events.append(kind))
        from epub_tts_narrator.review_tui import open_review
        other = open_review(self.book, player=object())
        other.chapter_index, other.info_segment_id = 0, "s2"
        other.set_direction("quietly")
        other.save()
        self.server.watch.poll()
        self.assertIn("surface_changed", events)
        page = self.client.get(f"/api/surfaces/{self.surface}/chapters/0").json()
        self.assertEqual(next(row for row in page["rows"] if row["segment_id"] == "s2")["direction"], "quietly")


class EventHubTests(unittest.TestCase):
    def test_a_reconnecting_page_gets_what_it_missed_or_is_told_to_look_again(self):
        from epub_tts_narrator.web.events import EventHub, format_event
        hub = EventHub(ring=3)
        for number in range(5):
            hub.publish("tick", {"n": number})
        listener = lambda *_: None  # noqa: E731
        self.assertEqual([data["n"] for _, _, data in hub.subscribe(listener, 3)], [3, 4], "event IDs start at 1")
        self.assertEqual([kind for _, kind, _ in hub.subscribe(listener, 0)], ["resync"])
        self.assertEqual(hub.subscribe(listener, None), [])
        self.assertEqual(format_event(7, "tick", {"n": 1}), 'id: 7\nevent: tick\ndata: {"n": 1}\n\n')


class FrontendBuildTests(unittest.TestCase):
    def test_a_missing_or_older_build_is_named(self):
        from epub_tts_narrator.web.frontend import build_problem, source_digest
        with tempfile.TemporaryDirectory() as folder:
            source, static = Path(folder) / "webui", Path(folder) / "static"
            (source / "src").mkdir(parents=True)
            (source / "src" / "main.tsx").write_text("one", encoding="utf-8")
            static.mkdir()
            self.assertIn("not built", build_problem(static, source))
            (static / "index.html").write_text("page", encoding="utf-8")
            (static / "build.json").write_text(json.dumps({"source_digest": source_digest(source)}), encoding="utf-8")
            self.assertIsNone(build_problem(static, source))
            (source / "src" / "main.tsx").write_text("two", encoding="utf-8")
            self.assertIn("older code", build_problem(static, source))


if __name__ == "__main__":
    unittest.main()
