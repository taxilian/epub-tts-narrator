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

    def test_a_held_lock_shows_from_its_owner_record_alone(self):
        book, _ = publish_book(self.root)
        lock = book / ".analysis-update.lock"
        lock.mkdir()
        self.assertEqual(library.scan([self.root])["books"][0]["in_use"], [])
        (lock / "owner.json").write_text("{}", encoding="utf-8")
        self.assertEqual(library.scan([self.root])["books"][0]["in_use"], ["saving"])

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


class ServerTests(unittest.TestCase):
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
