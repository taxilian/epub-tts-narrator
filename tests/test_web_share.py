"""``web --share``: cloudflared's output read, the public address admitted, events that end (offline)."""

import io
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest import mock

from epub_tts_narrator.web import app as web_app
from epub_tts_narrator.web import command, share
from epub_tts_narrator.web.auth import COOKIE
from tests.test_web import BASE, ServerCase

PUBLIC = "https://wilderness-howard-babies.trycloudflare.com"
# What cloudflared 2026.12 printed for a real Quick Tunnel (and, below, when it gave up: no error marker).
STARTED = f"""2026-12-26T21:56:41Z INF Requesting new quick Tunnel on trycloudflare.com...
2026-12-26T21:56:43Z INF |  Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):  |
2026-12-26T21:56:43Z INF |  {PUBLIC}                    |
2026-12-26T21:56:43Z INF Starting metrics server on 127.0.0.1:20241/metrics
2026-12-26T21:56:44Z INF Registered tunnel connection connIndex=0 event=0 ip=198.41.192.27 protocol=quic
"""
REFUSED = ('2026-12-26T21:56:41Z INF Requesting new quick Tunnel on trycloudflare.com...\n'
           'failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": no such host\n')


def cloudflared(output, *, then="time.sleep(60)", calls=None):
    """A stand-in process that says ``output`` and then does ``then``."""
    def spawn(argv, **options):
        if calls is not None:
            calls.append(argv)
        code = f"import sys, time\nsys.stderr.write({output!r})\nsys.stderr.flush()\n{then}"
        return subprocess.Popen([sys.executable, "-c", code], **options)
    return spawn


class TunnelTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(share.shutil, "which", return_value="/opt/bin/cloudflared")
        self.which = patcher.start()
        self.addCleanup(patcher.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)

    def test_the_public_address_is_read_and_close_ends_the_process(self):
        calls, lost = [], []
        tunnel = share.Tunnel(8765, self.state, on_lost=lost.append, spawn=cloudflared(STARTED, calls=calls))
        self.assertEqual(tunnel.url, PUBLIC)
        self.assertTrue(tunnel.connected)
        self.assertEqual(calls[0][-2:], ["--url", "http://127.0.0.1:8765"])
        self.assertIsNone(tunnel._process.poll())
        tunnel.close()
        self.assertIsNotNone(tunnel._process.poll())
        self.assertEqual(lost, [])

    def test_a_refusal_shows_what_cloudflared_said_and_is_never_taken_for_an_address(self):
        with self.assertRaisesRegex(RuntimeError, "failed to request quick Tunnel.*no such host"):
            share.Tunnel(8765, self.state, spawn=cloudflared(REFUSED, then=""))

    def test_all_output_of_both_streams_is_kept_without_secrets(self):
        tunnel = share.Tunnel(8765, self.state, safe=lambda line: line.replace("s3cret", "[REDACTED]"),
                              spawn=cloudflared(STARTED, then="print('to stdout: s3cret', flush=True)\n"
                                                              "time.sleep(60)"))
        self.addCleanup(tunnel.close)
        for _ in range(200):
            if "to stdout" in tunnel.said():
                break
            threading.Event().wait(0.05)
        kept = tunnel.log.read_text(encoding="utf-8")
        self.assertIn("to stdout: [REDACTED]", kept)
        self.assertIn(STARTED, kept)
        self.assertEqual(tunnel.log.stat().st_mode & 0o777, 0o600)

    def test_an_address_without_a_connection_is_told_apart(self):
        with mock.patch.object(share, "CONNECT_SECONDS", 0.1):
            tunnel = share.Tunnel(8765, self.state, spawn=cloudflared(STARTED.rsplit("2026", 1)[0]))
        self.addCleanup(tunnel.close)
        self.assertEqual((tunnel.url, tunnel.connected), (PUBLIC, False))

    def test_silence_ends_with_an_error_and_no_process_left(self):
        started = []
        spawn = cloudflared("")
        with mock.patch.object(share, "START_SECONDS", 0.1), self.assertRaisesRegex(
                RuntimeError, r"(?s)in time.*printed nothing"):
            share.Tunnel(8765, self.state,
                         spawn=lambda *args, **options: started.append(spawn(*args, **options)) or started[0])
        self.assertIsNotNone(started[0].poll())

    def test_a_tunnel_that_ends_by_itself_is_reported(self):
        said, lost = threading.Event(), []
        with mock.patch.object(share, "STOPPING_SECONDS", 0):
            tunnel = share.Tunnel(8765, self.state, on_lost=lambda last: (lost.append(last), said.set()),
                                  spawn=cloudflared(STARTED + "2026-12-26T22:00:00Z ERR gone away\n", then=""))
            self.assertTrue(said.wait(10))
        self.assertIn("gone away", lost[0])
        tunnel.close()

    def test_a_missing_cloudflared_is_named_before_anything_starts(self):
        self.which.return_value = None
        with self.assertRaisesRegex(ValueError, "brew install cloudflared"):
            share.Tunnel(8765, self.state, spawn=mock.Mock(side_effect=AssertionError("started")))


class SharedServerTests(ServerCase):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        self.link = self.server.guard.share(PUBLIC)
        self.guest = TestClient(self.client.app, base_url=PUBLIC, follow_redirects=False)

    def guest_login(self):
        response = self.guest.get(self.link)
        self.assertEqual((response.status_code, response.text), (200, "<!doctype html><title>page</title>"))
        self.assertIn("; Secure", response.headers["set-cookie"])
        self.guest.cookies.set(COOKIE, response.cookies[COOKIE])

    def test_the_link_opens_the_whole_interface_at_the_public_address_only(self):
        self.assertEqual(self.guest.get("/api/library").status_code, 401)
        self.guest_login()
        self.assertEqual(self.guest.get("/api/library").status_code, 200)
        body = {"kind": "review", "book": "0:review-book"}
        opened = self.guest.post("/api/surfaces", json=body,
                                 headers={"Origin": PUBLIC, "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(opened.status_code, 200, opened.text)
        self.assertEqual(self.guest.post("/api/surfaces", json=body,
                                         headers={"Origin": "https://other.trycloudflare.com"}).status_code, 403)
        self.assertEqual(self.guest.get("/api/library", headers={"Host": "other.trycloudflare.com"}).status_code, 421)

    def test_the_token_stays_in_the_address_so_a_copied_link_works_for_anyone(self):
        token = self.server.guard.login_token
        self.assertEqual(self.link, f"{PUBLIC}/?login={token}")
        # Without the token or a login there is nothing to open, and it says so instead of a broken page.
        for address in ("/", "/?login=old", "/review-book/cast"):
            refused = self.guest.get(address)
            self.assertEqual(refused.status_code, 403)
            self.assertIn("Ask for a new link", refused.text)
        # A link to one page opens that page.
        opened = self.guest.get(f"/review-book/cast?login={token}")
        self.assertEqual((opened.status_code, opened.text), (200, "<!doctype html><title>page</title>"))
        self.assertIn("SameSite=lax", opened.headers["set-cookie"])
        # Someone already logged in gets the full address back, on whichever page they are.
        self.guest_login()
        for page in ("/", "/review-book/cast/mara"):
            self.assertEqual(self.guest.get(page).headers["location"], f"{page}?login={token}")
        # Older kinds of link still work.
        self.assertEqual(self.guest.get(f"/login?token={token}").headers["location"], f"/?login={token}")
        self.assertEqual(self.guest.get(f"/?token={token}").headers["location"], f"/?login={token}")

    def test_a_link_never_leads_to_another_site(self):
        token = self.server.guard.login_token
        for path in ("//evil.example/x", "/%5Cevil.example", "/%2F%2Fevil.example"):
            for client, host in ((self.client, "http://127.0.0.1:8765"), (self.guest, PUBLIC)):
                answer = client.get(f"{host}{path}?login={token}")
                self.assertNotRegex(answer.headers.get("location", "/"), r"^(//|/\\|[a-z]+:)", path)

    def test_the_owners_own_address_works_as_before(self):
        response = self.client.get("/login", params={"token": self.server.guard.login_token})
        self.assertNotIn("Secure", response.headers["set-cookie"])
        self.login()
        self.assertEqual(self.client.get("/api/library").status_code, 200)

    def events(self, last=None):
        return self.guest.get("/api/events", headers={"Last-Event-ID": str(last)} if last is not None else {}).text

    def test_an_event_ends_the_response_so_the_tunnel_delivers_it(self):
        self.guest_login()
        self.server.hub.publish("job_changed", {"job_id": "old"})
        with mock.patch.object(web_app, "KEEPALIVE_SECONDS", 0.05):
            quiet = self.events()
        self.assertIn("id: 1\n\n", quiet, "a page that saw no event yet still learns where it stands")
        self.assertNotIn("old", quiet)
        # What happens between two requests is given at once by the next one.
        self.server.hub.publish("job_changed", {"job_id": "between"})
        self.assertIn("between", self.events(1))
        # And what happens while one waits ends it.
        timer = threading.Timer(0.3, self.server.hub.publish, ("job_changed", {"job_id": "now"}))
        timer.start()
        self.addCleanup(timer.join)
        self.assertIn("now", self.events(2))
        self.assertEqual(self.server.hub._listeners, [])


class CommandTests(unittest.TestCase):
    def test_a_first_failure_is_shown_and_tried_once_more(self):
        server, said = mock.Mock(settings=SimpleNamespace(port=8765, state_dir=Path("/unused"))), io.StringIO()
        server.guard.share.return_value = "the link"
        tunnel = mock.Mock(url=PUBLIC, connected=False, log="cloudflared.log")
        tunnel.said.return_value = "UDP is blocked"
        with (mock.patch.object(share, "Tunnel", side_effect=[RuntimeError("status 429"), tunnel]),
              mock.patch("signal.signal"), redirect_stderr(said)):
            self.assertEqual(command._share(server), (tunnel, "the link"))
        for words in ("status 429", "once more", "may not work", "UDP is blocked"):
            self.assertIn(words, said.getvalue())

    def start(self, *options):
        """``web`` with ``options`` and a server that ends at once: what it printed, its tunnel, what it opened."""
        import argparse
        from epub_tts_narrator.web.auth import Guard
        server = mock.Mock(guard=Guard(8765), settings=SimpleNamespace(port=8765, state_dir=Path("/unused")))
        server.busy.return_value = []
        tunnel = mock.Mock(url=PUBLIC)
        args = command.add_parser(argparse.ArgumentParser().add_subparsers()).parse_args(list(options))
        said, opened = io.StringIO(), []
        with (mock.patch.object(command, "prepare", return_value=server), mock.patch.object(share, "Tunnel",
              return_value=tunnel), mock.patch("epub_tts_narrator.web.app.create_app"), mock.patch("signal.signal"),
              mock.patch("uvicorn.run", side_effect=SystemExit(1)), redirect_stderr(said),
              mock.patch.object(command, "_open_when_ready", lambda url, port: opened.append(url)),
              self.assertRaises(SystemExit)):
            command.run(args)
        return said.getvalue(), tunnel, opened

    def test_a_shared_server_gives_the_public_link_first_and_closes_its_tunnel(self):
        said, tunnel, opened = self.start("--share")
        self.assertIn(f"Web interface: {PUBLIC}/?login=", said)
        self.assertIn(f"On this machine only: {BASE}/login?token=", said)
        tunnel.close.assert_called_once()
        self.assertEqual(opened, [])

    def test_a_browser_opens_only_when_asked_and_at_the_public_address_when_shared(self):
        said, _, opened = self.start()
        self.assertEqual(opened, [])
        self.assertIn(f"Web interface: {BASE}/login?token=", said)
        self.assertEqual(self.start("--no-browser")[2], [], "the old option still starts")
        self.assertTrue(self.start("--open")[2][0].startswith(f"{BASE}/login?token="))
        self.assertTrue(self.start("--share", "--open")[2][0].startswith(f"{PUBLIC}/?login="))

    def test_the_browser_opens_once_the_server_answers(self):
        import socket
        opened = threading.Event()
        with socket.socket() as free, mock.patch("webbrowser.open", side_effect=lambda url: opened.set()) as browser:
            free.bind(("127.0.0.1", 0))
            command._open_when_ready("the link", free.getsockname()[1])
            self.assertFalse(opened.wait(0.5), "nothing answers yet")
            free.listen()
            self.assertTrue(opened.wait(5))
        browser.assert_called_once_with("the link")

    def test_share_refuses_the_development_server(self):
        with self.assertRaisesRegex(ValueError, "--dev"):
            command.prepare(SimpleNamespace(share=True, dev=True, config=None, port=None))


if __name__ == "__main__":
    unittest.main()
