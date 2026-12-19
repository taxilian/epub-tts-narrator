"""A lost connection is waited for, never counted as a failed answer; stopping it leaves the run resumable.

Transport is mocked (``build_opener``); no test opens a network socket.
"""

import errno
import json
import socket
import ssl
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from epub_tts_narrator import provider
from epub_tts_narrator.provider import (
    OpenAICompatibleClient, ProviderError, _ConnectionWait, _lost_connection, allow_connection_waits,
    stop_connection_waits,
)
from test_provider import FakeClock, FakeResponse, StalledStream, completion, delta, delta_end, sse

OFFLINE = URLError(socket.gaierror(socket.EAI_NONAME, "private-host-lookup"))


def answer(content='{"ok": true}'):
    return FakeResponse(json.dumps(completion(content)).encode("utf-8"))


def not_found(request):
    return HTTPError(request.full_url, 404, "Not Found", {}, None)


class ConnectionState:
    """Every test starts with no host reached and waits allowed, and leaves it so."""

    def setUp(self):
        provider._reached.clear()
        allow_connection_waits()
        self.addCleanup(provider._reached.clear)
        self.addCleanup(allow_connection_waits)


class LostConnectionKindsTests(unittest.TestCase):
    def test_what_an_offline_machine_reports_is_a_lost_connection(self):
        for error in (OFFLINE, URLError(OSError(errno.ENETUNREACH, "x")), URLError(OSError(errno.EHOSTUNREACH, "x")),
                      ConnectionResetError(), ConnectionRefusedError(), TimeoutError(), URLError(TimeoutError()),
                      ssl.SSLEOFError()):
            with self.subTest(error=type(error).__name__):
                self.assertTrue(_lost_connection(error))

    def test_answers_and_certificate_problems_are_not(self):
        for error in (ssl.SSLCertVerificationError(), ValueError("bad URL"), URLError(ValueError()),
                      OSError(errno.EACCES, "x")):
            with self.subTest(error=type(error).__name__):
                self.assertFalse(_lost_connection(error))


class ClientConnectionWaitTests(ConnectionState, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.clock = FakeClock()
        for name in ("monotonic", "sleep"):
            patcher = patch(f"epub_tts_narrator.provider.time.{name}", getattr(self.clock, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.opener = Mock()
        patcher = patch("epub_tts_narrator.provider.build_opener", return_value=self.opener)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.notices = []
        self.sent = []

    def client(self, **options):
        options.setdefault("connection_wait", None)
        return OpenAICompatibleClient("model", api_key="DO NOT ECHO key", connection_notice=self.notices.append,
                                      **options)

    def script(self, completions, probes=()):
        """The opener answers completion requests and ``/models`` probes in order."""
        completions, probes = list(completions), list(probes)

        def open_(request, timeout):
            kind = "probe" if request.full_url.endswith("/models") else "completion"
            self.sent.append(kind)
            if kind == "probe":
                self.assertIsNone(request.get_header("Authorization"), "a probe never sends the key")
                self.assertIsNone(request.data, "a probe never sends the book")
            outcome = (probes if kind == "probe" else completions).pop(0)
            if outcome == "404":
                raise not_found(request)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        self.opener.open.side_effect = open_

    def test_a_lost_connection_is_waited_for_and_the_request_sent_again_without_spending_a_retry(self):
        client = self.client(max_retries=0)
        self.script([answer(), OFFLINE, answer('{"second": 1}')], probes=[OFFLINE, OFFLINE, OFFLINE, "404"])
        client.complete("System", {"text": "first"})
        self.assertEqual(client.complete("System", {"text": "second"}), {"second": 1})
        self.assertEqual(self.sent, ["completion", "completion", "probe", "probe", "probe", "probe", "completion"])
        # Asked again after 5s, then twice as long each time.
        self.assertEqual(round(sum(self.clock.sleeps)), 5 + 10 + 20)
        self.assertEqual(len(self.notices), 2, self.notices)
        self.assertIn("Lost the connection to the API (api.openai.com)", self.notices[0])
        self.assertIn("for as long as it takes", self.notices[0])
        self.assertIn("Ctrl-C stops", self.notices[0])
        self.assertIn("The connection to the API is back after 0:35; continuing.", self.notices[1])
        self.assertNotIn("DO NOT ECHO", "".join(self.notices))

    def test_a_stream_that_stalls_while_the_connection_is_lost_is_waited_for(self):
        client = self.client(max_retries=0)
        stalled = StalledStream(sse(delta('{"ok"'), delta(": true}"), delta_end("stop"), "[DONE]"), stall_after=1)
        self.script([answer(), stalled, answer()], probes=[OFFLINE, "404"])
        client.complete("System", {"text": "first"})
        self.assertEqual(client.complete("System", {"text": "second"}), {"ok": True})
        self.assertEqual(self.sent.count("probe"), 2)

    def test_a_host_never_reached_fails_at_once_so_a_wrong_address_is_not_waited_for(self):
        client = self.client(max_retries=0)
        self.script([OFFLINE])
        with self.assertRaises(ProviderError):
            client.complete("System", {"text": "first"})
        self.assertEqual(self.sent, ["completion"])
        self.assertEqual(self.notices, [])

    def test_a_blip_while_the_api_answers_is_sent_again_once_then_counts_as_a_failure(self):
        client = self.client(max_retries=0)
        self.script([answer(), ConnectionResetError(), answer()], probes=["404"])
        client.complete("System", {"text": "first"})
        self.assertEqual(client.complete("System", {"text": "second"}), {"ok": True})
        self.assertEqual(self.sent, ["completion", "completion", "probe", "completion"])
        self.assertEqual(self.notices, [])

        self.sent.clear()
        self.script([ConnectionResetError(), ConnectionResetError()], probes=["404", "404"])
        with self.assertRaises(ProviderError):
            client.complete("System", {"text": "third"})
        self.assertEqual(self.sent, ["completion", "probe", "completion", "probe"])

    def test_without_a_connection_wait_a_lost_connection_fails_as_before(self):
        client = self.client(max_retries=0, connection_wait=0)
        self.script([answer(), OFFLINE])
        client.complete("System", {"text": "first"})
        with self.assertRaises(ProviderError):
            client.complete("System", {"text": "second"})
        self.assertEqual(self.sent, ["completion", "completion"])

    def test_an_unattended_run_gives_up_after_its_limit_and_later_requests_fail_at_once(self):
        client = self.client(max_retries=0, connection_wait=60)
        self.script([answer(), OFFLINE], probes=[OFFLINE] * 10)
        client.complete("System", {"text": "first"})
        with self.assertRaises(ProviderError) as raised:
            client.complete("System", {"text": "second"})
        self.assertIn("longer than a run without a terminal waits", str(raised.exception))
        self.assertIn("rerun when the connection is back", str(raised.exception))
        self.assertLessEqual(sum(self.clock.sleeps), 60.0 + 1e-6)
        self.assertIn("for up to 1:00", self.notices[0])
        # Another client of the same command does not wait out another outage.
        other = self.client(max_retries=0, connection_wait=60)
        self.sent.clear()
        self.script([OFFLINE], probes=[])
        with self.assertRaises(ProviderError):
            other.complete("System", {"text": "third"})
        self.assertEqual(self.sent, ["completion"])

    def test_identity_and_cache_keys_do_not_depend_on_the_connection_wait(self):
        self.assertEqual(self.client(connection_wait=None).identity, self.client(connection_wait=0).identity)

    def test_invalid_connection_waits_are_refused(self):
        for value in (-1, float("inf"), True, "60"):
            with self.subTest(value=value), self.assertRaises(ProviderError):
                self.client(connection_wait=value)


class SharedConnectionWaitTests(ConnectionState, unittest.TestCase):
    """Real threads with tiny delays: one request asks, every other one waits."""

    def wait_for(self, probe, **options):
        options = {"limit": None, "initial": 0.01, "maximum": 0.02, "notice": lambda message: None,
                   "host": "api.example", **options}
        return _ConnectionWait(probe, **options)

    def test_while_the_connection_is_lost_every_request_waits_and_only_one_asks_at_a_time(self):
        lock, active, most, answers = threading.Lock(), [0], [0], iter([False] * 6 + [True])

        def probe():
            with lock:
                active[0] += 1
                most[0] = max(most[0], active[0])
            time.sleep(0.005)
            with lock:
                active[0] -= 1
                return next(answers, True)
        shared = self.wait_for(probe)
        results = []
        threads = [threading.Thread(target=lambda: results.append(shared.lost())) for _ in range(4)]
        threads += [threading.Thread(target=lambda: results.append(shared.wait()))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(sorted(map(str, results)), sorted(["True"] * 4 + ["None"]))
        self.assertLessEqual(most[0], 4)   # the first checks may overlap; the waiting asks one at a time

    def test_a_request_that_succeeds_ends_the_wait_for_every_other_request(self):
        shared = self.wait_for(lambda: False, initial=30, maximum=60)
        done = threading.Event()
        thread = threading.Thread(target=lambda: (shared.lost(), done.set()))
        thread.start()
        time.sleep(0.05)
        self.assertFalse(done.is_set())
        shared.succeeded()
        self.assertTrue(done.wait(5))

    def test_stopping_ends_every_wait_with_an_error_the_worker_raises(self):
        shared = self.wait_for(lambda: False, initial=30, maximum=60)
        errors = []

        def worker():
            try:
                shared.lost()
            except ProviderError as error:
                errors.append(str(error))
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for thread in threads:
            thread.start()
        time.sleep(0.05)
        stop_connection_waits()
        for thread in threads:
            thread.join(5)
        self.assertEqual(errors, ["Stopped while waiting for the connection to the API."] * 3)


if __name__ == "__main__":
    unittest.main()
