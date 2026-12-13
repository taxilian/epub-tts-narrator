"""The suite-wide guard keeping tests away from the shared local Drama 3 server."""

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from epub_tts_narrator.renderer import auto_serve
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.fish_http import PROTOCOL
import local_server_guard
from local_server_guard import SharedServerRefused


def run_inner(method, *, decorate=None):
    """Run ``method`` as its own test (not collected by discovery) and return its result."""
    namespace = {"test_it": method}
    if decorate is not None:
        namespace["test_it"] = decorate(method)
    case = type("InnerTests", (unittest.TestCase,), namespace)("test_it")
    result = unittest.TestResult()
    case.run(result)
    return case, result


def default_config():
    config = deepcopy(DEFAULTS)
    config["server"]["port"] = 1  # never the person's server, even if the guard failed
    return config


class LocalServerGuardTests(unittest.TestCase):
    def test_finding_the_shared_server_without_permission_fails_the_test_and_names_it(self):
        def method(test):
            auto_serve.resolve_small_job_engine(default_config())
        case, result = run_inner(method)
        self.assertEqual(len(result.errors), 1)
        failed, text = result.errors[0]
        self.assertIs(failed, case)
        self.assertIn("SharedServerRefused", text)
        self.assertIn(case.id(), text)
        self.assertIn("GET http://127.0.0.1:1/health", text)
        self.assertIn("server.auto_start = false", text)

    def test_a_refusal_the_program_swallows_still_fails_the_test(self):
        def method(test):
            try:
                auto_serve.server_absent(default_config())
            except SharedServerRefused:
                pass  # as a job queue or a retry loop might
        case, result = run_inner(method)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("without permission", result.errors[0][1])
        self.assertEqual(local_server_guard.take_refusals(case.id()), [])

    def test_building_a_client_for_the_shared_server_needs_permission(self):
        health = {"model": "drama-3", "protocol": PROTOCOL, "code_changed": []}
        def method(test):
            with patch.object(auto_serve, "_probe", return_value=health):
                auto_serve.resolve_small_job_engine(default_config())
        _, result = run_inner(method)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("send work to the shared local Drama 3 server (a client for http://127.0.0.1:1)",
                      result.errors[0][1])

    def test_a_test_with_permission_reaches_the_server_through_the_real_opener(self):
        inner = Mock()
        def method(test):
            with patch.object(auto_serve._PROBE_OPENER, "_opener", inner):
                auto_serve._PROBE_OPENER.open("http://127.0.0.1:1/health", timeout=1)
        _, result = run_inner(method, decorate=local_server_guard.allow("checks the guard lets it through"))
        self.assertEqual(result.errors, [])
        inner.open.assert_called_once_with("http://127.0.0.1:1/health", timeout=1)

    def test_a_permission_block_lets_the_code_inside_through(self):
        def method(test):
            with local_server_guard.allowed("checks the block"):
                auto_serve._client_settings(default_config(), 1)
            with test.assertRaises(SharedServerRefused):
                auto_serve._client_settings(default_config(), 1)
            local_server_guard.take_refusals(test.id())
        _, result = run_inner(method)
        self.assertEqual((result.errors, result.failures), ([], []))

    def test_starting_the_server_is_refused_even_with_permission(self):
        def method(test):
            auto_serve.subprocess.Popen(["serve", "--port", "1"])
        _, result = run_inner(method, decorate=local_server_guard.allow("tries to start serve"))
        self.assertEqual(len(result.errors), 1)
        self.assertIn("No test may start a speech server", result.errors[0][1])
        self.assertIn("port 1", result.errors[0][1])

    def test_a_stand_in_for_the_spawn_replaces_the_guard_only_while_patched(self):
        guarded = auto_serve.subprocess.Popen
        with patch(f"{auto_serve.__name__}.subprocess.Popen") as spawn:
            auto_serve.subprocess.Popen(["serve"])
        spawn.assert_called_once()
        self.assertIs(auto_serve.subprocess.Popen, guarded)
        self.assertIs(auto_serve.subprocess.DEVNULL, __import__("subprocess").DEVNULL)

    def test_permission_needs_a_reason(self):
        for empty in ("", "  "):
            with self.subTest(reason=empty):
                with self.assertRaises(ValueError):
                    local_server_guard.allow(empty)
