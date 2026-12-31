"""Keep tests away from the shared local Drama 3 server unless a test asks for it.

The renderer finds or starts one ``audiobook-render serve`` per machine
(``epub_tts_narrator/renderer/auto_serve.py``, default port 8080), and renders,
pronunciation previews and the cast tool send their audio to it. A test that
reaches it by accident talks to the person's real server (beside a running
render) or starts a second Drama 3 model, which has crashed this Mac.

Importing this module (``shared_fixtures`` does, and ``run_detached.py`` does
before discovery) wraps auto_serve's real contact points:

* the opener behind every ``/health`` probe and ``/v1/shutdown`` request,
* building a client for the shared server (every renderer path that sends audio
  to it, the cast tool's designs included, gets its address this way),
* starting ``serve`` (``subprocess.Popen``), refused even with permission: no
  test may start a real model.

It also gives tests a ``speech_memory`` lock folder and a ``render_link`` folder of
their own (no test follows the person's renders, or offers its own to their web
server), and refuses the
command that downloads speech models (``model_downloads.command``).

Each is refused with ``SharedServerRefused`` naming the test and what it tried,
and the test is failed even if the program caught the error. A test that stands
in for these on purpose (``server.auto_start = false``, or patching
``auto_serve.resolve_small_job_engine``, ``_probe``, ``_PROBE_OPENER`` or
``subprocess.Popen``) never reaches them. One that really needs to talk to a
server opts in with ``@local_server_guard.allow("why")`` on its class or method,
or ``with local_server_guard.allowed("why"):``. Production behaviour is untouched.
"""

from contextlib import contextmanager
import functools
from pathlib import Path
import subprocess
import tempfile
import threading
import types
import unittest

from epub_tts_narrator.renderer import auto_serve, model_downloads, speech_memory
from epub_tts_narrator.web import render_link


class SharedServerRefused(RuntimeError):
    """A test reached the shared local Drama 3 server without permission."""


_lock = threading.Lock()
_current = {"test": None}   # the running test; render threads it starts act for it too
_permissions = []           # reasons given by allowed(...) blocks now open
_refusals = {}              # test id -> refusal messages, checked when the test ends


def allow(reason):
    """Decorate a TestCase class or test method that may talk to a local speech server."""
    if not reason or not str(reason).strip():
        raise ValueError("local_server_guard.allow needs the reason the test talks to a server")

    def mark(target):
        target.local_server_permission = str(reason)
        return target
    return mark


@contextmanager
def allowed(reason):
    """Let the code inside talk to a local speech server (never start one)."""
    if not reason or not str(reason).strip():
        raise ValueError("local_server_guard.allowed needs the reason the test talks to a server")
    with _lock:
        _permissions.append(str(reason))
    try:
        yield
    finally:
        with _lock:
            _permissions.remove(str(reason))


def _permitted():
    if _permissions:
        return True
    test = _current["test"]
    if test is None:
        return False
    method = getattr(test, getattr(test, "_testMethodName", ""), None)
    return bool(getattr(method, "local_server_permission", None)
                or getattr(type(test), "local_server_permission", None))


def _test_name():
    test = _current["test"]
    return test.id() if test is not None else "code outside a running test (module import or class setup)"


def refuse(what, *, always=False):
    """Refuse ``what`` unless the running test has permission (``always``: even then)."""
    if not always and _permitted():
        return
    name = _test_name()
    message = (f"{name} tried to {what} without permission. Tests never use the shared local Drama 3 "
               "server (audiobook-render serve) by surprise: stand in for it (server.auto_start = false, or "
               "patch epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine), or opt in with "
               "@local_server_guard.allow('why') if the test really talks to a server.")
    if always:
        message = (f"{name} tried to {what}. No test may start a speech server (it would load a real "
                   "Drama 3 model) or download a real model: patch "
                   "epub_tts_narrator.renderer.auto_serve.subprocess.Popen or model_downloads.command with a stand-in.")
    with _lock:
        _refusals.setdefault(name, []).append(message)
    raise SharedServerRefused(message)


def take_refusals(test_id):
    """Remove and return the refusals recorded for ``test_id`` (for tests of this guard)."""
    with _lock:
        return _refusals.pop(test_id, [])


class _GuardedOpener:
    """auto_serve's probe/stop opener, refusing unless the test has permission."""

    def __init__(self, opener):
        self._opener = opener

    def open(self, request, *args, **kwargs):
        url = getattr(request, "full_url", request)
        method = request.get_method() if hasattr(request, "get_method") else "GET"
        refuse(f"reach the shared local Drama 3 server ({method} {url})")
        return self._opener.open(request, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._opener, name)


def _port_in(command):
    try:
        return command[list(command).index("--port") + 1]
    except (ValueError, IndexError, TypeError):
        return "?"


def _guarded_popen(command, *args, **kwargs):
    refuse(f"start the shared local Drama 3 server (audiobook-render serve on port {_port_in(command)})",
           always=True)


class _GuardedSubprocess(types.ModuleType):
    """``auto_serve.subprocess``: the real module, except that ``Popen`` (starting serve) is refused."""

    def __getattr__(self, name):
        return getattr(subprocess, name)


def _guard_client_settings(original):
    @functools.wraps(original)
    def client_settings(config, port, *args, **kwargs):
        refuse(f"send work to the shared local Drama 3 server (a client for http://127.0.0.1:{port})")
        return original(config, port, *args, **kwargs)
    client_settings.local_server_guarded = True
    return client_settings


def _guard_test_runs():
    original = unittest.TestCase.run
    if getattr(original, "local_server_guarded", False):
        return

    @functools.wraps(original)
    def run(self, result=None):
        previous = _current["test"]
        _current["test"] = self
        self.addCleanup(_fail_on_refusals, self)  # registered first, so it runs after the test's own cleanups
        try:
            return original(self, result)
        finally:
            _current["test"] = previous
    run.local_server_guarded = True
    unittest.TestCase.run = run


def _fail_on_refusals(test):
    refusals = take_refusals(test.id())
    result = getattr(getattr(test, "_outcome", None), "result", None)
    if any(failed is test and SharedServerRefused.__name__ in text for failed, text in getattr(result, "errors", ())):
        return  # the refusal itself already failed the test
    if refusals:
        # The program may have caught the refusal (a job showing its error, a retry): fail the test anyway.
        raise SharedServerRefused("\n".join(dict.fromkeys(refusals)))


def install():
    """Wrap auto_serve's contact points and the test runner; safe to call more than once."""
    if not isinstance(auto_serve._PROBE_OPENER, _GuardedOpener):
        auto_serve._PROBE_OPENER = _GuardedOpener(auto_serve._PROBE_OPENER)
    if not isinstance(auto_serve.subprocess, _GuardedSubprocess):
        proxy = _GuardedSubprocess("subprocess")
        proxy.Popen = _guarded_popen
        auto_serve.subprocess = proxy
    if not getattr(auto_serve._client_settings, "local_server_guarded", False):
        auto_serve._client_settings = _guard_client_settings(auto_serve._client_settings)
    if not getattr(speech_memory.directory, "local_server_guarded", False):
        # The lock that keeps one speech model in memory: tests take their own, never the person's.
        folder = tempfile.TemporaryDirectory(prefix="speech-memory-tests-")

        def directory():
            return Path(folder.name)
        directory.local_server_guarded = True
        speech_memory.directory = directory
    if not getattr(render_link.directory, "local_server_guarded", False):
        renders = tempfile.TemporaryDirectory(prefix="live-")

        def live_directory():
            return Path(renders.name)
        live_directory.local_server_guarded = True
        render_link.directory = live_directory
    if not getattr(model_downloads.command, "local_server_guarded", False):
        def command():
            refuse("download speech models (model_downloads.command)", always=True)
        command.local_server_guarded = True
        model_downloads.command = command
    _guard_test_runs()


install()
