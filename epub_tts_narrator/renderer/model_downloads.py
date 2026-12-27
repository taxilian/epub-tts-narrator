"""``serve`` installs the speech models that are missing, one at a time, in the background.

``Downloads`` belongs to the server: from its start it goes through the models
of ``local_designers`` that are neither there nor turned off (``enabled =
false`` in the model's section), the configured designer first and then the
smallest first, and has each installed by ``model_install`` in a process of its
own. Speech is served meanwhile; no model is loaded for this. A failure is said
and the next model follows; a broken connection is tried again a few times, and
everything else when the server next starts. Stopping the server stops the
process, and the next server continues where it was.

One program on the machine downloads at a time (a lock file, held by the
process that works too), so two servers never write the same files. How far it
is stands in a file every program can read (``progress_of``), so cast, ``doctor``
and another server say the same as this server's log and ``/health``.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import platform
import queue
import signal
import subprocess
import sys
import threading
import time

from .diagnostics import configured_secrets, safe_error_text
from .local_designers import CHANGERS, ROOT, SPECS, estimated_gb, missing, settings_of, spec_of

GB = 10 ** 9
LOCK_NAME, STATE_NAME = "model-downloads.lock", "model-downloads.json"
TRIES, TRY_AGAIN_SECONDS = 3, 60.0      # a model whose download broke off; the pause grows
POLL_SECONDS = 1.0
SAVE_SECONDS = 2.0
STOP_SECONDS = 5.0


def _directory():
    from .speech_memory import directory
    return directory()


def command():
    """What installs one model; tests replace it, and no test may start the real one."""
    return [sys.executable, "-m", "epub_tts_narrator.renderer.model_install"]


def supported():
    """Whether these models can run here at all: they need an Apple Silicon Mac."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def take_lock():
    """The right to install models on this machine, as an open file; ``None`` while another program has it."""
    root = _directory()
    root.mkdir(parents=True, exist_ok=True)
    handle = open(root / LOCK_NAME, "a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


# How far it is, for every program ------------------------------------------------


def _key(name, settings):
    """A model by where it is kept: two configurations may keep the same model in two places."""
    return f"{name}:{settings[spec_of(name).parts[0].setting]}"


def _read():
    try:
        state = json.loads((_directory() / STATE_NAME).read_text(encoding="utf-8"))
        return state if isinstance(state.get("models"), dict) else {"models": {}}
    except (OSError, ValueError, AttributeError):
        return {"models": {}}


def _alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def _words(entry):
    if entry["state"] == "failed":
        return f"download failed: {entry['error']}"
    if entry["state"] == "waiting":
        return "waiting to be downloaded" + (f", tried before: {entry['error']}" if entry.get("error") else "")
    if entry.get("step") not in (None, "downloading"):
        return f"being installed: {entry['step']}"
    done, total = entry["done"] / GB, entry["total"] / GB
    return f"downloading, {done:.0f} of {total:.0f} GB" if total >= 10 else f"downloading, {done:.1f} of {total:.1f} GB"


def progress_of(name, settings, state=None):
    """``{"state", "words", "error", "done", "total"}`` of a model being installed or that failed, else ``None``.

    ``state`` is ``waiting``, ``downloading`` or ``failed``. A program that ended while it downloaded says nothing.
    """
    state = _read() if state is None else state
    entry = state["models"].get(_key(name, settings))
    try:
        if entry is None or entry["state"] != "failed" and not _alive(state.get("pid")):
            return None
        return {"state": entry["state"], "words": _words(entry), "error": entry.get("error"),
                "done": entry["done"], "total": entry["total"]}
    except (KeyError, TypeError, ValueError):
        return None


# The server's side ----------------------------------------------------------------


class Downloads:
    """The missing models of one configuration, installed on a thread of the server's."""

    def __init__(self, config, *, notify=print, finished=lambda: None):
        self._config, self._notify, self._finished = config, notify, finished
        self._stopping = threading.Event()
        self._thread = self._lock = self._process = None
        self._entries = {}
        self._saved = 0.0
        self.working = False        # some are being installed: the server does not end for want of requests

    def _settings(self, name):
        return settings_of(name, self._config)

    def wanted(self):
        """The models to install: missing, and not turned off."""
        chosen = (self._config.get("voice_design") or {}).get("type")
        names = [name for name in (*SPECS, *CHANGERS) if name in self._config
                 and self._settings(name).get("enabled") is not False and missing(name, self._settings(name))]
        return sorted(names, key=lambda name: (name != chosen, estimated_gb(spec_of(name))))

    def start(self):
        if self._thread is None and supported():
            self._thread = threading.Thread(target=self._run, daemon=True, name="model-downloads")
            self._thread.start()

    def stop(self):
        """End the work under way; what was downloaded stays, and the next server goes on from there."""
        self._stopping.set()
        self._end_process()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_SECONDS * 2)

    def status(self):
        """For ``/health``: each model that is on its way or failed, with words, whichever server installs it."""
        state = _read()
        models = {}
        for name in (*SPECS, *CHANGERS):
            if name in self._config and self._settings(name).get("enabled") is not False:
                now = progress_of(name, self._settings(name), state)
                if now is not None and missing(name, self._settings(name)):
                    models[name] = {"label": spec_of(name).label, "state": now["state"], "words": now["words"],
                                    "done_gb": round(now["done"] / GB, 2), "total_gb": round(now["total"] / GB, 2)}
        return {"working": self.working, "models": models}

    # On its thread ---------------------------------------------------------------

    def _run(self):
        try:
            names = self.wanted()
            if not names:
                return
            listed = ", ".join(f"{spec_of(name).label} ({estimated_gb(spec_of(name)):.1f} GB)" for name in names)
            self._say(f"Not on this Mac yet, so downloaded now in the background, one at a time: {listed}. Speech is "
                      "served meanwhile. To leave one out, put enabled = false in its section of the configuration.")
            told = False
            while (lock := take_lock()) is None:
                if not told:
                    told = True
                    self._say("Another program is downloading speech models; this server goes on once it has finished.")
                if self._stopping.wait(POLL_SECONDS):
                    return
            self._lock, self.working = lock, True
            try:
                self._install_all(names)
            finally:
                self.working = False
                self._entries = {name: entry for name, entry in self._entries.items() if entry["state"] == "failed"}
                self._save(now=True)
                self._lock = None
                lock.close()
        except Exception as exc:    # the server speaks on
            self._say(f"Downloading speech models ended: {self._shown(exc)}")

    def _install_all(self, names):
        for name in names:
            self._entries[name] = {"state": "waiting", "done": 0, "total": int(estimated_gb(spec_of(name)) * GB)}
        for name in names:
            if self._stopping.is_set():
                return
            if not missing(name, self._settings(name)):
                self._entries.pop(name)     # another server has installed it meanwhile
                continue
            self._install(name)

    def _install(self, name):
        entry, label = self._entries[name], spec_of(name).label
        for tried in range(1, TRIES + 1):
            self._say(f"Downloading {label}." if tried == 1 else f"Downloading {label} again.")
            error, again = self._attempt(name, entry)
            if self._stopping.is_set():
                return
            if error is None and missing(name, self._settings(name)):
                error, again = "it was installed but is not whole", False
            if error is None:
                self._entries.pop(name)
                self._save(now=True)
                self._finished()
                self._say(f"{label} is installed and can be chosen in cast.")
                return
            entry["error"] = error
            if not again or tried == TRIES:
                break
            entry["state"] = "waiting"
            self._save(now=True)
            self._say(f"Downloading {label} stopped: {error}. It goes on in {TRY_AGAIN_SECONDS * tried:.0f} seconds.")
            if self._stopping.wait(TRY_AGAIN_SECONDS * tried):
                return
        entry["state"] = "failed"
        self._save(now=True)
        self._say(f"{label} was not installed: {error}. What was downloaded is kept; it is tried again when the server "
                  "next starts.")

    def _attempt(self, name, entry):
        """``(error or None, whether trying again may help)`` of one run of ``model_install``."""
        entry.update(state="downloading", step="starting")
        self._save(now=True)
        lines, errors = queue.Queue(), []
        try:
            process = subprocess.Popen(
                command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(ROOT),
                env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}, text=True, encoding="utf-8",
                pass_fds=(self._lock.fileno(),), start_new_session=True)
        except OSError as exc:
            return f"it could not be started ({self._shown(exc)})", False
        self._process = process
        if self._stopping.is_set():
            self._end_process()

        def read():
            with process.stdout:
                for line in process.stdout:
                    lines.put(line)
            lines.put(None)

        def listen():
            with process.stderr:
                for line in process.stderr:
                    errors.append(line)
                    del errors[:-5]
        for target in (read, listen):
            threading.Thread(target=target, daemon=True, name=f"{name}-download").start()
        answer, tenth = None, None
        try:
            process.stdin.write(json.dumps({
                "name": name, "settings": self._settings(name),
                "token": (self._config.get("huggingface") or {}).get("api_key") or None}) + "\n")
            process.stdin.flush()
        except OSError:
            pass                    # it has ended: what it printed says why
        while (line := lines.get()) is not None:
            try:
                message = json.loads(line)
                if "ok" in message:
                    answer = message
                    continue
                entry.update(step=str(message["step"]), done=int(message["done"]), total=int(message["total"]))
            except (ValueError, KeyError, TypeError):
                continue
            self._save()
            if entry["step"] == "downloading" and entry["total"]:
                now = entry["done"] * 10 // entry["total"]
                if tenth is not None and now > tenth:
                    self._say(f"{spec_of(name).label}: {_words(entry)}.")
                tenth = now if tenth is None else max(now, tenth)
        self._end_process()
        if answer is None:
            last = next((text.strip() for text in reversed(errors) if text.strip()), "no message")
            return f"its installer ended early ({self._shown(last)[:300]})", True
        if answer["ok"]:
            return None, False
        return self._shown(answer.get("error") or "unknown error"), answer.get("again") is True

    def _end_process(self):
        """End the installer, and git or uv with it."""
        process, self._process = self._process, None
        if process is None:
            return
        for sign in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sign)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                process.wait(timeout=STOP_SECONDS)
                break
            except subprocess.TimeoutExpired:
                continue
        try:
            process.stdin.close()
        except (OSError, ValueError):
            pass

    def _save(self, *, now=False):
        """This server's models in the file every program reads; what failed for other configurations stays in it."""
        if not now and time.monotonic() - self._saved < SAVE_SECONDS:
            return
        self._saved = time.monotonic()
        mine = {_key(name, self._settings(name)) for name in (*SPECS, *CHANGERS) if name in self._config}
        kept = {key: entry for key, entry in _read()["models"].items()
                if key not in mine and isinstance(entry, dict) and entry.get("state") == "failed"}
        state = {"pid": os.getpid(), "models": {
            **kept, **{_key(name, self._settings(name)): entry for name, entry in self._entries.items()}}}
        path = _directory() / STATE_NAME
        try:
            staged = path.with_name(path.name + ".tmp")
            staged.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            staged.replace(path)
        except OSError:
            pass                    # only what others are told

    def _shown(self, value):
        """On one line, without credentials."""
        return " ".join(safe_error_text(value, secrets=configured_secrets(self._config)).split())

    def _say(self, message):
        self._notify(message)
