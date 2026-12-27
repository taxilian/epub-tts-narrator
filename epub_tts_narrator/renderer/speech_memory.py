"""One large speech model in this machine's memory at a time, across every program of ours.

Drama 3 needs about 40 GB and has been seen holding 102 GB of 128 GB; a second
speech model beside it has crashed the Mac. The web page's one model place
(``tui_support.claim_speech_model``) covers only its own jobs, so the rule lives
here, on a lock file every process of ours sees:

* Drama 3 holds the lock *shared* from just before it loads until it is closed
  (its own rules about a second Drama 3 are ``auto_serve``'s, and unchanged);
* a local voice designer (``local_designers``) holds it *exclusively* while its
  process lives. It never waits: a render may hold Drama 3 for hours, so it
  refuses at once and says what is in the way. Drama 3 waits for a designer,
  which is gone once its voice is made.

A lock belongs to its open file, so it ends with the process however that ends.
The recognizer that checks a take's words (1.6-2.5 GB) is not a speech model
here: it has always run beside the model that made the take.

A speech server started before this file existed holds no lock, and other
programs know nothing of it, so a designer also asks the local server's port
and looks at the memory actually free (``refuse_unless_free``).
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .engines import EngineError

LOCK_NAME = "speech-model.lock"
WAIT_SECONDS = 1800  # Drama 3 waits this long for a voice designer to finish its voice
POLL_SECONDS = 1.0
#: Free memory left over once a designer is loaded, for the recognizer and everything else that is open.
MEMORY_MARGIN_GB = 6


class ModelInUse(EngineError):
    """Another large speech model is loaded; nothing was loaded and nothing was changed."""


def directory():
    from .auto_serve import _cache_root
    return _cache_root()


class Hold:
    """The lock, held until ``release`` (or until this process, and any it was handed to, ends)."""

    def __init__(self, handle):
        self._handle = handle

    def fileno(self):
        """For ``subprocess``'s ``pass_fds``: a child given the lock keeps it until it ends too."""
        return self._handle.fileno()

    def release(self):
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()  # never unlocked by name: a child holding the same open file keeps the lock


def _open():
    root = directory()
    root.mkdir(parents=True, exist_ok=True)
    return open(root / LOCK_NAME, "a+", encoding="utf-8")


def _try(handle, operation):
    try:
        fcntl.flock(handle.fileno(), operation | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _holder(handle):
    """What the voice designer holding the lock said about itself (``{}`` when unknown)."""
    try:
        handle.seek(0)
        value = json.loads(handle.read(4096) or "{}")
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _designer_words(handle):
    holder = _holder(handle)
    name = holder.get("model") if isinstance(holder.get("model"), str) else "A local voice designer"
    return f"{name} is making a voice (process {holder['pid']})" if isinstance(holder.get("pid"), int) else (
        f"{name} is making a voice")


def _say(message):
    print(message, file=sys.stderr, flush=True)


def hold_for_drama3(notify=None, *, wait=None):
    """The shared lock Drama 3 loads under; waits while a local voice designer has a model loaded."""
    wait = WAIT_SECONDS if wait is None else wait
    handle = _open()
    try:
        deadline, told = time.monotonic() + wait, False
        while not _try(handle, fcntl.LOCK_SH):
            if not told:
                told = True
                (notify or _say)(f"{_designer_words(handle)}, and only one speech model may be loaded at a time: "
                                 "Drama 3 loads once it has finished.")
            if time.monotonic() >= deadline:
                raise ModelInUse(f"{_designer_words(handle)} and has not finished after {wait / 60:.0f} minutes, so "
                                 "Drama 3 was not loaded. Close that cast (or stop that process), then try again.")
            time.sleep(POLL_SECONDS)
    except BaseException:
        handle.close()
        raise
    return Hold(handle)


def wait_for_designer(notify=None):
    """Before another process is started to load Drama 3 (the shared server), so its time limit covers only itself."""
    hold_for_drama3(notify).release()


def hold_for_designer(label, *, needs_gb=None, config=None):
    """The exclusive lock a voice designer's process runs under, or ``ModelInUse`` saying what is in the way."""
    handle = _open()
    try:
        if not _try(handle, fcntl.LOCK_EX):
            designer = not _try(handle, fcntl.LOCK_SH)  # free to share: Drama 3 has it, not a designer
            words = _designer_words(handle) if designer else _drama3_words(config)
            raise ModelInUse(f"{label} was not started: {words}")
        refuse_unless_free(label, needs_gb=needs_gb, config=config)
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "model": label}))
        handle.flush()
    except BaseException:
        handle.close()
        raise
    return Hold(handle)


def _drama3_words(config):
    """Drama 3 is loaded: by the shared local server, if its port answers, or by some other command."""
    port, minutes = _server(config)
    if port is None:
        return ("Drama 3 is loaded by another command (a render, a cast or an experiment), and only one speech model "
                "may be loaded at a time. Try again once it has ended.")
    return (f"the local Drama 3 server is running on port {port}, and only one speech model may be loaded at a time. "
            "Stop it with: just server stop"
            + (f". Otherwise it closes by itself once unused for {minutes:g} minutes" if minutes else "")
            + ", and a render starts it again when it needs it.")


def _server(config):
    """``(port, idle minutes)`` of the local speech server while it is loaded or loading, else ``(None, None)``."""
    if not config:
        return None, None
    from .auto_serve import AutoServeError, server_status
    try:
        status = server_status(config)
    except AutoServeError:
        return None, None  # some other program has the port: not a speech model of ours
    if status["state"] == "absent":
        return None, None
    return status["port"], status["idle_timeout_seconds"] / 60


def refuse_unless_free(label, *, needs_gb=None, config=None):
    """Refuse while an older speech server is loaded, or the machine has too little memory free for this model."""
    if _server(config)[0] is not None:
        raise ModelInUse(f"{label} was not started: {_drama3_words(config)}")
    free = available_memory_gb() if needs_gb else None
    if free is not None and free < needs_gb + MEMORY_MARGIN_GB:
        raise ModelInUse(
            f"{label} was not started: it needs about {needs_gb:g} GB of memory and {MEMORY_MARGIN_GB} GB to spare, "
            f"and this machine has {free:.0f} GB free. Close programs that use a lot of memory, then try again.")


def available_memory_gb():
    """Memory a new program could use without swapping, on macOS; ``None`` where it cannot be read."""
    try:
        text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = re.search(r"page size of (\d+) bytes", text)
    counts = dict(re.findall(r"^Pages (free|inactive|speculative|purgeable):\s+(\d+)\.", text, re.M))
    if page is None or "free" not in counts:
        return None
    # Inactive pages count purgeable ones too on some releases; a little too much is covered by the margin.
    pages = sum(int(counts.get(name, 0)) for name in ("free", "inactive", "speculative"))
    return pages * int(page.group(1)) / 1e9
