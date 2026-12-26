"""``web --share``: a temporary public address for the server, through a Cloudflare Quick Tunnel (stdlib).

``cloudflared`` connects out to Cloudflare and passes requests for a random ``https://….trycloudflare.com``
address on to this server's loopback port; no account is needed and the address dies with the process.
Quick Tunnels hold back a Server-Sent Events response until it ends, so ``app.create_app``'s event route
ends each one early for the shared address and the browser asks again.

Nothing cloudflared says is judged or dropped here (it prints why it gave up without any error marker):
a failure carries all of its output, and all of it is kept in ``state_dir/cloudflared.log``.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

START_SECONDS = 40
#: How long the connection may take after the address is known before the link is given anyway.
CONNECT_SECONDS = 10
#: Ctrl-C reaches cloudflared too: its end is news only when this server does not stop as well.
STOPPING_SECONDS = 5

_ADDRESS = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com\b")
_CONNECTED = "Registered tunnel connection"
#: How much of its output a message repeats (the log has all of it).
SHOWN_LINES = 40

MISSING = ("--share needs Cloudflare's cloudflared program, which is not installed. On a Mac: "
           "brew install cloudflared")


def _private(path, flags):
    return os.open(path, flags, 0o600)


class Tunnel:
    """A running ``cloudflared``; ``url`` is the public address. ``close`` ends both.

    ``safe(text)`` removes secrets from its output (a failed request's line may carry the login link).
    """

    def __init__(self, port: int, state_dir, *, safe=str, on_lost=lambda said: None, spawn=subprocess.Popen):
        program = shutil.which("cloudflared")
        if program is None:
            raise ValueError(MISSING)
        #: Whether cloudflared said its connection to Cloudflare is up (the link needs it).
        self.connected = False
        self._closing = threading.Event()
        self._on_lost = on_lost
        self._safe = safe
        self._said: deque[str] = deque(maxlen=SHOWN_LINES)
        self.log = Path(state_dir) / "cloudflared.log"
        self._news: queue.Queue = queue.Queue()
        # Its own configuration file: one kept for a named tunnel must not decide where this one leads.
        settings = Path(state_dir) / "cloudflared-share.yml"
        settings.write_text("no-autoupdate: true\n", encoding="utf-8")
        self._process = spawn(
            [program, "tunnel", "--no-autoupdate", "--config", str(settings), "--url", f"http://127.0.0.1:{port}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace")
        threading.Thread(target=self._read, name="cloudflared-output", daemon=True).start()
        try:
            self.url = self._wait_for_address()
        except BaseException:
            self.close()
            raise

    def _read(self):
        """Read everything cloudflared says for as long as it runs (a full pipe would stop it)."""
        with self._process.stdout as output, open(self.log, "w", encoding="utf-8", opener=_private) as log:
            for line in output:
                line = self._safe(line.rstrip())
                self._said.append(line)
                print(line, file=log, flush=True)
                if found := _ADDRESS.search(line):
                    self._news.put(("address", found.group()))
                elif _CONNECTED in line:
                    self._news.put(("connected", ""))
        self._news.put(("ended", ""))
        if not self._closing.wait(STOPPING_SECONDS):
            self._on_lost(self.said())

    def _wait_for_address(self) -> str:
        url, deadline = None, time.monotonic() + START_SECONDS
        while True:
            try:
                kind, value = self._news.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                if url:
                    return url
                raise RuntimeError("Cloudflare gave no public address in time" + self._output()) from None
            if kind == "ended":
                raise RuntimeError("cloudflared stopped before the public address worked" + self._output())
            if kind == "address":
                url, deadline = value, time.monotonic() + CONNECT_SECONDS
            else:
                self.connected = True
            if url and self.connected:
                return url

    def said(self) -> str:
        """The last of what cloudflared printed, as it printed it."""
        return "\n".join(self._said) or "(cloudflared printed nothing)"

    def _output(self) -> str:
        return ". cloudflared said:\n" + self.said()

    def close(self):
        self._closing.set()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
