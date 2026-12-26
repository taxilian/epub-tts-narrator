"""``web --share``: a temporary public address for the server, through a Cloudflare Quick Tunnel (stdlib).

``cloudflared`` connects out to Cloudflare and passes requests for a random ``https://….trycloudflare.com``
address on to this server's loopback port; no account is needed and the address dies with the process.
Quick Tunnels hold back a Server-Sent Events response until it ends, so ``app.create_app``'s event route
ends each one early for the shared address and the browser asks again.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import threading
import time

START_SECONDS = 40
#: How long the connection may take after the address is known before the link is given anyway.
CONNECT_SECONDS = 10
#: Ctrl-C reaches cloudflared too: its end is news only when this server does not stop as well.
STOPPING_SECONDS = 5

_ADDRESS = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com\b")
_CONNECTED = "Registered tunnel connection"
_PROBLEM = re.compile(r"^\S+ (?:ERR|FTL) (.+)$")

MISSING = ("--share needs Cloudflare's cloudflared program, which is not installed. On a Mac: "
           "brew install cloudflared")


class Tunnel:
    """A running ``cloudflared``; ``url`` is the public address. ``close`` ends both."""

    def __init__(self, port: int, *, on_lost=lambda problem: None, spawn=subprocess.Popen):
        program = shutil.which("cloudflared")
        if program is None:
            raise ValueError(MISSING)
        self._closing = threading.Event()
        self._on_lost = on_lost
        self._problem = ""
        self._news: queue.Queue = queue.Queue()
        # No configuration file: one kept for a named tunnel must not decide where this one leads.
        self._process = spawn(
            [program, "tunnel", "--no-autoupdate", "--config", os.devnull, "--url", f"http://127.0.0.1:{port}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace")
        threading.Thread(target=self._read, name="cloudflared-output", daemon=True).start()
        try:
            self.url = self._wait_for_address()
        except BaseException:
            self.close()
            raise

    def _read(self):
        """Read everything cloudflared says for as long as it runs (a full pipe would stop it)."""
        with self._process.stderr as output:
            for line in output:
                if found := _ADDRESS.search(line):
                    self._news.put(("address", found.group()))
                elif _CONNECTED in line:
                    self._news.put(("connected", ""))
                elif found := _PROBLEM.match(line.strip()):
                    self._problem = found.group(1)
        self._news.put(("ended", ""))
        if not self._closing.wait(STOPPING_SECONDS):
            self._on_lost(self._problem)

    def _wait_for_address(self) -> str:
        url, deadline = None, time.monotonic() + START_SECONDS
        while True:
            try:
                kind, value = self._news.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                if url:
                    return url
                raise RuntimeError("Cloudflare gave no public address in time" + self._reason()) from None
            if kind == "ended":
                raise RuntimeError("cloudflared stopped before the public address worked" + self._reason())
            if kind == "address":
                url, deadline = value, time.monotonic() + CONNECT_SECONDS
            elif url:
                return url

    def _reason(self) -> str:
        return ": " + self._problem if self._problem else ""

    def close(self):
        self._closing.set()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
