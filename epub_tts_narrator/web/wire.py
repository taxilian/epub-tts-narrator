"""JSON lines over a connected socket between the web server and a job worker (stdlib only).

``Connection.send`` never blocks the sending thread (a render publishes from
its own threads): messages go into a bounded queue a writer thread drains.
When the queue is full, droppable messages (view snapshots, log batches)
are dropped and the next message says ``gap``, so the server fetches the
whole view again; other messages wait for room.
"""

from __future__ import annotations

import json
import queue
import threading

QUEUE_LIMIT = 2000
DROPPABLE = frozenset({"view", "logs"})
MAX_LINE = 16 * 1024 * 1024


class Connection:
    def __init__(self, sock):
        self.sock = sock
        self.reader = sock.makefile("r", encoding="utf-8", newline="\n")
        self.queue = queue.Queue(QUEUE_LIMIT)
        self.gap = False
        self.closed = threading.Event()
        self.writer = threading.Thread(target=self._write, name="web-wire-writer", daemon=True)
        self.writer.start()

    def send(self, message):
        if self.closed.is_set():
            return False
        if message.get("type") in DROPPABLE:
            try:
                self.queue.put_nowait(message)
            except queue.Full:
                self.gap = True
                return False
            return True
        self.queue.put(message)
        return True

    def _write(self):
        while True:
            message = self.queue.get()
            if message is None:
                break
            if self.gap:
                message = {**message, "gap": True}
                self.gap = False
            try:
                self.sock.sendall((json.dumps(message, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
            except OSError:
                self.closed.set()
                break

    def receive(self):
        """The next message, or None once the other side has gone."""
        try:
            line = self.reader.readline(MAX_LINE)
        except (OSError, ValueError):
            line = ""
        if not line:
            self.closed.set()
            return None
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            return {"type": "invalid"}
        return message if isinstance(message, dict) else {"type": "invalid"}

    def close(self, *, flush_seconds=5.0):
        """Send what is queued (for up to ``flush_seconds``), then close."""
        self.queue.put(None)
        self.writer.join(flush_seconds)
        self.closed.set()
        import socket
        # A socket whose reader file is still open stays open until both close; shut it down so the other
        # side reads end-of-file now.
        for step in (lambda: self.sock.shutdown(socket.SHUT_RDWR), self.reader.close, self.sock.close):
            try:
                step()
            except OSError:
                pass
