"""Server-Sent Events: one hub every surface and flow publishes to (stdlib; WEB_DESIGN.md §5).

``publish(kind, data)`` may be called from any thread. Each event gets an increasing ID and is kept
in a bounded ring, so a browser that reconnects with ``Last-Event-ID`` gets what it missed; after a
gap it is told to fetch its snapshots again (``resync``). Events never carry book text beyond what
the page already shows, and never a path.
"""

from __future__ import annotations

import itertools
import json
import threading
from collections import deque

RING = 1000


class EventHub:
    def __init__(self, ring: int = RING):
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._ring: deque[tuple[int, str, dict]] = deque(maxlen=ring)
        self._listeners: list = []
        self.last_id = 0

    def publish(self, kind: str, data: dict) -> int:
        with self._lock:
            event_id = self.last_id = next(self._ids)
            self._ring.append((event_id, kind, data))
            listeners = list(self._listeners)
        for listener in listeners:
            listener(event_id, kind, data)
        return event_id

    def subscribe(self, listener, last_id: int | None = None) -> list[tuple[int, str, dict]]:
        """Add ``listener(id, kind, data)``; returns the events after ``last_id`` (a ``resync`` after a gap)."""
        with self._lock:
            self._listeners.append(listener)
            if last_id is None:
                return []
            missed = [event for event in self._ring if event[0] > last_id]
            oldest = self._ring[0][0] if self._ring else None
            if oldest is not None and last_id < oldest - 1:
                return [(missed[-1][0] if missed else last_id, "resync", {})]
            return missed

    def unsubscribe(self, listener):
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)


def format_event(event_id: int, kind: str, data: dict) -> str:
    return f"id: {event_id}\nevent: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
