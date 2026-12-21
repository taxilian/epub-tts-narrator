"""Surfaces: a Textual-free model bound for the web, one per book and kind (stdlib).

A surface serializes every call under its own lock, as a terminal screen does with one person,
and counts a version that changes whenever its state may have. Tabs share a surface. Surfaces
without unsaved work are dropped least recently used once more than ``limit`` are open.
"""

from __future__ import annotations

import hashlib
import itertools
import threading
from collections import OrderedDict


class Surface:
    kind = "surface"

    def __init__(self, surface_id: str, epoch: str):
        self.surface_id = surface_id
        self.epoch = epoch
        self.lock = threading.RLock()
        self._counter = itertools.count(1)
        self.counter = next(self._counter)
        self.listeners = []

    def version(self) -> dict:
        return {"epoch": self.epoch, "counter": self.counter}

    def changed(self):
        """Its state may have changed: a new version, and every listener told."""
        with self.lock:
            self.counter = next(self._counter)
        for listener in list(self.listeners):
            listener(self)

    def has_unsaved(self) -> bool:
        return False

    def close(self) -> list[str]:
        """What still runs (empty when it can close at once)."""
        return []


class SurfaceRegistry:
    def __init__(self, epoch: str, *, limit: int = 8):
        self.epoch = epoch
        self.limit = limit
        self._lock = threading.Lock()
        self._open: OrderedDict[str, Surface] = OrderedDict()

    def get(self, surface_id: str) -> Surface:
        with self._lock:
            surface = self._open.get(surface_id)
            if surface is None:
                raise LookupError("This view was closed; open it again")
            self._open.move_to_end(surface_id)
            return surface

    def open(self, kind: str, key: str, factory) -> Surface:
        """The open surface of this kind and key, else a new one made by ``factory(surface_id, epoch)``."""
        # An opaque ID: the key may hold a book's path within its root, which a URL path cannot carry plainly.
        surface_id = kind + "-" + hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:16]
        with self._lock:
            surface = self._open.get(surface_id)
            if surface is not None:
                self._open.move_to_end(surface_id)
                return surface
        made = factory(surface_id, self.epoch)
        with self._lock:
            surface = self._open.setdefault(surface_id, made)
            self._open.move_to_end(surface_id)
            self._evict()
            return surface

    def drop(self, surface_id: str):
        with self._lock:
            self._open.pop(surface_id, None)

    def opened(self):
        with self._lock:
            return list(self._open.values())

    def _evict(self):
        while len(self._open) > self.limit:
            idle = next((surface_id for surface_id, surface in self._open.items()
                         if not surface.has_unsaved() and not surface.close()), None)
            if idle is None:
                return
            del self._open[idle]
