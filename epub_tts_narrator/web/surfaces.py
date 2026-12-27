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
    flows: dict = {}                      # its actions (``ui_flows.FlowSpec`` by ID)
    opener = None                         # a sub-surface: (FlowSessions, the WebFlow that opened it)

    def __init__(self, surface_id: str, epoch: str):
        self.surface_id = surface_id
        self.epoch = epoch
        self.lock = threading.RLock()
        self._counter = itertools.count(1)
        self.counter = next(self._counter)
        self.listeners = []
        self.lanes = None
        self.safe = str

    def version(self) -> dict:
        return {"epoch": self.epoch, "counter": self.counter}

    def changed(self):
        """Its state may have changed: a new version, and every listener told."""
        with self.lock:
            self.counter = next(self._counter)
        for listener in list(self.listeners):
            listener(self)

    def redraw(self):
        """Work going on beside the page changed what it shows (a render's progress, a voice generated): every
        listener told, the version kept, so a dialog the person has open stays answerable. ``drawn`` counts them."""
        with self.lock:
            self.drawn = getattr(self, "drawn", 0) + 1
        for listener in list(self.listeners):
            listener(self)

    def opening(self):
        """What the terminal's screen does as it opens, before the page draws this one."""

    def has_unsaved(self) -> bool:
        return False

    def flow_rows(self, model, scope=None, target=None) -> list[dict]:
        """Its actions (``schema.FlowRow``) for ``model``, with labels as they read now; ``scope`` narrows them.

        ``target`` is what they would act on, asked of the flows of its own ``scope`` (``target["scope"]``)."""
        rows = []
        for spec in self.flows.values():
            if scope is not None and spec.scope != scope:
                continue
            if spec.available is None:
                available = True
            elif target is not None and spec.scope == target["scope"]:
                available = spec.available(model, target)
            else:
                available = spec.available(model)
            named = (spec.label_on(model, target) if spec.label_on and target is not None and spec.scope == target["scope"]
                     else None)
            rows.append({"id": spec.id, "label": named or (spec.label_for(model) if spec.label_for
                                                           else spec.button or spec.label),
                         "keys": spec.keys, "help": spec.help, "available": bool(available), "menu": spec.menu,
                         "scope": spec.scope})
        return rows

    def flow_arguments(self, spec, model, target):
        """What a flow of this surface is called with (after the model the focus gives)."""
        return (model,)

    def result(self, flow_id, ending, value) -> dict:
        from .flows import ending_result
        return ending_result(ending, value)

    def close(self) -> list[str]:
        """What still runs (empty when it can close at once)."""
        return []


class SurfaceRegistry:
    def __init__(self, epoch: str, *, limit: int = 8, on_change=None, lanes=None, safe=str):
        self.epoch = epoch
        self.limit = limit
        self.on_change = on_change
        self.lanes = lanes
        self.safe = safe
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
        made.lanes, made.safe = self.lanes, self.safe
        if self.on_change is not None:
            made.listeners.append(self.on_change)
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
