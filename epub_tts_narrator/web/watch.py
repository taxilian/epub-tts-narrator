"""The change watch: a stdlib poll of the files open surfaces read (WEB_DESIGN.md §6).

Every second each watched surface's ``signatures()`` (modification times and sizes, never contents)
are compared with the last ones; a changed one calls ``surface.files_changed(kinds)``. A surface's
own writes are taken as its new baseline (``surface.changed`` → ``rebaseline``), so they are not
echoed back.
"""

from __future__ import annotations

import os
import threading


def signature(paths) -> tuple:
    found = []
    for path in paths:
        try:
            info = os.lstat(path)
        except OSError:
            found.append((str(path), None))
            continue
        found.append((str(path), info.st_mtime_ns, info.st_size))
    return tuple(found)


class ChangeWatch:
    def __init__(self, surfaces, *, interval: float = 1.0):
        self.surfaces = surfaces
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="web-change-watch", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self.interval):
            self.poll()

    def poll(self):
        for surface in self.surfaces.opened():
            check = getattr(surface, "check_files", None)
            if check is None:
                continue
            try:
                check()
            except Exception:  # noqa: BLE001 — a surface's trouble never stops the watch of the others
                continue
