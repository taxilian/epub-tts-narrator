"""A book's series notes on the web (``notes BOOK``, hosted by its job's worker; stdlib).

``notes_flows`` does every change, as the terminal's ``notes_tui.NotesApp`` does: this surface lists
``NotesModel``'s notes and runs its flows. After a saved change a flow's result names
``check_after`` (``then``), which the page starts next, so the question whether checks run again
follows a change here as on the terminal. Sorting old notes (``m``) runs on the ask lane; its line
questions are read from standard input, which the job's worker turns into the page's dialogs.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from .flows import ending_result
from .surfaces import Surface


class NotesSurface(Surface):
    kind = "notes"

    def __init__(self, surface_id, epoch, model, *, title=""):
        from ..notes_flows import FLOWS
        super().__init__(surface_id, epoch)
        self.model = model
        self.title = title
        self.flows = FLOWS
        self.closed = threading.Event()
        self.notices = model.opening_notices()

    @contextmanager
    def focused(self, target):
        with self.lock:
            yield self.model

    def flow_arguments(self, spec, model, target):
        return (model, {"note": (target or {}).get("note")})

    def result(self, flow_id, ending, value):
        from ..notes_flows import Failed, changed
        from ..ui_flows import Run
        if not isinstance(ending, Run):
            return ending_result(ending, None)
        saved, words, _ = changed(flow_id, value)
        result = ending_result(ending, False if isinstance(value, Failed) else None, words)
        if saved and self.model.offers_check():
            result["then"] = "check_after"
        return result

    def snapshot(self):
        with self.lock:
            model = self.model
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                    "notes": [{"note_id": note_id, "cells": list(cells), "retired": retired}
                              for note_id, cells, retired in model.rows()],
                    "empty": "" if model.notes else model.detail(None), "notices": list(self.notices),
                    "busy": model.busy(), "flows": self.flow_rows(model)}

    def note(self, note_id):
        """One note in full, and its actions with their labels as they read for it (Restore, Remove, Retire)."""
        from ..notes_flows import FLOWS
        with self.lock:
            target = {"note": note_id}
            rows = []
            for spec in FLOWS.values():
                if not spec.menu:
                    continue
                rows.append({"id": spec.id, "label": spec.label_for(self.model, target) if spec.label_for else spec.button or spec.label,
                             "keys": spec.keys, "help": spec.help, "available": True, "menu": True,
                             "scope": spec.scope})
            return {"note_id": note_id, "text": self.model.detail(note_id), "flows": rows}

    def refreshed(self):
        with self.lock:
            self.model.reload()
        self.redraw()

    def close(self):
        """What still runs (sorting old notes)."""
        return self.model.busy()

    def request_close(self, *, now=False):
        self.closed.set()
