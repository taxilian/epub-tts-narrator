"""A book's accent plan on the web: ``accents BOOK``'s review, or the cast's accent view (stdlib).

Every action is a ``renderer/accent_flows`` flow, the same the terminal's ``AccentScreen`` runs, over
the same ``AccentController``; the groups, a group's words and the accent picker's rows come from
``accent_review``'s Textual-free views (pieces of words with tones), as the terminal draws them.
Leaving runs the ``leave`` flow (save, discard or stay); once it lets the plan go its result is
``ok`` and the page closes the view.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from .cast_surface import job_rows, log_rows
from .flows import ending_result
from .surfaces import Surface


def _pieces(pieces):
    return [{"text": text, "tone": tone} for text, tone in pieces]


class AccentSurface(Surface):
    kind = "accents"

    def __init__(self, surface_id, epoch, controller, *, title="", instructions=None, open_sub=None, on_saved=None):
        from ..renderer.accent_flows import FLOWS
        super().__init__(surface_id, epoch)
        self.controller = controller
        self.title = title
        self.flows = FLOWS
        self.opener_of = open_sub
        self.on_saved = on_saved or (lambda: None)
        self.closed = threading.Event()
        self.opened = 0                   # accent pickers opened (each its own sub-surface ID)
        from ..renderer.accent_review import opening
        self.first = opening(controller, instructions)   # the flow the page starts first (a first plan), or None

    @contextmanager
    def focused(self, target):
        with self.lock:
            yield self.controller

    def flow_arguments(self, spec, model, target):
        target = dict(target or {})
        return (model, {"voice_id": target.get("voice_id"), "group": target.get("group")})

    def result(self, flow_id, ending, value):
        from ..ui_flows import Cancelled, Done, Run
        if flow_id == "first_plan":
            self.first = None
        if isinstance(ending, Cancelled) and flow_id in {"first_plan", "propose"}:
            self.controller.log("No plan was asked for; press n when you want one.")
        saved = isinstance(ending, Run) and isinstance(value, Done) and value.value == "saved"
        if saved:
            self.on_saved()
        result = ending_result(ending, None)
        result["value"] = None
        if flow_id == "leave":
            # Leaving is allowed (nothing unsaved, discarded, or saved): the page closes the view.
            left = (isinstance(ending, Done) and ending.value in {"leave", "discard"}) or saved
            result["ok"] = bool(left)
        return result

    def open_sub(self, ask, sessions, web_flow):
        if ask.what != "accent_picker":
            raise ValueError("This view cannot open " + ask.what)
        self.opened += 1
        surface = AccentPickerSurface(f"{self.surface_id}-picker-{self.opened}", self.epoch, ask.args,
                                      title=ask.title)
        return self.opener_of(surface) if self.opener_of is not None else surface

    def refreshed(self):
        self.redraw()

    def close(self):
        """What still runs (a model request for the plan)."""
        return [job.label for job in self.controller.jobs.jobs() if job.active]

    def request_close(self, *, now=False):
        self.closed.set()

    # What the page draws ------------------------------------------------------------------------

    def snapshot(self):
        from ..renderer.accent_review import group_rows, plan_status
        controller = self.controller
        with self.lock:
            planner = controller.planner
            jobs = job_rows(controller)
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(),
                    "drawn": getattr(self, "drawn", 0), "title": self.title, "status": plan_status(controller),
                    "groups": [{"key": key, "cells": [_pieces(cell) for cell in cells]}
                               for key, cells in group_rows(planner)],
                    "dirty": bool(planner.dirty), "first": self.first, "jobs": jobs, "log": log_rows(controller),
                    "busy": [job["label"] for job in jobs if job["state"] in ("queued", "running")],
                    "flows": self.flow_rows(controller)}

    def group(self, key):
        """One group's words and its characters (``accent_review.group_detail``)."""
        from ..renderer.accent_review import group_detail, group_rows
        with self.lock:
            rows = {row_key for row_key, _ in group_rows(self.controller.planner)}
            if key is not None and key not in rows:
                key = None
            detail = group_detail(self.controller, key)
            return {"key": key, "lines": [_pieces(line) for line in detail["lines"]],
                    "members": [{"voice_id": voice_id, "label": label, "about": about, "tone": tone}
                                for voice_id, label, about, tone in detail["members"]],
                    "flows": self.flow_rows(self.controller, {"group": key})}


class AccentPickerSurface(Surface):
    """The accent picker a flow opens (``Open("accent_picker")``): the catalog's accents in its order, the
    ones other origins use marked, then typing one's own. The page answers the Open with an accent's name,
    or ``{"own": text}`` to type one (the flow then asks for it)."""

    kind = "accent_picker"
    flows = {}

    def __init__(self, surface_id, epoch, args, *, title=""):
        super().__init__(surface_id, epoch)
        self.args = args
        self.title = title

    @contextmanager
    def focused(self, target):
        with self.lock:
            yield self

    def snapshot(self):
        from ..renderer.accent_review import PICKER_HELP, TYPE_OWN, accent_options, shown
        rows = accent_options(self.args.get("current"), self.args.get("used") or {}, self.args.get("own_origin"))
        return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                "help": PICKER_HELP, "own": TYPE_OWN, "typed_default": shown(self.args.get("current")) or "",
                "rows": [{"value": row["value"], "family": row["family"], "current": row["current"],
                          "search": row["search"], "label": _pieces(row["label_pieces"]),
                          "grouped": _pieces(row["grouped_pieces"])} for row in rows]}

    def result_of_open(self, answer):
        from ..renderer import accent_catalog
        from ..renderer.accent_review import TYPE_OWN
        if isinstance(answer, dict):
            own = answer.get("own")
            if not isinstance(own, str) or len(own) > 200:
                raise ValueError("Type an accent")
            return {"own": own}
        if answer == TYPE_OWN:
            return {"own": ""}
        if not isinstance(answer, str) or answer not in accent_catalog.ACCENTS:
            raise ValueError("Choose an accent from the list")
        return answer
