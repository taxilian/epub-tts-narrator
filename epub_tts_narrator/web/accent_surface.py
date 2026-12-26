"""A book's accent plan on the web: ``accents BOOK``'s review, or the open cast's accent view (stdlib).

The Accents page shows the plan of the book's open cast (``beside``: ``Worker.accents_beside``), as the
terminal's ``v`` does: one plan, kept while the person goes between the two pages, read again when a voice
changed and nothing in it is unsaved; each character is shown with its voice's state and recording.

Every action is a ``renderer/accent_flows`` flow, the same the terminal's ``AccentScreen`` runs, over
the same ``AccentController``; the groups, a group's words and the accent picker's rows come from
``accent_review``'s Textual-free views (pieces of words with tones), as the terminal draws them.
Leaving runs the ``leave`` flow (save, discard or stay); once it lets the plan go its result is
``ok`` and the page closes the view.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from ..ui_flows import button_names, name_actions
from .cast_surface import job_rows, log_rows
from .flows import ending_result
from .surfaces import Surface


def name_buttons():
    """This process says the accent plan's actions by their buttons' names, not the terminal's keys."""
    from ..renderer.accent_flows import FLOWS
    names = button_names(FLOWS)
    name_actions({**names, "Tab to a character and m": names["m"]}, "accents")


def _pieces(pieces):
    return [{"text": text, "tone": tone} for text, tone in pieces]


class AccentSurface(Surface):
    kind = "accents"

    def __init__(self, surface_id, epoch, controller, *, title="", instructions=None, open_sub=None, on_saved=None,
                 beside=None):
        from ..renderer.accent_flows import FLOWS
        super().__init__(surface_id, epoch)
        self.controller = controller
        self.beside = beside              # the open cast (``CastSurface``) this plan belongs to, or None
        self.read_at = beside.ctl.voice_changes if beside is not None else 0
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
        from ..ui_flows import Cancelled, Done, Run, act
        if flow_id == "first_plan" and not isinstance(ending, Cancelled):
            self.first = None
        if isinstance(ending, Cancelled) and flow_id in {"first_plan", "propose"}:
            self.controller.log(f"No plan was asked for; {act('n', 'accents')} asks for one whenever you want.")
        saved = isinstance(ending, Run) and isinstance(value, Done) and value.value == "saved"
        if saved:
            self.on_saved()
        elif flow_id == "discard" and self.beside is not None and isinstance(ending, Done):
            self.controller.log("Discarded the unsaved accent plan; the saved accents stay.")
            self.reread()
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

    def reread(self):
        """Read the plan again as it is saved now (its log carries on)."""
        from ..renderer.accent_review import opening
        read = self.beside.accent_controller()
        with self.lock:
            before, self.controller = self.controller, read
            read.messages.extendleft(reversed(before.messages))
            before._on_change = lambda: None
            read._on_change = self.redraw
            self.read_at = self.beside.ctl.voice_changes
            self.first = "first_plan" if not read.planner.groups and read.planner.pending else None
        before.close()
        self.redraw()

    def reread_if_stale(self, *, in_use=False):
        """A voice changed since this plan was read: read it again, unless it holds unsaved changes, a request
        runs, or someone answers one of its questions (``in_use``)."""
        if self.read_at == self.beside.ctl.voice_changes:
            return
        if in_use or self.controller.planner.dirty or self.controller.busy():
            return
        self.reread()

    def close(self):
        """What still runs (a model request for the plan)."""
        return [job.label for job in self.controller.jobs.jobs() if job.active]

    def has_unsaved(self):
        return bool(self.controller.planner.dirty)

    def request_close(self, *, now=False):
        self.closed.set()

    # What the page draws ------------------------------------------------------------------------

    def snapshot(self):
        from ..renderer.accent_review import group_of, group_rows, plan_status
        controller = self.controller
        voices = self.beside.slugs() if self.beside is not None else {}
        with self.lock:
            planner = controller.planner
            jobs = job_rows(controller)
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(),
                    "drawn": getattr(self, "drawn", 0), "title": self.title, "status": plan_status(controller),
                    "groups": [{"key": key, "cells": [_pieces(cell) for cell in cells]}
                               for key, cells in group_rows(planner)],
                    "beside": self.beside.surface_id if self.beside is not None else None,
                    "places": {voices[voice_id]: key for voice_id, key in group_of(planner).items() if voice_id in voices},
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
                    "members": [{"voice_id": voice_id, "label": label, "about": about, "tone": tone,
                                 "voice": self.beside.voice_mark(voice_id) if self.beside is not None else None}
                                for voice_id, label, about, tone in detail["members"]],
                    "flows": self.flow_rows(self.controller, target={"scope": "group", "group": key})}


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
