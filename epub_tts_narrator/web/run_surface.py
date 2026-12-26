"""A render job's run view on the web: the run shell's views and actions, hosted in the job's worker (stdlib).

The same words and decisions as ``run_shell.RunApp``: rows from ``run_views``, decisions from
``run_controller.RunController``, actions from ``run_flows``. A failure's and a chapter's detail
come from the controller (``failure``/``chapter`` calls); a passage's takes open as a takes
sub-surface (``web/takes_surface.TakesSurface``) in the same worker, so judging a take while the
render runs goes through the render itself (WEB_DESIGN.md §7).
"""

from __future__ import annotations

import secrets
from contextlib import contextmanager

from .. import run_flows, run_views, ui_flows
from ..run_controller import action_rows, failure_text
from ..ui_flows import Cancelled, FlowSpec, Open, Refused, Run, registry
from .flows import ending_result
from .surfaces import Surface


# Repairs of a passage's history (``renderer/history_review``) the page does not offer yet: the terminal's run
# shell has them (WEB_DESIGN.md P4).
TERMINAL_ONLY = {"heard", "word", "stream"}
TERMINAL_ONLY_WORDS = ("Hearing what this passage hears as history, a voice's takes of a word, or its stream in the "
                       "chapter is in the terminal's run shell for now (audiobook-render render, this book).")


def _web_actions(actions, text):
    kept = [action for action in actions if (action[0] if isinstance(action, tuple) else action) not in TERMINAL_ONLY]
    if len(kept) < len(actions):
        text += "\n\n" + TERMINAL_ONLY_WORDS
    return kept, text


def _cells(cells):
    return [{"text": str(text), "tone": tone} for text, tone in cells]


def _failure(ctl, target):
    try:
        item = ctl.model.failure_by_id(int((target or {}).get("failure")))
    except (TypeError, ValueError):
        item = None
    if item is None:
        raise LookupError("That failure is no longer listed")
    return item


def _rejection(ctl, key):
    return next((item for item in ctl.model.visible_rejections() if run_views.rejection_key(item) == key), None)


def _book(ctl, target):
    book = (target or {}).get("book")
    if not isinstance(book, str) or not book:
        return None, None, "Choose a book first."
    if book not in ctl.model.book_states:
        raise LookupError("That book is not in this render")
    return book, (ctl.model.book_states.get(book) or {}).get("state"), None


def takes(ctl, target, *, retired_words):
    """Every take of a failed passage or of a rejected take's passage; a chosen one is used."""
    failure = None
    if (target or {}).get("rejection"):
        item = _rejection(ctl, target["rejection"])
        if item is None:
            return Refused("That rejected take is no longer listed.")
        if (refusal := ctl.rejection_refusal(item)):
            return Refused(refusal)
        scope, review, highlight = item["scope"], item["review"], item["attempt"]
        tail = "every take of this passage"
    else:
        failure = _failure(ctl, target)
        scope, review, highlight = failure["scope"], failure.get("repair"), None
        if review is None:
            return Refused("This failure is not tied to one passage's takes; its detail shows what failed.")
        tail = "takes of the passage that failed"
    title = ((f"[{scope['book']}] " if scope.get("book") else "") + f"Chapter {scope.get('chapter')}"
             + (f", block {scope['block']}" if scope.get("block") else "") + f": {tail}")
    choice = yield Open("takes", {"review": review, "retired": lambda attempt: retired_words(scope, attempt),
                                  "highlight": highlight}, title=title)
    if not choice:
        return Cancelled()
    return Run(lambda: ctl.use_take(scope, review, choice, failure), lane="use-take")


def _web_flows(surface):
    """The run's flows as the page calls them: each with its target read on the surface."""
    def book_flow(function):
        return lambda ctl, target: function(ctl, *_book(ctl, target))

    def failure_flow(ctl, target):
        try:
            item = _failure(ctl, target)
        except LookupError as error:
            return run_flows.retry(ctl, None, str(error))
        return run_flows.retry(ctl, item)

    def direction(ctl, target):
        item = _failure(ctl, target)
        return run_flows.edit_direction(ctl, item, ctl.failure_view(item)["passage"])

    def resume(ctl, target):
        book = (target or {}).get("book")
        return run_flows.resume(ctl, [book] if isinstance(book, str) and book else None)

    specs = []
    for spec in run_flows.RUN_FLOWS.values():
        flow = {"add_book": lambda ctl, target: run_flows.add_book(ctl, books=surface.book_choices(),
                                                                   path_of=surface.book_path),
                "cancel_book": book_flow(run_flows.cancel_book), "refresh_book": book_flow(run_flows.refresh_book),
                "retry": failure_flow, "edit_direction": direction, "resume": resume}.get(
            spec.id, lambda ctl, target, function=spec.flow: function(ctl))
        specs.append(FlowSpec(spec.id, spec.label, flow, scope=spec.scope, keys=spec.keys, help=spec.help,
                              menu=spec.menu))
    specs.append(FlowSpec("takes", "Takes", lambda ctl, target: takes(ctl, target, retired_words=ctl.render_again),
                          scope="failure", keys="t", menu=False,
                          help="Listen to every take of the passage, mark them, and choose the one used"))
    return registry(*specs)


class RunSurface(Surface):
    kind = "run"

    def __init__(self, surface_id, epoch, ctl, *, books=None, open_takes=None):
        super().__init__(surface_id, epoch)
        self.ctl = ctl
        self.books = books               # [(book ID, label, path)] the library's other books, for "Add books"
        self.open_takes = open_takes     # open_takes(ask, sessions, web_flow) -> a hosted TakesSurface
        self.flows = _web_flows(self)

    def _books(self):
        return list(self.books() if callable(self.books) else self.books or [])

    def book_choices(self):
        return [(book_id, label) for book_id, label, _ in self._books()]

    def book_path(self, book_id):
        for known, _, path in self._books():
            if known == book_id:
                return path
        raise LookupError("That book is no longer in the library")

    @contextmanager
    def focused(self, target):
        with self.lock:
            yield self.ctl

    def flow_arguments(self, spec, model, target):
        return (model, target or {})

    def result(self, flow_id, ending, value):
        return ending_result(ending, value if not isinstance(ending, ui_flows.Run) else None)

    def open_sub(self, ask, sessions, web_flow):
        if ask.what != "takes" or self.open_takes is None:
            raise ValueError("This view cannot open " + ask.what)
        return self.open_takes(ask, sessions, web_flow)

    # What the page draws ------------------------------------------------------------------------

    def snapshot(self):
        ctl, model = self.ctl, self.ctl.model
        with self.lock:
            nodes, capacity = ctl.node_status()
            chapters = model.visible_chapters()
            tally = model.chapter_breakdown()
            completed = [run_views.completed_members(chapter) for _, chapter in chapters]
            shown = sum(len(numbers) or 1 for numbers in completed)
            collapsed = sum(len(numbers) for numbers in completed)
            level, health = model.health()
            node_view = run_views.node_views(model, nodes, capacity)
            failures = model.visible_failures()
            return {
                "surface_id": self.surface_id, "kind": self.kind, "version": self.version(),
                "title": model.title, "state": model.state, "running": model.running, "summary": model.summary(),
                "health": {"level": level, "text": health}, "pause_banner": model.pause_banner(),
                "glance": [{"name": name, "value": value, "detail": detail, "level": tile_level}
                           for name, (value, detail, tile_level) in model.glance().items()],
                "books": {"columns": list(run_views.BOOK_COLUMNS),
                          "rows": [{"key": str(row[0]), "book": row[0], "state": row[2],
                                    "cells": _cells(run_views.book_cells(row))} for row in model.book_rows()]},
                "chapters": {"title": run_views.chapters_title(tally), "columns": list(run_views.CHAPTER_COLUMNS),
                             "breakdown": [_cells(line) for line in run_views.breakdown_lines(
                                 tally, shown, model.filter, collapsed, expand_key="Expand", clear_key="Clear")],
                             "collapsed": model.collapse_completed,
                             "rows": [{"key": key, "book": chapter["book"], "chapter": chapter["chapter"],
                                       "state": chapter["state"], "summary": bool(chapter.get("completed")),
                                       "failure": self._chapter_failure_id(chapter),
                                       "cells": _cells(run_views.chapter_cells(chapter, expand_words="Expand"))}
                                      for key, chapter in chapters]},
                "nodes": {"coordinators_title": node_view["coordinators_title"],
                          "coordinators": [{"key": key, "cells": _cells(cells)} for key, cells in node_view["coordinators"]],
                          "work": [{"key": key, "cells": _cells(cells)} for key, cells in node_view["work"]],
                          "slots_title": node_view["slots_title"],
                          "slots": [{"key": key, "cells": _cells(cells)} for key, cells in node_view["slots"]],
                          "summary": _cells(node_view["summary"]),
                          "stages": [{"key": key, "cells": _cells(cells)} for key, cells in run_views.stage_rows(model.sched)]},
                "errors": {"title": f"Errors ({len(model.current_failures())})" if model.current_failures() else "Errors",
                           "columns": list(run_views.ERROR_COLUMNS),
                           "rows": [{"key": str(item["id"]), "id": item["id"], "kind": item["kind"],
                                     "book": item["scope"].get("book"), "chapter": item["scope"].get("chapter"),
                                     "cells": _cells(run_views.failure_cells(model, item, more="open it for the full error"))}
                                    for item in failures]},
                "rejected": {"title": run_views.rejected_title(model), "columns": list(run_views.REJECTED_COLUMNS),
                             "rows": [{"key": run_views.rejection_key(item), "judged": model.take_verdict(item) is not None,
                                       "openable": item.get("review") is not None,
                                       "cells": _cells(run_views.rejected_cells(model, item))}
                                      for item in model.visible_rejections()[:2000]]},
                "idle": model.idle(), "holds": bool(model.holds), "can_add": callable(model.add_book),
                "changes_books": model.changes_books, "stopping": model.stopping,
                "flows": self.flow_rows(ctl), "saved": None,
            }

    def _chapter_failure_id(self, chapter):
        if chapter.get("completed") or chapter["state"] not in ("failed", "blocked", "retrying"):
            return None
        failure = self.ctl.model.chapter_failure(chapter["book"], chapter["chapter"])
        return failure["id"] if failure is not None else None

    def failure(self, failure_id):
        """One failure in full: its words, its passage and attempts, and the repairs that apply."""
        ctl = self.ctl
        with self.lock:
            try:
                item = ctl.model.failure_by_id(int(failure_id))
            except (TypeError, ValueError):
                item = None
            if item is None:
                raise LookupError("That failure is no longer listed")
            if item["kind"] == "book":
                view = ctl.book_failure_view(item["scope"].get("book"))
                if view is None:
                    raise LookupError("This book has no failure now")
                title, text = failure_text(view["item"], view["hint"], view["details"], log_view="Log")
                chapters = [{"id": entry["id"], "chapter": entry["scope"].get("chapter")} for entry in view["chapters"]]
            else:
                view = ctl.failure_view(item)
                title, text = failure_text(item, view["hint"], view["details"], view["summary"], log_view="Log")
                chapters = []
            actions, text = _web_actions(view["actions"], text)
            return {"id": item["id"], "kind": item["kind"], "title": title, "text": text,
                    "book": item["scope"].get("book"), "chapter": item["scope"].get("chapter"),
                    "actions": action_rows(actions), "chapters": chapters}

    def chapter(self, key):
        ctl = self.ctl
        with self.lock:
            chapter = next((item for row_key, item in ctl.model.visible_chapters() if row_key == key), None)
            if chapter is None:
                raise LookupError("That chapter is no longer listed")
            title, lines = ctl.chapter_detail(chapter)
            return {"key": key, "title": title, "lines": lines, "failure": self._chapter_failure_id(chapter)}

    def expand(self, expanded):
        with self.lock:
            self.ctl.model.collapse_completed = not expanded
        self.changed()


def new_surface_id(job_id):
    return f"job-{job_id}-run-{secrets.token_hex(4)}"
