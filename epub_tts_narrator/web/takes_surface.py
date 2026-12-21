"""One passage's takes for the web page: ``TakeReview`` with the shared take view and flows (stdlib).

Opened by the review's ``takes`` flow (``ui_flows.Open("takes")``). Its own flows mark a take
(``take_flows.mark``) or choose one to use (``take_flows.use``), whose choice answers the flow that
opened it. Audio plays in the browser through audio tokens.
"""

from __future__ import annotations

from contextlib import contextmanager

from .. import take_flows, ui_flows
from ..ui_flows import FlowSpec, registry
from .flows import ending_result
from .surfaces import Surface


def _row(surface, attempt):
    for row in surface.rows():
        if row["attempt"] == attempt:
            return row
    raise LookupError("No such take")


def _mark(surface, target):
    row = _row(surface, target.get("attempt"))
    verdict = target.get("verdict")
    if verdict not in {"good", "bad", "truncated", None}:
        raise ValueError("Choose good, bad, truncated or no mark")
    return take_flows.mark(surface.review, row, verdict, name=f"Take {row['attempt']}", retired=surface.retired_words(row))


def _use(surface, target):
    return take_flows.use(_row(surface, target.get("attempt")))


TAKE_FLOWS = registry(
    FlowSpec("mark", "Mark", _mark, scope="take", help=take_flows.MARK_HELP),
    FlowSpec("use", "Use this take", _use, scope="take",
             help="Use this take for the passage; its chapter is rebuilt from its verified clips with it"),
)


class TakesSurface(Surface):
    kind = "takes"
    flows = TAKE_FLOWS

    def __init__(self, surface_id, epoch, *, review, retired, title, audio, safe, opener=None, lanes=None):
        super().__init__(surface_id, epoch)
        self.review, self.retired, self.title = review, retired, title
        self.audio, self.safe = audio, safe
        self.opener = opener              # (FlowSessions, the opening WebFlow): its Open question takes our choice
        self.lanes = lanes
        self._rows = None

    def rows(self):
        if self._rows is None:
            self._rows = self.review.takes()
        return self._rows

    def retired_words(self, row):
        return (lambda: self.retired(row["attempt"])) if callable(self.retired) else None

    def snapshot(self) -> dict:
        with self.lock:
            self._rows = None
            view = take_flows.takes_view(self.rows())
            for shown, row in zip(view["rows"], self.rows()):
                shown["audio"] = self.audio.url(row["audio_path"]) if row.get("audio_path") else None
            return {"surface_id": self.surface_id, "title": self.title, **view, "help": take_flows.MARK_HELP,
                    "version": self.version()}

    @contextmanager
    def focused(self, target):
        with self.lock:
            yield self

    def flow_arguments(self, spec, model, target):
        return (self, target or {})

    def result(self, flow_id, ending, value):
        if isinstance(ending, ui_flows.Run) and isinstance(value, dict):
            return {**ending_result(ending, value.get("ok")), "notice": value.get("message", "")}
        return ending_result(ending, value)

    def changed(self):
        self._rows = None
        super().changed()

    def result_of_open(self, answer):
        """The opener's answer when the page answers the Open question directly: a usable take."""
        if not isinstance(answer, dict) or type(answer.get("attempt")) is not int:
            raise ValueError("Choose a take")
        row = _row(self, answer["attempt"])
        if not row["eligible"] or row["accepted"]:
            raise ValueError(f"Take {row['attempt']} cannot be used")
        return {"attempt": row["attempt"], "learn": bool(answer.get("learn")) and bool(row.get("learnable"))}

    result_for_opener = result_of_open
