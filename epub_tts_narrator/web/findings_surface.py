"""verify-attribution's findings on the web: a surface hosted inside the job's worker (stdlib).

The same decisions as the terminal's ``FindingsScreen``: ``finding_flows``
over the command's ``FindingReview``. The ``save`` and ``quit`` flows end the
review (``on_decided("save"|"leave")``); the command then publishes, as it
does on the terminal.
"""

from __future__ import annotations

from contextlib import contextmanager

from .. import finding_flows, ui_flows
from .flows import ending_result, speaker_shape
from .surfaces import Surface


class FindingsSurface(Surface):
    kind = "findings"
    flows = finding_flows.FLOWS

    def __init__(self, surface_id, epoch, review, *, book="", on_decided=None):
        super().__init__(surface_id, epoch)
        self.review, self.book, self.on_decided = review, book, on_decided

    @contextmanager
    def focused(self, target):
        index = (target or {}).get("index", 0)
        if not isinstance(index, int) or not 0 <= index < max(1, len(self.review.found)):
            raise LookupError("No such finding")
        with self.lock:
            yield self.review

    def flow_arguments(self, spec, model, target):
        return (model, (target or {}).get("index", 0))

    def result(self, flow_id, ending, value):
        if isinstance(ending, ui_flows.Done) and ending.value in {"save", "leave"} and self.on_decided:
            self.on_decided(ending.value)
        return ending_result(ending, None)

    def snapshot(self):
        review = self.review
        with self.lock:
            rows = []
            for index, finding in enumerate(review.found):
                segment_id = review.segment_id(index)
                status = review.status(index)
                rows.append({"index": index, "status": status, "mark": finding_flows.MARKS[status],
                             "text": finding["text"][:160], "review_only": bool(finding["review_only"]),
                             "saved": finding_flows.speakers_of(review.originals[segment_id]),
                             "proposed": finding_flows.speakers_of(review.proposals[segment_id])})
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(),
                    "heading": finding_flows.heading(review, self.book), "book": self.book,
                    "names": dict(review.names), "statuses": dict(finding_flows.STATUS), "rows": rows,
                    "flows": self.flow_rows(review)}

    def finding(self, index):
        """One finding's detail and its story (the speaker dialog's view and colours)."""
        with self.focused({"index": index}) as review:
            view = finding_flows.finding_view(review, index)
            shape = speaker_shape(view, ())
            return {"index": index, "detail": finding_flows.finding_detail(review, index),
                    "view": view, "colours": shape["colours"]}
