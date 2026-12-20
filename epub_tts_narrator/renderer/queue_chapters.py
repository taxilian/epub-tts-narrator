"""One bounded, book-ordered chapter coordinator pool for a render queue.

Each chapter unit runs in a copy of its submitting book's context, so a stop
scoped to one book (a person cancelling it) reaches that book's chapters only.

Only a stop (``KeyboardInterrupt``: a person's stop or a book's cancel) closes
a book's admission. Any other error a unit raises is handed to that book's
``on_error`` the moment it happens and the book's remaining units still run;
it is raised again only once every unit of the book has finished.
"""

from __future__ import annotations

from concurrent.futures import Future
from contextvars import copy_context
import heapq
from itertools import count
from threading import Condition, Thread


class QueueChapterCoordinators:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Queue chapter capacity must be a positive integer")
        self.capacity = capacity
        self._condition = Condition()
        self._pending = []
        self._sequence = count()
        self._closed = False
        self._threads = [Thread(target=self._work, name=f"queue-chapter-{index + 1}")
                         for index in range(capacity)]
        for thread in self._threads:
            thread.start()

    def run(self, units, admission, *, priority, on_submitted=None, on_error=None):
        futures = []
        with self._condition:
            if self._closed:
                raise RuntimeError("Queue chapter coordinators are closed")
            for index, unit in enumerate(units):
                future = Future()
                futures.append(future)
                heapq.heappush(self._pending, (priority, index, next(self._sequence),
                                              unit, admission, on_error, future, copy_context()))
            if on_submitted is not None:
                on_submitted()
            self._condition.notify_all()
        results = [None] * len(futures)
        failure = None
        for index, future in enumerate(futures):
            try:
                results[index] = future.result()
            except BaseException as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure
        return results

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._closed)
                if not self._pending:
                    return
                _, index, _, unit, admission, on_error, future, context = heapq.heappop(self._pending)
            try:
                admission.enter()
                result = context.run(unit, index)
            except Exception as error:  # this unit's own failure: shown now, the others still run
                from .render_chapter_flow import report_unit_error
                context.run(report_unit_error, on_error, index, error)
                future.set_exception(error)
            except BaseException as error:  # a stop: no further unit of this book starts
                admission.fail(error)
                future.set_exception(error)
            else:
                future.set_result(result)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for thread in self._threads:
            thread.join()
