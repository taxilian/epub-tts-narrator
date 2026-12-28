"""A serial background job queue for terminal UIs (stdlib only, UI-independent).

Interactive screens hand slow work (voice generation, verification, saves that
take a lock) to one worker thread so the screen stays responsive. Jobs run one
at a time in submission order, which also serializes every write the work
makes. A job may instead name a *lane* (``add_lane``): consecutive jobs of one
lane run together, up to the lane's limit, and never beside any other job; the
lane's ``opening`` runs before its first job and ``closing`` after its last, so
the lane can hold a shared resource (a lock, a pool of workers) while it runs.
Lanes added with the same ``group`` may be open together, each running its own
jobs up to its own limit, so one lane's full slots never hold up another's
jobs queued behind them (still never beside ungrouped work).
An *independent* lane instead runs its jobs on workers of its own (one unless
it says more), beside everything else: saves that need not wait for long work.
A job there may name the earlier jobs it must follow (``after``); only those
hold it up, and jobs behind it that need not wait go first.
Each job records its state, timing, and a sanitized error, so a screen
can list failures and retry one while later jobs keep running. A job never
decides anything on a person's behalf: it only runs what was submitted.
"""

from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
import itertools
import json
import threading
import time
from typing import Any, Callable


QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"

_CURRENT = ContextVar("tui_job", default=None)   # (queue, job) of the job this code runs in


class JobCancelled(Exception):
    """A person cancelled the running job while it only waited; it changed nothing."""


def waiting_for(words):
    """The running job waits for something, in plain ``words`` (``None``: it goes on). Outside a job, nothing.

    While it waits it can be cancelled like a queued one: call this again now and
    then, and ``JobCancelled`` is raised here once a person has.
    """
    current = _CURRENT.get()
    if current is None:
        return
    queue, job = current
    with queue._lock:
        cancelled = (job.cancel_asked or queue._closed) and words is not None
        changed = job.waiting != words
        job.waiting = words
        if words is None:
            job.cancel_asked = False
    if cancelled:
        raise JobCancelled("Cancelled while it waited")
    if changed:
        queue._changed(job)


@dataclass
class Job:
    """One unit of background work and its outcome."""

    job_id: int
    label: str
    run: Callable[[], Any]
    scope: dict = field(default_factory=dict)
    state: str = QUEUED
    submitted: float = 0.0
    started: float | None = None
    finished: float | None = None
    result: Any = None
    error: str | None = None
    error_type: str | None = None
    retry_of: int | None = None
    lane: str | None = None
    after: Callable[[Any], bool] | None = None   # which earlier unfinished jobs it follows (independent lanes)
    waiting: str | None = None    # what a running job waits for (``waiting_for``)
    cancel_asked: bool = False
    announced: bool = False       # its start is in the log (``LoggedJobs``)

    @property
    def active(self):
        return self.state in (QUEUED, RUNNING)

    def elapsed(self, now):
        if self.started is None:
            return 0.0
        return (self.finished if self.finished is not None else now) - self.started


class JobQueue:
    """Run submitted jobs one at a time on a daemon worker thread.

    ``on_change(job)`` is called from the worker thread (and from the
    submitting thread for queue changes) after every state change; UI code
    must marshal it onto its own thread. ``describe_error`` turns an exception
    into display text, so callers can strip secrets before anything is shown.
    """

    def __init__(self, *, on_change=None, describe_error=None, clock=time.monotonic, history=200):
        self._on_change = on_change or (lambda job: None)
        self._describe = describe_error or (lambda error: str(error) or type(error).__name__)
        self._clock = clock
        self._ids = itertools.count(1)
        self._lock = threading.Condition()
        self._pending: deque[Job] = deque()
        self._jobs: dict[int, Job] = {}
        self._order: deque[int] = deque()
        self._history = history
        self._closed = False
        self._thread = None
        self._lanes = {}
        self._open_lanes = set()  # lanes whose ``opening`` ran and whose ``closing`` has not
        self._lane_running = {}  # lane -> its jobs running now
        self._side = {}  # independent lane -> its own pending jobs
        self._side_threads = {}  # independent lane -> how many workers it has now
        self._side_limits = {}

    def add_independent_lane(self, name, limit=1):
        """Let jobs submitted with ``lane=name`` run on their own workers, up to ``limit`` at once, in order,
        never waiting for other jobs but the earlier ones they name (``submit``'s ``after``)."""
        with self._lock:
            self._side.setdefault(name, deque())
            self._side_limits[name] = limit

    def add_lane(self, name, limit, *, opening=None, closing=None, group=None):
        """Let jobs submitted with ``lane=name`` run up to ``limit`` at once.

        ``opening()`` runs on the queue's worker before the lane's first job of
        a run of consecutive lane jobs, and ``closing()`` after the last one
        finishes. A failed ``opening`` fails the job waiting to start, and a
        failed ``closing`` is recorded as a failed job of its own. Lanes of one
        ``group`` count as consecutive with each other: queued jobs of any of
        them run beside each other, each lane up to its own ``limit``.
        """
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("A lane needs a limit of at least 1")
        with self._lock:
            self._lanes[name] = (limit, opening or (lambda: None), closing or (lambda: None), group)
            self._lane_running.setdefault(name, 0)

    def submit(self, label, run, *, scope=None, retry_of=None, lane=None, after=None):
        """``after(job)``: whether this job must wait for that earlier queued or running one (independent lanes only,
        since other jobs keep their order anyway)."""
        if after is not None and lane not in self._side:
            raise ValueError("Only a job on an independent lane can name the jobs it follows")
        if lane is not None and lane not in self._lanes and lane not in self._side:
            raise ValueError(f"Unknown job lane: {lane}")
        job = Job(next(self._ids), label, run, dict(scope or {}), submitted=self._clock(), retry_of=retry_of,
                  lane=lane, after=after)
        with self._lock:
            if self._closed:
                raise RuntimeError("The job queue is closed")
            self._jobs[job.job_id] = job
            self._order.append(job.job_id)
            self._trim()
            if lane in self._side:
                self._side[lane].append(job)
                if self._side_threads.get(lane, 0) < self._side_limits[lane]:
                    self._side_threads[lane] = self._side_threads.get(lane, 0) + 1
                    threading.Thread(target=self._side_work, args=(lane,), name=f"tui-jobs-{lane}",
                                     daemon=True).start()
                self._lock.notify_all()
                pending_main = False
            else:
                self._pending.append(job)
                pending_main = True
            if pending_main and self._thread is None:
                self._thread = threading.Thread(target=self._work, name="tui-jobs", daemon=True)
                self._thread.start()
            self._lock.notify_all()
        self._changed(job)
        return job

    def retry(self, job_id):
        """Submit a failed or cancelled job's work again as a new job."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.state not in (FAILED, CANCELLED) or job.run is None:
            raise ValueError("Only a failed or cancelled job can be retried")
        return self.submit(job.label, job.run, scope=job.scope, retry_of=job.job_id, lane=job.lane,
                           after=job.after)

    def cancel_queued(self, predicate=lambda job: True):
        """Cancel jobs that have not started; a running job always finishes."""
        cancelled = []
        with self._lock:
            for pending in (self._pending, *self._side.values()):
                for job in list(pending):
                    if predicate(job):
                        pending.remove(job)
                        job.state, job.finished = CANCELLED, self._clock()
                        cancelled.append(job)
            self._lock.notify_all()  # what waited for a cancelled job goes on
        for job in cancelled:
            self._changed(job)
        return cancelled

    def cancel_waiting(self, predicate=lambda job: True):
        """Cancel running jobs that only wait for something (``waiting_for``); each ends within a moment."""
        with self._lock:
            waiting = [job for job in self._jobs.values() if job.state == RUNNING and job.waiting and predicate(job)]
            for job in waiting:
                job.cancel_asked = True
        return waiting

    def jobs(self):
        """Snapshot of known jobs, oldest first (finished ones beyond history dropped)."""
        with self._lock:
            return [self._jobs[job_id] for job_id in self._order]

    def running(self):
        with self._lock:
            return next((self._jobs[job_id] for job_id in self._order
                         if self._jobs[job_id].state == RUNNING), None)

    def active_scopes(self, key):
        """``{value: state}`` for queued/running jobs' ``scope[key]`` (running wins)."""
        result = {}
        with self._lock:
            for job_id in self._order:
                job = self._jobs[job_id]
                if job.active:
                    for value in _scope_values(job.scope.get(key)):
                        if result.get(value) != RUNNING:
                            result[value] = job.state
        return result

    def failures(self):
        """Failed jobs not yet superseded by a later retry of the same work."""
        jobs = self.jobs()
        retried = {job.retry_of for job in jobs if job.retry_of is not None}
        return [job for job in jobs if job.state == FAILED and job.job_id not in retried]

    def wait_idle(self, timeout=None):
        """Block until nothing is queued or running (for tests and orderly exit)."""
        deadline = None if timeout is None else self._clock() + timeout
        with self._lock:
            while (self._pending or self._open_lanes or any(self._side.values())
                   or any(self._jobs[job_id].state == RUNNING for job_id in self._order)):
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return False
                self._lock.wait(remaining)
            return True

    def close(self):
        """Cancel queued jobs, and running ones that only wait, and stop accepting new ones; a running job finishes."""
        self.cancel_queued()
        self.cancel_waiting()
        with self._lock:
            self._closed = True
            self._lock.notify_all()

    def _trim(self):
        while len(self._order) > self._history:
            oldest = self._jobs[self._order[0]]
            if oldest.active:
                return
            self._order.popleft()
            del self._jobs[oldest.job_id]

    def _changed(self, job):
        try:
            self._on_change(job)
        except Exception:
            # A closing screen must not stop the work or lose its outcome.
            pass

    def _work(self):
        while True:
            with self._lock:
                action, job = self._next()
                if action == "stop":
                    return
                if action in ("run", "lane"):
                    self._pending.remove(job)
                    job.state, job.started = RUNNING, self._clock()
                    if action == "lane":
                        self._lane_running[job.lane] += 1
            if action == "open":
                self._open(job)
            elif action == "close":
                self._close_lane(job)
            elif action == "lane":
                self._changed(job)
                threading.Thread(target=self._run_lane_job, args=(job,), name=f"tui-jobs-{job.lane}",
                                 daemon=True).start()
            else:
                self._changed(job)
                if not self._execute(job):
                    # Interruption and exit still stop the worker after recording;
                    # a later submission starts a fresh worker.
                    with self._lock:
                        self._thread = None
                    return

    def _beside(self, lane, other):
        """Whether ``other``'s jobs may run while ``lane`` is open."""
        if lane == other:
            return True
        group = self._lanes[lane][3]
        return group is not None and other is not None and other in self._lanes and self._lanes[other][3] == group

    def _next(self):
        """What the worker does next (called holding the lock): wait until there is something.

        While lanes are open, the queued jobs that may run beside them are the
        leading run of jobs in their lanes' group; each lane's first job there
        starts when its lane has a free slot, so a full lane never blocks
        another lane's jobs queued behind its own. A lane closes once it has
        nothing running and no job in that leading run.
        """
        while True:
            head = self._pending[0] if self._pending else None
            if self._open_lanes:
                anchor = next(iter(self._open_lanes))
                seen = set()
                for job in self._pending:
                    if job.lane is None or not self._beside(anchor, job.lane):
                        break
                    if job.lane in seen:
                        continue
                    seen.add(job.lane)
                    if job.lane not in self._open_lanes:
                        return "open", job
                    if self._lane_running[job.lane] < self._lanes[job.lane][0]:
                        return "lane", job
                idle = next((lane for lane in self._open_lanes
                             if lane not in seen and not self._lane_running[lane]), None)
                if idle is not None:
                    return "close", idle
                self._lock.wait()
                continue
            if head is None:
                if self._closed:
                    return "stop", None
                self._lock.wait()
                continue
            if head.lane is None:
                return "run", head
            return "open", head

    def _open(self, job):
        opening = self._lanes[job.lane][1]
        try:
            opening()
        except BaseException as error:  # noqa: BLE001 - the waiting job carries the failure
            with self._lock:
                if job in self._pending:
                    self._pending.remove(job)
                job.started = job.started or self._clock()
                job.state, job.finished = FAILED, self._clock()
                job.error, job.error_type = self._describe(error), type(error).__name__
                self._lock.notify_all()
            self._changed(job)
            return
        with self._lock:
            self._open_lanes.add(job.lane)
            self._lock.notify_all()

    def _close_lane(self, name):
        try:
            self._lanes[name][2]()
        except BaseException as error:  # noqa: BLE001 - recorded as its own failed job
            now = self._clock()
            failed = Job(next(self._ids), f"Finish {name}", None, submitted=now, state=FAILED, started=now,
                         finished=now, error=self._describe(error), error_type=type(error).__name__)
            with self._lock:
                self._jobs[failed.job_id] = failed
                self._order.append(failed.job_id)
                self._trim()
            self._changed(failed)
        with self._lock:
            self._open_lanes.discard(name)
            self._lock.notify_all()

    def _side_work(self, lane):
        while True:
            with self._lock:
                job = self._side_next(lane)
                while job is None:
                    if self._closed and not self._side[lane]:
                        self._side_threads[lane] -= 1
                        return
                    self._lock.wait()
                    job = self._side_next(lane)
                self._side[lane].remove(job)
                job.state, job.started = RUNNING, self._clock()
            self._changed(job)
            if not self._execute(job):
                with self._lock:
                    self._side_threads[lane] -= 1
                return

    def _side_next(self, lane):
        """The lane's first job that waits for no earlier one (called holding the lock), or None."""
        return next((job for job in self._side[lane] if not self._follows(job)), None)

    def _follows(self, job):
        """The earlier queued and running jobs ``job`` waits for (called holding the lock)."""
        if job.after is None:
            return []
        return [other for other in self._jobs.values()
                if other.job_id < job.job_id and other.active and job.after(other)]

    def followed(self, job):
        """The earlier jobs a queued ``job`` waits for now, oldest first."""
        with self._lock:
            return self._follows(job) if job.state == QUEUED else []

    def _run_lane_job(self, job):
        try:
            self._execute(job)
        finally:
            with self._lock:
                self._lane_running[job.lane] -= 1
                self._lock.notify_all()

    def _execute(self, job):
        """Run one job and record its outcome; False when it was interrupted."""
        token = _CURRENT.set((self, job))
        try:
            result = job.run()
        except JobCancelled:
            with self._lock:
                job.state, job.finished, job.waiting = CANCELLED, self._clock(), None
                self._lock.notify_all()
            self._changed(job)
            return True
        except BaseException as error:  # noqa: BLE001 - every outcome is recorded
            with self._lock:
                job.state, job.finished, job.waiting = FAILED, self._clock(), None
                job.error, job.error_type = self._describe(error), type(error).__name__
                self._lock.notify_all()
            self._changed(job)
            return isinstance(error, Exception)
        finally:
            _CURRENT.reset(token)
        with self._lock:
            job.state, job.finished, job.result, job.waiting = DONE, self._clock(), result, None
            self._lock.notify_all()
        self._changed(job)
        return True


class LoggedJobs:
    """The shared part of a full-screen controller (cast, accents): a bounded log and logged background jobs.

    ``messages`` holds ``(time, severity, text)`` records for
    ``tui_widgets.MessageLog``; ``jobs`` is a ``JobQueue`` whose jobs are
    logged as they start, fail, finish or are cancelled. Every change calls
    ``on_change`` (from any thread; the screen redraws on its own thread).
    ``_job_finished(job)`` lets a controller count what a finished job changed,
    ``_job_failed(job)`` act on a failure once it is logged. The log gives a
    failure's reason on one line (``error_headline``); the job keeps it whole.
    """

    def _start_log(self, *, jobs=None, on_change=None, clock=time.monotonic, describe_error=None):
        self._on_change = on_change or (lambda: None)
        self._clock = clock
        self.messages = deque(maxlen=500)
        self.jobs = jobs or JobQueue(on_change=self._job_changed, describe_error=describe_error, clock=clock)

    def log(self, text, severity="info"):
        from .speaker_decisions import _display
        self.messages.append((self._clock(), severity, _display(text)))
        self._on_change()

    def busy(self):
        """Whether any job is queued or running."""
        return any(job.active for job in self.jobs.jobs())

    def _job_finished(self, job):
        pass

    def _job_failed(self, job):
        pass

    def _job_changed(self, job):
        if job.state == RUNNING:
            if job.announced:
                if job.waiting:
                    self.log(f"Waiting: {job.label}: {job.waiting}")
                else:
                    self._on_change()
                return
            job.announced = True
            self.log("Started: " + job.label)
        elif job.state == FAILED:
            self.log(f"Failed: {job.label}: {error_headline(job.error) or job.error_type}", "error")
            self._job_failed(job)
        elif job.state == DONE:
            self._job_finished(job)
            self.log("Done: " + job.label)
        elif job.state == CANCELLED:
            self.log("Cancelled: " + job.label, "warning")
        else:
            self._on_change()


def described(error):
    """An error as a person reads it, on one safe line: its message, or its kind when the kind tells more."""
    from .speaker_decisions import _display
    text = " ".join(_display(error).split())
    return text if isinstance(error, (ValueError, RuntimeError, OSError)) and text else (
        f"{type(error).__name__}: {text}" if text else type(error).__name__)


# What a take loop's error says after "failed after N attempts. Inspect FOLDER": the reason itself.
_CAUSES = ("\nLast error: ", "\nLast take rejected: ")


def error_headline(error, limit=None):
    """Why something failed, on one line: the last cause an error names, with a provider's own message.

    A take loop's error opens with how many attempts failed and where they are
    saved, and a provider's with the HTTP status and a JSON body; what a person
    needs is after both. The whole error stays with the job.
    """
    text = str(error or "").strip()
    for marker in _CAUSES:
        text = text.rpartition(marker)[2]
    lines = text.splitlines()
    if not lines:
        return ""
    said = _provider_message(text)
    headline = " ".join(lines[0].split())
    if said and said not in headline:
        headline = f"{headline.rstrip(':. ')}: {said}"
    return headline if limit is None or len(headline) <= limit else headline[:limit - 1] + "…"


def _provider_message(text):
    """The message inside an error's JSON body (``{"error": {"message": …}}``, ``{"detail": …}``), or ''."""
    start = text.find("{")
    if start < 0:
        return ""
    try:
        body, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return ""
    for key in ("error", "detail"):
        body = body.get(key, body) if isinstance(body, dict) else body
    said = body.get("message") if isinstance(body, dict) else body
    return " ".join(said.split()) if isinstance(said, str) else ""


def _scope_values(value):
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(value)
    return (value,)
