"""The one place for a loaded speech model in a ``serve`` process, and when it may be given to another.

``serve`` can run Drama 3 and, where they are installed, the local voice
designers (``local_designers``), but this machine has room for one of them at a
time. Each request names its model. Nothing is loaded until it is asked for; the
seat keeps at most one model loaded, unloads it completely before the next loads,
and unloads it by itself once nothing has used it for ``idle_seconds``
(``server.model_idle_seconds``; 0 keeps it). The server goes on running.

**The rule.** A model gives up the seat only when it is not in use. It is in use

* while a request for it is running;
* while a job on it is open: one voice being made, with the seconds between its
  recordings in which their words are checked. A job says itself when it ends;
* for ``idle_seconds`` after a request that is not part of a job, because a
  render or a cast is probably between two of them. After that it is unloaded
  anyway, so this is one number, not two.

A person may have it unloaded sooner (``unload``), whenever nothing is running,
open or waiting: the next request only has to load it again.

Work under way is never cut off. Whoever asks for another model waits in the
order they asked, is told what is in the way, and may give up (``gone``). A
request for the loaded Drama 3 does not wait behind them: it is that render or
cast going on. A new job does: otherwise a long list of voices would keep a
waiting render out. So a render that never pauses keeps a designer waiting, and
both sides can see it: ``status`` is part of ``/health``.

A model that fails to load leaves the seat empty and usable. One that fails to
unload is unloaded again before anything else loads.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
import time

POLL_SECONDS = 0.5   # how often one that waits looks whether its asker is still there


class SeatClosed(RuntimeError):
    """The server is stopping, so nothing more is loaded."""


class InUse(Exception):
    """The model was not unloaded: something is using it, or is about to."""


class AskerGone(Exception):
    """Whoever asked for a model stopped waiting for it."""


class SeatModel:
    """One model the server can run.

    ``key`` tells one loaded model from another (a designer with another
    temperature is another one); ``shared`` ones take several requests at once.
    """

    def __init__(self, name, label, load, unload, *, key=None, shared=False):
        self.name, self.label, self.load, self.unload = name, label, load, unload
        self.key, self.shared = key or name, shared


class _Waiter:
    def __init__(self, model, job, since):
        self.model, self.job, self.since = model, job, since


class ModelSeat:
    def __init__(self, *, idle_seconds, notify=None, clock=time.monotonic):
        self.idle_seconds = idle_seconds
        self._notify = notify or (lambda message: None)
        self._clock = clock
        self._changed = threading.Condition()
        self._loaded = None
        self._leftover = None        # a model whose unloading failed
        self._change = None          # what is loading or unloading, in words
        self._users = 0
        self._jobs = 0               # how many of the users are jobs
        self._free_at = float("-inf")    # when the last use stops counting
        self._unused_since = float("-inf")   # when the last use ended
        self._waiting = []
        self._closed = False
        self._janitor = None

    # Using a model -------------------------------------------------------------

    @contextmanager
    def use(self, model, *, job=False, gone=None, tell=None):
        """``model`` loaded and kept while the body runs.

        ``gone()`` is asked while waiting; ``tell(words)`` is called with what
        is in the way whenever that changes, and to a job when the model starts loading.
        """
        self._enter(model, job, gone or (lambda: False), tell or (lambda words: None))
        try:
            yield
        finally:
            with self._changed:
                self._users -= 1
                self._jobs -= bool(job)
                self._free_at = max(self._free_at, self._clock() + (0 if job else self.idle_seconds))
                self._unused_since = self._clock()
                self._changed.notify_all()

    def _enter(self, model, job, gone, tell):
        with self._changed:
            waiter = _Waiter(model, job, self._clock())
            self._waiting.append(waiter)
        told = None
        try:
            while True:
                if gone():
                    raise AskerGone()
                with self._changed:
                    if self._closed:
                        raise SeatClosed("This speech server is stopping")
                    words = self._in_the_way(waiter)
                    if words is None:
                        self._users += 1
                        self._jobs += bool(job)
                        if self._loaded is not None and self._loaded.key == model.key:
                            return
                        old = self._leftover or self._loaded
                        self._change = self._change_words(old, model)
                        break
                    if words == told:
                        self._changed.wait(POLL_SECONDS)
                        continue
                tell(words)
                told = words
        finally:
            with self._changed:
                self._waiting.remove(waiter)
                self._changed.notify_all()
        self._exchange(old, model, job, gone, tell)

    def _in_the_way(self, waiter):
        """Why ``waiter`` cannot have its model yet, or None when it can (called holding the lock)."""
        model, loaded = waiter.model, self._loaded
        if self._change is not None:
            return self._change + "."
        same = loaded is not None and loaded.key == model.key
        if same and model.shared:
            return None
        first = self._waiting[0]
        if self._users:
            return self._use_words(loaded, model)
        if first is not waiter:
            if first.model.name == model.name:
                return f"Others asked for {model.label} first; this waits its turn."
            return f"{first.model.label} was asked for first; {model.label} waits its turn."
        if not same and loaded is not None and self._clock() < self._free_at:
            return self._use_words(loaded, model)
        return None

    def _use_words(self, loaded, model):
        if self._jobs:
            return f"{loaded.label} is making a voice; {model.label} waits until that voice is done."
        return (f"{loaded.label} is in use (a render, a cast or a preview); {model.label} waits until it has been "
                f"unused for {self.idle_seconds:g} seconds." if self.idle_seconds else
                f"{loaded.label} is in use; {model.label} waits until it is not.")

    @staticmethod
    def _change_words(old, model):
        if old is None:
            return f"{model.label} is loading"
        if model is None:
            return f"{old.label} is being unloaded"
        return f"{old.label} is being unloaded and {model.label} loaded"

    # Changing the model ----------------------------------------------------------

    def _exchange(self, old, model, job, gone, tell):
        """Unload ``old`` and load ``model``; the caller already counts as its user, so nobody else comes in."""
        try:
            with self._changed:
                words = self._change
            self._notify(words + ".")
            if job:
                tell(words + ".")   # a request's own log need not repeat what the server's just said
            self._put_away(old)
            if gone():
                raise AskerGone()
            started = self._clock()
            try:
                model.load()
            except BaseException:
                self._put_away(model)   # whatever of it did load
                raise
            self._notify(f"{model.label} is loaded ({self._clock() - started:.0f}s).")
        except BaseException as error:
            with self._changed:
                self._users -= 1
                self._jobs -= bool(job)
                self._change = None
                self._changed.notify_all()
            if not isinstance(error, AskerGone):
                # The type only: an engine's words may hold what was being read.
                self._notify(f"{model.label} could not be loaded ({type(error).__name__}); no speech model is loaded.")
            raise
        with self._changed:
            self._loaded, self._change = model, None
            if self._janitor is None and self.idle_seconds:
                self._janitor = threading.Thread(target=self._unload_unused, name="serve-model-idle", daemon=True)
                self._janitor.start()
            self._changed.notify_all()

    def _put_away(self, old):
        if old is None:
            return
        with self._changed:
            self._loaded, self._leftover = None, old
        old.unload()
        with self._changed:
            self._leftover = None
            self._free_at = float("-inf")

    def _unload_unused(self):
        """The janitor: a model nothing has used for ``idle_seconds`` gives its memory back."""
        while True:
            with self._changed:
                while True:
                    if self._closed:
                        return
                    if self._loaded is None or self._users or self._change is not None:
                        self._changed.wait()
                        continue
                    left = self._unused_since + self.idle_seconds - self._clock()
                    if left <= 0:
                        break
                    self._changed.wait(min(left, POLL_SECONDS))
                model = self._loaded
                self._change = self._change_words(model, None)
            self._notify(f"{model.label} has not been used for {self.idle_seconds:g} seconds; it is being unloaded.")
            try:
                self._let_go(model)
            except Exception as error:
                self._notify(f"{model.label} could not be unloaded ({type(error).__name__}); it is tried again before "
                             "another model loads.")

    def _let_go(self, model):
        try:
            self._put_away(model)
        finally:
            with self._changed:
                self._change = None
                self._changed.notify_all()

    def unload(self):
        """Unload the model now, because a person asked; its label, or None when none is loaded.

        ``InUse`` when a request runs, a job is open or something waits. The
        seconds after a request do not count here: at worst it loads again.
        """
        with self._changed:
            model = self._leftover or self._loaded
            if self._change is not None:
                raise InUse(self._change + ".")
            if self._users:
                raise InUse(f"{model.label} is " + ("making a voice." if self._jobs else "working on "
                            f"{self._users} request{'s' if self._users != 1 else ''} (a render, a cast or a preview)."))
            if self._waiting:
                raise InUse(f"{self._waiting[0].model.label} was just asked for.")
            if model is None:
                return None
            self._change = self._change_words(model, None)
        self._notify(f"{model.label} is being unloaded, as asked.")
        self._let_go(model)
        return model.label

    # What is happening -------------------------------------------------------------

    def status(self):
        """For ``/health``: the loaded model, whether it is in use, what waits, and the same in ``words``."""
        with self._changed:
            now, loaded = self._clock(), self._loaded
            waiting = [{"model": waiter.model.name, "label": waiter.model.label,
                        "seconds": round(now - waiter.since, 1)} for waiter in self._waiting]
            in_use = bool(self._users) or loaded is not None and now < self._free_at
            if self._change is not None:
                state, words = "switching", self._change
            elif loaded is None:
                state, words = "empty", "no speech model is loaded"
            else:
                state = "loaded"
                words = f"{loaded.label} is loaded" + (
                    ", making a voice" if self._jobs else ", in use" if in_use else ", not in use")
            others = {}
            for item in waiting:
                if loaded is None or item["model"] != loaded.name:
                    others[item["label"]] = max(others.get(item["label"], 0), item["seconds"])
            if others and self._change is None:
                words += "; " + ", ".join(f"{label} has waited {_span(seconds)}" for label, seconds in others.items())
            return {"loaded": loaded.name if loaded is not None else None,
                    "label": loaded.label if loaded is not None else None,
                    "state": state, "in_use": in_use, "waiting": waiting, "words": words}

    # Ending --------------------------------------------------------------------------

    def stop(self):
        """Nobody waits any longer; work under way still finishes."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    @property
    def closed(self):
        return self._closed

    def close(self):
        """Unload whatever is loaded, once nothing uses it."""
        self.stop()
        with self._changed:
            while self._change is not None:
                self._changed.wait(POLL_SECONDS)
            old = self._leftover or self._loaded
        self._put_away(old)


def _span(seconds):
    return f"{seconds:.0f} seconds" if seconds < 90 else f"{seconds / 60:.0f} minutes"
