"""One command run under a front end (the run shell, a web job worker); stdlib only.

``RunHost(spec)`` owns what both front ends set up around a command: the
event bus and the ``RunModel`` it feeds, the ``QuestionChannel`` its terminal
questions go through, and (``active``) the process-wide hooks that send a
command's output, boards, prompts and questions to the front end instead of
the terminal. ``run`` runs the command on a non-main thread, as
``RenderInterrupts`` needs, and ``finish`` records its end in the model the
way the run shell does.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from contextlib import ExitStack, contextmanager

from .question_channel import QuestionChannel, question_host, visible
from .run_events import EventBus
from .run_shell_model import RunModel


@contextmanager
def raise_interrupts():
    """Default stop for commands without safe stop boundaries: Ctrl-C as ``KeyboardInterrupt``.

    Yields a ``request`` callable that raises ``KeyboardInterrupt`` in the
    command's thread at its next Python instruction, as Ctrl-C would in the
    line interface (blocking calls finish first).
    """
    thread_id = threading.get_ident()

    def request():
        # Requests waiting for a lost connection give up at once, so the command's workers let it stop.
        from .provider import stop_connection_waits
        stop_connection_waits()
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), ctypes.py_object(KeyboardInterrupt))
    yield request


class LineWriter:
    """A text stream that hands each complete line to ``deliver(line)`` in the writing thread.

    ``tee`` also gets every write (a ``QuestionChannel``'s output, so a
    question's printed context reaches the question); ``tty`` is what
    ``isatty`` reports, for commands that ask only on a terminal.
    """

    def __init__(self, deliver, *, tty=False, tee=None):
        self._deliver = deliver
        self._partial = {}
        self._lock = threading.Lock()
        self._tty = tty
        self._tee = tee
        self.encoding = "utf-8"

    def write(self, text):
        if self._tee is not None:
            self._tee.write(text)
        key = threading.get_ident()
        with self._lock:
            pending = self._partial.pop(key, "") + str(text)
            *lines, rest = pending.split("\n")
            if rest:
                self._partial[key] = rest
        for line in lines:
            line = visible(line)
            if line.strip():
                self._deliver(line)
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return self._tty


class RunHost:
    """``spec`` (``shell_spec.ShellSpec``); ``channel`` the question channel (default: one answering through
    ``ask``). Every answer is logged as ``> answer``."""

    def __init__(self, spec, *, channel=None, ask=None, keys=None):
        self.spec = spec
        self.bus = EventBus()
        self.model = RunModel(spec.title, exit_meanings=spec.exit_meanings, keys=keys)
        self.bus.subscribe(self.model.on_event)
        self.channel = channel or QuestionChannel(ask, on_answer=self.answered)

    def answered(self, answer):
        self.bus.log("> " + (answer or "(no answer)"))

    @contextmanager
    def active(self, *, ask=None, screen=None, stdin=None, capture=False):
        """The front end's hooks while it is open.

        ``ask``: answers ``question_channel`` questions (the web); ``screen``:
        a ``tui_support.screen_host`` show (the terminal's Textual screens).
        ``stdin`` (default: the spec's ``interactive_input``) sends
        ``sys.stdin`` to the channel. ``capture`` sends ``sys.stdout`` and
        ``sys.stderr`` lines to the bus (the run shell's app does its own).
        """
        from .renderer.progress import shell_board
        from .run_events import set_active_bus
        from .tui_support import prompt_streams, screen_host
        stdin = self.spec.interactive_input if stdin is None else stdin
        previous = set_active_bus(self.bus), sys.stdin, sys.stdout, sys.stderr
        try:
            if stdin:
                sys.stdin = self.channel.input
            if capture:
                tee = self.channel.output if stdin else None
                sys.stdout = LineWriter(self.bus.log, tty=stdin, tee=tee)
                sys.stderr = LineWriter(self.bus.log, tee=tee)
            with ExitStack() as stack:
                stack.enter_context(shell_board(self.bus))
                stack.enter_context(prompt_streams(self.channel.input, self.channel.output))
                if screen is not None:
                    stack.enter_context(screen_host(screen))
                if ask is not None:
                    stack.enter_context(question_host(ask))
                yield self
        finally:
            set_active_bus(previous[0])
            sys.stdin, sys.stdout, sys.stderr = previous[1:]

    def run(self, command, *, interrupt_scope, started=None):
        """Run ``command()`` on its own thread under ``interrupt_scope``; ``(result, raised)`` once it ends.

        ``started(request)`` hears the scope's stop request (None once it ended).
        """
        outcome = {"result": None, "raised": None}

        def body():
            try:
                with interrupt_scope() as request:
                    if started is not None:
                        started(request)
                    outcome["result"] = command()
            except BaseException as error:  # noqa: BLE001 - handed back to the caller
                outcome["raised"] = error
            finally:
                if started is not None:
                    started(None)
        thread = threading.Thread(target=body, name="run-host-command", daemon=True)
        thread.start()
        thread.join()
        return outcome["result"], outcome["raised"]

    def finish(self, result, raised):
        """Record the command's end in the model; the exit status it ends with."""
        interrupted = isinstance(raised, KeyboardInterrupt) or result == 130
        error = None if raised is None or interrupted else f"{type(raised).__name__}: {raised}"
        if error:
            self.bus.log(error, severity="error")
        status = 130 if interrupted else (result if raised is None else 1)
        self.model.finish(status, error, interrupted=interrupted)
        return status if isinstance(status, int) else 0 if status is None else 1
