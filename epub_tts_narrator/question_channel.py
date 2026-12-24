"""Questions a command asks a person, whichever front end answers them (stdlib only).

A command running under a front end (the run shell, a web job) asks with a
kind and a plain view instead of opening a screen of its own:

==========  =========================================  ===================================
kind        view                                       answer
==========  =========================================  ===================================
speaker     ``speaker_decisions.passage_view``          ``{"action": …}``
merge,      ``rerun_questions.*_view``                  one letter
gender,
narrator,
joint,
split
findings    ``{"book": name}``; ``live`` is the         ``"save"`` or ``"leave"``
            ``attribution_manual_review.FindingReview``
choice      ``{"title", "help", "filter", "options":   the chosen option's index (an int,
            [{"label", "detail", "disabled"}]}``        or its digits), or None
            (``chapter_range.chapter_view``)
prompt      ``{"text", "question", "choices"}``: the    a typed line, or None (input ended)
            asking thread's printed text
==========  =========================================  ===================================

``question_host(ask)`` installs the front end's ``ask(Question)``; the
terminal's full-screen UI answers through ``tui_questions`` (its screens),
the web worker sends the question to the browser. Without either the caller
asks on its own line prompt, unchanged.

``QuestionChannel`` turns a command's terminal questions (printed text, then
``sys.stdin.readline()``) into ``prompt`` questions: each thread's printed
text is kept apart, so two threads asking at once never mix their context.
When the front end has gone (``end``), a question raises ``HostGone`` in the
asking thread, an interrupt: it is never answered as end of input, so the
answers given so far stay journaled and the next run asks the rest.
"""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

KINDS = ("speaker", "merge", "gender", "narrator", "joint", "split", "findings", "choice", "prompt")
# The rerun questions' screens (rerun_review_tui) by kind.
SCREEN_KINDS = {"MergeScreen": "merge", "GenderScreen": "gender", "NarratorScreen": "narrator",
                "JointLineScreen": "joint", "SplitScreen": "split"}


class HostGone(KeyboardInterrupt):
    """The front end answering this command's questions has gone; the command stops as on Ctrl-C."""


@dataclass
class Question:
    kind: str
    view: Any
    live: Any = None


_HOST = None


@contextmanager
def question_host(ask):
    """While open, ``ask(Question)`` answers every question a command asks (process-wide: commands ask
    from worker threads)."""
    global _HOST
    previous, _HOST = _HOST, ask
    try:
        yield
    finally:
        _HOST = previous


def active_host():
    """The front end's ``ask(Question)``, or None for the line prompt.

    A full-screen UI that only offers ``tui_support.screen_host`` answers on
    the screen ``tui_questions`` gives each kind.
    """
    if _HOST is not None:
        return _HOST
    from .tui_support import active_screen_host
    show = active_screen_host()
    if show is None:
        return None

    def ask(question):
        def make():
            from .tui_questions import screen_for
            return screen_for(question)
        return show(make)
    return ask


def ask(kind, view, live=None, *, default=None):
    """The answer to one question on the open front end; ``default`` when there is none."""
    host = active_host()
    return default if host is None else host(Question(kind, view, live))


ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
_CHOICE = re.compile(r"\[([A-Za-z0-9])\]\s*([^/\[]*?)\s*(?=/|\[|$)")
_YES_NO = re.compile(r"\[(y/N|Y/n|y/n)\]\s*:?\s*$")


def visible(line):
    """What a terminal would show: the text after the last carriage return, without escapes."""
    return ESCAPE.sub("", line.rstrip("\r").rsplit("\r", 1)[-1])


def prompt_choices(question):
    """``[(key, label)]`` from a question like ``[A] apply the new directions / [L] leave it``.

    A yes/no question (``… now? [y/N]``) gets Yes and No, the default first.
    """
    yes_no = _YES_NO.search(question.rstrip())
    if yes_no:
        choices = [("y", "Yes"), ("n", "No")]
        return choices[::-1] if yes_no.group(1) == "y/N" else choices
    text = question.rstrip().rstrip(":").rstrip()
    choices = [(key, label.strip(" :")) for key, label in _CHOICE.findall(text)]
    return choices if len(choices) >= 2 else []


def letter_of(key, choices):
    """The choice a pressed key answers, any case (``[A] …`` answers ``a`` and ``A``), else None."""
    key = (key or "").casefold()
    return next((choice[0] for choice in choices if key and choice[0].casefold() == key), None)


def prompt_view(text, context_lines=400):
    """A ``prompt`` question's view from the text printed before it: the last line is the question."""
    lines = [visible(line) for line in text.split("\n")]
    lines = [line for line in lines if line.strip()][-context_lines:]
    question = lines[-1] if lines else ""
    return {"text": "\n".join(lines), "question": question, "context": "\n".join(lines[:-1]),
            "choices": [list(choice) for choice in prompt_choices(question)]}


class _Output:
    def __init__(self, channel):
        self._channel = channel

    def write(self, text):
        self._channel.printed(str(text))
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return True


class _Input:
    def __init__(self, channel):
        self._channel = channel

    def readline(self, *_):
        answer = self._channel.ask_line()
        # A question closed without an answer ends input, as end-of-file does on a terminal.
        return "" if answer is None else answer + "\n"

    def isatty(self):
        return True


class QuestionChannel:
    """A command's terminal questions as ``prompt`` questions to ``ask(Question)``.

    ``output`` takes what the command prints (from any thread); ``input``'s
    ``readline`` asks the reading thread's printed text as one question.
    ``on_answer(text)`` hears every answer (the run shell logs it).
    """

    CONTEXT_LINES = 400
    LIMIT = 20000

    def __init__(self, ask=None, *, on_answer=None):
        self.ask = ask
        self.on_answer = on_answer
        self.lock = threading.Lock()
        self.pending = {}
        self.gone = False
        self.output = _Output(self)
        self.input = _Input(self)

    def printed(self, text):
        key = threading.get_ident()
        with self.lock:
            # Bounded: long runs print far more than any one question needs.
            self.pending[key] = (self.pending.get(key, "") + text)[-self.LIMIT:]

    def take(self):
        """The calling thread's printed text since its last question, as a ``prompt`` view."""
        with self.lock:
            text = self.pending.pop(threading.get_ident(), "")
        return prompt_view(text, self.CONTEXT_LINES)

    def ask_line(self):
        if self.gone:
            raise HostGone("the front end answering questions has gone")
        view = self.take()
        answer = self.ask(Question("prompt", view)) if self.ask is not None else None
        if self.gone:
            raise HostGone("the front end answering questions has gone")
        if self.on_answer is not None:
            self.on_answer(answer if answer is not None else "(input ended)")
        return answer

    def end(self):
        """The front end has gone: every question asked from now on raises ``HostGone``."""
        self.gone = True
