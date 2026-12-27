"""Full-screen questions the ``analyze BOOK`` rerun reviews ask inside the run shell.

Each screen draws a ``rerun_questions`` view and dismisses with the letter
the line prompt takes, so the answer goes through the review's own code:

* ``MergeScreen`` — the cast review's "are these the same character?":
  both entries side by side, what merging does; [M] merge / [K] keep apart /
  [L] decide later, ``d`` shows the full plan with its IDs.
* ``GenderScreen`` — the gender check's old and new description for a
  character whose voice exists: [F] use the new one / [L] keep the old one.
* ``NarratorScreen`` — the narrator check's changes of voice, each with its
  old and new voice: [A] use the new / [L] keep the old / [K] keep and stop checking.
* ``SplitScreen`` — the character split's "are some of these lines someone
  else's?": the lines that would move and where: [S] split / [K] keep / [L] later.
* ``JointLineScreen`` — the joint-line check's "do they say this together?"
  for a line a person gave to one speaker: [J] together / [K] keep / [L] later.

Escape answers like the end of input on a terminal: decide later / leave.
Nothing here changes the book.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Label, Static

from .rerun_questions import CHOICES as QUESTION_CHOICES, HELP, LATER, question_blocks
from .tui_widgets import BASE_CSS, ChoiceRow, Dialog


QUESTION_CSS = BASE_CSS + """
QuestionScreen { align: center middle; }
.question { width: 90%; max-width: 150; height: auto; max-height: 95%; }
.question-body { height: auto; max-height: 60vh; }
.question-why { color: $text-muted; margin-bottom: 1; }
.question-summary { text-style: bold; margin-top: 1; }
.question-note { color: $text-muted; }
.question-box { border: round $primary-background; padding: 0 1; height: auto; }
.question-cards { height: auto; }
.question-card { width: 1fr; height: auto; border: round $primary-background; padding: 0 1; }
.question-details { display: none; border: round $primary-background; padding: 0 1; margin-top: 1; }
.question-details.shown { display: block; }
"""


class QuestionScreen(Dialog):
    """A question with lettered answers: each letter (or its button) answers at once, Escape answers ``later``.

    Subclasses set ``CHOICES`` (``[(letter, label, variant)]``) and yield their
    content from ``body``; each letter, either case, is bound for them (before
    the vim keys are, so a choice's letter is never taken for moving), with the
    buttons drawn by the shared ``tui_widgets.ChoiceRow``.
    """

    DEFAULT_CSS = QUESTION_CSS
    BINDINGS = [Binding("escape", "later", "Later", show=False, priority=True)]
    CHOICES = ()
    LATER = "l"
    HELP = ""
    ESCAPE = "Escape decides later"

    def __init_subclass__(cls, **kwargs):
        if "CHOICES" in cls.__dict__:
            taken = {key for binding in cls.__dict__.get("BINDINGS", []) for key in binding.key.split(",")}
            cls.BINDINGS = [*cls.__dict__.get("BINDINGS", []), *(
                Binding(f"{letter},{letter.upper()}", "later" if letter == cls.LATER else f"choose('{letter}')",
                        label, priority=True)
                for letter, label, _ in cls.CHOICES if letter not in taken)]
        super().__init_subclass__(**kwargs)

    def __init__(self, view):
        super().__init__()
        self.view = view

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog question"):
            yield Label(Text(self.view["title"]), classes="dialog-title")
            with VerticalScroll(classes="question-body"):
                yield from self.body()
            yield ChoiceRow(self.CHOICES)
            yield Static(Text("Press a letter (or its button) to answer · " + (self.HELP + " · " if self.HELP else "")
                              + self.ESCAPE), classes="dialog-help")

    def body(self):  # pragma: no cover - overridden
        return []

    def on_mount(self):
        self.query_one(ChoiceRow).focus_first()

    def action_choose(self, letter):
        self.dismiss(letter)

    def action_later(self):
        self.dismiss(self.LATER)



_EMPHASIS = {"": "", "bold": "bold", "quiet": "dim", "italic": "dim italic", "warn": "yellow"}
_BLOCK_CLASSES = {"why": "question-why", "summary": "question-summary", "note": "question-note", "box": "question-box",
                  "plain": "", "details": "question-details"}


def _text(block):
    text = Text()
    for part, emphasis in block["parts"]:
        text.append(part, style=_EMPHASIS[emphasis])
    return text


def draw_blocks(blocks):
    """The widgets for ``rerun_questions.question_blocks``."""
    for block in blocks:
        if block["style"] == "cards":
            with Horizontal(classes="question-cards"):
                for card in block["cards"]:
                    yield Static(Text("\n").join(_text(item) for item in card), classes="question-card")
        else:
            yield Static(_text(block), classes=_BLOCK_CLASSES[block["style"]])


class _KindScreen(QuestionScreen):
    KIND = ""

    def __init_subclass__(cls, **kwargs):
        if cls.KIND:
            cls.CHOICES = QUESTION_CHOICES[cls.KIND]
            cls.ESCAPE = LATER[cls.KIND][1]
            cls.HELP = HELP.get(cls.KIND, "")
        super().__init_subclass__(**kwargs)

    def body(self):
        yield from draw_blocks(question_blocks(self.KIND, self.view))


class MergeScreen(_KindScreen):
    """Two cast entries the review thinks are one person: merge, keep apart, or decide later."""

    KIND = "merge"
    BINDINGS = [Binding("d", "details", "Details", priority=True)]

    def action_details(self):
        details = self.query_one(".question-details", Static)
        details.toggle_class("shown")
        if details.has_class("shown"):
            self.call_after_refresh(details.scroll_visible, animate=False)


class GenderScreen(_KindScreen):
    """A character whose voice description gives the wrong gender: fix the description, or leave it."""

    KIND = "gender"


class NarratorScreen(_KindScreen):
    """Who reads each part of the narration: apply these narrators, leave the narration as it is for now, or keep
    one narrator for this book (remembered)."""

    KIND = "narrator"


class JointLineScreen(_KindScreen):
    """A line a person gave to one speaker that the book says several say together."""

    KIND = "joint"


class SplitScreen(_KindScreen):
    """Some of one cast entry's lines belong to another character: split them off, keep them, or decide later."""

    KIND = "split"
