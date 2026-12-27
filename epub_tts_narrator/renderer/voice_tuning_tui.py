"""The cast screen's tuning dialog (``g`` on a changed voice): ZONOS3-Mini's controls, set before it makes the clips.

The state is ``zonos_voice.TuningDraft`` (Textual-free); this screen draws it,
a window of rows around the highlighted one so every group fits a small
terminal. Enter makes the clips, moved or not: the same settings again give
another try. Listening and choosing are the cast screen's own (Takes).
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Label, Static

from epub_tts_narrator.tui_widgets import BASE_CSS, Dialog, ask_unsaved

from . import cast_editors as words
from .cast_tui_model import label

AROUND_ROWS = 14  # what the title, help, summary and keys take of the screen's height


def rows_of(draft):
    """``[(group, None) | (None, field)]``: the dialog's lines, a heading before each group."""
    lines, group = [], None
    for field in draft.FIELDS:
        if draft.GROUPS[field] != group:
            group = draft.GROUPS[field]
            lines.append((group, None))
        lines.append((None, field))
    return lines


class TuningScreen(Dialog):
    """Dismisses with the draft to make the clips with, or None."""

    DEFAULT_CSS = BASE_CSS + """
    TuningScreen #tuning-rows { height: auto; }
    TuningScreen #tuning-summary { margin-top: 1; }
    """
    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("left", "change(-1)", "Less", show=False),
        Binding("right", "change(1)", "More", show=False),
        Binding("0", "put_back", "Put back", show=False),
        Binding("x", "clear", "Put all back", show=False),
        Binding("enter,ctrl+s", "save", "Make the clips"),
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, row, draft):
        super().__init__()
        self.row, self.draft, self.current = row, draft, 0

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(f"Tune {label(self.row)} with ZONOS3-Mini"), classes="dialog-title")
            yield Static(id="tuning-rows")
            yield Static(id="tuning-help", classes="dialog-help")
            yield Static(id="tuning-summary")
            yield Static(Text(words.TUNING_KEYS), classes="dialog-help")

    def on_mount(self):
        self.redraw()

    def on_resize(self):
        self.redraw()

    @property
    def field(self):
        return self.draft.FIELDS[self.current]

    def redraw(self):
        lines = rows_of(self.draft)
        at = lines.index((None, self.field))
        height = max(5, int(self.app.size.height * 0.9) - AROUND_ROWS)
        first = max(0, min(at - height // 2, len(lines) - height))
        shown = Text()
        for index, (group, field) in enumerate(lines[first:first + height], first):
            if shown:
                shown.append("\n")
            if group is not None:
                shown.append(group, style="bold underline")
                continue
            moved = self.draft.value(field) != self.draft.DEFAULTS[field]
            style = "bold" if index == at else "dim" if not self.draft.editable(field) else ""
            shown.append(f"{'›' if index == at else ' '} {self.draft.LABELS[field]:<21} ‹ {self.draft.value_text(field)} ›"
                         + (" •" if moved else ""), style=style)
        self.query_one("#tuning-rows", Static).update(shown)
        self.query_one("#tuning-help", Static).update(Text(self.draft.help_text(self.field)))
        self.query_one("#tuning-summary", Static).update(Text("\n".join(self.draft.summary())))

    def action_move(self, step):
        self.current = max(0, min(len(self.draft.FIELDS) - 1, self.current + step))
        self.redraw()

    def action_change(self, step):
        if not self.draft.step(self.field, step) and self.draft.refusal(self.field):
            self.notify(self.draft.refusal(self.field), severity="warning")
        self.redraw()

    def action_put_back(self):
        self.draft.put_back(self.field)
        self.redraw()

    def action_clear(self):
        self.draft.reset()
        self.redraw()

    def action_save(self):
        self.dismiss(self.draft)

    def action_cancel(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        ask_unsaved(self.app, words.tuning_unsaved(self.draft), discard=lambda: self.dismiss(None),
                    leave="close the controls")
