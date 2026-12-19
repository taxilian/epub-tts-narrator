"""The cast screen's effects dialog (``E``): one voice's pitch, effect, strength and space, heard before saving.

The state is ``cast_tui_model.EffectsDraft`` (Textual-free); this screen only
draws it and turns keys into its steps. Listen (``p``) plays one of the
voice's takes in the book (else its recording) as the draft would sound, and
``d`` the same take without the effects: the voice as it is recorded and cloned
(the sound is added only when chapters are put together, so no clone ever hears
it; pitch is in both, since a recording is shifted before cloning). Both go
through the cast screen's ``Playback``; nothing is synthesized for them.
"""

from __future__ import annotations

from copy import copy

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Label, Static

from epub_tts_narrator.tui_widgets import BASE_CSS, ConfirmScreen, Dialog, ask_unsaved

from .cast_tui_model import EffectsDraft, label


class EffectsScreen(Dialog):
    """Dismisses with the draft to save, or None."""

    DEFAULT_CSS = BASE_CSS + """
    EffectsScreen #effect-rows { height: auto; margin-bottom: 1; }
    EffectsScreen #effect-summary { margin-top: 1; }
    """
    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("left", "change(-1)", "Less", show=False),
        Binding("right", "change(1)", "More", show=False),
        Binding("p", "listen", "Listen"),
        Binding("d", "listen(True)", "Dry"),
        Binding("space", "stop", "Stop", show=False),
        Binding("greater_than_sign", "speed", "Speed", show=False),
        Binding("x", "clear", "No effect", show=False),
        Binding("enter,ctrl+s", "save", "Save"),
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, controller, row, playback):
        super().__init__()
        self.controller, self.row, self.playback = controller, row, playback
        self.draft: EffectsDraft = controller.effects_draft(row)
        self.current = 0

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(f"Effects — {label(self.row)}"), classes="dialog-title")
            yield Static(id="effect-rows")
            yield Static(id="effect-help", classes="dialog-help")
            yield Static(id="effect-summary")
            yield Static(id="effect-keys", classes="dialog-help")

    def on_mount(self):
        self.redraw()

    @property
    def field(self):
        return EffectsDraft.FIELDS[self.current]

    def redraw(self):
        rows = Text()
        for index, field in enumerate(EffectsDraft.FIELDS):
            marker = "›" if index == self.current else " "
            style = "bold" if index == self.current else ""
            if not self.draft.editable(field):
                style = "dim"
            line = f"{marker} {EffectsDraft.LABELS[field]:<9} ‹ {self.draft.value_text(field)} ›"
            rows.append(line + ("\n" if index + 1 < len(EffectsDraft.FIELDS) else ""), style=style)
        self.query_one("#effect-rows", Static).update(rows)
        self.query_one("#effect-help", Static).update(Text(self.draft.help_text(self.field)))
        self.query_one("#effect-summary", Static).update(Text("\n".join(self.draft.summary())))
        from .playback_speed import help_text as speed_help
        self.query_one("#effect-keys", Static).update(Text(
            "↑/↓ choose · ←/→ change · p listens with the effects (one of its takes) · d listens without them "
            "(as recorded and cloned; pitch in both) · Space stops · "
            f"{speed_help()} · x no effect · Enter saves · Escape cancels"))

    def action_move(self, step):
        self.current = max(0, min(len(EffectsDraft.FIELDS) - 1, self.current + step))
        self.redraw()

    def action_change(self, step):
        if not self.draft.step(self.field, step):
            if self.field == "pitch" and self.draft.pitch_reason:
                self.notify(f"Its pitch cannot be changed: {self.draft.pitch_reason}", severity="warning")
            elif self.field == "strength" and self.draft.effect is None:
                self.notify("Choose an effect first: strength belongs to an effect", severity="warning")
        self.redraw()

    def action_clear(self):
        self.draft.reset()
        self.redraw()

    def action_listen(self, dry=False):
        draft = copy(self.draft)
        self.playback.play(lambda: self.controller.effect_preview(self.row, draft, dry=dry),
                           f"{label(self.row)} " + ("without its effects" if dry else "with its effects"),
                           key=(self.row["voice_id"], "dry" if dry else "effects"))

    def action_stop(self):
        self.playback.stop()

    def action_speed(self):
        self.playback.toggle_speed()
        self.redraw()

    def action_save(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        if self.draft.pitch_changed:
            def answered(yes):
                if yes:
                    self.dismiss(self.draft)
            self.app.push_screen(ConfirmScreen(
                "\n".join(self.draft.summary()) + "\n\nSave these changes?", title="New takes for every line",
                yes="Save", no="Back"), answered)
            return
        self.dismiss(self.draft)

    def action_cancel(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        ask_unsaved(self.app, "Unsaved effects: " + " ".join(self.draft.summary()),
                    save=lambda: self.action_save(), discard=lambda: self.dismiss(None),
                    leave="close the effects")
