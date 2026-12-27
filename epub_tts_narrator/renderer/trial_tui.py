"""The cast screen's trial dialog (``y``): lines of the book in a voice being tried, played as they are made.

The state is ``voice_trial.Trial`` and every word is ``cast_editors``'. Closing
it stops the trial (the line being spoken is finished) and keeps what is made.
Dismisses with "use" to give the character the voice, or None.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Label, Static

from epub_tts_narrator.tui_widgets import BASE_CSS, ConfirmScreen, Dialog, from_any_thread

from . import cast_editors as words

_STYLES = {"ready": "green", "failed": "red", "making": "yellow", "waiting": "dim"}


class TrialScreen(Dialog):
    DEFAULT_CSS = BASE_CSS + """
    TrialScreen #trial-lines { height: auto; max-height: 30; margin-bottom: 1; }
    TrialScreen .trial-line { height: auto; margin-bottom: 1; }
    """
    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("p,enter", "listen(False)", "Play line"),
        Binding("b", "listen(True)", "Book's own"),
        Binding("a", "listen_all(False)", "Play all"),
        Binding("B", "listen_all(True)", "Book's own, all", show=False),
        Binding("n", "redo", "Another take"),
        Binding("m", "make", "Make missing"),
        Binding("x", "halt", "Stop making"),
        Binding("u", "use", "Use this voice"),
        Binding("D", "delete", "Delete", show=False),
        Binding("space", "stop", "Stop", show=False),
        Binding("greater_than_sign", "speed", "Speed", show=False),
        Binding("escape", "cancel", "Close", priority=True),
    ]

    def __init__(self, controller, trial, playback, *, title):
        super().__init__()
        self.controller, self.trial, self.playback, self.heading = controller, trial, playback, title
        self.current = 0

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.heading), classes="dialog-title")
            yield Static(id="trial-summary")
            with VerticalScroll(id="trial-lines"):
                for position in range(len(self.trial.lines)):
                    yield Static(id=f"trial-line-{position}", classes="trial-line")
            yield Static(Text(words.TRIAL_NOTE), classes="dialog-help")
            yield Static(id="trial-keys", classes="dialog-help")

    def on_mount(self):
        self.trial.listeners.append(self._moved)
        self.set_interval(1.0, self.redraw)  # what its job waits for
        self.redraw()

    def on_unmount(self):
        self.trial.listeners.remove(self._moved)
        self.controller.stop_trial(self.trial)

    def _moved(self):
        from_any_thread(self.app, self.redraw)

    def redraw(self):
        if not self.is_attached:
            return
        view = words.trial_view(self.trial)
        summary = Text(view["summary"])
        for line in (view["left_out"], view["problem"]):
            if line:
                summary.append("\n" + line, style="yellow")
        self.query_one("#trial-summary", Static).update(summary)
        for line in view["lines"]:
            chosen = line["position"] == self.current
            text = Text(("› " if chosen else "  ") + f"{line['place']} · {line['who']}", style="bold" if chosen else "")
            if line["direction"]:
                text.append(f"  [{line['direction']}]", style="italic")
            text.append("\n    " + line["text"], style="" if chosen else "dim")
            said = " · ".join(part for part in (line["said"] or "made", line["book_note"] or (
                "the book has its own take" if line["book"] else "")) if part)
            text.append("\n    " + said, style=_STYLES[line["state"]])
            self.query_one(f"#trial-line-{line['position']}", Static).update(text)
        from .playback_speed import help_text as speed_help
        self.query_one("#trial-keys", Static).update(Text(words.TRIAL_KEYS.format(speed=speed_help())))

    def _attempt(self, action):
        try:
            return action()
        except ValueError as error:
            self.notify(str(error), severity="warning")
            return None

    def action_move(self, step):
        self.current = max(0, min(len(self.trial.lines) - 1, self.current + step))
        self.redraw()
        self.query_one(f"#trial-line-{self.current}").scroll_visible(animate=False)

    def _play(self, position, book):
        paths = self._attempt(lambda: words.trial_audio(self.trial, position, book=book))
        if paths:
            self.playback.play(paths, words.trial_title(self.trial, position, book=book),
                               key=("trial", self.trial.id, position, book))

    def action_listen(self, book):
        self._play(self.current, book)

    def action_listen_all(self, book):
        self._play(None, book)

    def action_redo(self):
        self._attempt(lambda: self.controller.redo_trial(self.trial, self.current))

    def action_make(self):
        self._attempt(lambda: self.controller.make_trial(self.trial))

    def action_halt(self):
        self.controller.stop_trial(self.trial)

    def action_delete(self):
        def answered(yes):
            if yes:
                self.playback.stop()
                self._attempt(self.trial.delete)
        self.app.push_screen(ConfirmScreen(words.TRIAL_DELETE, title="Delete the trial?", yes="Delete", no="Keep it",
                                           danger=True), answered)

    def action_stop(self):
        self.playback.stop()

    def action_speed(self):
        self.playback.toggle_speed()
        self.redraw()

    def action_use(self):
        if not self.trial.usable:
            self.notify("It is this character's voice already", severity="warning")
            return
        self.playback.stop()
        self.dismiss("use")

    def action_cancel(self):
        self.playback.stop()
        self.dismiss(None)
