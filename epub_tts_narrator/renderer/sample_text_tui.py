"""The cast screen's sample text dialog (``T``): the words a voice's sample is sent to Drama 3 with.

Drama 3 clones a voice from its sample's audio together with that audio's
words, and copies how the sample says each word into every line. This dialog
shows those words clip by clip, plays each clip on its own (``p``) or the
whole sample (``a``), and lets a person correct a clip's words (``e``) or
leave a clip out (``x``) when they do not match what it says. The state is
``cast_tui_model.SampleTextDraft`` (Textual-free); saving goes through
``CastController.save_sample_text`` as a job.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Label, Static

from epub_tts_narrator.tui_widgets import BASE_CSS, ConfirmScreen, Dialog, TextEditScreen, ask_unsaved

from . import cast_editors as words
from .cast_tui_model import SampleTextDraft, label


class SampleTextScreen(Dialog):
    """Dismisses with the draft to save, or None."""

    DEFAULT_CSS = BASE_CSS + """
    SampleTextScreen #clip-rows { height: auto; max-height: 30; margin-bottom: 1; }
    """
    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("p", "listen", "Play clip"),
        Binding("a", "listen_all", "Play sample"),
        Binding("space", "stop", "Stop", show=False),
        Binding("greater_than_sign", "speed", "Speed", show=False),
        Binding("e,enter", "edit", "Edit words"),
        Binding("x", "leave_out", "Leave out"),
        Binding("ctrl+s", "save", "Save", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, controller, row, playback, *, draft=None):
        super().__init__()
        self.controller, self.row, self.playback = controller, row, playback
        # ``draft``: the one a flow already read (``cast_flows.sample_text``).
        self.draft: SampleTextDraft = draft if draft is not None else controller.sample_text(row)
        self.current = 0

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(f"Sample text — {label(self.row)}"), classes="dialog-title")
            with VerticalScroll(id="clip-rows"):
                yield Static(id="clip-text")
            yield Static(id="clip-note", classes="dialog-help")
            yield Static(id="clip-keys", classes="dialog-help")

    def on_mount(self):
        self.redraw()

    def redraw(self):
        draft, rows = self.draft, Text()
        for clip in words.sample_clips(draft):
            chosen = clip["position"] == self.current
            rows.append(("› " if chosen else "  ") + clip["name"], style="bold" if chosen else "")
            if clip["changed"]:
                rows.append(f"  ({words.CHANGED})", style="yellow")
            elif clip["source"]:
                rows.append(f"  ({clip['source']})", style="yellow")
            rows.append("\n")
            if clip["left_out"]:
                rows.append(f"    {words.LEFT_OUT}\n", style="dim italic")
            else:
                rows.append("    " + clip["text"] + "\n", style="" if chosen else "dim")
            if clip["heard"] and not clip["left_out"]:
                rows.append(f"    {words.HEARD} " + clip["heard"] + "\n", style="dim")
            rows.append("\n")
        self.query_one("#clip-text", Static).update(rows)
        self.query_one("#clip-note", Static).update(Text(words.sample_note(draft, self.row)))
        from .playback_speed import help_text as speed_help
        self.query_one("#clip-keys", Static).update(Text(words.SAMPLE_KEYS.format(speed=speed_help())))

    def action_move(self, step):
        self.current = max(0, min(len(self.draft.texts) - 1, self.current + step))
        self.redraw()

    def action_listen(self):
        position = self.current
        what = f"{label(self.row)} sample" + (f" clip {position + 1}" if len(self.draft.texts) > 1 else "")
        self.playback.play(lambda: self.controller.clip_audio(self.row, position), what,
                           key=(self.row["voice_id"], "sample-clip", position))

    def action_listen_all(self):
        self.playback.play(lambda: self.controller.sample(self.row), f"{label(self.row)} sample",
                           key=(self.row["voice_id"], None))

    def action_stop(self):
        self.playback.stop()

    def action_speed(self):
        self.playback.toggle_speed()
        self.redraw()

    def _editable(self):
        reason = words.sample_editable(self.draft)
        if reason:
            self.notify(reason, severity="warning")
            return False
        return True

    def action_edit(self):
        if not self._editable():
            return
        position = self.current

        def saved(text):
            if text is not None:
                self.draft.set_text(position, text)
                self.redraw()

        self.app.push_screen(TextEditScreen(
            words.sample_edit_title(self.draft, self.row, position), words.sample_edit_start(self.draft, position),
            validate=lambda text: words.check_sample_words(self.controller, text),
            help_text=words.SAMPLE_EDIT_HELP), saved)

    def action_leave_out(self):
        refused = words.leave_out(self.draft, self.current)
        if refused:
            self.notify(refused, severity="warning")
            return
        self.redraw()

    def action_save(self):
        if not self.draft.savable:
            self.dismiss(None)
            return

        def answered(yes):
            if yes:
                self.dismiss(self.draft)
        self.app.push_screen(ConfirmScreen(words.sample_save_question(self.draft), title=words.sample_save_title(self.draft),
                                           yes="Go on" if self.draft.publishing else "Save", no="Back"), answered)

    def action_cancel(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        ask_unsaved(self.app, words.sample_unsaved(self.draft),
                    save=lambda: self.action_save(), discard=lambda: self.dismiss(None),
                    leave="close the sample text")


class ScriptsScreen(SampleTextScreen):
    """The scripts the next generation of a voice reads, clip by clip (cast ``s``); dismisses with the draft or None.

    Nothing is recorded or rendered again by saving: the scripts are used the
    next time the voice is generated (``g``). Clips 2 and on that the person
    leaves alone are chosen at generation from the book's speech (or the
    prepared invented scripts); once any of them is edited, all are kept.
    """

    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("e,enter", "edit", "Edit script"),
        Binding("ctrl+s", "save", "Save", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
    ]
    SOURCES = words.SCRIPT_SOURCES

    def __init__(self, controller, row, playback=None, *, draft=None):
        Dialog.__init__(self)
        self.controller, self.row, self.playback = controller, row, playback
        # ``draft``: the one a flow already read (``cast_flows`` script).
        self.draft: SampleTextDraft = draft if draft is not None else controller.next_scripts(row)
        self.current = 0

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(f"Sample scripts — {label(self.row)}"), classes="dialog-title")
            with VerticalScroll(id="clip-rows"):
                yield Static(id="clip-text")
            yield Static(id="clip-note", classes="dialog-help")
            yield Static(id="clip-keys", classes="dialog-help")

    def redraw(self):
        rows = Text()
        for clip in words.script_clips(self.draft):
            chosen = clip["position"] == self.current
            rows.append(("› " if chosen else "  ") + clip["name"], style="bold" if chosen else "")
            rows.append(f"  ({clip['source']})", style="yellow" if clip["changed"] else "dim")
            rows.append("\n    " + clip["text"] + "\n\n", style="" if chosen else "dim")
        self.query_one("#clip-text", Static).update(rows)
        self.query_one("#clip-note", Static).update(Text(words.SCRIPTS_NOTE))
        self.query_one("#clip-keys", Static).update(Text(words.SCRIPTS_KEYS))

    def _editable(self):
        return True

    def action_edit(self):
        position = self.current

        def saved(text):
            if text is not None:
                self.draft.set_text(position, text)
                self.redraw()

        self.app.push_screen(TextEditScreen(
            words.script_edit_title(self.row, position), self.draft.texts[position],
            validate=lambda text: words.check_script(self.controller, self.row, text),
            help_text=words.SCRIPT_EDIT_HELP), saved)

    def action_save(self):
        self.dismiss(self.draft if self.draft.changed else None)

    def action_cancel(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        ask_unsaved(self.app, words.scripts_unsaved(self.draft),
                    save=lambda: self.action_save(), discard=lambda: self.dismiss(None),
                    leave="close the sample scripts")
