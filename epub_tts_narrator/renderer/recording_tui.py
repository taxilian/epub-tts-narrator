"""The shared voices' recording dialog in the terminal: an audio file and its words for each clip of a new voice.

A terminal cannot record, so each clip is a file somebody recorded elsewhere
(``f``); the web page's own dialog records in the browser. The state is
``recorded_voices.Recording``, saved after every change, and every word is
``cast_editors``'. Dismisses with the recording to save as a voice, or None.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Label, Static

from epub_tts_narrator.tui_widgets import BASE_CSS, ConfirmScreen, Dialog, TextEditScreen, UnsavedChangesScreen

from . import cast_editors as words
from .recorded_voices import check_words, given_path


class RecordingScreen(Dialog):
    DEFAULT_CSS = BASE_CSS + """
    RecordingScreen #clip-rows { height: auto; max-height: 30; margin-bottom: 1; }
    """
    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("f,enter", "file", "Audio file"),
        Binding("e", "edit", "Edit words"),
        Binding("p", "listen", "Play clip"),
        Binding("space", "stop", "Stop", show=False),
        Binding("greater_than_sign", "speed", "Speed", show=False),
        Binding("x", "remove", "Remove"),
        Binding("w", "check", "Check words"),
        Binding("ctrl+s", "save", "Save", priority=True),
        Binding("escape", "cancel", "Leave", priority=True),
    ]

    def __init__(self, controller, recording, playback, *, title):
        super().__init__()
        self.controller, self.recording, self.playback, self.heading = controller, recording, playback, title
        self.current, self.reading = 0, None    # reading: the clip whose file is being checked

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.heading), classes="dialog-title")
            with VerticalScroll(id="clip-rows"):
                yield Static(id="clip-text")
            yield Static(id="clip-note", classes="dialog-help")
            yield Static(id="clip-keys", classes="dialog-help")

    def on_mount(self):
        self.recording.listeners.append(self._heard)
        self.redraw()

    def on_unmount(self):
        self.recording.listeners.remove(self._heard)

    def _heard(self):
        from epub_tts_narrator.tui_widgets import from_any_thread
        from_any_thread(self.app, self.redraw)

    def redraw(self):
        if not self.is_mounted:
            return
        rows = Text()
        for clip in words.recording_clips(self.recording):
            chosen = clip["position"] == self.current
            rows.append(("› " if chosen else "  ") + clip["name"], style="bold" if chosen else "")
            state = "reading the file…" if self.reading == clip["position"] else clip["state"]
            rows.append(f"  ({state})\n", style="green" if clip["recorded"] else "yellow")
            rows.append("    " + clip["text"] + "\n", style="" if chosen else "dim")
            for warning in clip["warnings"]:
                rows.append(f"    {warning}\n", style="yellow")
            if heard := words.recording_heard(clip):
                rows.append(f"    {heard}\n", style="yellow" if clip["differs"] else "green")
            rows.append("\n")
        for warning in words.recording_together(self.recording):
            rows.append(warning + "\n", style="yellow")
        self.query_one("#clip-text", Static).update(rows)
        self.query_one("#clip-note", Static).update(Text(words.RECORDING_NOTE + " " + words.RECORDING_KEPT))
        from .playback_speed import help_text as speed_help
        self.query_one("#clip-keys", Static).update(Text(words.RECORDING_KEYS.format(speed=speed_help())))

    def action_move(self, step):
        self.current = max(0, min(len(self.recording.clips) - 1, self.current + step))
        self.redraw()

    def action_file(self):
        if self.reading is not None:
            return
        position = self.current

        def given(value):
            if value is None:
                return
            self.reading = position
            self.redraw()
            self.run_worker(lambda: self._read(position, given_path(value)), thread=True)

        def check(value):
            if not given_path(value).is_file():
                raise ValueError("There is no such file")
        self.app.push_screen(TextEditScreen(f"Audio file for clip {position + 1}", "", single_line=True, validate=check,
                                            help_text=words.recording_file_help()), given)

    def _read(self, position, path):
        problem = None
        try:
            self.controller.put_recording(self.recording, position, path)
        except (ValueError, OSError) as error:
            problem = str(error)

        def done():
            self.reading = None
            if problem:
                self.notify(f"Clip {position + 1} was not taken: {problem}", severity="error", timeout=15)
            self.redraw()
        from epub_tts_narrator.tui_widgets import from_any_thread
        from_any_thread(self.app, done)

    def action_edit(self):
        position = self.current

        def saved(text):
            if text is not None:
                self.recording.set_text(position, text)
                self.redraw()

        self.app.push_screen(TextEditScreen(
            words.recording_edit_title(self.recording, position), self.recording.clips[position]["text"],
            validate=check_words, help_text=words.RECORDING_EDIT_HELP), saved)

    def _recorded(self):
        if self.current in self.recording.recorded:
            return True
        self.notify("This clip is not recorded yet", severity="warning")
        return False

    def action_listen(self):
        if self._recorded():
            position = self.current
            self.playback.play(lambda: self.recording.audio(position), f"{self.recording.name}, clip {position + 1}",
                               key=("recording", self.recording.id, position))

    def action_stop(self):
        self.playback.stop()

    def action_speed(self):
        self.playback.toggle_speed()
        self.redraw()

    def action_remove(self):
        if self._recorded():
            self.playback.stop()
            self.recording.clear(self.current)
            self.redraw()

    def action_check(self):
        if not self.recording.recorded:
            self.notify(words.RECORDING_NOTHING, severity="warning")
            return
        self.controller.check_recorded_words(self.recording)
        self.notify(words.CHECKING_WORDS)

    def action_save(self):
        if self.reading is not None:
            return
        if not self.recording.recorded:
            self.notify(words.RECORDING_NOTHING, severity="warning")
            return
        question = words.recording_save_question(self.recording)
        if not question:
            self.dismiss(self.recording)
            return
        self.app.push_screen(ConfirmScreen(question, title=words.RECORDING_SAVE_TITLE, yes="Save", no="Back"),
                             lambda yes: self.dismiss(self.recording) if yes else None)

    def action_cancel(self):
        if self.reading is not None:
            return
        if not self.recording.begun:
            self.dismiss(None)
            return

        def answered(choice):
            if choice == "discard":
                self.recording.discard()
            if choice in ("save", "discard"):
                self.playback.stop()
                self.dismiss(None)
        self.app.push_screen(UnsavedChangesScreen("", ask=words.recording_leaving_question(self.recording)), answered)
