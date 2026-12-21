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

    def __init__(self, controller, row, playback):
        super().__init__()
        self.controller, self.row, self.playback = controller, row, playback
        self.draft: SampleTextDraft = controller.sample_text(row)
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
        many = len(draft.texts) > 1
        for position, clip in enumerate(draft.clips):
            chosen = position == self.current
            name = f"Clip {position + 1}" if many else "Sample"
            text = draft.texts[position]
            rows.append(("› " if chosen else "  ") + name, style="bold" if chosen else "")
            if text != draft.original[position]:
                rows.append("  (changed)", style="yellow")
            rows.append("\n")
            if not text:
                rows.append("    left out of the sample\n", style="dim italic")
            else:
                rows.append("    " + text + "\n", style="" if chosen else "dim")
            if clip.get("heard") and text:
                rows.append("    the recognizer heard: " + clip["heard"] + "\n", style="dim")
            rows.append("\n")
        self.query_one("#clip-text", Static).update(rows)
        view = draft.view
        note = ("These are the words sent to Drama 3 beside this recording, with every line of the voice: they "
                "must be what the recording says. Correcting them makes the same recording its accepted take "
                "with your words, and every line of the voice is rendered again.")
        if view["voice_id"] != self.row["voice_id"]:
            note += " The recording is shared: the correction changes every voice that uses it."
        if not view["editable"]:
            note = view["reason"] + "."
        self.query_one("#clip-note", Static).update(Text(note))
        from .playback_speed import help_text as speed_help
        self.query_one("#clip-keys", Static).update(Text(
            "↑/↓ choose a clip · p plays it · a plays the whole sample · Space stops · "
            f"{speed_help()} · e edits its words · x leaves it out (or puts it back) · Ctrl+S saves · "
            "Escape cancels"))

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
        if not self.draft.view["editable"]:
            self.notify(self.draft.view["reason"], severity="warning")
            return False
        return True

    def action_edit(self):
        if not self._editable():
            return
        position = self.current
        current = self.draft.texts[position] or self.draft.original[position]

        def check(text):
            if not text.strip():
                raise ValueError("A clip needs words; leave it out with x instead")
            problem = self.controller.check_sample_words(text)
            if problem:
                raise ValueError(problem)

        def saved(text):
            if text is not None:
                self.draft.set_text(position, text)
                self.redraw()

        name = f"clip {position + 1}" if len(self.draft.texts) > 1 else "the sample"
        self.app.push_screen(TextEditScreen(
            f"Words of {name} — {label(self.row)}", current, validate=check,
            help_text="Exactly the words this clip says, as the book spells them. Ctrl+S keeps them · "
                      "Escape cancels"), saved)

    def action_leave_out(self):
        if not self._editable():
            return
        if len(self.draft.texts) == 1:
            self.notify("The sample has one clip: correct its words (e), or make the voice again (g)",
                        severity="warning")
            return
        if not self.draft.left_out(self.current) and sum(bool(text) for text in self.draft.texts) == 1:
            self.notify("Keep at least one clip, or make the voice again (g)", severity="warning")
            return
        self.draft.toggle_left_out(self.current)
        self.redraw()

    def action_save(self):
        if not self.draft.changed:
            self.dismiss(None)
            return

        def answered(yes):
            if yes:
                self.dismiss(self.draft)
        self.app.push_screen(ConfirmScreen(
            "\n".join(self.draft.summary()) + "\n\nThe same recording becomes the accepted take with these words, "
            "and every line of the voice is rendered again. Save?", title="Correct the sample's words",
            yes="Save", no="Back"), answered)

    def action_cancel(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        ask_unsaved(self.app, "Unsaved sample words: " + " ".join(self.draft.summary()),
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
    SOURCES = {"user": "yours", "book_excerpt": "from the book", "book_excerpts": "from the book",
               "casting_script": "written for this character", "fallback": "a default script"}

    def __init__(self, controller, row, playback=None):
        Dialog.__init__(self)
        self.controller, self.row, self.playback = controller, row, playback
        self.draft: SampleTextDraft = controller.next_scripts(row)
        self.current = 0

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(f"Sample scripts — {label(self.row)}"), classes="dialog-title")
            with VerticalScroll(id="clip-rows"):
                yield Static(id="clip-text")
            yield Static(id="clip-note", classes="dialog-help")
            yield Static(id="clip-keys", classes="dialog-help")

    def redraw(self):
        draft, rows = self.draft, Text()
        for position, clip in enumerate(draft.clips):
            chosen = position == self.current
            changed = draft.texts[position] != draft.original[position]
            where = "yours" if changed else self.SOURCES.get(clip.get("source"), "chosen at generation")
            rows.append(("› " if chosen else "  ") + f"Clip {position + 1}", style="bold" if chosen else "")
            rows.append(f"  ({where})", style="yellow" if changed else "dim")
            rows.append("\n    " + draft.texts[position] + "\n\n", style="" if chosen else "dim")
        self.query_one("#clip-text", Static).update(rows)
        self.query_one("#clip-note", Static).update(Text(
            "What the next generation (g) has the designer say, one script per clip; the clips are joined into "
            "the voice's sample. Saving records nothing and renders nothing again. The number of clips is c."))
        self.query_one("#clip-keys", Static).update(Text(
            "↑/↓ choose a clip · e edits its script · Ctrl+S saves · Escape cancels"))

    def _editable(self):
        return True

    def action_edit(self):
        position = self.current

        def check(text):
            self.controller.validate_field(self.row, "reference_text", text)
            problem = self.controller.check_sample_words(text, next_generation=True)
            if problem:
                raise ValueError(problem.split(". Leave")[0] + ". Write the script without it")

        def saved(text):
            if text is not None:
                self.draft.set_text(position, text)
                self.redraw()

        self.app.push_screen(TextEditScreen(
            f"Clip {position + 1} script — {label(self.row)}", self.draft.texts[position], validate=check,
            help_text="The words the designer says for this clip: 25–60 spoken words suit a sample. "
                      "Ctrl+S keeps them · Escape cancels"), saved)

    def action_save(self):
        self.dismiss(self.draft if self.draft.changed else None)

    def action_cancel(self):
        if not self.draft.changed:
            self.dismiss(None)
            return
        ask_unsaved(self.app, "Unsaved sample scripts: " + " ".join(self.draft.summary()),
                    save=lambda: self.action_save(), discard=lambda: self.dismiss(None),
                    leave="close the sample scripts")
