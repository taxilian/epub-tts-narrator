"""Full-screen ``pronounce``: choose a word's reading by ear, then settle unsure uses.

The listening loop stays in ``name_pronunciation_tool.NameTool``, which runs
on a worker thread exactly as on the line interface; this app answers its
questions. Before each question the tool reports what it is about
(``NameTool.report``): the current reading, its possessive and plural, the
test sentence with every use marked, or one use to tag with its excerpt.
Every choice becomes the complete command the loop already reads
(``e M AY1 L``, ``i more like sal-vuh-TORE``, ``s proper noun, adjective``),
so the tool asks no follow-up questions. Audio plays here; Space stops it.
"""

from __future__ import annotations

import queue
import threading
import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from ..tui_widgets import BASE_CSS, MessageLog, MultiChoiceScreen, Playback, TextEditScreen, VimKeysMixin
from . import playback_speed


from .pronounce_words import (  # noqa: F401 - the screens' words, shared with the web
    DEFINE_ACTIONS, QUEUE_ACTIONS, TAG_ACTIONS, Parts, Typed, command as define_command, define_heading,
    help_text as define_help, needs as define_needs, part_options, queue_command, queue_detail, queue_heading,
    queue_needs, queue_resume_index, sentence_pieces, tag_heading, tag_question,
)
from . import pronounce_words as words
_EOF = object()


class PartsScreen(MultiChoiceScreen):
    """Which parts of speech get the reading: the shared marking dialog, one or more."""

    def __init__(self, chosen):
        options, selected = part_options(chosen)
        super().__init__(words.PARTS_TITLE, options, selected=selected, minimum=1, order="options",
                         too_few=words.PARTS_TOO_FEW, help_text="Space marks · Enter confirms · Escape goes back")

    def finish(self, values):
        self.dismiss(list(values))


def sentence_text(sentence, spans):
    """The test sentence with every use that gets the reading highlighted."""
    text = Text()
    for piece, marked in sentence_pieces(sentence, spans):
        text.append(piece, style="bold black on yellow" if marked else "")
    return text


class PronounceApp(VimKeysMixin, App):
    """Runs ``command(input_fn, output, playback_fn, observer)`` on a worker; its exit code is the result."""
    forced_exit = None  # Quit now's exit code (tui_support.quit_now); the launcher ends the process

    CSS = BASE_CSS + """
    #pron-heading { text-style: bold; height: auto; padding: 0 1; }
    #pron-body { height: 1fr; }
    #pron-main { width: 3fr; padding: 0 1; }
    #pron-reading, #pron-sentence { border: round $primary-background; padding: 0 1; height: auto; margin-bottom: 1; }
    #pron-status { height: auto; color: $warning; padding: 0 1; }
    #pron-actions { width: 2fr; min-width: 40; }
    #pron-log { height: 9; border: round $primary-background; }
    #pron-help { color: $text-muted; height: auto; padding: 0 1; }
    """
    BINDINGS = [Binding("space", "stop_audio", "Stop audio"), Binding("escape", "quit_word", "Quit"),
                Binding("greater_than_sign", "speed", "Speed"),
                *[Binding(key, f"command('{key}')", show=False) for key in "pbainers"],
                Binding("y", "command('y')", show=False), Binding("q", "quit_word", show=False),
                # Textual's own Ctrl-Q would close the screen and then wait, unseen, for the running step.
                Binding("ctrl+q", "quit_word", show=False, priority=True)]

    def __init__(self, command, *, title="pronounce"):
        super().__init__()
        self.command, self.title_text = command, title
        self.answers = queue.Queue()
        self.stop_playback = threading.Event()
        self.state, self.waiting, self.result, self.raised = None, False, 0, None
        self.help_base = ""
        self.status_text = ""
        # Words play on the tool's own worker (``play_here``); the speed key restarts what plays.
        self.playback = Playback(self, None, report=lambda text, severity: self.log_line(text),
                                 changed=self.show_help)

    def compose(self) -> ComposeResult:
        yield Static(Text(self.title_text), id="pron-heading")
        with Horizontal(id="pron-body"):
            with Vertical(id="pron-main"):
                yield Static(id="pron-reading")
                yield Static(id="pron-sentence")
                yield Static(id="pron-status")
            yield OptionList(id="pron-actions")
        yield MessageLog(id="pron-log")
        yield Static(id="pron-help")

    def on_mount(self):
        self.set_status("Starting…")
        self.query_one("#pron-actions", OptionList).focus()
        self.run_worker(self._run, thread=True, exclusive=True)

    # Worker side -------------------------------------------------------------
    def _call(self):
        return self.command(self._input, self._output, self._play, self._observe)

    def _run(self):
        try:
            self.result = self._call()
        except BaseException as error:  # Shown after the screen closes, as on the line interface.
            self.raised = error
        self.call_from_thread(self.exit, self.result)

    def _observe(self, state):
        self.call_from_thread(self.show_state, dict(state))

    def _output(self, text):
        self.call_from_thread(self.log_line, str(text))

    def _input(self, prompt=""):
        self.call_from_thread(self.set_waiting, True)
        answer = self.answers.get()
        self.call_from_thread(self.set_waiting, False)
        if answer is _EOF:
            raise EOFError
        return answer

    def _wait(self, seconds):
        """The pause after a play: a key ends it early (returned), else None."""
        if self.stop_playback.wait(seconds):
            self.stop_playback.clear()
            return "key"
        return None

    PLAYING = words.PLAYING

    def _play(self, player, path):
        """Play until done or Space; True only when it played to the end."""
        self.stop_playback.clear()
        self.call_from_thread(self.set_status, self.PLAYING)
        try:
            return self.playback.play_here(path, "the word", player=player)
        finally:
            self.call_from_thread(self.set_status, "")

    def _interrupt(self):
        """Space (or, in the queue, any key): stop the word playing and end the pause after it."""
        self.stop_playback.set()
        self.playback.stop(quiet=True)

    # UI side -------------------------------------------------------------------
    def log_line(self, text):
        self.query_one("#pron-log", MessageLog).write_line(text)
        if not self.waiting and text.strip():
            self.set_status(text if len(text) < 160 else text[:157] + "…")

    def set_status(self, text):
        self.status_text = text
        self.query_one("#pron-status", Static).update(Text(text))

    def set_waiting(self, waiting):
        self.waiting = waiting
        if waiting:
            self.set_status("")
        self.query_one("#pron-actions", OptionList).disabled = not waiting
        if waiting:
            self.query_one("#pron-actions", OptionList).focus()

    def show_state(self, state):
        self.state = state
        actions = self.query_one("#pron-actions", OptionList)
        actions.clear_options()
        if state["kind"] == "define":
            self._show_define(state)
        else:
            self._show_tag(state)
        actions.add_options([Option(Text(label), id=f"cmd:{key}") for key, label in words.actions(state)])
        actions.highlighted = 0
        self.help_base = define_help(state)
        self.show_help()

    def show_help(self):
        self.query_one("#pron-help", Static).update(Text(self.help_base + " · " + self.playback.help()))

    def action_speed(self):
        """Switch every playback between 1x and 2x; a word playing now starts again at the new speed."""
        self.playback.toggle_speed()

    def _show_define(self, state):
        self.query_one("#pron-heading", Static).update(Text(define_heading(self.title_text, state)))
        reading = Text()
        reading.append("Reading  ", style="dim")
        if state.get("say_as"):
            reading.append("said as ", style="dim")
            reading.append(state["say_as"], style="bold")
        else:
            reading.append(state["phonemes"] or words.NO_READING, style="bold")
        if state.get("respelling"):
            reading.append(f"   say it like {state['respelling']}", style="italic")
        reading.append("\nApplies to  ", style="dim")
        reading.append(state["applies"])
        for label, form in (("Possessive", state["possessive"]), ("Plural", state["plural"])):
            if form is None:
                continue
            word, value = form
            reading.append(f"\n{label}  ", style="dim")
            reading.append(f"{word} → {value}")
        self.query_one("#pron-reading", Static).update(reading)
        sentence = Text("Test sentence\n", style="dim")
        sentence.append_text(sentence_text(state["sentence"], state["spans"]))
        self.query_one("#pron-sentence", Static).update(sentence)

    def _show_tag(self, state):
        self.query_one("#pron-heading", Static).update(Text(tag_heading(self.title_text, state)))
        reading = Text()
        reading.append(tag_question(state) + "\n", style="bold")
        reading.append(state["label"], style="dim")
        self.query_one("#pron-reading", Static).update(reading)
        excerpt = Text(state["before"])
        excerpt.append(state["word"], style="bold black on yellow")
        excerpt.append(state["after"])
        self.query_one("#pron-sentence", Static).update(excerpt)

    def answer(self, command):
        if not self.waiting:
            self.set_status(words.STILL_WORKING)
            return
        self.answers.put(command)

    def on_option_list_option_selected(self, event):
        self.action_command(event.option.id.removeprefix("cmd:"))

    def action_command(self, key):
        if not self.waiting:
            self.set_status(words.STILL_WORKING)
            return
        state = self.state or {}
        asked = define_needs(state, key)
        if isinstance(asked, Typed):
            # A reading the tool would refuse keeps the box open with the reason, to correct it.
            self.push_screen(TextEditScreen(asked.title, asked.value, single_line=True, help_text=asked.help,
                                            validate=asked.check),
                             lambda text: self._send(define_command(state, key, text)))
        elif isinstance(asked, Parts):
            self.push_screen(PartsScreen(asked.chosen), lambda parts: self._send(define_command(state, key, parts)))
        else:
            self._send(define_command(state, key))

    def _send(self, command):
        if command is not None:
            self.answer(command)

    def check_action(self, action, parameters):
        # While a dialog is open its own keys apply (typing, Escape to cancel).
        if action in {"command", "quit_word", "stop_audio", "speed"} and len(self.screen_stack) > 1:
            return False
        return True

    def action_stop_audio(self):
        self._interrupt()

    def action_quit_word(self):
        self.request_quit()

    def request_quit(self):
        """Quit as ``q`` does; while a step runs (an audition being made or checked), wait for it with Quit now."""
        from epub_tts_narrator.tui_support import quit_when_idle
        self._interrupt()
        if self.waiting:
            self.answer("q")
            return
        quit_when_idle(
            self, lambda: [] if self.waiting else [self.status_text or "Working on the next step"],
            on_done=lambda: self.answer("q"), cleanup=[self.stop_playback.set, self.playback.stop_now],
            waiting="Quitting when this step finishes (choices you made are saved):",
            consequence="Quit now ends at once: the step in progress is lost; every choice already saved stays.")

    def on_unmount(self):
        # Closing the screen ends input, which the tool treats as quitting: an unaccepted reading is discarded.
        self._interrupt()
        self.answers.put(_EOF)


def run_pronounce_app(command, *, title):
    """Run ``command`` (see ``PronounceApp``) full-screen; print its messages afterwards and return its code.

    Under another front end (a web job, ``tui_support.active_surface_host``) its own screen runs it instead."""
    from epub_tts_narrator.tui_support import active_surface_host
    host = active_surface_host()
    if host is not None:
        return host("pronounce", command, title=title)
    app = PronounceApp(command, title=title)
    result = app.run()
    from epub_tts_narrator.tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for the step in progress
    if app.raised is not None:
        raise app.raised
    return result if isinstance(result, int) else app.result




class PronunciationQueueApp(PronounceApp):
    """``pronunciations BOOK``: the listening queue, its entries listed, any key interrupting a walk.

    ``command(input_fn, output, playback_fn, observer, wait_fn, redraw)``
    runs ``pronunciation_review_queue.run_pronunciation_queue``; every
    choice is the command its line menu reads (``e 3 mile-key``, ``s 7``).
    """

    CSS = PronounceApp.CSS + """
    #queue-entries { width: 3fr; border: round $primary-background; }
    #queue-side { width: 2fr; min-width: 44; }
    #queue-detail { height: auto; border: round $primary-background; padding: 0 1; margin-bottom: 1; }
    """
    PLAYING = words.QUEUE_PLAYING
    BINDINGS = [Binding("escape,q", "command('q')", "Quit"), Binding("ctrl+q", "command('q')", show=False, priority=True),
                Binding("s", "command('s')", "Listen"),
                Binding("greater_than_sign", "speed", "Speed"),
                *[Binding(key, f"command('{key}')", show=False) for key in "becirop"],
                Binding("O", "command('o all')", show=False)]

    def compose(self) -> ComposeResult:
        yield Static(Text(self.title_text), id="pron-heading")
        with Horizontal(id="pron-body"):
            yield OptionList(id="queue-entries")
            with Vertical(id="queue-side"):
                yield Static(id="queue-detail")
                yield Static(id="pron-status")
                yield OptionList(*[Option(Text(label), id=f"cmd:{key}") for key, label in QUEUE_ACTIONS],
                                 id="pron-actions")
        yield MessageLog(id="pron-log")
        yield Static(id="pron-help")

    def on_mount(self):
        self.help_base = (words.QUEUE_HELP_KEYS + f" · while listening, any key but {playback_speed.KEY} interrupts")
        self.show_help()
        self.set_status("Starting…")
        self.query_one("#queue-entries", OptionList).focus()
        self.run_worker(self._run, thread=True, exclusive=True)

    def _call(self):
        return self.command(self._input, self._output, self._play, self._observe, self._wait,
                            lambda text: self.call_from_thread(self.set_status, text.strip("\r\n").replace("\x1b[K", "")))

    def set_waiting(self, waiting):
        self.waiting = waiting
        if waiting:
            self.set_status("")
        self.query_one("#pron-actions", OptionList).disabled = not waiting

    def show_state(self, state):
        previous, self.state = self.state, state
        entries = self.query_one("#queue-entries", OptionList)
        current = entries.highlighted
        entries.clear_options()
        for row in state["rows"]:
            label = Text()
            label.append("● " if row["queued"] else "  ", style="yellow")
            label.append(f"{row['number']:>3}. ")
            label.append(row["word"], style="bold")
            label.append(f" — {row['description']}", style="dim")
            if row["error"]:
                label.append("  audio unavailable", style="red")
            if row["conflict"]:
                label.append("  capitalization differs", style="magenta")
            entries.add_option(Option(label, id=str(row["number"])))
        if entries.option_count:
            # A walk that stopped moves the selection to where listening resumes.
            entries.highlighted = queue_resume_index(state, previous, current)
        self.query_one("#pron-heading", Static).update(Text(queue_heading(self.title_text, state)))
        self._show_detail()

    def _selected(self):
        entries = self.query_one("#queue-entries", OptionList)
        if not self.state or entries.highlighted is None or not self.state["rows"]:
            return None
        return self.state["rows"][entries.highlighted]

    def _show_detail(self):
        detail = Text()
        styles = {"bold": "bold", "warn": "yellow", "dim": "dim", "fail": "red", "": ""}
        for index, (line, tone) in enumerate(queue_detail(self._selected())):
            detail.append(("\n" if index else "") + line, style=styles[tone])
        self.query_one("#queue-detail", Static).update(detail)

    def on_option_list_option_highlighted(self, event):
        if event.option_list.id == "queue-entries":
            self._show_detail()

    def on_option_list_option_selected(self, event):
        if event.option_list.id == "queue-entries":
            self.action_command("play")
        else:
            self.action_command(event.option.id.removeprefix("cmd:"))

    def on_key(self, event):
        # While a word plays or in the pause after it, any key interrupts the walk.
        # The speed key only changes the speed (a word playing restarts at it), so listening goes on.
        if not self.waiting and len(self.screen_stack) == 1 and event.character != playback_speed.KEY:
            self._interrupt()
            event.stop()
            if event.key in {"q", "escape", "ctrl+q"}:
                self.request_quit()

    COMMANDS = words.QUEUE_COMMANDS

    def action_command(self, key):
        if key == "q" and not self.waiting:
            return self.request_quit()
        if not self.waiting or key not in self.COMMANDS:
            return
        row = self._selected()
        asked = queue_needs(key, row)
        if asked is not None:
            self.push_screen(TextEditScreen(asked.title, asked.value, single_line=True, help_text=asked.help,
                                            validate=asked.check),
                             lambda text: self._send(queue_command(key, row, text)))
            return
        self._send(queue_command(key, row))


_name_reading_check = words.name_reading_check
_word_reading_check = words.word_reading_check


def run_queue_app(command, *, title):
    from epub_tts_narrator.tui_support import active_surface_host
    host = active_surface_host()
    if host is not None:
        return host("queue", command, title=title)
    app = PronunciationQueueApp(command, title=title)
    result = app.run()
    from epub_tts_narrator.tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for the step in progress
    if app.raised is not None:
        raise app.raised
    return result if isinstance(result, int) else app.result
