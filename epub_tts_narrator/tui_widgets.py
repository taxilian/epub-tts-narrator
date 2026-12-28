"""Reusable Textual pieces for every full-screen interface in this project.

Import this module only after ``tui_support.wants_tui`` said yes: Textual is an
optional extra, and nothing else in the package imports it at module level.

* ``ConfirmScreen``, ``TextEditScreen``, ``ChoiceScreen``, ``MultiChoiceScreen``,
  ``PromptScreen``, ``UnsavedChangesScreen`` — modal dialogs that return their
  answer through ``dismiss``; ``ask_unsaved`` and ``direction_editor`` build two of them.
* ``Playback`` — listening on any screen (play, stop, speed) without blocking it.
* ``PromptBridge`` — file-like input/output streams that turn a worker
  thread's line prompt (``readline``) into a ``PromptScreen``, so code written
  for a terminal (model download confirmation, speaker choices) can run under a
  full-screen UI unchanged.
* ``sync_table`` — refill a ``DataTable`` by row key, keeping the cursor on
  the same row.
* ``MessageLog`` — a scrolling, severity-colored log fed from ``(time,
  severity, text)`` records.
* ``JobsTable`` — a ``DataTable`` showing a ``tui_jobs.JobQueue``.
* ``VimKeysMixin`` — for an ``App``: vim movement keys do what the arrow,
  page and home/end keys do wherever the person is.
"""

from __future__ import annotations

import sys
import threading
import time

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Label, OptionList, RichLog, Static, TextArea
from textual.widgets.option_list import Option

from .tui_jobs import CANCELLED, DONE, FAILED, QUEUED, RUNNING, described
from .question_channel import letter_of, prompt_choices, visible
from .run_host import LineWriter
from .run_views import format_seconds  # noqa: F401  (screens import it from here)
from .tui_support import matches


BASE_CSS = """
.dialog {
    width: 80%;
    max-width: 110;
    height: auto;
    max-height: 90%;
    padding: 1 2;
    border: thick $accent;
    background: $panel;
}
.dialog-title { text-style: bold; margin-bottom: 1; }
.dialog-help { color: $text-muted; margin-top: 1; }
.dialog-error { color: $error; margin-top: 1; }
.dialog-buttons { height: auto; margin-top: 1; align-horizontal: right; }
.dialog-buttons Button { margin-left: 2; }
TextEditScreen TextArea { height: 12; }
ChoiceScreen OptionList { height: auto; max-height: 20; }
ModalScreen { align: center middle; }
"""

SEVERITY_STYLES = {"error": "bold red", "warning": "yellow", "info": "", "debug": "dim"}
JOB_STYLES = {QUEUED: "dim", RUNNING: "bold cyan", DONE: "green", FAILED: "bold red", CANCELLED: "yellow"}


_LineWriter = LineWriter


_visible = visible


class CapturePrintMixin:
    """For an ``App``: send ``print`` output from any thread to ``on_captured_line(text, stderr)``.

    Code written for a terminal prints freely; under a full-screen UI those
    lines would be lost or garble the screen, so they become log records.
    Lines are delivered synchronously in the printing thread, so they keep
    their order relative to other messages that thread reports. Textual
    restores the original streams when the app exits.
    """

    def capture_prints(self, *, stdout_tty=False, tee=None):
        """``stdout_tty``: report stdout as a terminal, for commands that only
        ask questions when it is one (their questions then go through ``tee``,
        a ``PromptBridge`` output, and the bridge's input)."""
        sys.stdout = _LineWriter(lambda line: self.on_captured_line(line, False), tty=stdout_tty, tee=tee)
        sys.stderr = _LineWriter(lambda line: self.on_captured_line(line, True), tee=tee)

    def on_captured_line(self, text, stderr):  # pragma: no cover - overridden
        pass


# Vim movement: each key does what the key it stands for does in the focused list, table or pane.
VIM_KEYS = {"j": "down", "k": "up", "h": "left", "l": "right", "ctrl+d": "pagedown", "ctrl+u": "pageup",
            "g": "top", "G": "bottom"}
_VIM_ACTION = "vim_key"


def _binding_keys(binding):
    return {key.strip() for key in binding.key.split(",")}


class VimKeysMixin:
    """For an ``App`` or a screen: j/k/h/l, Ctrl+D/Ctrl+U and g/G move like the arrow, page and home/end keys.

    Apps get it, and so does every ``Dialog``, because Textual checks no app
    bindings under a modal screen. A vim key the class (or a base) already
    binds keeps that meaning (the cast's ``g`` generates; a takes dialog's
    ``g`` marks a take good), and a subclass's own key replaces an
    inherited vim key; a screen that binds or handles a key itself still
    wins over the app's, because app bindings are checked last; and text
    boxes still type the letters. Each key is replayed as the key it stands for, so it
    does exactly what that key does where the person is: the cursor of a
    table or list, a dialog's own up/down, or scrolling a pane. ``g``/``G``
    go to the first/last row of a table (Ctrl+Home/End there) and the
    top/bottom of a list or pane.
    """

    def __init_subclass__(cls, **kwargs):
        own = list(cls.__dict__.get("BINDINGS", []))
        inherited = kwargs.get("inherit_bindings", True)
        classes = cls.__mro__[1:] if inherited else ()
        taken = {key for klass in (cls, *classes) for binding in
                 (own if klass is cls else klass.__dict__.get("BINDINGS", []))
                 if isinstance(binding, Binding) for key in _binding_keys(binding)}
        added = [Binding(key, f"{_VIM_ACTION}({key!r})", f"Vim {motion}", show=False)
                 for key, motion in VIM_KEYS.items() if key not in taken]
        if added:
            cls.BINDINGS = [*own, *added]
        super().__init_subclass__(**kwargs)

    def action_vim_key(self, key):
        from textual.app import App
        app = self.app
        motion = VIM_KEYS[key]
        if motion in {"top", "bottom"}:
            # A table's Home/End scroll sideways; its first/last row is Ctrl+Home/End.
            wanted = "ctrl+home" if motion == "top" else "ctrl+end"
            node, binds = app.focused, False
            while node is not None and not isinstance(node, App) and not binds:
                binds = any(wanted in _binding_keys(binding) for binding in getattr(node, "BINDINGS", [])
                            if isinstance(binding, Binding))
                node = node.parent
            motion = wanted if binds else ("home" if motion == "top" else "end")
        app.simulate_key(motion)


def vim_help(bindings):
    """The one key-help row for the vim keys among ``bindings`` (an app's), else None."""
    keys = [key for binding in bindings if isinstance(binding, Binding) and binding.action.startswith(_VIM_ACTION)
            for key in _binding_keys(binding)]
    if not keys:
        return None
    names = {"j": "j/k", "k": "j/k", "h": "h/l", "l": "h/l", "ctrl+d": "Ctrl+D/U", "ctrl+u": "Ctrl+D/U",
             "g": "g/G", "G": "g/G"}
    shown = []
    for key in keys:
        if names[key] not in shown:
            shown.append(names[key])
    # A pair whose second key the app uses for something else is shown with only the free one.
    free = set(keys)
    shown = [name if all(part in free for part in _pair(name)) else next(part for part in _pair(name) if part in free)
             for name in shown]
    return (", ".join(_key_name(name) if "/" not in name else name for name in shown),
            "Vim movement: down/up, left/right, page down/up, first/last (as the arrow, page and Home/End keys)")


def _pair(name):
    return {"j/k": ("j", "k"), "h/l": ("h", "l"), "Ctrl+D/U": ("ctrl+d", "ctrl+u"), "g/G": ("g", "G")}[name]


class Dialog(VimKeysMixin, ModalScreen):
    """A modal screen that closes once.

    Two selections can reach a dialog before it closes (a held or bouncing
    Enter, a double click). Textual would then run the result callback a
    second time and fail popping a screen that is already gone, so every
    dismissal after the first is ignored. Nothing awaits ``dismiss`` here.
    """

    _dismissed_once = False

    def dismiss(self, result=None):
        if self._dismissed_once:
            return None
        self._dismissed_once = True
        return super().dismiss(result)


class ConfirmScreen(Dialog):
    """Ask a yes/no question; ``y``/Enter confirms, ``n``/Escape declines."""

    DEFAULT_CSS = BASE_CSS
    BINDINGS = [Binding("y", "answer(True)", "Yes"), Binding("n,escape", "answer(False)", "No")]

    def __init__(self, message, *, title="Confirm", yes="Yes", no="No", danger=False):
        """``danger``: something that stops work; No is focused, so Enter or Escape keeps it running."""
        super().__init__()
        self.message, self.title_text, self.yes, self.no = message, title, yes, no
        self.danger = danger

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            yield Static(Text(self.message))
            with Horizontal(classes="dialog-buttons"):
                yield Button(self.no, id="no", variant="primary" if self.danger else "default")
                yield Button(self.yes, id="yes", variant="error" if self.danger else "primary")
            if self.danger:
                yield Static("Press y (or choose the button) to confirm; Enter or Escape keeps running.",
                             classes="dialog-help")

    def on_mount(self):
        self.query_one("#no" if self.danger else "#yes", Button).focus()

    def action_answer(self, value):
        self.dismiss(bool(value))

    def on_button_pressed(self, event):
        self.dismiss(event.button.id == "yes")


class QuitWaitScreen(Dialog):
    """Quitting waits for work in progress: say what it is, live, and offer to quit at once.

    ``describe()`` returns the lines saying what is still running; it is called
    every half second on the screen's thread, so it must be cheap. When it
    returns nothing the work is done and the dialog closes with ``"done"``.
    Quit now (``Q``) closes it with ``"now"`` and Don't quit (Escape, when
    ``can_cancel``) with ``"cancel"``. ``consequence`` says what Quit now loses.
    """

    DEFAULT_CSS = BASE_CSS
    BINDINGS = [Binding("Q", "answer('now')", "Quit now"), Binding("escape,n", "answer('cancel')", "Don't quit")]

    def __init__(self, describe, *, title="Quitting…", waiting="Quitting when this finishes:",
                 consequence="Quit now ends at once: work in progress is lost, and everything already saved stays.",
                 can_cancel=True, clock=time.monotonic):
        super().__init__()
        self.describe, self.title_text, self.waiting = describe, title, waiting
        self.consequence, self.can_cancel, self.clock = consequence, can_cancel, clock
        self.started = clock()

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            yield Static(Text(self.waiting))
            yield Static("", id="quit-wait-work")
            yield Static("", id="quit-wait-elapsed", classes="dialog-help")
            with Horizontal(classes="dialog-buttons"):
                if self.can_cancel:
                    yield Button("Don't quit", id="cancel", variant="primary")
                yield Button("Quit now", id="now", variant="error")
            yield Static(Text(self.consequence + " Q quits now" + ("; Escape keeps working." if self.can_cancel
                                                                     else ".")), classes="dialog-help")

    def on_mount(self):
        if self._never_composed():
            return
        self.query_one("#cancel" if self.can_cancel else "#now", Button).focus()
        self._refresh()
        self.set_interval(0.5, self._refresh)

    def _never_composed(self):
        """The work ended and the app is closing while this dialog opens: nothing is left to show."""
        return not self.query("#now")

    def _refresh(self):
        if self._dismissed_once or self._never_composed():
            return
        try:
            lines = list(self.describe())
        except Exception as error:  # noqa: BLE001 - the dialog must stay usable to quit now
            lines = [f"(could not tell what is running: {type(error).__name__})"]
        if not lines:
            self.dismiss("done")
            return
        self.query_one("#quit-wait-work", Static).update(Text("\n".join("• " + line for line in lines)))
        self.query_one("#quit-wait-elapsed", Static).update(
            Text(f"Waiting {int(self.clock() - self.started)} s"))

    def action_answer(self, value):
        if value == "cancel" and not self.can_cancel:
            return
        self.dismiss(value)

    def on_button_pressed(self, event):
        self.action_answer(event.button.id)


class KeysScreen(Dialog):
    """List every key an app binds, including ones the footer has no room for."""

    DEFAULT_CSS = BASE_CSS
    BINDINGS = [Binding("escape,question_mark,q", "close", "Close", priority=True)]

    def __init__(self, bindings, *, title="Keys"):
        super().__init__()
        self.title_text = title
        self.rows = []
        bindings = list(bindings)
        for binding in bindings:
            if binding.action.startswith(_VIM_ACTION):
                continue  # Summed up in one row below.
            keys = ", ".join(_key_name(key) for key in binding.key.split(","))
            detail = binding.description
            if binding.tooltip and binding.tooltip != binding.description:
                detail += " — " + binding.tooltip
            self.rows.append((keys, detail))
        self.rows.append(("Tab", "Move between the panels"))

    def compose(self) -> ComposeResult:
        # The vim keys are the app's (``VimKeysMixin``), whichever screen's keys are listed.
        vim = vim_help(binding for klass in type(self.app).__mro__ for binding in klass.__dict__.get("BINDINGS", []))
        if vim is not None and vim not in self.rows:
            self.rows.append(vim)
        text = Text()
        width = max((len(keys) for keys, _ in self.rows), default=0)
        for keys, description in self.rows:
            text.append(keys.ljust(width + 2), style="bold")
            text.append(description + "\n")
        from textual.containers import VerticalScroll
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            # A long list scrolls (arrows, j/k, PgUp/PgDn) instead of losing its last keys off the screen.
            with VerticalScroll(id="keys-list"):
                yield Static(text)
            yield Static("Escape closes; arrows scroll", classes="dialog-help")

    def on_mount(self):
        self.query_one("#keys-list").focus()

    def action_close(self):
        self.dismiss(None)


class DetailScreen(Dialog):
    """Show a long text (an error's saved detail, a record) in a scrollable dialog."""

    DEFAULT_CSS = BASE_CSS
    BINDINGS = [Binding("escape,enter,q", "close", "Close", priority=True)]

    def __init__(self, title, text):
        super().__init__()
        self.title_text, self.text = title, text

    def compose(self) -> ComposeResult:
        from textual.containers import VerticalScroll
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            with VerticalScroll():
                yield Static(Text(self.text), id="detail-text")
            yield Static("Escape closes", classes="dialog-help")

    def action_close(self):
        self.dismiss(None)


_KEY_NAMES = {"slash": "/", "space": "Space", "enter": "Enter", "escape": "Esc", "question_mark": "?",
              "tab": "Tab", "backspace": "Backspace", "delete": "Delete"}


def _key_name(key):
    key = key.strip()
    if key in _KEY_NAMES:
        return _KEY_NAMES[key]
    if key.startswith("ctrl+"):
        return "Ctrl+" + key[5:].upper()
    return key


class TextEditScreen(Dialog):
    """Edit multi-line text; Ctrl+S saves, Escape cancels (returns ``None``).

    ``validate(text)`` may raise ``ValueError``; its message is shown and the
    dialog stays open, so nothing invalid is ever handed back.
    """

    DEFAULT_CSS = BASE_CSS
    BINDINGS = [Binding("ctrl+s", "save", "Save", priority=True),
                Binding("escape", "cancel", "Cancel", priority=True)]

    def __init__(self, title, value, *, help_text="", validate=None, single_line=False):
        super().__init__()
        self.title_text, self.value, self.help_text = title, value, help_text
        self.validate = validate
        self.single_line = single_line

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            if self.single_line:
                yield Input(self.value, id="editor")
            else:
                yield TextArea(self.value, id="editor", soft_wrap=True)
            yield Static("", id="error", classes="dialog-error")
            yield Static(Text(self.help_text or "Ctrl+S saves · Escape cancels"), classes="dialog-help")

    def on_mount(self):
        self.query_one("#editor").focus()

    def text(self):
        editor = self.query_one("#editor")
        return editor.value if isinstance(editor, Input) else editor.text

    def action_save(self):
        text = self.text()
        if self.single_line:
            text = text.strip()
        if self.validate is not None:
            try:
                self.validate(text)
            except ValueError as error:
                self.query_one("#error", Static).update(Text(str(error)))
                return
        self.dismiss(text)

    def on_input_submitted(self, event):
        self.action_save()

    def action_cancel(self):
        self.dismiss(None)


def direction_editor(value, *, where="", note=""):
    """The one dialog for typing a passage's delivery direction (review-ui, verify-attribution, the run shell).

    The question is ``attribution_edits.direction_question``, checked as it is
    saved: a direction over the limit keeps the dialog open with the reason.
    Returns the typed text through ``dismiss`` (``None`` when cancelled).
    """
    from .attribution_edits import direction_question
    return ask_screen(direction_question(value, where=where, note=note))


def ask_screen(ask):
    """The terminal's dialog for one flow question (``ui_flows``), or None for one it draws otherwise
    (waiting, playing, opening another screen)."""
    from . import ui_flows
    if isinstance(ask, ui_flows.Choice) and [option.value for option in ask.choices] in (
            ["save", "discard", "stay"], ["discard", "stay"]):
        return UnsavedChangesScreen(ask.title, ask=ask)  # leaving unsaved work: s, d and Escape answer it
    if isinstance(ask, ui_flows.Choice):
        return ChoiceScreen(ask.title, [(option.value, option.label) for option in ask.choices],
                            help_text=ask.help, filterable=ask.filterable, filter_text=ask.filter,
                            disabled=[option.value for option in ask.choices if option.disabled])
    if isinstance(ask, ui_flows.Multi):
        return MultiChoiceScreen(ask.title, [(option.value, option.label) for option in ask.choices],
                                 selected=ask.selected, help_text=ask.help, minimum=ask.minimum, order=ask.order,
                                 too_few=ask.too_few)
    if isinstance(ask, ui_flows.Text):
        def validate(text):
            ask.check(text)
        return TextEditScreen(ask.title, ask.initial, help_text=ask.help, single_line=ask.single_line,
                              validate=validate)
    if isinstance(ask, ui_flows.Confirm):
        return ConfirmScreen(ask.message, title=ask.title, yes=ask.yes, no=ask.no, danger=ask.danger)
    if isinstance(ask, ui_flows.NewCharacter):
        from .speaker_tui import NewVoiceScreen
        return NewVoiceScreen()
    if isinstance(ask, ui_flows.Speaker):
        from .speaker_tui import SpeakerScreen
        return SpeakerScreen(ask.view, actions=ask.actions, back=True, title=ask.title)
    return None


def run_flow(app, flow_function, *args, log, on_end, play=None, opens=None, **kwargs):
    """Run a flow (``ui_flows``) with the terminal's dialogs.

    Each question becomes its dialog (``ask_screen``); a cancelled dialog ends
    the flow with ``Cancelled``. ``Wait`` computes on a worker thread, ``Play``
    calls ``play(audio, label)``, ``Open`` pushes ``opens[what](ask)`` (a screen
    whose dismissal is the answer). ``Run`` works where it is ("now") or on a
    worker in its lane's group. ``on_end(ending, result)`` gets the ending and,
    for ``Run``, what its work returned; ``log(text, severity)`` says notes and refusals.
    """
    from . import ui_flows
    try:
        flow, item = ui_flows.begin(flow_function, *args, **kwargs)
    except ValueError as error:
        log(str(error), "warning")
        return

    def step(item):
        if isinstance(item, ui_flows.Ending):
            return finish(item)
        if isinstance(item, ui_flows.Wait):
            def compute():
                value = item.compute()
                app.call_from_thread(answer, value)
            app.run_worker(compute, thread=True, group=item.lane)
            return
        if isinstance(item, ui_flows.Play):
            return answer(play(item.audio, item.title) if play else "stopped")
        if getattr(item, "note", ""):
            log(item.note, "info")
        if isinstance(item, ui_flows.Open):
            screen = (opens or {}).get(item.what)
            if screen is None:
                log(f"This screen cannot open {item.what} here.", "warning")
                return finish(flow.cancel())
            app.push_screen(screen(item), dismissed)
            return
        app.push_screen(ask_screen(item), dismissed)

    def dismissed(value):
        # A confirm's No ends the flow as cancelling does (its dialog answers False).
        if value is None or value is False and isinstance(flow.ask, ui_flows.Confirm):
            return finish(flow.cancel())
        answer(value)

    def answer(value):
        try:
            following = flow.answer(value)
        except ValueError as error:
            log(str(error), "warning")
            return finish(flow.cancel())
        step(following)

    def finish(ending):
        if isinstance(ending, ui_flows.Refused):
            log(ending.reason, "warning")
            on_end(ending, None)
        elif isinstance(ending, ui_flows.Run):
            if ending.starting:
                log(ending.starting, "info")
            if ending.lane == "now":
                on_end(ending, ending.work())
                return

            def work():
                result = ending.work()
                app.call_from_thread(on_end, ending, result)
            app.run_worker(work, thread=True, group=ending.lane, exclusive=ending.lane == "save")
        elif isinstance(ending, ui_flows.Done) and ending.detail is not None:
            app.push_screen(DetailScreen(ending.detail_title, ending.detail))
            on_end(ending, None)
        else:
            on_end(ending, None)

    step(item)


def flow_bindings(flows, *ids, priority=()):
    """Textual key bindings for registered flows (``ui_flows.FlowSpec``), in the order given (every flow when
    none is named); ``priority``: the flow IDs whose keys come before a focused widget's own."""
    return [Binding(flows[flow_id].keys, f"flow('{flow_id}')", flows[flow_id].label, show=flows[flow_id].show,
                    tooltip=flows[flow_id].help, priority=flow_id in priority) for flow_id in ids or flows]


def first_enabled(choices, start=0):
    """The first option of ``choices`` at or after ``start`` that can be chosen (headings are disabled), or None."""
    return next((index for index in range(start, choices.option_count)
                 if not choices.get_option_at_index(index).disabled), None)


def move_highlight(choices, step):
    """Move ``choices``' highlight to the next option that can be chosen, ``step`` 1 down or -1 up; stays at the ends."""
    if choices.highlighted is None:
        choices.highlighted = first_enabled(choices)
        return
    index = choices.highlighted + step
    while 0 <= index < choices.option_count:
        if not choices.get_option_at_index(index).disabled:
            choices.highlighted = index
            return
        index += step


class FilterBox(Input):
    """The filter box of every list: what is typed filters the list (``tui_support.matches``).

    The same keys in every one: Up and Down move the list's highlight while
    the box keeps the typing; Enter chooses (the screen's ``on_input_submitted``);
    ``/`` as the first character is the filter key itself, so it is not typed.
    In a list that marks (``marks=True``) Space marks the highlighted entry
    unless it follows a typed letter (then it is part of the filter).
    ``target`` selects the list on the same screen.
    """

    def __init__(self, *args, target="#choices", marks=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.target, self.marks = target, marks
        self._typing = False

    def _leaves(self, key):
        return self.marks and key == "space" and (not self.value.strip() or not self._typing)

    def check_consume_key(self, key, character):
        return False if self._leaves(key) else super().check_consume_key(key, character)

    async def _on_key(self, event):
        if event.key in ("up", "down"):
            event.prevent_default()
            event.stop()
            self._typing = False
            move_highlight(self.screen.query_one(self.target), 1 if event.key == "down" else -1)
            return
        if self._leaves(event.key) or (event.key == "slash" and not self.value):
            event.prevent_default()  # Input's own handler would type it; the screen's Space marks instead
            return
        if event.is_printable:
            self._typing = True


class InlineFilter(Input):
    """A screen's own filter box above its table or log (cast ``/``, run shell ``/``): hidden until ``open()``.

    It filters as it is typed, like ``FilterBox``; Enter, Escape, Up or Down
    go back to the list (``back()``), and an empty box hides again.
    """

    DEFAULT_CSS = "InlineFilter { display: none; } InlineFilter.visible { display: block; }"

    def __init__(self, *args, back=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.back = back or (lambda: None)

    def open(self):
        self.add_class("visible")
        self.focus()

    def leave(self):
        if not self.value:
            self.remove_class("visible")
        self.back()

    async def _on_key(self, event):
        if event.key in ("escape", "up", "down"):
            event.prevent_default()
            event.stop()
            self.leave()
            return
        if event.key == "slash" and not self.value:
            event.prevent_default()  # the key that opened it
            return

    async def action_submit(self):
        await super().action_submit()
        self.leave()


class ChoiceScreen(Dialog):
    """Choose one of ``options`` (``[(value, label)]``); type to filter, Escape cancels.

    ``filter_text`` is in the filter box when it opens; ``disabled`` values are
    listed but cannot be chosen. A list that plays what it offers comes back
    while it plays, so Space stops it and ``>`` changes its speed here too
    (Textual checks no app bindings under a modal screen; in a filter box both are typed).
    """

    DEFAULT_CSS = BASE_CSS
    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True),
                Binding("space", "playback('stop')", "Stop", show=False),
                Binding("greater_than_sign", "playback('toggle_speed')", "Speed", show=False)]

    def __init__(self, title, options, *, help_text="", filterable=True, filter_text="", disabled=()):
        super().__init__()
        self.title_text, self.options, self.help_text = title, list(options), help_text
        # Not ``self.disabled``: that is Textual's own, and would switch the whole screen off.
        self.filterable, self.filter_text, self.unavailable = filterable, filter_text, list(disabled)

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            if self.filterable:
                yield FilterBox(self.filter_text, placeholder="Type to filter", id="choice-filter")
            yield OptionList(*self._options(self.filter_text if self.filterable else ""), id="choices")
            yield Static(Text(self.help_text or "Enter chooses · Escape cancels"), classes="dialog-help")

    def action_playback(self, what):
        playback = getattr(self.app, "playback", None)
        if playback is not None:
            getattr(playback, what)()

    def _options(self, text):
        return [Option(Text(label), id=str(index), disabled=value in self.unavailable)
                for index, (value, label) in enumerate(self.options) if matches(text, label)]

    def on_mount(self):
        self.query_one("#choice-filter" if self.filterable else "#choices").focus()
        choices = self.query_one("#choices", OptionList)
        choices.highlighted = first_enabled(choices)

    def on_input_changed(self, event):
        choices = self.query_one("#choices", OptionList)
        choices.clear_options()
        choices.add_options(self._options(event.value))
        choices.highlighted = first_enabled(choices)

    def on_input_submitted(self, event):
        choices = self.query_one("#choices", OptionList)
        index = choices.highlighted if choices.highlighted is not None else first_enabled(choices)
        if index is not None:
            self.dismiss(self.options[int(choices.get_option_at_index(index).id)][0])

    def on_option_list_option_selected(self, event):
        self.dismiss(self.options[int(event.option.id)][0])

    def action_cancel(self):
        self.dismiss(None)


class UnsavedChangesScreen(ChoiceScreen):
    """Leaving unsaved work, asked the same way on every screen: Save (``s``), Discard (``d``) or Stay (Escape).

    Dismisses with ``"save"``, ``"discard"`` or ``"stay"``. ``summary`` says
    what is unsaved; ``leave`` what happens next (``quit``, ``show the cast``);
    ``can_save=False`` when saving is not possible now (only Discard and Stay).
    """

    BINDINGS = [Binding("s", "pick('save')", "Save", show=False), Binding("d", "pick('discard')", "Discard", show=False)]

    def __init__(self, summary, *, leave="quit", can_save=True, save_note="", ask=None):
        from .ui_flows import unsaved_choice
        # ``ask``: a flow's ``ui_flows.unsaved_choice`` question, drawn with its own words.
        ask = ask or unsaved_choice(summary, leave=leave, can_save=can_save, save_note=save_note)
        self.can_save = any(option.value == "save" for option in ask.choices)
        super().__init__(ask.title, [(option.value, option.label) for option in ask.choices], filterable=False,
                         help_text=ask.help)

    def action_pick(self, value):
        if value != "save" or self.can_save:
            self.dismiss(value)

    def action_cancel(self):
        self.dismiss("stay")


def ask_unsaved(app, summary, *, discard, save=None, leave="quit", save_note=""):
    """Ask before leaving unsaved work (``UnsavedChangesScreen``); run ``save()`` or ``discard()`` for the answer.

    ``save`` is None when the work cannot be saved now; Stay does nothing.
    """
    def chosen(choice):
        if choice == "save" and save is not None:
            save()
        elif choice == "discard":
            discard()
    app.push_screen(UnsavedChangesScreen(summary, leave=leave, can_save=save is not None, save_note=save_note), chosen)


class MultiChoiceScreen(Dialog):
    """Choose one option, or mark several (Space) and choose them together; Escape cancels.

    ``options`` is ``[(value, label)]``; a value of ``None`` means "none of
    them" and always returns ``[]``. Enter returns the highlighted option
    alone, unless it is marked or two or more are marked: then it returns the
    marked ones, in the order they were marked (``order="options"``: in the
    options' order). With ``minimum``, Enter always returns the marked ones and
    refuses fewer than ``minimum`` with ``too_few`` (speakers said together: 2;
    parts of speech: 1). Typing filters the list (``FilterBox``); Space marks the
    highlighted option, except right after a typed letter, where it is a space.
    Marks are kept while the filter hides them, and listed under the list.
    Subclasses turn the values into their answer in ``finish``.
    """

    DEFAULT_CSS = BASE_CSS + """
    MultiChoiceScreen OptionList { height: auto; max-height: 20; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True),
                Binding("space", "toggle", "Mark", show=False)]

    def __init__(self, title, options, *, selected=(), help_text="", minimum=None, order="marked", too_few=None):
        super().__init__()
        self.title_text, self.options, self.help_text = title, list(options), help_text
        self.marked = [value for value in selected if value is not None]
        self.minimum, self.order = minimum, order
        self.too_few = too_few or f"Mark at least {minimum}."
        self._shown = []

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.title_text), classes="dialog-title")
            yield FilterBox(placeholder="Type to filter", id="choice-filter", marks=True)
            yield OptionList(id="choices")
            yield Static("", id="choice-marked", classes="dialog-help")
            yield Static(Text(self.help_text or "Enter chooses the highlighted one, or the marked ones · "
                                                "Space marks · Escape cancels"),
                         classes="dialog-help")

    def _label(self, value, label):
        if value is None:
            return Text(("[x] " if not self.marked else "[ ] ") + label, style="italic")
        return Text(("[x] " if value in self.marked else "[ ] ") + label)

    def _fill(self, text, keep=None):
        self._shown = [index for index, (_, label) in enumerate(self.options) if matches(text, label)]
        choices = self.query_one("#choices", OptionList)
        choices.clear_options()
        choices.add_options([Option(self._label(*self.options[index]), id=str(index)) for index in self._shown])
        if self._shown:
            position = self._shown.index(keep) if keep in self._shown else 0
            choices.highlighted = position
        labels = dict(self.options)
        self.query_one("#choice-marked", Static).update(
            Text("Marked: " + ", ".join(labels.get(value, str(value)) for value in self.marked)) if self.marked else "")

    def on_mount(self):
        self._fill("")
        first = next((index for index, (value, _) in enumerate(self.options) if value in self.marked), None)
        if first is not None:
            self.query_one("#choices", OptionList).highlighted = self._shown.index(first)
        self.query_one("#choice-filter", Input).focus()

    def _highlighted(self):
        choices = self.query_one("#choices", OptionList)
        if not choices.option_count or choices.highlighted is None:
            return None
        return int(choices.get_option_at_index(choices.highlighted).id)

    def on_input_changed(self, event):
        self._fill(event.value)

    def action_toggle(self):
        index = self._highlighted()
        if index is None:
            return
        value = self.options[index][0]
        if value is None:
            self.marked.clear()
        elif value in self.marked:
            self.marked.remove(value)
        else:
            self.marked.append(value)
        self._fill(self.query_one("#choice-filter", Input).value, keep=index)

    def _choose(self, index):
        value = self.options[index][0] if index is not None else None
        if self.minimum is not None:
            if len(self.marked) < self.minimum:
                self.notify(self.too_few, severity="warning")
            else:
                self.finish(self._ordered(self.marked))
        elif index is None:
            return
        elif value is None:
            self.finish([])
        elif len(self.marked) >= 2 or value in self.marked:
            self.finish(self._ordered(self.marked))
        else:
            self.finish([value])

    def _ordered(self, values):
        if self.order == "options":
            return [value for value, _ in self.options if value in values]
        return list(values)

    def finish(self, values):
        self.dismiss(values)

    def on_input_submitted(self, event):
        self._choose(self._highlighted())

    def on_option_list_option_selected(self, event):
        self._choose(int(event.option.id))

    def action_cancel(self):
        self.dismiss(None)






def confirm(app, message, then, *, title="Confirm", **options):
    """Ask ``message`` in a ``ConfirmScreen`` and run ``then()`` on yes (``options``: ``yes``, ``danger``)."""
    app.push_screen(ConfirmScreen(message, title=title, **options), lambda yes: yes and then())


def attempt(app, action, *, log=None, errors=(ValueError, RuntimeError, OSError), failed=None):
    """Run ``action()``; one of ``errors`` is shown as an error notification (and ``log(text, "error")``).

    Returns the action's result, or ``failed`` after an error.
    """
    try:
        return action()
    except errors as error:
        text = described(error)
        if log is not None:
            log(text, "error")
        app.notify(text, severity="error", timeout=10)
        return failed


def from_any_thread(app, function, *args, ui_thread=None):
    """Run ``function`` on ``app``'s own thread, from any thread; nothing once the app has closed.

    On the app's thread (``ui_thread``, recorded when the screen mounted) it
    runs at once; from a worker it runs there and the worker waits for it.
    Every controller callback and worker report uses this, so a job finishing
    as the screen closes never raises.
    """
    if ui_thread is not None and threading.get_ident() == ui_thread:
        return function(*args)
    try:
        return app.call_from_thread(function, *args)
    except RuntimeError:
        return None  # The app is closing (or already gone): nothing is left to draw.


SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class BusyBanner(Static):
    """A banner across a screen while a model request runs, so it cannot be missed (accents, cast).

    ``show(jobs)`` (a ``tui_jobs.JobQueue``'s jobs, read on every timer tick)
    shows the first active job of ``lanes`` (all lanes when None) with a
    spinner and its time, then ``note``; hidden when none runs. Returns
    whether one runs.
    """

    DEFAULT_CSS = """
    BusyBanner { display: none; height: auto; padding: 0 1; background: $warning 25%; color: $text;
                 text-style: bold; border: heavy $warning; }
    BusyBanner.running { display: block; }
    """

    def __init__(self, *, lanes=None, note="", **kwargs):
        super().__init__("", **kwargs)
        self.lanes, self.note = (set(lanes) if lanes is not None else None), note

    def show(self, jobs):
        active = [job for job in jobs if job.active and (self.lanes is None or job.lane in self.lanes)]
        self.set_class(bool(active), "running")
        if not active:
            return False
        job = next((job for job in active if job.started is not None), active[0])
        now = time.monotonic()
        seconds = int(job.elapsed(now)) if job.started is not None else 0
        text = Text(f"{SPINNER[int(now * 8) % len(SPINNER)]} Asking the model: {job.label} — {seconds} s",
                    style="bold")
        if self.note:
            text.append("\n" + self.note, style="")
        self.update(text)
        return True


class ChoiceRow(Horizontal):
    """A question's lettered answers as a row of buttons, ``[(letter, label)]`` or ``(letter, label, variant)``.

    Every button reads ``[X] label`` and answers its screen with its letter
    (``screen.dismiss``); the letter keys are the screen's own (``QuestionScreen``
    binds them, ``PromptScreen`` reads them). Used by every lettered question.
    """

    DEFAULT_CSS = "ChoiceRow { height: auto; margin-top: 1; } ChoiceRow Button { margin-right: 2; }"

    def __init__(self, choices, **kwargs):
        super().__init__(**kwargs)
        self.choices = [tuple(choice) for choice in choices]

    def compose(self) -> ComposeResult:
        for letter, label, *variant in self.choices:
            yield Button(Text(f"[{letter.upper()}] {label}"), id=f"choice-{letter}",
                         variant=variant[0] if variant else "default")

    def focus_first(self):
        if self.choices:
            self.query_one(f"#choice-{self.choices[0][0]}", Button).focus()

    def on_button_pressed(self, event):
        if event.button.id and event.button.id.startswith("choice-"):
            event.stop()
            self.screen.dismiss(event.button.id.removeprefix("choice-"))




class PromptScreen(Dialog):
    """A question the command asks on its terminal, answered in a dialog.

    The command's recent output scrolls above; the question itself always
    stays visible at the bottom. Lettered choices (``[A] … / [L] …``) become
    buttons, and pressing a choice's letter answers at once; any other
    question takes a typed line. Escape ends input, exactly like Ctrl-D on a
    terminal (the commands treat it as leaving things unchanged); it
    dismisses with ``None``.
    """

    DEFAULT_CSS = BASE_CSS + """
    PromptScreen .dialog { height: 90%; }
    PromptScreen #prompt-context { height: 1fr; border: round $primary-background; padding: 0 1; }
    PromptScreen #prompt-question { text-style: bold; margin-top: 1; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True)]

    def __init__(self, text, question=None):
        super().__init__()
        if question is None:
            lines = text.rstrip("\n").split("\n")
            question, text = lines[-1], "\n".join(lines[:-1])
        self.text, self.question = text, question.strip()
        self.choices = prompt_choices(self.question)

    def compose(self) -> ComposeResult:
        from textual.containers import VerticalScroll
        with Vertical(classes="dialog"):
            yield Label("The command asks", classes="dialog-title")
            if self.text.strip():
                with VerticalScroll(id="prompt-context"):
                    yield Static(Text(self.text))
            yield Static(Text(self.question.strip() or "Answer:"), id="prompt-question")
            if self.choices:
                yield ChoiceRow(self.choices, id="prompt-choices")
            yield Input(id="answer", placeholder="Or type an answer and press Enter" if self.choices else
                        "Type an answer and press Enter")
            yield Static(Text(("Press a choice's letter (or its button) to answer · " if self.choices else "")
                              + "Escape ends input, which leaves things unchanged"), classes="dialog-help")

    def on_mount(self):
        if self.text.strip():
            self.query_one("#prompt-context").scroll_end(animate=False)
        if self.choices:
            self.query_one(ChoiceRow).focus_first()
        else:
            self.query_one("#answer", Input).focus()

    def on_key(self, event):
        # A choice's letter answers at once, unless the person is typing in the box.
        if not self.choices or isinstance(self.focused, Input):
            return
        match = letter_of(event.character, self.choices)
        if match is not None:
            event.stop()
            self.dismiss(match)

    def on_input_submitted(self, event):
        self.dismiss(event.value)

    def action_cancel(self):
        self.dismiss(None)


class PromptBridge:
    """Line prompts from a worker thread, answered in a ``PromptScreen`` (a ``question_channel.QuestionChannel``
    whose questions open on ``app``).

    Text written to ``output`` accumulates per thread until that thread calls
    ``input.readline()``; the accumulated text becomes the dialog's question.
    Must never be used from the UI thread itself (that would deadlock).
    """

    def __init__(self, app, *, on_answer=None):
        from .question_channel import QuestionChannel
        self.app = app
        self.channel = QuestionChannel(self.answer, on_answer=on_answer)
        self.output, self.input = self.channel.output, self.channel.input

    def ask(self):
        return self.channel.ask_line()

    def answer(self, question):
        """The answer to a ``question_channel.Question`` on its screen (``tui_questions``)."""
        def make():
            from .tui_questions import screen_for
            return screen_for(question)
        return self.show(make)

    def show(self, make_screen):
        """Open ``make_screen()`` (built on the UI thread) and wait for its dismissal value."""
        answered = threading.Event()
        result = {"value": None}

        def done(value):
            result["value"] = value
            answered.set()

        self.app.call_from_thread(lambda: self.app.push_screen(make_screen(), done))
        self._wait(answered)
        return result["value"]

    def _wait(self, answered):
        """Wait for the answer; a screen that closed meanwhile answers nothing (end of input), so a
        worker asking a question never keeps the process from ending."""
        while not answered.wait(0.2):
            if not getattr(self.app, "is_running", True):
                return


def _cell(value):
    # Plain strings are shown literally: a book or voice name may contain [brackets].
    return Text(value) if isinstance(value, str) else value


def _same(before, after):
    """Whether a cell would look the same (rich's ``Text ==`` ignores the text's own style)."""
    if isinstance(before, Text) and isinstance(after, Text):
        return before == after and str(before.style) == str(after.style) and before.justify == after.justify
    return type(before) is type(after) and before == after


def sync_table(table: DataTable, rows):
    """Show ``rows`` (``[(key, cells)]``) in ``table`` without moving what the person is looking at.

    The same keys in the same order (most updates: a status changes) only
    update the cells that changed, so the cursor and scroll position stay
    exactly where they are. Added, removed or reordered rows rebuild the
    table, then keep the highlighted row on the same line of the screen
    (``clear`` alone would scroll back to the top).
    """
    keys = [key for key, _ in rows]
    current = [row_key.value for row_key in table.rows]
    if current == keys:
        columns = [column.key for column in table.ordered_columns]
        for key, cells in rows:
            shown = table.get_row(key)
            for column, before, value in zip(columns, shown, map(_cell, cells)):
                if not _same(before, value):
                    # Widen the column when the value grows (1421/5830, not 1421/5).
                    table.update_cell(key, column, value, update_width=True)
        return keys
    cursor, line = None, 0
    if table.row_count:
        try:
            cursor = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
            line = table.cursor_row - round(table.scroll_y)
        except Exception:
            cursor = None
    scroll_y = table.scroll_y
    table.clear()
    for key, cells in rows:
        table.add_row(*map(_cell, cells), key=key)
    if cursor in keys:
        index = keys.index(cursor)
        table.move_cursor(row=index, scroll=False)
        target = max(0, index - line)
    else:
        target = scroll_y
    # The new rows' heights are measured on the next refresh; scroll then.
    table.call_after_refresh(table.scroll_to, y=target, animate=False)
    return keys


class Playback:
    """Listening in a full-screen screen, the same on every screen that plays audio to a person.

    ``host`` is the ``App`` or screen whose workers play; ``player`` an
    ``audition.AudioPlayer`` (``start``/``poll``/``stop``/``restart`` and its
    speed); ``report(text, severity)`` says what happened where that screen
    says things (its log, its message line); ``changed()`` redraws whatever
    shows the playing state (``status``) or the speed (``help``).

    The player is only ever started, polled and restarted on a worker thread:
    starting at 2x with a player that has no rate option makes an FFmpeg copy
    first, which would freeze the screen. ``play`` starts one take (a newer
    play replaces it), Space's ``stop`` ends it, ``toggle_speed`` switches
    1x/2x and restarts what plays, and quitting calls ``stop_now``. A worker
    that already blocks (``pronounce``'s tool) plays with ``play_here``.
    """

    POLL_SECONDS = 0.05

    def __init__(self, host, player, *, report, changed=None):
        self.host, self.player, self.report, self.changed = host, player, report, changed
        self.playing = None  # what plays: its label
        self.key = None  # the caller's own name for it (a voice and take), or None
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._token = 0
        self._stopped = False
        self._restart = False
        self._app = None

    def _application(self):
        """The ``App`` (found on the UI thread the first time: a worker thread cannot look it up)."""
        if self._app is None:
            self._app = self.host if hasattr(self.host, "call_from_thread") else self.host.app
        return self._app

    def _changed(self):
        if self.changed is not None:
            self.changed()

    def _next(self, *, stopped):
        with self._lock:
            self._token += 1
            self._stopped, self._restart = stopped, False
            return self._token

    def _current(self, token):
        with self._lock:
            return token == self._token

    def _from_worker(self, function, *args):
        from_any_thread(self._application(), function, *args)

    def _loop(self, token, source):
        """Start ``source`` (a path or a list of paths played one after another, or a function returning
        either: a voice's clips) and wait: True when it played to its end."""
        with self._start_lock:  # One start at a time, so a replaced take never starts after its replacement.
            if not self._current(token):
                return False
            path = source() if callable(source) else source
            if not self._current(token):
                return False
        paths = list(path) if isinstance(path, (list, tuple)) else [path]
        for item in paths:
            with self._start_lock:
                if not self._current(token):
                    return False
                self.player.start(item)
            if not self._wait(token):
                return False
        return True

    def _wait(self, token):
        """Wait for the started file: True when it played to its end, False when stopped or replaced."""
        while True:
            with self._lock:
                current, stopped = token == self._token, self._stopped
                restart, self._restart = (self._restart and current), (self._restart and not current)
            if not current or not getattr(self._application(), "is_running", True):
                if stopped or current:  # stopped, or the app closed: nothing may go on playing
                    self.player.stop()
                return False
            if restart:
                again = getattr(self.player, "restart", None)
                if callable(again):
                    again()
            if not self.player.poll():
                return True
            time.sleep(self.POLL_SECONDS)

    def play(self, source, label, *, key=None):
        """Play ``source`` (a path, or a function returning one, called on the worker) as ``label``."""
        from .renderer import playback_speed
        self._application()
        token = self._next(stopped=False)
        self.playing, self.key = label, key
        self.report(f"Playing {label} (Space stops)", "info")
        self._changed()

        def work():
            try:
                done = self._loop(token, source)
            except Exception as error:  # noqa: BLE001 - playback trouble is reported, never closes the screen
                self._from_worker(self._ended, token, playback_speed.failed(error, label), "error")
                return
            if done:
                self._from_worker(self._ended, token, playback_speed.FINISHED, "info")
        self.host.run_worker(work, thread=True, group="playback")

    def play_here(self, source, label, *, player=None):
        """Play on this (worker) thread until the end (True) or a stop (False); errors are raised."""
        if player is not None:
            self.player = player
        token = self._next(stopped=False)
        self.playing, self.key = label, None
        self._from_worker(self._changed)
        try:
            return self._loop(token, source)
        finally:
            if self._current(token):
                self.playing = None
                self._from_worker(self._changed)

    def _ended(self, token, text, severity):
        if not self._current(token):
            return  # Stopped or replaced: that was said then.
        self.playing = self.key = None
        self.report(text, severity)
        self._changed()

    def stop(self, *, quiet=False):
        """Stop what plays (Space); the worker stops the player, so this never waits."""
        self._next(stopped=True)
        if self.playing is None:
            return
        self.playing = self.key = None
        if not quiet:
            from .renderer import playback_speed
            self.report(playback_speed.STOPPED, "info")
        self._changed()

    def stop_now(self):
        """Stop at once, waiting for the player (quitting)."""
        self.stop(quiet=True)
        try:
            if self.player is not None:
                self.player.stop()
        except (ValueError, OSError):
            pass

    def toggle_speed(self):
        """``>``: switch every playback between 1x and 2x; a take playing starts again at the new speed."""
        from .renderer import playback_speed
        playback_speed.toggle(self.player, restart=False)
        with self._lock:
            self._restart = self.playing is not None
        self.report(playback_speed.toggled_notice(self.player), "info")
        self._changed()

    def status(self):
        """``playing take 2 (Space stops)`` while something plays, else ``""``."""
        return f"playing {self.playing} (Space stops)" if self.playing is not None else ""

    def help(self):
        from .renderer import playback_speed
        return playback_speed.help_text(self.player)


def highlighted_key(table: DataTable):
    if not table.row_count:
        return None
    try:
        return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
    except Exception:
        return None


def log_line(seconds, severity, text, *, prefix=()):
    """One log line as every screen shows it: time since start (dim), ``prefix`` parts (bold), the text in its severity's style."""
    line = Text(format_seconds(seconds) + " ", style="dim")
    for part in prefix:
        line.append(part, style="bold")
    line.append(text, style=SEVERITY_STYLES.get(severity, ""))
    return line


class FollowsNewest:
    """A list whose newest entry is its last, kept in view as entries come (``follow_newest``).

    A person who scrolls back is left where they are until they return to the end, or until an entry comes more than
    ``HOLD_SECONDS`` after they last moved in it. The web page's ``follow.ts`` keeps the same rule. Mix in before the
    Textual widget. Textual's own ``anchor`` is not used: it never returns to the end by itself, and ``sync_table``'s
    scrolling would release it.
    """
    HOLD_SECONDS = 60
    _moved_away = None  # when the person last moved in the list, away from its end

    def follows(self):
        if self._moved_away is not None and time.monotonic() - self._moved_away > self.HOLD_SECONDS:
            self._moved_away = None
        return self._moved_away is None

    def follow_newest(self):
        if self.follows():
            self.scroll_end(animate=False, x_axis=False)

    def _away(self):
        """Whether the person's scrolling leaves the end out of view (its target: scrolling is animated)."""
        return round(self.scroll_target_y) < self.max_scroll_y

    def _away_by_key(self):
        return self._away()

    def _person_moved(self, away):
        self._moved_away = time.monotonic() if away() else None

    # Textual calls these beside the widget's own handlers; each looks once the widget has done its scrolling.

    def on_mouse_scroll_up(self):
        self.call_after_refresh(self._person_moved, self._away)

    on_mouse_scroll_down = on_scroll_to = on_scroll_up = on_scroll_down = on_mouse_scroll_up

    def on_key(self):
        self.call_after_refresh(self._person_moved, self._away_by_key)

    def on_resize(self):
        if self._moved_away is None:
            self.scroll_end(animate=False, x_axis=False)


class MessageLog(FollowsNewest, RichLog):
    """A screen's log: ``sync`` writes new ``(time, severity, text)`` records, ``write_line`` one line now."""

    def __init__(self, **kwargs):
        super().__init__(wrap=True, markup=False, highlight=False, **kwargs)
        self._last = None  # the last record written
        self._started = time.monotonic()

    def write(self, content, width=None, expand=False, shrink=True, scroll_end=None, animate=False):
        return super().write(content, width, expand, shrink, self.follows() if scroll_end is None else scroll_end, animate)

    def clear(self):
        self._moved_away = None  # other lines follow (a filter changed): their newest is shown
        return super().clear()

    def sync(self, messages, *, started=None):
        # Continue after the last record written, found by identity: a bounded log drops its oldest records as new
        # ones come, so a count of written records would stop matching (and the log stop) once it is full.
        messages = list(messages)
        start = next((index + 1 for index in range(len(messages) - 1, -1, -1) if messages[index] is self._last), 0)
        origin = self._started if started is None else started
        for stamp, severity, text in messages[start:]:
            self.write(log_line(stamp - origin, severity, text))
        self._last = messages[-1] if messages else None

    def write_line(self, text, severity=None):
        """Write ``text`` stamped now; its severity read from its own markers (``run_events.classify``) when not given."""
        from .run_events import classify
        self.write(log_line(time.monotonic() - self._started, severity or classify(text), str(text)))


class JobsTable(FollowsNewest, DataTable):
    """Background jobs: state, elapsed time, label, and why a failed one failed (``tui_jobs.error_headline``).

    A new job is scrolled to, and highlighted unless the person is in the table (keys act on the highlighted job).
    """

    def on_mount(self):
        self.cursor_type = "row"
        self.add_columns("State", "Time", "Job", "Error")

    def show(self, jobs, now=None):
        from .tui_jobs import error_headline
        now = time.monotonic() if now is None else now
        rows = []
        for job in jobs:
            state = Text(job.state, style=JOB_STYLES.get(job.state, ""))
            rows.append((str(job.job_id), (state, format_seconds(job.elapsed(now)), job.label,
                                           error_headline(job.error or job.waiting, 200))))
        newest = next(reversed(self.rows)).value if self.rows else None
        keys = sync_table(self, rows)
        if keys and keys[-1] != newest and self.follows():
            if not self.has_focus:
                self.move_cursor(row=len(keys) - 1, scroll=False)
            self.follow_newest()
        return keys

    def _away_by_key(self):
        return self.cursor_row < self.row_count - 1

    def on_click(self):
        self.call_after_refresh(self._person_moved, self._away_by_key)
