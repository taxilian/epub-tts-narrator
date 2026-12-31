"""Full-screen casting (Textual): browse, play, compare, generate, accept, and edit voices.

Only the layout and key handling live here; every decision and action is in
``cast_tui_model.CastController`` so it can be tested without a terminal.
Import this module only after ``tui_support.wants_tui`` said yes.
"""

from __future__ import annotations

import inspect
import threading
import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Label, SelectionList, Static

from epub_tts_narrator.tui_jobs import described as _described
from epub_tts_narrator.tui_widgets import (
    BASE_CSS, CapturePrintMixin, VimKeysMixin, DetailScreen, Dialog, JobsTable, BusyBanner, InlineFilter, KeysScreen,
    attempt, flow_bindings, from_any_thread, MessageLog, Playback, ask_unsaved, highlighted_key, run_flow, sync_table,
)
from epub_tts_narrator.ui_flows import Done, Open, Run

from .cast_flows import CLONE_HELP, FLOWS, REVISE_SCOPES
from .shared_cast_flows import FLOWS as SHARED_FLOWS
from .cast_tui_model import SHARED_MARK, SHOW_ALL_WORDS, STATUS_FILTERS, CastController, candidate_rows, label, share_note


STATUS_STYLES = {
    "failed": "bold red", "generating": "bold cyan", "queued": "cyan", "needs regeneration": "yellow",
    "missing": "bold black on yellow", "pending": "magenta", "accepted": "green", "shared": "blue",
    "derived": "blue", "inherited": "dim green",
}


def word_changes(before, after):
    """``after`` with the words it added in green and the words it dropped struck through in red."""
    from .cast_editors import word_changes as pieces
    styles = {"removed": "red strike", "added": "bold green", "": ""}
    text = Text()
    for words, tone in pieces(before, after):
        text.append(words, style=styles[tone])
    return text


class RevisionScreen(Dialog):
    """Review the model's revised descriptions: every change is marked; Space unmarks one; Enter saves the marked.

    ``changes``: ``{voice_id: (now, revised)}``. Dismisses with the marked voice IDs to save, or None.
    """

    DEFAULT_CSS = BASE_CSS + """
    RevisionScreen .dialog { width: 90%; height: 90%; }
    RevisionScreen #revision-body { height: 1fr; }
    RevisionScreen #revision-voices { width: 34%; height: 1fr; }
    RevisionScreen #revision-scroll { width: 1fr; height: 1fr; border: round $primary-background; padding: 0 1; }
    """
    BINDINGS = [Binding("escape", "cancel", "Discard", priority=True),
                Binding("enter", "save", "Save marked", priority=True)]

    def __init__(self, changes, names, instructions):
        super().__init__()
        self.changes, self.names, self.instructions = changes, names, instructions

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(f"{len(self.changes)} revised description(s): {self.instructions}"),
                        classes="dialog-title")
            with Horizontal(id="revision-body"):
                yield SelectionList(*[(self.names.get(voice_id, voice_id), voice_id, True) for voice_id in self.changes],
                                    id="revision-voices")
                with VerticalScroll(id="revision-scroll"):
                    yield Static("", id="revision-detail")
            from .cast_editors import REVISION_HELP
            yield Static(Text(REVISION_HELP), classes="dialog-help")

    def on_mount(self):
        voices = self.query_one("#revision-voices", SelectionList)
        voices.focus()
        if self.changes:
            voices.highlighted = 0
            self.show(next(iter(self.changes)))

    def show(self, voice_id):
        before, after = self.changes[voice_id]
        text = Text(self.names.get(voice_id, voice_id) + "\n", style="bold")
        text.append("Now\n", style="dim")
        text.append(before + "\n\n")
        text.append("Revised\n", style="dim")
        text.append_text(word_changes(before, after))
        self.query_one("#revision-detail", Static).update(text)

    def on_selection_list_selection_highlighted(self, event):
        self.show(event.selection.value)

    def action_save(self):
        marked = set(self.query_one("#revision-voices", SelectionList).selected)
        self.dismiss([voice_id for voice_id in self.changes if voice_id in marked])

    def action_cancel(self):
        self.dismiss(None)




MIN_COLUMN = 8  # a cut column never gets narrower than this
_CELL_GAPS = 2 * 3 + 2  # one cell of padding each side of the three columns, plus the scrollbar


def fit_columns(width, names, statuses, notes):
    """``(voice, note)`` column widths that share a voice table ``width`` cells wide.

    The status is shown whole. When every name and note fits, each column is
    as wide as its longest value. Otherwise the name, which is how a person
    finds a row, keeps up to two thirds of the room, and the note takes the
    rest; both are cut with "…" (the detail pane shows them whole).
    """
    status = max([len("Status"), *map(len, statuses)])
    room = max(width - _CELL_GAPS - status, 2 * MIN_COLUMN)
    voice = max([len("Voice"), *map(len, names)])
    note = max([len("Note"), *map(len, notes)])
    if voice + note <= room:
        return voice, note
    note_share = min(note, max(MIN_COLUMN, room // 3))
    voice = max(min(voice, room - note_share), MIN_COLUMN)
    return voice, max(room - voice, min(note_share, MIN_COLUMN))


def _cut(text, width):
    return text if len(text) <= width else text[:width - 1].rstrip() + "…"


class CastApp(VimKeysMixin, CapturePrintMixin, App):
    """The casting screen. ``controller`` owns all state; this class only displays it."""

    TITLE = "Cast"
    forced_exit = None  # Quit now's exit code (tui_support.quit_now); the launcher ends the process
    CSS = BASE_CSS + """
    #main { height: 1fr; }
    #left { width: 46%; min-width: 40; }
    #right { width: 1fr; }
    #voices { height: 1fr; }
    #detail-scroll { height: 1fr; border: round $primary-background; padding: 0 1; }
    #takes { height: 9; border: round $primary-background; }
    #bottom { height: 11; }
    #log { width: 1fr; height: 1fr; border: round $primary-background; }
    #jobs { width: 45%; height: 1fr; border: round $primary-background; }
    """
    BINDINGS = [
        Binding("q", "quit_cast", "Quit"),
        # Textual's own Ctrl-Q would close at once, even mid-generation.
        Binding("ctrl+q", "quit_cast", "Quit", show=False, priority=True),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        Binding("slash", "filter", "Filter", tooltip="Filter by name, voice ID, description or accent"),
        Binding("f", "status_filter", "Status", tooltip="Cycle the status filter"),
        Binding("o", "sort", "Sort", tooltip="Sort by status (what needs attention first) or cast order"),
        Binding("H", "show_all", "All voices", show=False,
                tooltip="Also list this book's voices with no line in it and earlier books' characters"),
        *flow_bindings(FLOWS, "play"),
        Binding("space", "stop", "Stop", show=False, tooltip="Stop playback"),
        Binding("greater_than_sign", "speed", "Speed",
                tooltip="Play at 2x or 1x (pitch unchanged); also in every other listening screen"),
        *flow_bindings(FLOWS, "generate", "accept", "try"),
        # Every other key is a flow (cast_flows): the same actions, words and refusals the web page offers.
        *flow_bindings(FLOWS, "modify", "again", "discard", "discard_others", "original", "mark", "compare", "description",
                       "script", "sample_text", "pitch", "traits", "effects",
                       "accent", "notes", "accents", "share", "stop_sharing", "from_book", "publish", "import_voice",
                       "shared_library", "clone", "merge", "rename", "remove_voice", "remove_unused",
                       "level_samples", "lines", "clips", "ensemble", "instruct", "refresh_prompt", "bulk", "pronounce", "retry",
                       "unload_model", "cancel_job"),
    ]


    def __init__(self, controller: CastController, *, title="Cast", startup=True):
        super().__init__()
        self.controller = controller
        self.book_title = title
        self.run_startup = startup
        self._ui_thread = None
        self.playback = Playback(self, controller.player, report=controller.log, changed=self.render_all)
        self._started = time.monotonic()
        self._voice_widths = None
        self._fitted_width = None
        # The accent view: None, "opening", or {"controller", "screen", "changes"} once open. It stays alive
        # while the cast is shown, so v switches between the two at once and keeps an unsaved plan.
        self._accents = None
        controller._on_change = self._changed
        self._reloading = self._outdated = False

    # Layout --------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        from .cast_tui_model import ASK_LANE
        yield Header()
        # Kept by reference: the timer updates it while the accent view is the screen shown.
        self.busy_banner = BusyBanner(id="busy", lanes={ASK_LANE},
                                      note="Its answer appears here when it arrives; other work goes on meanwhile.")
        yield self.busy_banner
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield InlineFilter(placeholder="Filter by name, voice ID, description or accent", id="filter",
                                   back=lambda: self.query_one("#voices", DataTable).focus())
                yield DataTable(id="voices", cursor_type="row", zebra_stripes=True)
            with Vertical(id="right"):
                with VerticalScroll(id="detail-scroll"):
                    yield Static("", id="detail")
                yield DataTable(id="takes", cursor_type="row")
        with Horizontal(id="bottom"):
            yield MessageLog(id="log")
            yield JobsTable(id="jobs")
        yield Footer()

    def on_mount(self):
        self._ui_thread = threading.get_ident()
        self.capture_prints()
        self.title = f"Cast — {self.book_title}"
        voices = self.query_one("#voices", DataTable)
        self.query_one("#takes", DataTable).add_columns("", "Take", "Created", "Designer", "Clips", "Verified")
        self.query_one("#log", MessageLog).border_title = "Log"
        self.query_one("#jobs", JobsTable).border_title = "Jobs"
        self.query_one("#takes", DataTable).border_title = "Takes"
        if self.run_startup:
            self.controller.startup()
        else:
            self.controller.refresh()
        self.render_all()
        voices.focus()
        self.set_interval(0.5, self._tick)
        self.controller.watch_speech_model()
        if self.run_startup:
            self._accents_first()

    def _accents_first(self):
        """Open on the accent plan while any voice here has no accent decided: voices are designed with theirs."""
        undecided = self.controller.undecided_accents(self.controller.rows)
        if undecided:
            self.controller.log(f"{len(undecided)} voice(s) have no accent decided yet, so the accent plan opens "
                                "first; v switches between it and the cast.", "warning")
            self._show_accents()

    # Updates -------------------------------------------------------------------

    def on_captured_line(self, text, stderr):
        from epub_tts_narrator.run_events import classify
        self.controller.log(text, classify(text))

    def _changed(self):
        """Controller callback from any thread: redraw on the UI thread."""
        from_any_thread(self, self._schedule_reload, ui_thread=self._ui_thread)

    def _schedule_reload(self):
        """Read the cast again, one reading at a time: a busy cast reports changes faster than a long one is read."""
        self._outdated = True
        if not self._reloading:
            self._reloading, self._outdated = True, False
            self.run_worker(self._reload, thread=True, group="reload")

    def _reloaded(self):
        self._reloading = False
        self.render_all()
        if self._outdated:
            self._schedule_reload()

    def _reload(self):
        try:
            self.controller.refresh()
        except Exception as error:  # noqa: BLE001 - a worker's error would otherwise close the whole screen
            self.call_from_thread(self.controller.log, f"Could not reread the cast: {_described(error)}", "error")
        self.call_from_thread(self._reloaded)

    def _tick(self):
        from textual.css.query import NoMatches
        try:
            width = self.query_one("#voices", DataTable).size.width
        except NoMatches:
            return  # The screen is closing; a last timer tick has nothing to draw.
        if width != self._fitted_width:
            # The screen was resized: fit the voice table's columns to its new width.
            self.render_all()
        if self.controller.ready_to_reopen():
            self.exit()
            return
        if self.controller.jobs.running() is not None:
            self.query_one("#jobs", JobsTable).show(self.controller.jobs.jobs())
        self.busy_banner.show(self.controller.jobs.jobs())

    def render_all(self):
        controller = self.controller
        counts = controller.counts()
        flt = controller.filter
        summary = f"{controller.ready()}/{len(controller.rows)} ready"
        if counts.get("missing"):
            summary += f" · {counts['missing']} missing (f shows them)"
        if counts.get("failed"):
            summary += f" · {counts['failed']} failed"
        if flt.status or flt.text:
            summary += f" · filter: {flt.status or 'any status'}{(' ' + repr(flt.text)) if flt.text else ''}"
        if flt.by_status:
            summary += " · sorted by status"
        if controller.show_all:
            summary += " · all voices of the series (H hides those without lines here)"
        if controller.speech_model:
            summary += " · speech model: " + controller.speech_model
        if self.playback.status():
            summary += " · " + self.playback.status()
        summary += " · " + self.playback.help()
        self.sub_title = summary
        # A group's voices are listed under it, indented (sorted by status, each stands alone).
        indent = "" if controller.filter.by_status else "  └ "
        # A voice whose recording is shared (it uses another's, or others use its own) is marked by name.
        visible = [(row, (indent if row.get("member_of") else "") + label(row)
                    + (SHARED_MARK if share_note(row, controller.rows) else ""), status,
                    note.splitlines()[0] if note else "")
                   for row, status, note in controller.visible()]
        table = self.query_one("#voices", DataTable)
        # Long names (a changed-voice state) and notes are cut to the table's own width, so it stays
        # usable on any screen; the columns are fitted again when that width changes.
        self._fitted_width = table.size.width
        width = table.size.width or max(40, self.size.width * 46 // 100)
        # Room for "generating" too, so a job starting never refits the table.
        statuses = [status for _, _, status, _ in visible] + ["generating"]
        widths = fit_columns(width, [name for _, name, _, _ in visible], statuses,
                             [note for _, _, _, note in visible])
        fitted = (*widths, max(map(len, statuses)))
        highlighted = line = None
        if fitted != self._voice_widths:
            # Refitting rebuilds the columns; keep the highlighted row on the same line of the screen.
            highlighted = highlighted_key(table)
            if highlighted is not None:
                line = table.cursor_row - round(table.scroll_y)
            table.clear(columns=True)
            table.add_column("Voice", width=widths[0], key="voice")
            table.add_column("Status", key="status")
            table.add_column("Note", width=widths[1], key="note")
            self._voice_widths = fitted
        rows = [(row["voice_id"], (_cut(name, widths[0]), Text(status, style=STATUS_STYLES.get(status, "")),
                                   _cut(note, widths[1])))
                for row, name, status, note in visible]
        keys = sync_table(table, rows)
        if highlighted in keys:
            index = keys.index(highlighted)
            table.move_cursor(row=index, scroll=False)
            table.call_after_refresh(table.scroll_to, y=max(0, index - line), animate=False)
        self.render_detail()
        self.query_one("#log", MessageLog).sync(controller.messages, started=self._started)
        self.query_one("#jobs", JobsTable).show(controller.jobs.jobs())

    def render_detail(self):
        row = self.current_row()
        detail = self.query_one("#detail", Static)
        takes = self.query_one("#takes", DataTable)
        if row is None:
            detail.update(Text(self.controller.empty_words()))
            sync_table(takes, [])
            return
        text = Text()
        text.append(label(row) + "\n", style="bold")
        for title, value, key in self.controller.details(row):
            text.append(f"{title}", style="bold")
            if key:
                text.append(f" ({key})", style="dim")
            text.append(f": {value}\n")
        detail.update(text)
        marked = self.controller.compare
        rows = []
        for item in candidate_rows(row):
            marker = "●" if item["accepted"] else ""
            if marked == (row["voice_id"], item["candidate_id"]):
                marker += "A"
            rows.append((item["candidate_id"], (marker, item["candidate_id"], item["created"], item["designer"],
                                                str(item["clips"]), item["verified"])))
        sync_table(takes, rows)

    def on_data_table_row_highlighted(self, event):
        if event.data_table.id == "voices":
            self.render_detail()

    def on_data_table_row_selected(self, event):
        """Enter inside a table: play a voice or take, or open a job's full detail."""
        if event.data_table.id in {"voices", "takes"}:
            self.action_play()
        elif event.data_table.id == "jobs":
            job = next((job for job in self.controller.jobs.jobs()
                        if str(job.job_id) == event.row_key.value), None)
            if job is not None:
                lines = [f"State: {job.state}", f"Job: {job.label}"]
                if job.error:
                    lines += ["", f"{job.error_type}: {job.error}"]
                if job.state == "failed":
                    lines += ["", "Press R with this job highlighted to retry it."]
                self.push_screen(DetailScreen(f"Job {job.job_id}", "\n".join(lines)))

    # Helpers -------------------------------------------------------------------

    # Helpers -------------------------------------------------------------------

    def current_row(self):
        key = highlighted_key(self.query_one("#voices", DataTable))
        return self.controller.row(key) if key is not None else None

    def current_take(self):
        takes = self.query_one("#takes", DataTable)
        return highlighted_key(takes) if self.focused is takes else None

    def _target(self):
        """What a flow acts on: the highlighted voice, take (Takes focused) and job (Jobs focused)."""
        row, jobs = self.current_row(), self.query_one("#jobs", JobsTable)
        return {"voice_id": row["voice_id"] if row is not None else None, "take": self.current_take(),
                "job": highlighted_key(jobs) if self.focused is jobs else None}

    def _attempt(self, action):
        return attempt(self, action, log=self.controller.log)

    def _say(self, text, severity="info"):
        """A flow's refusal or note: in the log and as a notification."""
        self.controller.log(text, "warning" if severity == "warning" else "info")
        self.notify(text, severity={"info": "information"}.get(severity, severity), timeout=10)

    # Display (the list and playback; nothing is saved) --------------------------

    def action_keys(self):
        self.push_screen(KeysScreen(self.BINDINGS, title="Casting keys"))

    def action_filter(self):
        self.query_one("#filter", InlineFilter).open()

    def on_input_changed(self, event):
        if event.input.id == "filter":
            self.controller.filter.text = event.value
            self.render_all()

    def action_status_filter(self):
        self.controller.cycle_status_filter()
        self.render_all()

    def action_sort(self):
        self.controller.toggle_sort()
        self.render_all()

    def action_show_all(self):
        shown = not self.controller.show_all
        self.controller.show_all = shown
        self.notify(SHOW_ALL_WORDS[shown])
        self._schedule_reload()

    def action_play(self):
        self.action_flow("play")

    def _play_audio(self, voice_id, audio, title):
        """A flow's ``Play``: on the screen's playback (its copy is prepared on the worker, never here)."""
        row = self.controller.row(voice_id) if voice_id is not None else None
        self.playback.play(audio, title, key=self.controller.take_key(row, audio) if row is not None else None)
        return "ended"

    def action_stop(self):
        self.playback.stop()

    def action_speed(self):
        self.playback.toggle_speed()

    # Actions: every change is a flow (cast_flows), drawn with the shared dialogs -------------

    def action_flow(self, flow_id, target=None, **kwargs):
        target = self._target() if target is None else target
        if flow_id == "compare":
            kwargs["playing"] = self.playback.key
        run_flow(self, self._guarded(self.controller.flows[flow_id].flow), self.controller, target, log=self._say,
                 on_end=lambda ending, result: self._flow_ended(target, ending, result),
                 play=lambda audio, title: self._play_audio(target["voice_id"], audio, title),
                 opens=self._opens(), **kwargs)

    def _guarded(self, flow):
        """``flow`` as this screen runs it: the screens it opens that are no dialogs (the accent view, pronounce)
        are answered here, and its acting step says an error as ``attempt`` does."""
        here = {"accents": lambda ask: self._show_accents(), "pronounce": self._pronounce}

        def guarded(*args, **kwargs):
            made = flow(*args, **kwargs)
            ending = made
            if inspect.isgenerator(made):
                answer, first = None, True
                try:
                    while True:
                        try:
                            item = next(made) if first else made.send(answer)
                        except StopIteration as stop:
                            ending = stop.value
                            break
                        first = False
                        if isinstance(item, Open) and item.what in here:
                            answer = here[item.what](item)
                            continue
                        answer = yield item
                finally:
                    made.close()
            if isinstance(ending, Run):
                work = ending.work
                return Run(lambda: self._attempt(work), lane=ending.lane, busy=ending.busy, starting=ending.starting)
            return ending
        return guarded

    def _opens(self):
        """The screens a flow opens (``cast_flows``), by ``Open.what``."""
        def row(ask):
            return self.controller.row(ask.args["voice_id"])

        def effects(ask):
            from .voice_effects_tui import EffectsScreen
            return EffectsScreen(self.controller, row(ask), self.playback, draft=ask.args["draft"])

        def tuning(ask):
            from .voice_tuning_tui import TuningScreen
            return TuningScreen(row(ask), ask.args["draft"])

        def scripts(ask):
            from .sample_text_tui import ScriptsScreen
            return ScriptsScreen(self.controller, row(ask), draft=ask.args["draft"])

        def sample_text(ask):
            from .sample_text_tui import SampleTextScreen
            return SampleTextScreen(self.controller, row(ask), self.playback, draft=ask.args["draft"])

        def recording(ask):
            from .recording_tui import RecordingScreen
            return RecordingScreen(self.controller, ask.args["recording"], self.playback, title=ask.title)

        def trial(ask):
            from .trial_tui import TrialScreen
            return TrialScreen(self.controller, ask.args["trial"], self.playback, title=ask.title)

        def revision(ask):
            return RevisionScreen(ask.args["changes"], ask.args["names"], ask.args["instructions"])

        def murmur_takes(ask):
            from ..run_shell_screens import TakesScreen
            self.playback.stop()
            return TakesScreen(ask.title, ask.args["review"], self.controller.player)
        return {"effects": effects, "tuning": tuning, "scripts": scripts, "sample_text": sample_text, "recording": recording,
                "trial": trial, "revision": revision,
                "murmur_takes": murmur_takes}

    def _flow_ended(self, target, ending, result):
        """Say what a flow ended with; a saved notes' follow-up question starts here (``Done.value["next"]``)."""
        said = result if isinstance(result, Done) else ending if isinstance(ending, Done) else None
        if said is not None and said.notice:
            self.notify(said.notice, timeout=8)
        if isinstance(ending, Run):
            self.render_all()
        follow = said.value if said is not None and isinstance(said.value, dict) else None
        if follow and follow.get("cast"):
            if self._attempt(lambda: self.controller.open_cast(follow["cast"]) or True):
                self._tick()
            return
        if follow and follow.get("next") in self.controller.flows:
            self.action_flow(follow["next"], target, **(follow.get("args") or {}))

    # Pronunciations ---------------------------------------------------------------

    def _pronounce(self, ask):
        """``pronounce`` for one word, with this screen suspended; its exit code (None when it could not start)."""
        row, word = self.controller.row(ask.args["voice_id"]), ask.args["word"]
        argv = self._attempt(lambda: self.controller.pronounce_command(row, word))
        if argv is None:
            return None
        self.controller.log(f"Opening pronounce for {word}; the cast comes back when it closes.")
        code = self.run_external(argv)
        self.controller.log(f"Pronounce for {word} closed" + ("." if code == 0 else f" (exit code {code})."),
                            "info" if code in (0, 2) else "error")
        self._schedule_reload()
        return code

    def run_external(self, argv):
        """Run a command on the real terminal with this screen suspended; its exit code."""
        import subprocess
        with self.suspend():
            code = subprocess.run(argv, check=False).returncode
            if code not in (0, 2):
                # Keep its error on screen until read. sys.stdin may be the screen's dialog bridge, so ask the terminal.
                try:
                    with open("/dev/tty", "r+") as terminal:
                        terminal.write(f"\n{argv[3]} exited with code {code}. Press Enter to return to the cast… ")
                        terminal.flush()
                        terminal.readline()
                except (OSError, KeyboardInterrupt):
                    pass
        return code


    # The accent view ---------------------------------------------------------------

    def _accent_view(self):
        from .accent_tui import AccentScreen
        return next((screen for screen in self.screen_stack if isinstance(screen, AccentScreen)), None)

    def check_action(self, action, parameters):
        """While the accent view is open, the cast's own keys do nothing (its keys are the accent view's)."""
        if action in _CAST_ACTIONS and action != "quit_cast" and self._accent_view() is not None:
            return False
        if action == "flow" and parameters and parameters[0] not in self.controller.flows:
            return False
        return True

    def _show_accents(self):
        """The accent view (v, the ``accents`` flow): opened on the plan, read again when a voice changed."""
        if self._accent_view() is not None:
            return
        view = self._accents
        if view == "opening":
            self.notify("The accent plan is still opening…")
            return
        if view is not None:
            accents = view["controller"]
            if (view["changes"] == self.controller.voice_changes or accents.planner.dirty or accents.busy()):
                self.push_screen(view["screen"])
                return
            # A voice changed since this untouched plan was read: read it again.
            self.close_accents()
        self._accents = "opening"
        self.controller.log("Opening the book's accent plan…")
        if self._attempt(lambda: self.controller.open_accents(self._accents_ready, self._accents_failed)) is None:
            self._accents = None

    def _accents_failed(self):
        def reset():
            if self._accents == "opening":
                self._accents = None
        try:
            self.call_from_thread(reset)
        except RuntimeError:
            pass  # The cast screen closed first.

    def _accents_ready(self, accents):
        def show():
            from .accent_tui import CastAccentScreen
            if self._accents != "opening":
                accents.close()
                return
            screen = CastAccentScreen(accents, title=self.book_title, on_saved=self._accents_saved)
            self._accents = {"controller": accents, "screen": screen, "changes": self.controller.voice_changes}
            self.controller.accents_unsaved = lambda: accents.planner.dirty
            self.install_screen(screen, name="accents")  # kept while the cast is shown
            self.push_screen(screen)
        try:
            self.call_from_thread(show)
        except RuntimeError:
            accents.close()  # The cast screen closed first.

    def _accents_saved(self):
        self.controller.log("Saved the accent plan; voices now use its accents.")
        self._schedule_reload()

    def close_accents(self):
        """Close the accent view's plan and its model jobs (when the cast closes, or to read it again)."""
        view, self._accents = self._accents, None
        if isinstance(view, dict):
            if self.is_screen_installed(view["screen"]) and view["screen"] not in self.screen_stack:
                self.uninstall_screen(view["screen"])
            self.controller.accents_unsaved = lambda: False
            view["controller"].close()

    def action_quit_cast(self):
        from epub_tts_narrator.tui_widgets import QuitWaitScreen
        if any(isinstance(screen, QuitWaitScreen) for screen in self.screen_stack):
            return  # Already quitting; its dialog offers Quit now.
        view = self._accents if isinstance(self._accents, dict) else None
        if view is not None and (view["controller"].busy() or view["controller"].planner.dirty):
            # The accent view asks as it does when it is left: save, discard or stay.
            screen, planner = view["screen"], view["controller"].planner
            if view["controller"].busy():
                ask_unsaved(self, "A model request for the accent plan is still running.", discard=self._quit_cast)
            else:
                ask_unsaved(self, screen._unsaved_summary(), discard=self._quit_cast,
                            save=(lambda: screen._save() and self._quit_cast()) if planner.groups else None)
            return
        self._quit_cast()

    def _quit_cast(self):
        if not self._running_work():  # every lane: generations, saves and model requests
            if isinstance(self._accents, dict) and self._accents["controller"].busy():
                # Its plan is not kept, so its model request is not waited for either.
                self._quit_now()
            else:
                self.exit()
            return
        from epub_tts_narrator.tui_support import quit_when_idle
        cancelled = self.controller.jobs.cancel_queued() + self.controller.jobs.cancel_waiting()
        quit_when_idle(
            self, self._running_work, on_now=self._quit_now,
            waiting="Casting closes when this finishes" + (
                f" ({len(cancelled)} queued job(s) were cancelled):" if cancelled else ":"),
            consequence="Quit now ends at once: the running job's work is lost (a voice being generated is not "
                        "saved); everything already saved stays.",
            on_cancel=lambda: self.notify("Not quitting; the running job carries on. Cancelled jobs stay cancelled "
                                          "(R retries one)."))

    def _running_work(self):
        now = time.monotonic()
        from .cast_tui_model import PLAYBACK_LANE
        # Warming playback copies is not waited for: an interrupted copy is made again when played.
        return [f"{job.label} — {int(job.elapsed(now))} s" for job in self.controller.jobs.jobs()
                if job.state == "running" and job.lane != PLAYBACK_LANE]

    def _quit_now(self):
        from epub_tts_narrator.tui_support import quit_now
        accents = self._accents["controller"] if isinstance(self._accents, dict) else None
        quit_now(self, cleanup=[self.controller.jobs.cancel_queued, self.controller.jobs.cancel_waiting,
                                self.controller.stop_watching, self.playback.stop_now,
                                *([accents.close] if accents is not None else [])])


# The cast's own actions; vim movement keys keep moving in the accent view.
_CAST_ACTIONS = {binding.action.split("(")[0] for binding in CastApp.BINDINGS} - {"vim_key"}


class SharedCastApp(CastApp):
    """The casting screen over the shared voices (``shared_casting``): its own actions, and none that need a book."""

    BINDINGS = flow_bindings(SHARED_FLOWS, "new_voice", "describe", "rename_voice", "remove_voice", "to_book",
                             "generate", "accept", "discard", "modify", "again", "description", "effects", "traits", "accent", "bulk")

    def check_action(self, action, parameters):
        return False if action == "show_all" else super().check_action(action, parameters)

    def action_keys(self):
        own = [*CastApp.BINDINGS, *type(self).BINDINGS]
        by_key = {binding.key: binding for binding in own}   # this screen's own key replaces the cast's
        self.push_screen(KeysScreen([binding for binding in by_key.values()
                                     if self.check_action(*_parsed(binding.action)) is not False],
                                    title="Shared voices keys"))


def _parsed(action):
    """``("flow", ("play",))`` of ``"flow('play')"``."""
    from textual.actions import parse
    _namespace, name, parameters = parse(action)
    return name, parameters


def run_cast_tui(controller, *, title="Cast"):
    """Open the casting screen; returns after the person quits and jobs settle."""
    from epub_tts_narrator.tui_support import prompt_streams
    from epub_tts_narrator.tui_widgets import PromptBridge
    app = (CastApp if controller.in_book else SharedCastApp)(controller, title=title)
    # Model download questions are answered in a dialog, never on the raw terminal.
    bridge = PromptBridge(app)
    try:
        with prompt_streams(bridge.input, bridge.output):
            app.run()
    finally:
        if getattr(app, "forced_exit", None) is None:
            app.close_accents()
            controller.close()
    from epub_tts_narrator.tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for the running job
    return 0


__all__ = ["CastApp", "SharedCastApp", "run_cast_tui", "STATUS_FILTERS", "CLONE_HELP", "REVISE_SCOPES"]
