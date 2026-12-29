"""The full-screen run shell (Textual) that long-running commands run inside.

``run_in_shell(command, ...)`` opens the screen, runs ``command()`` on a
worker thread with the process's render boards, prints and terminal prompts
routed to the screen, and returns the command's exit code. The screen shows
live chapter status with block counts, ETA and worker activity, a filterable
log, and every failure with its saved detail; after a run that failed or was
interrupted it stays open so the person can read the errors and resume
(rerun the same command, which reuses every checkpoint) with ``R``.

Import this module only after ``tui_support.wants_tui`` said yes.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import sys
import threading

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid
from textual.widgets import DataTable, Footer, Header, Input, Static, TabbedContent, TabPane

from . import run_views
from .run_host import raise_interrupts  # noqa: F401  (the default stop; tests use it from here)
from .run_shell_model import next_severity
from .tui_widgets import (
    BASE_CSS, CapturePrintMixin, ChoiceScreen, VimKeysMixin, ConfirmScreen, DetailScreen, KeysScreen, PromptBridge,
    InlineFilter, MessageLog, QuitWaitScreen, log_line, SEVERITY_STYLES, from_any_thread,
    highlighted_key, sync_table,
)


TONE_STYLES = {"running": "bold cyan", "busy": "cyan", "warn": "bold yellow", "caution": "yellow", "dim": "dim",
               "ok": "green", "bad": "bold red", "odd": "bold magenta", "bold": "bold", "dim-caution": "dim yellow",
               "error": "red", "good": "green", "redo": "magenta"}


def _cell(cell):
    """A ``run_views`` cell drawn: plain words, or Rich text in its tone's style."""
    text, tone = cell
    return Text(text, style=TONE_STYLES[tone]) if tone else text


def _cells(cells):
    return tuple(_cell(cell) for cell in cells)


def _pieces(lines):
    """``run_views`` lines of ``(text, tone)`` pieces as one Rich text."""
    result = Text()
    for index, line in enumerate(lines):
        if index:
            result.append("\n")
        for text, tone in line:
            result.append(text, style=TONE_STYLES.get(tone, ""))
    return result


def _verdict_cell(verdict):
    """A rejected take's verdict in the Rejected table."""
    return _cell(run_views.verdict_cell(verdict))


def _error_cell(error, width=160):
    return run_views.error_cell(error, width)


def _failure_takes_cell(counts):
    return _cell(run_views.failure_takes_cell(counts))


class RunApp(VimKeysMixin, CapturePrintMixin, App):
    """At-a-glance health, books, chapters, workers, log and errors for one command run (and its resumes)."""

    CSS = BASE_CSS + """
    #glance { height: 10; grid-size: 4 2; grid-rows: 5 5; grid-gutter: 0 1; padding: 0 1; }
    .tile { height: 5; border: round $primary-background; padding: 0 1; }
    .tile.ok { border: round $success; }
    .tile.busy { border: round $accent; }
    .tile.warning { border: round $warning; }
    .tile.error { border: round $error; }
    #books { height: 1fr; }
    /* A list's own height must be bounded, or it grows past the screen and never scrolls to its cursor. */
    #rows, #workers, #errors, #rejected { height: 1fr; }
    #chapter-breakdown { height: auto; padding: 0 1; }
    #coordinators { height: auto; max-height: 18; }
    #node-work { height: auto; max-height: 8; }
    .section-title { color: $text-muted; padding: 0 1; margin-top: 1; }
    #nodes-line { height: auto; padding: 0 1; }
    #stages { height: auto; max-height: 12; }
    #sched { height: auto; color: $text-muted; padding: 0 1; }
    #progress { height: auto; padding: 0 1; }
    #filters { height: auto; color: $text-muted; padding: 0 1; }
    #log { height: 1fr; }
    #paused-banner { display: none; height: 1; padding: 0 1; background: $warning; color: $background;
                     text-style: bold; }
    #paused-banner.on { display: block; }
    """
    TILES = ("Health", "Books", "Generating", "Verifying", "Accepted", "Rejected takes", "Failures", "Left")
    TABS = {"summary": "summary", "chapters": "chapters", "workers": "workers-tab", "log": "log-tab",
            "errors": "errors-tab", "rejected": "rejected-tab"}
    BINDINGS = [
        Binding("q", "quit_run", "Quit", tooltip="Quit; while running this asks before stopping anything"),
        # Textual's own Ctrl-Q would close the screen at once; it asks here too.
        Binding("ctrl+q", "quit_run", "Quit", show=False, priority=True, tooltip="Same as q"),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        Binding("1", "tab('summary')", "Summary", tooltip="At a glance: health, books, clips, verification"),
        Binding("2", "tab('chapters')", "Chapters", tooltip="Every chapter of the shown books: its state, blocks, "
                                                            "rejected takes and active work, with a count per state"),
        Binding("3", "tab('workers')", "Nodes", tooltip="Chapter workers, each node's speech and verify slots and "
                                                        "their blocks, and the pipeline's stages"),
        Binding("4", "tab('log')", "Log", tooltip="Every message, filtered"),
        Binding("5", "tab('errors')", "Errors", tooltip="Every failure with its detail and repairs"),
        Binding("6", "tab('rejected')", "Rejected", tooltip="Every rejected take: listen, judge it, or use it"),
        Binding("E", "collapse_completed", "Toggle", tooltip="Chapters view: collapse or expand runs of "
                "completed chapters (Enter on a summary row expands it and highlights its first chapter)"),
        Binding("e", "export_feedback", "Export", show=False,
                tooltip="Write the takes you judged differently from verification, for detection work"),
        Binding("b", "pick('book')", "Book", tooltip="Filter by book"),
        Binding("c", "pick('chapter')", "Chapter", tooltip="Filter by chapter"),
        Binding("w", "pick('worker')", "Worker", tooltip="Filter by worker"),
        Binding("s", "pick('state')", "State", tooltip="Show only chapters in one state (rendering, done, failed, …)"),
        Binding("V", "pick('voice')", "Voice", show=False,
                tooltip="Show chapters with a block spoken by this voice"),
        Binding("v", "severity", "Level", tooltip="Cycle the message level: info, warnings, errors, everything"),
        Binding("slash", "search", "Search", tooltip="Filter messages by text"),
        Binding("x", "clear_filters", "Clear", tooltip="Clear every filter"),
        Binding("r", "retry", "Retry", tooltip="Try the highlighted failed chapter again, first in line: its failed "
                                               "passage gets new takes, verified takes are reused (a failed book goes "
                                               "back in its command-line place)"),
        Binding("t", "takes", "Takes", tooltip="Listen to the failed passage's takes and accept a good one"),
        Binding("d", "detail", "Detail", tooltip="The highlighted failure, chapter or book in full: the whole "
                                                 "error, its passage, every attempt and its repairs"),
        Binding("F", "finish", "Finish", show=False,
                tooltip="Stop waiting for retries; the run reports what still failed (asks first)"),
        Binding("R", "resume", "Resume", tooltip="Run again (only the failed books when one is highlighted); "
                                                 "completed work is reused"),
        Binding("a", "add_book", "Add book", tooltip="Add another analyzed book to this render: it joins the end "
                                                     "of the queue and starts when there is room"),
        Binding("C", "cancel_book", "Cancel book", tooltip="Cancel the highlighted book (Summary or Chapters; asks "
                "first): a waiting one leaves the queue, a rendering one stops at safe boundaries with its accepted "
                "work kept, a failed one no longer counts as a failure; the other books carry on"),
        Binding("U", "refresh_book", "Refresh book", tooltip="Read the highlighted book again (its analysis, voices "
                "and notes) and render it in its place; a rendering one stops first (asks); completed work is "
                "reused"),
        Binding("u", "refresh_book", "Refresh book", show=False, tooltip="Same as U"),
        Binding("X", "dismiss_done", "Dismiss done", tooltip="Clear the finished and cancelled books from the lists "
                                                             "(their audiobooks stay; a adds one back)"),
        Binding("o", "switch_node", "Node on/off", tooltip="Turn a speech node off (its takes finish; the local "
                "one then shuts down and frees its memory) or back on"),
        Binding("p", "pause", "Pause", tooltip="Pause or resume: no new speech or model request starts while "
                                               "paused, and one that loses its connection is sent again on "
                                               "resume (for moving the laptop)"),
        Binding("ctrl+c", "interrupt", "Stop", priority=True, show=False,
                tooltip="Stop at safe boundaries, after confirming (again: stop immediately)"),
    ]

    def __init__(self, model, bus, command, *, interrupt_scope=raise_interrupts, title="Run",
                 interactive_input=False, resumable=True, bridge=None, resume_command=None):
        super().__init__()
        self.resume_command = resume_command
        self.interactive_input = interactive_input
        self.resumable = resumable
        self.bridge = bridge
        self.model = model
        self.bus = bus
        self.command = command
        self.interrupt_scope = interrupt_scope
        self.run_title = title
        self.request_stop = None
        self.exit_when_done = False
        self.forced_exit = None  # The exit code of a second stop, once the screen has closed.
        self.result = None
        self.raised = None
        self._log_seen = 0
        self._log_filter = None
        self._thread = None
        self._player = None
        self._was_idle = False      # the queue was waiting for more books when last drawn
        self._ui_thread = None
        from .run_controller import RunController
        self.ctl = RunController(model, bus, say=self._say, resumable=lambda: self.resumable,
                                 resume=lambda books: from_any_thread(self, self._restart, books, ui_thread=self._ui_thread),
                                 stop=lambda: self.request_stop)

    def _say(self, text, severity="information", timeout=None):
        """The controller's words as a notification, from any thread."""
        options = {"severity": severity, **({"timeout": timeout} if timeout else {})}
        from_any_thread(self, lambda: self.notify(text, **options), ui_thread=self._ui_thread)

    def _flow(self, flow_function, *args, **kwargs):
        """One of the run's flows (``run_flows``) with the terminal's dialogs."""
        from .tui_widgets import run_flow
        run_flow(self, flow_function, self.ctl, *args, log=lambda text, severity: self.notify(
            text, severity="warning" if severity == "warning" else "information"),
            on_end=lambda ending, result: self.refresh_view(force=True), **kwargs)

    PROFILE = "render"
    FILTER_KEYS = "b book · c chapter · s state · w worker · V voice · v level · / text · x clear"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="paused-banner")
        with TabbedContent(initial="summary", id="tabs"):
            with TabPane("Summary", id="summary"):
                with Grid(id="glance"):
                    for name in self.TILES:
                        yield Static("", classes="tile", id=_tile_id(name))
                yield from self._compose_summary()
            yield from self._compose_tabs()
        yield Footer()

    def _compose_summary(self):
        yield Static("", id="nodes-line")
        yield Static("", id="progress")
        yield DataTable(id="books", cursor_type="row", zebra_stripes=True)

    def _compose_tabs(self):
        """Every tab after Summary; the render layout adds chapters, nodes and rejected takes."""
        render = self.PROFILE == "render"
        if render:
            with TabPane("Chapters", id="chapters"):
                yield Static("", id="chapter-breakdown")
                yield DataTable(id="rows", cursor_type="row", zebra_stripes=True)
                yield Static("", id="sched")
            with TabPane("Nodes", id="workers-tab"):
                yield Static("", id="coordinators-title", classes="section-title")
                yield DataTable(id="coordinators", cursor_type="row")
                yield Static(Text("What each speech node reports doing now (it counts every client, not only "
                                  "this render)"), classes="section-title")
                yield DataTable(id="node-work", cursor_type="row")
                yield Static("", id="nodes-title", classes="section-title")
                yield DataTable(id="workers", cursor_type="row", zebra_stripes=True)
                yield DataTable(id="stages", cursor_type="row")
        with TabPane("Log", id="log-tab"):
            yield Static("", id="filters")
            yield InlineFilter(placeholder="Filter messages by text", id="search",
                               back=lambda: self.query_one("#log", MessageLog).focus())
            yield MessageLog(id="log")
        with TabPane("Errors", id="errors-tab"):
            yield DataTable(id="errors", cursor_type="row")
        if render:
            with TabPane("Rejected", id="rejected-tab"):
                yield Static(Text("Every take verification rejected in this run. Enter opens all takes of the "
                                  "passage: listen, mark each good (wrongly rejected) or bad, or change which one "
                                  "is used. e writes the takes you marked differently from verification to "
                                  "render-work/take-feedback-review.json for later study."), classes="section-title")
                yield DataTable(id="rejected", cursor_type="row", zebra_stripes=True)

    def on_mount(self):
        self.title = self.run_title
        self._ui_thread = threading.get_ident()
        if self.interactive_input and self.bridge is not None:
            # Commands that ask only on a terminal keep asking, through dialogs.
            self.capture_prints(stdout_tty=True, tee=self.bridge.output)
        else:
            self.capture_prints()
        self.query_one("#errors", DataTable).add_columns("Run", "State", "Book", "Chapter", "Kind",
                                                         "Rejected takes", "Error")
        self._mount_profile()
        self.start_command()
        self.set_interval(0.5, self.refresh_view)
        self.refresh_view(force=True)

    def _mount_profile(self):
        """The render layout's tables and its node polling."""
        self.query_one("#books", DataTable).add_columns("Done", "Book", "State", "Chapters", "Active", "Blocks", "Failures")
        self.query_one("#coordinators", DataTable).add_columns("Chapter worker", "Book", "Chapter", "Blocks", "Working on")
        self.query_one("#rows", DataTable).add_columns("Book", "Chapter", "Title", "State", "Blocks",
                                                       "Rejected takes", "Elapsed", "Left", "Now")
        self.query_one("#workers", DataTable).add_columns("Node", "Role", "Slot", "Book", "Chapter", "Block",
                                                          "Since sent")
        self.query_one("#node-work", DataTable).add_columns("Node", "Batch rows", "Decoding", "Prefilling",
                                                            "Waiting on the node", "Requests on the node",
                                                            "Sent by this render", "Speed (last 5 min)")
        self.query_one("#stages", DataTable).add_columns("Pipeline stage", "Active", "Queued")
        self.query_one("#rejected", DataTable).add_columns("When", "Book", "Chapter", "Block", "Take",
                                                           "Your verdict", "Why")
        # Nodes report their own batch state; asking can take a moment, so never on the UI thread.
        self.set_interval(2.0, lambda: self.run_worker(self._probe_nodes, thread=True, exclusive=True,
                                                       group="node-probe"))

    # Command thread ------------------------------------------------------------

    def start_command(self):
        def run():
            result = raised = None
            try:
                with self.interrupt_scope() as request:
                    self.request_stop = request
                    result = self.command()
            except BaseException as error:  # noqa: BLE001 - handed back to the caller after the screen closes
                raised = error
            finally:
                self.request_stop = None
            try:
                self.call_from_thread(self._command_done, result, raised)
            except RuntimeError:
                pass
        self._thread = threading.Thread(target=run, name="run-shell-command", daemon=True)
        self._thread.start()

    def _command_done(self, result, raised):
        self.result, self.raised = result, raised
        outcome = self.ctl.command_done(result, raised)
        if outcome["resume"] is not False:
            text, severity, timeout = outcome["notice"]
            self.notify(text, severity=severity, timeout=timeout)
            self._restart(books=outcome["resume"])
            return
        if not outcome["hold"] or self.exit_when_done:
            self.exit()
            return
        self.refresh_view(force=True)
        self.action_tab(outcome["tab"])
        text, severity, timeout = outcome["notice"]
        self.notify(text, severity=severity, timeout=timeout)

    def on_captured_line(self, text, stderr):
        # Routine notices (cache paths, endpoints) also go to stderr; the text decides.
        self.bus.log(text)

    # Drawing -------------------------------------------------------------------

    def refresh_view(self, force=False):
        if not force and not self.model.changed.is_set() and not self.model.running:
            return
        self.model.changed.clear()
        model = self.model
        for notice in model.pop_notices():
            self.notify(notice, severity="warning", timeout=20)
            self.bus.log(notice, severity="warning")
        idle = self.PROFILE == "render" and model.idle()
        if idle and not self._was_idle:
            self.notify("Every book has finished. a adds another book, X clears the finished ones, q closes.",
                        timeout=15)
        self._was_idle = idle
        self.sub_title = model.summary()
        self._draw_pause()
        self._draw_glance()
        self._draw_profile()
        width = max(60, self.size.width - 70)
        failures = [(str(item["id"]), _cells(run_views.failure_cells(model, item, width=width)))
                    for item in model.visible_failures()]
        sync_table(self.query_one("#errors", DataTable), failures)
        tabs = self.query_one("#tabs", TabbedContent)
        current = len(model.current_failures())
        tabs.get_tab("errors-tab").label = f"Errors ({current})" if current else "Errors"
        self._draw_log()
        self.query_one("#filters", Static).update(Text(
            "Filters: " + (model.filter.describe() or "none") + "   (" + self.FILTER_KEYS + ")"))

    def _draw_profile(self):
        """The render layout's chapters, nodes, pipeline stages and rejected takes."""
        model = self.model
        model.sched = self._sched_status()
        chapters = model.visible_chapters()
        rows = self.query_one("#rows", DataTable)
        previous = highlighted_key(rows)
        sync_table(rows, [(key, _chapter_cells(chapter)) for key, chapter in chapters])
        if previous is not None and previous not in {key for key, _ in chapters}:
            # The highlight was a chapter a summary absorbed (or a summary that
            # dissolved): land on the summary / its first member, not a shifted row.
            target = _collapsed_cursor_target(previous, chapters)
            if target is not None:
                index = next(n for n, (key, _) in enumerate(chapters) if key == target)
                rows.move_cursor(row=index, scroll=False)
        tally = model.chapter_breakdown()
        completed = [_completed_members(chapter) for _, chapter in chapters]
        shown = sum(len(numbers) or 1 for numbers in completed)
        collapsed = sum(len(numbers) for numbers in completed)
        self.query_one("#chapter-breakdown", Static).update(
            _breakdown_text(tally, shown, model.filter, collapsed))
        self.query_one("#tabs", TabbedContent).get_tab("chapters").label = run_views.chapters_title(tally)
        self.query_one("#sched", Static).update(self._sched_line())
        self._draw_nodes()
        sync_table(self.query_one("#stages", DataTable),
                   [(key, _cells(cells)) for key, cells in run_views.stage_rows(model.sched)])
        sync_table(self.query_one("#rejected", DataTable), [
            (run_views.rejection_key(item), _cells(run_views.rejected_cells(model, item)))
            for item in model.visible_rejections()[:2000]])
        self.query_one("#tabs", TabbedContent).get_tab("rejected-tab").label = run_views.rejected_title(model)

    def _draw_nodes(self):
        """Chapter workers (not tied to a node) and every node's speech/verify slots (``run_views.node_views``)."""
        nodes, capacity = self._node_status()
        view = run_views.node_views(self.model, nodes, capacity)
        self.query_one("#coordinators-title", Static).update(Text(view["coordinators_title"]))
        sync_table(self.query_one("#coordinators", DataTable),
                   [(key, _cells(cells)) for key, cells in view["coordinators"]])
        sync_table(self.query_one("#node-work", DataTable), [(key, _cells(cells)) for key, cells in view["work"]])
        self.query_one("#nodes-title", Static).update(Text(view["slots_title"]))
        sync_table(self.query_one("#workers", DataTable), [(key, _cells(cells)) for key, cells in view["slots"]])
        self.query_one("#nodes-line", Static).update(_pieces([view["summary"]]))

    @staticmethod
    def _probe_nodes():
        try:
            from .renderer.node_activity import ACTIVITY
            ACTIVITY.probe_nodes()
        except Exception:
            pass

    @staticmethod
    def _node_status():
        try:
            from .renderer.node_activity import ACTIVITY
            return ACTIVITY.snapshot(), ACTIVITY.chapter_capacity
        except Exception:
            return [], None

    def _glance(self):
        return self.model.glance()

    def _progress_text(self):
        progress = self.model.progress if self.model.running else None
        return "" if not progress else "\n".join(line for line in (
            f"Step {progress['step']}/{progress['steps']}: {progress['step_name']} "
            f"{progress['step_fraction']:.0%}" + (f" (~{progress['left']})" if progress.get("left") else "")
            + f" · {progress['stage']}",
            progress.get("activity", ""), progress.get("totals", "")) if line)

    def _draw_glance(self):
        model = self.model
        for name, (value, detail, level) in self._glance().items():
            tile = self.query_one("#" + _tile_id(name), Static)
            text = Text(name + "\n", style="dim")
            text.append(value, style="bold")
            if detail:
                text.append("\n" + detail, style="dim")
            tile.update(text)
            for other in ("ok", "busy", "warning", "error"):
                tile.set_class(other == level, other)
        self._draw_summary_extra()

    def _draw_summary_extra(self):
        model = self.model
        self.query_one("#progress", Static).update(Text(self._progress_text()))
        sync_table(self.query_one("#books", DataTable),
                   [(str(row[0]), _cells(run_views.book_cells(row))) for row in model.book_rows()])

    def _draw_log(self):
        log = self.query_one("#log", MessageLog)
        signature = repr(self.model.filter)
        if signature != self._log_filter:
            log.clear()
            self._log_seen, self._log_filter = 0, signature
        items = self.model.visible_logs(after=self._log_seen)
        if self._log_seen == 0:
            items = items[-3000:]
        for sequence, event in items:
            log.write(_log_line(event, self.model.started))
            self._log_seen = sequence

    @staticmethod
    def _sched_status():
        try:
            from .renderer.render_schedule_status import scheduling_status
            return scheduling_status()
        except Exception:
            return None

    @staticmethod
    def _sched_line():
        try:
            from .renderer.progress import _scheduling_segment
            return _scheduling_segment()
        except Exception:
            return ""

    # Navigation and filters ------------------------------------------------------

    def action_keys(self):
        self.push_screen(KeysScreen(self.BINDINGS, title="Run shell keys"))

    def action_tab(self, name):
        self.query_one("#tabs", TabbedContent).active = self.TABS[name]

    def action_pick(self, dimension):
        values = self.model.chapter_states() if dimension == "state" else self.model.choices(dimension)
        if not values:
            self.notify(f"No {dimension} seen yet", severity="warning")
            return
        options = [("__all__", f"Any {dimension}")] + [(value, str(value)) for value in values]

        def chosen(value):
            if value is not None:
                setattr(self.model.filter, dimension, None if value == "__all__" else value)
                self.refresh_view(force=True)
        self.push_screen(ChoiceScreen(f"Show which {dimension}?", options), chosen)

    def action_severity(self):
        self.model.filter.severity = next_severity(self.model.filter.severity)
        self.refresh_view(force=True)

    def action_collapse_completed(self):
        """``E`` in the Chapters view: collapse or expand every run of completed chapters; elsewhere it does nothing."""
        if self.query_one("#tabs", TabbedContent).active != "chapters":
            return
        table = self.query_one("#rows", DataTable)
        previous = highlighted_key(table)
        self.model.collapse_completed = not self.model.collapse_completed
        self.refresh_view(force=True)
        if previous is not None:
            rows = {key.value: index for index, key in enumerate(table.rows)}
            if previous in rows:
                table.move_cursor(row=rows[previous], scroll=False)
            else:
                target = _collapsed_cursor_target(previous, self.model.visible_chapters())
                if target in rows:
                    table.move_cursor(row=rows[target], scroll=False)

    def _expand_completed_summary(self, key):
        """Enter on a summary row: expand completed chapters and highlight the group's first chapter."""
        self.model.collapse_completed = False
        self.refresh_view(force=True)
        table = self.query_one("#rows", DataTable)
        target = _collapsed_cursor_target(key, self.model.visible_chapters())
        rows = {row_key.value: index for index, row_key in enumerate(table.rows)}
        if target in rows:
            table.move_cursor(row=rows[target], scroll=False)

    def action_search(self):
        self.action_tab("log")
        self.query_one("#search", InlineFilter).open()

    def on_input_changed(self, event):
        if event.input.id == "search":
            self.model.filter.text = event.value
            self.refresh_view(force=True)

    def action_clear_filters(self):
        from .run_shell_model import RunFilter
        self.model.filter = RunFilter()
        box = self.query_one("#search", Input)
        box.value = ""
        box.remove_class("visible")
        self.refresh_view(force=True)

    def on_data_table_row_selected(self, event):
        table = event.data_table.id
        if table == "books":
            key = event.row_key.value
            book = None if key == "None" else key
            if not self._open_book_failure(book):
                self._show_book(book)
        elif table == "rows":
            key = event.row_key.value
            chapter = next((item for row_key, item in self.model.visible_chapters() if row_key == key), None)
            if chapter is not None and chapter.get("completed"):
                self._expand_completed_summary(key)
            else:
                self._chapter_detail(key)
        elif table == "errors":
            item = self._failure_at(event.row_key.value)
            if item is not None:
                self._open_failure(item)
        elif table == "rejected":
            item = self._highlighted_rejection()
            if item is not None:
                self._open_rejection(item)

    def _show_book(self, book):
        """Drill into one book: its chapters, workers, log and errors."""
        self.model.filter.book = book
        self.action_tab("chapters")
        self.refresh_view(force=True)

    def _open_book_failure(self, book):
        """A failed book's error, its failed chapters and how to resume it; False for a book that has not failed."""
        from .run_shell_screens import FailureScreen
        view = self.ctl.book_failure_view(book)
        if view is None:
            return False
        failure, chapters = view["failure"], view["chapters"]

        def chosen(action):
            if action == "retry_book":
                self._retry(failure)
            elif action == "resume_book":
                self._resume(books=[book])
            elif action == "resume":
                self._resume()
            elif action == "chapters":
                self._show_book(book)
            elif isinstance(action, str) and action.startswith("chapter:"):
                entry = next((entry for entry in chapters if f"chapter:{entry['scope'].get('chapter')}" == action), None)
                if entry is not None:
                    self._open_failure(entry)
        self.push_screen(FailureScreen(view["item"], view["hint"], view["actions"], details=view["details"]), chosen)
        return True

    def _chapter_detail(self, key):
        chapter = next((item for row_key, item in self.model.visible_chapters() if row_key == key), None)
        if chapter is None:
            return
        if not chapter.get("completed") and chapter["state"] in ("failed", "blocked", "retrying"):
            failure = self.model.chapter_failure(chapter["book"], chapter["chapter"])
            if failure is not None:
                # A failed chapter opens its failure: what failed, every attempt, and its repairs.
                self._open_failure(failure)
                return
        title, lines = self.ctl.chapter_detail(chapter)
        if chapter.get("completed"):
            lines += ["", "Close this detail, then press E or Enter on the summary to expand completed chapters."]
        self.push_screen(DetailScreen(title, "\n".join(lines)))

    # Failures and repairs ------------------------------------------------------

    def _failure_at(self, key):
        try:
            return self.model.failure_by_id(int(key))
        except (TypeError, ValueError):
            return None

    def _highlighted_failure(self):
        errors = self.query_one("#errors", DataTable)
        return self._failure_at(highlighted_key(errors))

    def _target_failure(self):
        """``(failure, why_not)`` for the highlighted row of the view in use, never another view's highlight.

        Errors: its failure. Chapters: that chapter's failure. Summary: that
        book's failure (or its first failed chapter). Rejected: the failure of
        that take's chapter. ``why_not`` says why there is none.
        """
        tab = self.query_one("#tabs", TabbedContent).active
        if tab == "errors-tab":
            item = self._highlighted_failure()
            return item, None if item is not None else "Highlight a failure in Errors first."
        if tab == "chapters":
            key = highlighted_key(self.query_one("#rows", DataTable))
            chapter = next((item for row_key, item in self.model.visible_chapters() if row_key == key), None)
            if chapter is None:
                return None, "Highlight a chapter first."
            if chapter.get("completed"):
                return None, "That row summarizes completed chapters; highlight a chapter that needs attention."
            item = self.model.chapter_failure(chapter["book"], chapter["chapter"])
            name = self.model.chapter_name(chapter["book"], chapter["chapter"])
            return item, None if item is not None else (
                f"{name[0].upper()}{name[1:]} has not failed ({_state_label(chapter)}), so there is nothing to retry.")
        if tab == "summary":
            key = highlighted_key(self.query_one("#books", DataTable))
            if key is None:
                return None, "Highlight a book first."
            book = None if key == "None" else key
            failure, chapters = self.model.book_failure(book)
            item = failure or (chapters[0] if chapters else None)
            return item, None if item is not None else f"{book or 'This book'} has no failure now."
        if tab == "rejected-tab":
            rejection = self._highlighted_rejection()
            if rejection is None:
                return None, "Highlight a rejected take first."
            scope = rejection["scope"]
            item = self.model.chapter_failure(scope.get("book"), scope.get("chapter"))
            return item, None if item is not None else (
                f"{self.model.chapter_name(scope.get('book'), scope.get('chapter')).capitalize()} has not failed; "
                "this take was rejected and the passage tried again.")
        return None, "Highlight a failed chapter in Chapters (2) or Errors (5), or a failed book in Summary (1)."

    def _open_failure(self, item):
        """A failure's full error, its passage and every attempt, and the repairs that apply; never a dead end."""
        if item["kind"] == "book":
            if not self._open_book_failure(item["scope"].get("book")):
                self.notify("This book has no failure now.", severity="information")
            return
        from .run_shell_screens import FailureScreen
        view = self.ctl.failure_view(item)
        history, problem, passage = view["history"], view["problem"], view["passage"]
        scope = item["scope"]

        def chosen(action):
            if action == "retry":
                self._retry(item)
            elif action == "takes":
                self._takes(item)
            elif action in ("heard", "word", "stream"):
                self._open_history(item, history, action, next(iter(problem), None))
            elif action == "edit_direction":
                self._edit_direction(item, passage)
            elif action == "resume_book":
                self._resume(books=[scope["book"]])
            elif action == "resume":
                self._resume()
            elif action == "log":
                self.model.filter.book, self.model.filter.chapter = scope.get("book"), scope.get("chapter")
                self.action_tab("log")
                self.refresh_view(force=True)
        self.push_screen(FailureScreen(item, view["hint"], view["actions"], details=view["details"],
                                       summary=view["summary"]), chosen)

    def _open_history(self, item, history, mode, key):
        """What a passage blocked on a name heard, the voice's takes of the word, or its stream."""
        from .run_shell_screens import HistoryTakesScreen
        if self._player is None:
            from .renderer.audition import AudioPlayer
            self._player = AudioPlayer(item["repair"].player_command)
        scope = item["scope"]
        name = self.model.chapter_name(scope.get("book"), scope.get("chapter"))
        word = history.problem_words().get(key) if key else None
        titles = {
            "heard": (f"What the failed passage of {name} hears",
                      "Each take this passage's attempts heard before speaking: Drama 3 says a name the way its "
                      "history says it. " + (f"The name check's verdict on “{word}” is shown for each. " if word else "")
                      + "Mark one bad to retire it everywhere (a take in the book renders again), or press a / A so "
                      "only this passage stops hearing it: nothing else renders again.",
                      lambda: history.heard(key)),
            "word": (f"Every take of this voice saying “{word}”",
                     "This book first, then the series' earlier books, in book order. Enter plays the take around "
                     "the word, f the whole take. A take said wrong is a bad example for every line near it: mark it "
                     "bad (a take in the book renders again).",
                     lambda: history.word_takes(key)),
            "stream": (f"This voice's stream in {name}",
                       "The voice's takes in this chapter that led to the failed passage, each heard by the next. "
                       "r renders the stream again from the highlighted take (it and every later take of the voice "
                       "in the chapter are set aside: never used or heard again, not counted as bad). h changes only "
                       "this passage's history: it stops hearing its first and latest lines, and nothing else renders "
                       "again.",
                       lambda: history.stream(key)),
        }
        title, intro, loader = titles[mode]

        def chosen(outcome):
            self.model.judgements_changed()
            self.refresh_view(force=True)
            if not outcome:
                return
            from . import run_flows
            if outcome["action"] == "avoid":
                self._flow(run_flows.avoid_history, item, history, outcome["rows"])
            elif outcome["action"] == "immediate":
                self._flow(run_flows.avoid_history, item, history, history.immediate(key))
            elif outcome["action"] == "stream":
                self._flow(run_flows.stream_again, item, history, outcome["start"], key)
        self.push_screen(HistoryTakesScreen(title, intro, history, loader, self._player, mode=mode,
                                            on_retired=lambda row: self.ctl.history_retired(scope, history, row)),
                         chosen)

    def _edit_direction(self, item, passage):
        from . import run_flows
        self._flow(run_flows.edit_direction, item, passage)

    def _retry(self, item, *, fresh=True):
        self.ctl.retry(item, fresh=fresh)
        self.refresh_view(force=True)

    def action_detail(self):
        """``d``: the highlighted row in full, whatever the table's column widths cut."""
        tab = self.query_one("#tabs", TabbedContent).active
        if tab == "errors-tab":
            item = self._highlighted_failure()
            if item is not None:
                self._open_failure(item)
                return
        elif tab == "chapters":
            key = highlighted_key(self.query_one("#rows", DataTable))
            if key is not None:
                self._chapter_detail(key)
                return
        elif tab == "summary":
            key = highlighted_key(self.query_one("#books", DataTable))
            if key is not None:
                book = None if key == "None" else key
                if not self._open_book_failure(book):
                    self._show_book(book)
                return
        elif tab == "rejected-tab":
            item = self._highlighted_rejection()
            if item is not None:
                self._open_rejection(item)
                return
        self.notify("Highlight a row in Summary, Chapters, Errors or Rejected first.", severity="information")

    def action_retry(self):
        item, why_not = self._target_failure()
        if item is None:
            self.notify(why_not, severity="warning")
            return
        self._retry(item)

    def action_takes(self):
        tab = self.query_one("#tabs", TabbedContent).active
        if tab == "rejected-tab":
            item = self._highlighted_rejection()
            if item is not None:
                self._open_rejection(item)
            return
        item, why_not = self._target_failure()
        if item is None or item.get("repair") is None:
            self.notify(why_not or "This failure is not tied to one passage's takes; Enter shows what failed.",
                        severity="warning")
            return
        self._takes(item)

    def _takes(self, item):
        self._open_takes(item["scope"], item["repair"], failure=item,
                         title_tail="takes of the passage that failed")

    def _open_takes(self, scope, review, *, failure=None, highlight=None, title_tail="every take of this passage"):
        from .run_shell_screens import TakesScreen
        if self._player is None:
            from .renderer.audition import AudioPlayer
            self._player = AudioPlayer(review.player_command)
        title = ((f"[{scope['book']}] " if scope.get("book") else "") +
                 f"Chapter {scope.get('chapter')}" + (f", block {scope['block']}" if scope.get("block") else "") +
                 f": {title_tail}")

        def chosen(choice):
            self.model.judgements_changed()
            self.refresh_view(force=True)
            if choice is not None:
                self.run_worker(lambda: self._use_take(scope, review, choice, failure), thread=True,
                                group="use-take")
        self.push_screen(TakesScreen(title, review, self._player, highlight=highlight,
                                     on_retired=lambda attempt: self._render_again(scope, attempt)), chosen)

    def _render_again(self, scope, attempt):
        return self.ctl.render_again(scope, attempt)

    def _use_take(self, scope, review, choice, failure=None):
        """On a worker thread: use the take (``RunController.use_take``), then redraw."""
        self.ctl.use_take(scope, review, choice, failure)
        from_any_thread(self, self.refresh_view, True, ui_thread=self._ui_thread)

    # Rejected takes ----------------------------------------------------------------

    def _highlighted_rejection(self):
        table = self.query_one("#rejected", DataTable)
        key = highlighted_key(table)
        return next((item for item in self.model.visible_rejections()
                     if f"{item['request_hash']}:{item['attempt']}" == key), None)

    def _open_rejection(self, item):
        refusal = self.ctl.rejection_refusal(item)
        if refusal:
            self.notify(refusal, severity="warning", timeout=10)
            return
        self._open_takes(item["scope"], item["review"], highlight=item["attempt"])

    def action_export_feedback(self):
        from . import run_flows
        self._flow(run_flows.export_feedback)

    # More books, and clearing finished ones ---------------------------------------

    def action_add_book(self):
        from . import run_flows
        self._flow(run_flows.add_book)

    def _target_book(self):
        """``(book, state, why_not)``: the book highlighted in Summary, or the highlighted chapter's in Chapters."""
        tab = self.query_one("#tabs", TabbedContent).active
        book = None
        if tab == "summary":
            key = highlighted_key(self.query_one("#books", DataTable))
            book = None if key in (None, "None") else key
        elif tab == "chapters":
            key = highlighted_key(self.query_one("#rows", DataTable))
            chapter = next((item for row_key, item in self.model.visible_chapters() if row_key == key), None)
            book = chapter["book"] if chapter is not None else None
        else:
            return None, None, "Highlight a book in Summary (1) or one of its chapters in Chapters (2) first."
        if book is None:
            return None, None, "Highlight a book first."
        state = (self.model.book_states.get(book) or {}).get("state")
        return book, state, None

    def action_cancel_book(self):
        from . import run_flows
        book, state, why_not = self._target_book()
        self._flow(run_flows.cancel_book, book, state, why_not)

    def action_refresh_book(self):
        from . import run_flows
        book, state, why_not = self._target_book()
        self._flow(run_flows.refresh_book, book, state, why_not)

    def action_dismiss_done(self):
        from . import run_flows
        self._flow(run_flows.dismiss_done)

    def action_finish(self):
        from . import run_flows
        self._flow(run_flows.finish)

    def action_switch_node(self):
        """Turn a speech node off or on (``renderer.pool.RenderPool.switch_worker``), chosen in a dialog."""
        from . import run_flows
        self._flow(run_flows.switch_node)

    def _draw_pause(self):
        """A bar above every tab while the render is paused (``p``)."""
        banner = self.query_one("#paused-banner", Static)
        text = self.model.pause_banner()
        banner.set_class(text is not None, "on")
        if text is not None:
            banner.update(Text("⏸ " + text))

    def action_pause(self):
        """Pause or resume the render's speech and model requests (``renderer.render_pause``)."""
        from . import run_flows
        self._flow(run_flows.pause)

    # Stopping (always confirmed) --------------------------------------------------

    def _stop(self, *, then_exit=False):
        """Ask the running command to stop at safe boundaries (a second request stops at once)."""
        self.exit_when_done = self.exit_when_done or then_exit
        self.ctl.stop()

    def action_interrupt(self):
        if not self.model.running:
            self.action_quit_run()
            return
        from . import run_flows
        self._flow(run_flows.stop)

    def action_quit_run(self):
        if not self.model.running:
            self.exit()
            return
        if any(isinstance(screen, QuitWaitScreen) for screen in self.screen_stack):
            return  # Already quitting; its dialog offers Quit now.
        if self.model.stopping:
            # Already stopping at safe boundaries: quit when that is done (another stop request would force it).
            self.exit_when_done = True
            self._wait_to_quit()
            return
        if self.model.idle():
            # Every book finished and nothing runs: closing loses nothing, so it needs no question.
            self._stop(then_exit=True)
            self.notify("Closing: every book has finished.")
            return
        if self.model.only_waiting():
            message = ("The run is waiting for you to retry failed chapters. Quit? It reports what still failed "
                       "and closes.")
        else:
            message = ("The command is still running. Stop it at safe boundaries and quit when it has stopped? "
                       "Rerunning the same command resumes from what was saved.")
        self.push_screen(ConfirmScreen(message, title="Quit and stop the run?", danger=True, yes="Stop and quit"),
                         lambda yes: yes and (self._stop(then_exit=True), self._wait_to_quit()))

    def _wait_to_quit(self):
        """Show what the stop still waits for, with Quit now, until the command has stopped."""
        from .tui_support import quit_when_idle
        graceful = self.interrupt_scope is not raise_interrupts
        quit_when_idle(
            self, self._still_running, title="Stopping…", on_now=self._quit_now, on_cancel=self._keep_running,
            waiting=("Stopping at safe boundaries: takes in progress finish verification and are saved, then "
                     "this closes." if graceful else "Stopping the command, then this closes:"),
            consequence=("Quit now ends at once: takes in progress are lost; everything verified and saved stays "
                         "and is reused when you run the same command again." if graceful else
                         "Quit now ends at once: the step in progress is lost; what it already saved stays, and "
                         "running the same command again resumes from there."))

    def _still_running(self):
        model = self.model
        if not model.running:
            return []
        if model.holds and not model.stopping:
            return ["Finishing: reporting the chapters that still failed"]
        if self.PROFILE == "task":
            glance = model.task_glance()
            step, detail = glance["Step"][0], glance["Step"][1]
            lines = [f"Step: {step}" + (f" ({detail})" if detail else "")]
            requests = glance["Model requests"][0]
            if requests not in {"0", "—"}:
                lines.append(f"Model requests in progress: {requests}")
            return lines
        counts = model.activity()
        active = [f"{counts[name]} {label}" for name, label in (("generating", "generating"),
                                                                ("verifying", "verifying or saving"),
                                                                ("waiting", "waiting for a node"),
                                                                ("other", "in other steps")) if counts[name]]
        return ["Takes in progress: " + ", ".join(active)] if active else ["Finishing the stop"]

    def _keep_running(self):
        """Escape on the stopping dialog: the run still stops, but the shell stays open."""
        self.exit_when_done = False
        self.notify("Not quitting; the run still stops at safe boundaries. R resumes it once stopped.",
                    severity="warning", timeout=8)

    def _quit_now(self):
        """End at once: a render's own immediate stop (it ends its child processes), else the process exit."""
        from .tui_support import quit_now
        if self.request_stop is not None and self.interrupt_scope is not raise_interrupts:
            if not self.model.stopping:
                self._stop()
            self._stop()  # a second stop request stops immediately, as a second Ctrl-C does
            return
        quit_now(self)

    # Resuming ------------------------------------------------------------------

    def action_resume(self):
        item = self._highlighted_failure() if self.query_one("#tabs", TabbedContent).active == "errors-tab" else None
        books = [item["scope"]["book"]] if item is not None and item["scope"].get("book") else None
        self._resume(books=books)

    def _resume(self, books=None):
        """Run the command again (``RunController.resume``: refused while running or when it would redo work)."""
        self.ctl.resume(books)

    def resume_from_elsewhere(self, books=None):
        """Run again, asked on the web page (``web.render_link``), from any thread."""
        def restart():
            if not self.model.running:  # asked here and there at once: it runs once
                self._restart(books)
        from_any_thread(self, restart, ui_thread=self._ui_thread)

    def _restart(self, books=None):
        command = self.resume_command(self.model, books) if self.resume_command is not None else None
        self.model.restart()
        self.bus.log(f"Resuming: attempt {self.model.attempt}" + (f" ({', '.join(books)})" if books else ""),
                     severity="warning")
        self.action_tab("summary")
        if command is not None:
            # Commands that start fresh on rerun resume the run they printed; a
            # multi-book render resumes only the books that did not finish.
            self.command = command
        self.start_command()


def _tile_id(name):
    return "tile-" + name.lower().replace(" ", "-")


class TaskApp(RunApp, inherit_bindings=False):
    """The run shell for commands that are not renders: analysis, attribution review, assembly, imports.

    Their work is a sequence of steps with model requests, not books of
    chapters on render nodes, so the Summary shows the run's health, its
    current step and live model requests, warnings and errors, and the
    latest output; the Log and Errors views are the same as for a render.
    """

    PROFILE = "task"
    FILTER_KEYS = "v level · / text · x clear"
    TILES = ("Health", "Step", "Model requests", "Warnings", "Errors", "Elapsed")
    TABS = {"summary": "summary", "log": "log-tab", "errors": "errors-tab"}
    CSS = RunApp.CSS + """
    #glance { grid-size: 3 2; }
    #recent { height: 1fr; border: round $primary-background; }
    """
    BINDINGS = [
        Binding("q", "quit_run", "Quit", tooltip="Quit; while running this asks before stopping anything"),
        Binding("ctrl+q", "quit_run", "Quit", show=False, priority=True, tooltip="Same as q"),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        Binding("1", "tab('summary')", "Summary", tooltip="At a glance: health, step, model requests, latest output"),
        Binding("2", "tab('log')", "Log", tooltip="Every message, filtered"),
        Binding("3", "tab('errors')", "Errors", tooltip="Every failure with its detail"),
        Binding("v", "severity", "Level", tooltip="Cycle the message level: info, warnings, errors, everything"),
        Binding("slash", "search", "Search", tooltip="Filter messages by text"),
        Binding("x", "clear_filters", "Clear", tooltip="Clear every filter"),
        Binding("R", "resume", "Resume", tooltip="Run the same command again; completed work is reused"),
        Binding("ctrl+c", "interrupt", "Stop", priority=True, show=False,
                tooltip="Stop, after confirming (completed work is kept)"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._recent_seen = 0

    def _compose_summary(self):
        yield Static("", id="progress")
        yield Static(Text("Latest output (2 shows everything, with filters)"), classes="section-title")
        yield MessageLog(id="recent")

    def _mount_profile(self):
        pass

    def _draw_profile(self):
        pass

    def _glance(self):
        return self.model.task_glance()

    def _draw_summary_extra(self):
        self.query_one("#progress", Static).update(Text(self._progress_text()))
        recent = self.query_one("#recent", MessageLog)
        for sequence, event in self.model.visible_logs(after=self._recent_seen)[-500:]:
            recent.write(_log_line(event, self.model.started))
            self._recent_seen = sequence


def _log_line(event, started):
    prefix = ([f"[{event.scope['book']}] "] if event.scope.get("book") else []) + (
        [f"Ch {event.scope['chapter']}: "] if event.scope.get("chapter") is not None else [])
    return log_line(event.time - started, event.severity, event.text, prefix=prefix)


STAGE_NAMES = run_views.STAGE_NAMES
BOOK_STYLES = {state: TONE_STYLES.get(tone, "") for state, tone in run_views.BOOK_TONES.items()}
CHAPTER_STYLES = {state: TONE_STYLES.get(tone, "") for state, tone in run_views.CHAPTER_TONES.items()}
_state_label = run_views.state_label
_completed_members = run_views.completed_members
_members_text = run_views.members_text
_number_span = run_views.number_span
_active_text = run_views.active_text


def _chapter_cells(chapter):
    """One Chapters row (``run_views.chapter_cells``) in the terminal's styles."""
    return _cells(run_views.chapter_cells(chapter))


def _collapsed_cursor_target(previous, chapters):
    """Where the highlight lands when ``previous`` left the list: a summary absorbs its done chapter; a dissolved summary yields its first member."""
    parts = str(previous).split("\x1f")
    if len(parts) == 3 and parts[1] == "done":
        try:
            book, number = parts[0], int(parts[2].split("-")[0])
        except ValueError:
            return None
    elif len(parts) == 2 and parts[1].isdigit():
        book, number = parts[0], int(parts[1])
    else:
        return None
    return next((key for key, chapter in chapters if chapter["book"] == book
                 and (chapter["chapter"] == number or number in chapter.get("completed", ()))), None)


def _breakdown_text(tally, shown, flt, collapsed=0):
    """How many chapters are in each state, per book (``run_views.breakdown_lines``)."""
    return _pieces(run_views.breakdown_lines(tally, shown, flt, collapsed))


# How long a stopping screen may take to give the terminal back before the process exits anyway.
FORCED_EXIT_GRACE_SECONDS = 3.0


def _render_interrupts(app, *, exit_process=None, grace=FORCED_EXIT_GRACE_SECONDS):
    """Renderer commands: Ctrl-C keys drive ``RenderInterrupts`` exactly like SIGINT would.

    A second stop closes the screen the ordinary way, so Textual restores the
    terminal (its restore sequences go through a writer thread that an
    immediate ``os._exit`` would cut off), and ``run_in_shell`` then exits the
    process. Should the screen not close within ``grace`` seconds, the process
    exits anyway.
    """
    @contextmanager
    def scope():
        from .renderer.interrupts import hard_exit, keyboard_interrupts
        leave = exit_process or hard_exit

        def force_exit(code):
            app.forced_exit = code
            if not app.is_running:
                leave(code)
                return
            timer = threading.Timer(grace, leave, (code,))
            timer.daemon = True
            timer.start()
            try:
                app.call_from_thread(app.exit)
            except RuntimeError:  # Already on the screen's own thread.
                app.exit()
        with keyboard_interrupts(lambda message: print(message, file=sys.stderr), force_exit=force_exit) as controller:
            yield controller.request
    return scope


def run_in_shell(command, *, title, graceful_render_stop=False, interactive_input=False, resumable=True,
                 resume_command=None, closing_output=None, layout="task", exit_meanings=None, books=(), remote=False,
                 config=None):
    """Run ``command()`` inside the run shell; return its result (or re-raise its error).

    Render boards, prints and terminal prompts go to the screen while it is
    open. With ``graceful_render_stop`` Ctrl-C stops a render at safe
    boundaries (a second press exits at once); otherwise it raises
    ``KeyboardInterrupt`` in the command. With ``interactive_input`` the
    command's own terminal questions (``sys.stdin.readline`` after a printed
    question) are asked in dialogs. ``resumable`` allows ``R`` to run the
    command again; ``resume_command(model)`` may return a different command
    for that (one that resumes the printed run ID). When the screen closes, the final messages and every error
    are printed so the terminal keeps a record. ``layout`` is ``"render"``
    for the render dashboard, else the task layout (step, model requests,
    latest output). ``exit_meanings``: what the command's exit statuses mean
    (``run_shell_model.RENDERER_EXITS`` for the renderer; the analyzer's by default).
    A render is also offered to the web interface on this machine (``web.render_link``): ``books`` are the
    folders it names, ``remote`` a render on the paid managed service, ``config`` its settings file.
    """
    from .run_host import RunHost
    from .shell_spec import ShellSpec
    spec = ShellSpec(title=title, layout=layout, interactive_input=interactive_input,
                     graceful_render_stop=graceful_render_stop, resumable=resumable,
                     **({} if exit_meanings is None else {"exit_meanings": dict(exit_meanings)}))
    bridge = PromptBridge(None)
    host = RunHost(spec, channel=bridge.channel)
    bridge.channel.on_answer = host.answered
    bus, model = host.bus, host.model
    # A render's dashboard (books, chapters, nodes, rejected takes) or the plainer task layout.
    app_class = RunApp if layout == "render" else TaskApp
    app = app_class(model, bus, command, title=title, interactive_input=interactive_input,
                 resumable=resumable, bridge=bridge, resume_command=resume_command)
    bridge.app = app
    if graceful_render_stop:
        app.interrupt_scope = _render_interrupts(app)
    link = None
    if layout == "render":
        from .web.render_link import offer
        link = offer(model, bus, books=books, remote=remote, config=config, resumable=lambda: app.resumable,
                     resume=app.resume_from_elsewhere, stop=lambda: app.request_stop, exit_words=spec.exit_words)
    try:
        with host.active(screen=bridge.show):
            app.run()
    finally:
        if link is not None:
            link.close(app.forced_exit if app.forced_exit is not None else
                       model.exit_code if isinstance(model.exit_code, int) else 130 if model.running else 1)
    output = closing_output or (lambda line: print(line, file=sys.stderr))
    for line in model.closing_lines():
        output(line)
    if app.forced_exit is not None:
        # A second stop or Quit now: the terminal is restored; blocked workers must not delay the exit.
        from .tui_support import end_forced_quit
        end_forced_quit(app)
    if app.raised is not None:
        raise app.raised
    if model.running:
        # The screen closed while the command was still running (terminal lost).
        return 130
    return app.result
