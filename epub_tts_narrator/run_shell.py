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
from pathlib import Path
import sys
import threading

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid
from textual.widgets import DataTable, Footer, Header, Input, RichLog, Static, TabbedContent, TabPane

from .run_events import EventBus
from .run_shell_model import CHAPTER_STATES, RunModel, book_paths, next_severity, plain_failure, repair_hint
from .tui_support import prompt_streams, screen_host
from .tui_widgets import (
    BASE_CSS, CapturePrintMixin, ChoiceScreen, VimKeysMixin, ConfirmScreen, DetailScreen, KeysScreen, PromptBridge,
    InlineFilter, QuitWaitScreen, log_line, SEVERITY_STYLES, TextEditScreen, format_seconds, highlighted_key, sync_table,
)


@contextmanager
def raise_interrupts():
    """Default stop for commands without safe stop boundaries: Ctrl-C as ``KeyboardInterrupt``.

    Yields a ``request`` callable that raises ``KeyboardInterrupt`` in the
    command's thread at its next Python instruction, as Ctrl-C would in the
    line interface (blocking calls finish first).
    """
    thread_id = threading.get_ident()

    def request():
        # Requests waiting for a lost connection give up at once, so the command's workers let it stop.
        from .provider import stop_connection_waits
        stop_connection_waits()
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), ctypes.py_object(KeyboardInterrupt))
    yield request


def _verdict_cell(verdict):
    """A rejected take's verdict in the Rejected table."""
    return {"good": Text("good", style="green"), "bad": Text("bad", style="red"),
            "truncated": Text("truncated", style="yellow"), "redo": Text("redo", style="magenta"), "?": "?"}.get(
        verdict, Text("not judged", style="bold yellow"))


def _error_cell(error, width=160):
    """The error's first line for the Errors table; a longer error says so (Enter shows it all)."""
    if not error:
        return ""
    lines = error.splitlines()
    first = lines[0] if lines else ""
    if len(first) <= width and len(lines) == 1:
        return first
    return first[:width - 1].rstrip() + "… (Enter: full error)"


def _passage_lines(item, *, attempts=True):
    """Where a chapter failure happened: its passage (block, speakers, text) and, optionally, every attempt."""
    record, scope = item["record"], item["scope"]
    where = [f"Chapter {record.get('number') or scope.get('chapter')}"]
    if record.get("block"):
        where.append(f"block {record['block']}")
    if record.get("speakers"):
        where.append("spoken by " + ", ".join(record["speakers"]))
    review = item.get("repair")
    if not record.get("request_hash") and not item.get("passage"):
        return [", ".join(where) + " (the chapter stopped outside any one passage's takes)"]
    lines = ["Failed passage: " + ", ".join(where)]
    try:
        passage = review.passage() if callable(getattr(review, "passage", None)) else None
        rows = review.attempts() if callable(getattr(review, "attempts", None)) and attempts else []
    except (ValueError, OSError) as error:
        passage, rows = None, []
        lines.append(f"  Its saved takes could not be read: {error}")
    if not passage and item.get("passage"):
        passage = {"text": item["passage"], "directions": []}
    if passage:
        lines.append(f"  Text: {passage['text']}")
        directions = [text for text in passage["directions"] if text]
        if directions:
            lines.append("  Direction: " + " | ".join(directions))
    if not attempts:
        return lines
    if not rows:
        lines.append("  No attempt of this passage is saved.")
        return lines
    lines += ["", f"Attempts ({len(rows)}):"]
    for row in rows:
        if row["passed"]:
            outcome = "passed"
        elif row["pending"]:
            outcome = "no result (interrupted, or still being made)"
        else:
            outcome = ", ".join(row["reasons"]) or "rejected"
        line = f"  {row['attempt']}: {'audio' if row['audio'] else 'no audio'}, {outcome}"
        if row["echo"]:
            line += " (repeated an earlier line: history echo)"
        if row["error"]:
            line += f"\n     {row['error']}"
        lines.append(line)
    return lines


def _failure_takes_cell(counts):
    """A failed passage's rejected takes and how many a person has judged, for the Errors table."""
    if counts is None:
        return ""
    rejected, judged = counts
    if not rejected:
        return "none"
    if judged >= rejected:
        return Text(f"{rejected}, all judged", style="green")
    return Text(f"{rejected}, {rejected - judged} to judge", style="bold yellow")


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
                               back=lambda: self.query_one("#log", RichLog).focus())
            yield RichLog(id="log", wrap=True, markup=False, highlight=False)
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
        interrupted = isinstance(raised, KeyboardInterrupt) or result == 130
        error = None if raised is None or interrupted else f"{type(raised).__name__}: {raised}"
        if error:
            self.bus.log(error, severity="error")
        wanted = self.model.wanted_books()
        self.model.finish(130 if interrupted else (result if raised is None else 1), error, interrupted=interrupted)
        if wanted and not interrupted and self.resumable:
            # Chapters a person asked to retry while no render could take them: render their books again now.
            self.notify("Rendering again the chapters you asked to retry: " + ", ".join(str(book) for book in wanted)
                        + " (completed work is reused).", timeout=10)
            self._resume(books=[book for book in wanted if book is not None] or None)
            return
        if not self.model.should_hold() or self.exit_when_done:
            self.exit()
            return
        self.refresh_view(force=True)
        if self.model.state == "finished":
            # It rendered, but rejected takes still wait for a person to judge them.
            self.action_tab("rejected")
            self.notify(f"Finished. {len(self.model.unjudged())} rejected take(s) are not judged yet: Enter opens "
                        "one to listen and mark it good or bad; q quits.", severity="warning", timeout=10)
            return
        if self.model.state == "interrupted":
            self.action_tab("errors" if self.model.current_failures() else "summary")
            self.notify("Stopped. R resumes from where it stopped (completed work is reused); q quits.",
                        severity="warning", timeout=10)
            return
        self.action_tab("errors" if self.model.current_failures() else "log")
        self.notify("The run ended with problems. R resumes (completed work is reused); q quits.",
                    severity="warning", timeout=10)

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
        failures = []
        for item in model.visible_failures():
            scope = item["scope"]
            # Keyed by the failure's own id: a row that leaves the list never shifts the highlight to another.
            state = item.get("state", "failed") + (f" after retry {item['after_retry']}"
                                                   if item.get("after_retry") else "")
            failures.append((str(item["id"]), (str(item["attempt"]), state,
                                          scope.get("book") or "", str(scope.get("chapter") or ""),
                                          item["record"].get("error_type") or item["kind"],
                                          _failure_takes_cell(model.failure_takes(item)),
                                          _error_cell(item["error"], width=max(60, self.size.width - 70)))))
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
        total = sum(item[1] for item in tally)
        done = sum(item[2].get("done", 0) for item in tally)
        self.query_one("#tabs", TabbedContent).get_tab("chapters").label = (
            f"Chapters ({done}/{total} done)" if total else "Chapters")
        self.query_one("#sched", Static).update(self._sched_line())
        self._draw_nodes()
        stages = (model.sched or {}).get("stages") or {}
        sync_table(self.query_one("#stages", DataTable), [
            (name, (STAGE_NAMES.get(name, name), str(gauges.get("active_now", 0)), str(gauges.get("queued_now", 0))))
            for name, gauges in sorted(stages.items()) if name in STAGE_NAMES])
        sync_table(self.query_one("#rejected", DataTable), [
            (f"{item['request_hash']}:{item['attempt']}",
             (format_seconds(item["time"] - model.started), str(item["scope"].get("book") or ""),
              str(item["scope"].get("chapter") or ""), f"#{item['scope']['block']}" if item["scope"].get("block") else "",
              str(item["attempt"]), _verdict_cell(model.take_verdict(item)),
              (", ".join(item["reasons"]) + (f" ({item['detail']})" if item["detail"] else ""))[:160]))
            for item in model.visible_rejections()[:2000]])
        rejected = len(model.rejections)
        waiting = sum(1 for item in list(model.rejections) if model.take_verdict(item) is None)
        self.query_one("#tabs", TabbedContent).get_tab("rejected-tab").label = (
            (f"Rejected ({rejected}, {waiting} to judge)" if waiting else f"Rejected ({rejected})")
            if rejected else "Rejected")

    def _draw_nodes(self):
        """Chapter workers (not tied to a node) and every node's speech/verify slots."""
        model = self.model
        nodes, capacity = self._node_status()
        live = [(key, scope, snapshot) for key, scope, snapshot, _ in model.visible_rows() if snapshot]
        title = (f"Chapter workers: {len(live)} of {capacity} busy" if capacity
                 else f"Chapter workers: {len(live)} busy")
        self.query_one("#coordinators-title", Static).update(
            Text(title + " — each runs one chapter, sending its blocks to any free node"))
        coordinator_rows = [(str(key), (f"#{number}", scope.get("book") or "", f"{snapshot['chapter']}/{snapshot['total_chapters']}",
                                        f"{snapshot['done']}/{snapshot['blocks']}", _active_text(snapshot)))
                            for number, (key, scope, snapshot) in enumerate(live, 1)]
        coordinator_rows += [(f"idle-{number}", (f"#{number}", "", "", "", Text("idle", style="dim")))
                             for number in range(len(live) + 1, (capacity or 0) + 1)]
        sync_table(self.query_one("#coordinators", DataTable), coordinator_rows)
        rows = []
        for name, role, slot, job in model.node_rows(nodes):
            label = "speech" if role == "speech" else "verify"
            if job is None:
                cells = (name, label, str(slot), Text("idle", style="dim"), "", "", "")
            else:
                cells = (name, label, str(slot), str(job.get("book") or ""), str(job.get("chapter") or ""),
                         f"#{job['block']}" if job.get("block") else "", format_seconds(job.get("elapsed", 0)))
            rows.append((f"{name}:{role}:{slot}", cells))
        def number(value):
            return "—" if value is None else str(value)

        def speed(value):
            # Audio frames a second (Drama 3 makes ~21.5 per second of audio) and how much faster than real time.
            return "—" if not value else f"{value['fps']:.0f} fps · {value['realtime']:.2f}× real time"
        model.set_nodes(nodes)
        states = model.node_states(nodes)

        def label(name):
            return Text(f"{name} ({states[name]})", style="yellow") if name in states else name
        work_rows = [
            (name, (label(name), number(rows), number(decoding), number(prefilling), number(waiting),
                    number(requests), str(sent), speed(made)))
            for name, rows, decoding, prefilling, waiting, requests, sent, made in model.node_work_rows(nodes)]
        if len(work_rows) > 1:
            work_rows.append(("all-nodes", (Text("all nodes", style="bold"), "", "", "", "", "", "",
                                            Text(speed(model.overall_speed(nodes)), style="bold"))))
        sync_table(self.query_one("#node-work", DataTable), work_rows)
        self.query_one("#nodes-title", Static).update(Text(
            "This render's requests on each node: speech (TTS) and verify (transcription) slots and the block "
            "each is working on, timed from when it was sent (so it includes waiting on the node)"
            if rows else "Render nodes: none reported (no worker pool; speech and verification run in this process)"))
        sync_table(self.query_one("#workers", DataTable), rows)
        summary = model.node_summary(nodes)
        line = Text()
        for name, roles in summary.items():
            line.append(f"{name}: ", style="bold")
            line.append(" · ".join(f"{'speech' if role == 'speech' else 'verify'} {busy}/{slots}"
                                   for role, (busy, slots) in sorted(roles.items(), key=lambda item: item[0] != "speech")))
            if name in states:
                line.append(f" ({states[name]})", style="yellow")
            line.append("    ")
        self.query_one("#nodes-line", Static).update(line)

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
        sync_table(self.query_one("#books", DataTable), [
            (str(book), (Text("" if percent is None else f"{percent:3d}%", style="bold"),
                         str(book or "this run"), Text(state, style=BOOK_STYLES.get(state, "")),
                         f"{ready}/{total}" if total else (str(ready) if ready else ""),
                         str(active) if active else "", blocks, str(failed) if failed else ""))
            for book, percent, state, ready, total, active, blocks, failed in model.book_rows()])

    def _draw_log(self):
        log = self.query_one("#log", RichLog)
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
        failure, chapters = self.model.book_failure(book)
        state = self.model.book_states.get(book, {}).get("state")
        if failure is None and state != "failed":
            return False
        item = failure or {"kind": "book", "scope": {"book": book}, "error": "", "record": {}, "state": "failed"}
        actions = []
        if (failure is not None and failure.get("state", "failed") == "failed" and self.model.running
                and callable(failure.get("retry"))):
            actions.append("retry_book")
        elif failure is not None and failure.get("state") == "retrying":
            pass  # already back in the queue; its state says so
        elif self.resumable and not self.model.running:
            actions.append("resume_book" if book is not None else "resume")
        for entry in chapters:
            number = entry["scope"].get("chapter")
            actions.append((f"chapter:{number}", f"Open chapter {number}: what failed, every attempt, and its repairs"))
        actions.append("chapters")
        details = []
        for entry in chapters:
            details += [*_passage_lines(entry, attempts=False),
                        f"  {entry['record'].get('error_type') or 'Error'}: {entry['error'] or 'no message'}", ""]
        if details:
            details = ["Failed chapters:", *details]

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
        if failure is None and not chapters:
            details.append("No error reached the screen for this book; the Log (4) has its messages.")
        self.push_screen(FailureScreen(item, repair_hint(item), actions, details=details), chosen)
        return True

    def _chapter_detail(self, key):
        chapter = next((item for row_key, item in self.model.visible_chapters() if row_key == key), None)
        if chapter is None:
            return
        if chapter.get("completed"):
            # A summary row is not one chapter: say what the group holds, never a member's failure.
            numbers = chapter["completed"]
            lines = [f"{len(numbers)} completed chapter{'s' if len(numbers) != 1 else ''} of "
                     f"{chapter['book']}: {_members_text(chapter)}."]
            if chapter["completed_reused"]:
                lines.append(f"{chapter['completed_reused']} restored from an earlier run, not re-rendered.")
            lines += ["", "Close this detail, then press E or Enter on the summary to expand completed chapters."]
            self.push_screen(DetailScreen(f"[{chapter['book']}] completed chapters", "\n".join(lines)))
            return
        if chapter["state"] in ("failed", "blocked", "retrying"):
            failure = self.model.chapter_failure(chapter["book"], chapter["chapter"])
            if failure is not None:
                # A failed chapter opens its failure: what failed, every attempt, and its repairs.
                self._open_failure(failure)
                return
        snapshot = chapter["snapshot"]
        lines = [f"State: {_state_label(chapter)}"]
        if chapter["title"]:
            lines.insert(0, chapter["title"])
        if chapter.get("why") and not chapter["reused"]:
            lines.append(f"Needed new audio: {chapter['why']}.")
        if snapshot:
            lines.append(f"{snapshot['done']} of {snapshot['blocks']} blocks accepted, "
                         f"{format_seconds(snapshot['elapsed'])} so far"
                         + (f", about {format_seconds(snapshot['remaining'])} left" if snapshot.get("remaining") else "")
                         + ".")
        elif chapter["blocks"] is not None:
            lines.append(f"{chapter['done']} of {chapter['blocks']} blocks accepted.")
        if chapter["rejected"]:
            lines.append(f"{chapter['rejected']} rejected take(s) this run (Rejected, 6).")
        if chapter["error"]:
            lines += ["", f"{chapter['error_type'] or 'Error'}: {chapter['error']}",
                      "Errors (5) has its repairs: r retries the chapter, t listens to its takes."]
        lines.append("")
        for task in (snapshot or {}).get("active", []):
            lines.append(f"Block {task['block']}: {task['phase']} for {format_seconds(task.get('elapsed', 0))}"
                         + (f" on {task['worker']}" if task.get("worker") else "")
                         + (f" (voices: {', '.join(task['voices'])})" if task.get("voices") else ""))
        recent = [event.text for _, event in self.model.visible_logs()
                  if event.scope.get("chapter") == chapter["chapter"]
                  and event.scope.get("book") == chapter["book"]][-15:]
        if recent:
            lines += ["", "Recent messages:", *recent]
        title = (f"[{chapter['book']}] " if chapter["book"] else "") + f"Chapter {chapter['chapter'] or ''}".rstrip()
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
        review = item.get("repair")
        running, state = self.model.running, item.get("state", "failed")
        scope = item["scope"]
        actions, notes = [], []
        takes = []
        if review is not None:
            try:
                takes = review.takes()
            except (ValueError, OSError) as error:
                notes.append(f"Its takes could not be read ({error}).")
        if item.get("wanted"):
            notes.append("You asked to retry this chapter; it renders again as soon as its book's render can take it.")
        if state == "retrying":
            notes.append("This chapter is being rendered again now; its row in Chapters (2) shows its progress.")
        elif state == "failed" and running and not item.get("wanted"):
            if (item.get("record") or {}).get("unexpected"):
                # New takes cannot help a fault in the renderer's own code; say so rather than promise them.
                actions.append(("retry", "Retry anyway: a fault in the renderer stops it the same way until the "
                                "renderer is fixed and the render started again"))
            else:
                actions.append(("retry", "Retry now, ahead of everything waiting: the failed passage gets new takes "
                                "(its used-up best-effort choice and repair are set aside, never deleted); every "
                                "verified take, and any take you chose, is kept"))
        if takes:
            actions.append("takes")
        history = self._history_review(review)
        problem = {}
        if history is not None:
            try:
                problem = history.problem_words()
            except (ValueError, OSError):
                problem = {}
            word = next(iter(problem.values()), None)
            actions.append(("heard", "Hear what this passage hears as history (its voice's first and latest lines, "
                            "a name example from another chapter or book), mark one bad, or keep this passage "
                            "from hearing it"))
            if word:
                actions.append(("word", f"Hear every take of this voice saying “{word}” (around the word) and mark "
                                        "the ones said wrong"))
            actions.append(("stream", "Hear this voice's stream in the chapter (each take heard by the next) and "
                            "render it again from a chosen take, or change only this passage's history"))
        if not takes and review is not None:
            notes.append("No attempt made audio (each one stopped with the error listed), so there is no take to "
                         "hear or use; retry for new takes.")
        passage = None
        if callable(getattr(review, "passage", None)):
            try:
                passage = review.passage()
            except (ValueError, OSError):
                passage = None
        if passage and getattr(review, "book", None) is not None and len(passage["segment_ids"]) == 1:
            actions.append(("edit_direction", "Change this passage's direction (how it is performed), saved to "
                            "the book; the book's next render makes new takes with it"))
        elif passage and len(passage["segment_ids"]) > 1:
            notes.append(f"This passage joins {len(passage['segment_ids'])} lines of one paragraph; change a line's "
                         "direction with review-ui for this book, then render it again.")
        if not running and self.resumable and scope.get("book") is not None:
            actions.append(("resume_book", "Render this book again now: failed passages get fresh takes "
                            "(completed work is reused)"))
        elif not running and self.resumable:
            actions.append("resume")
        actions.append(("log", "Show this chapter's messages in the Log"))
        summary = ""
        if callable(getattr(review, "attempts", None)):
            try:
                summary = plain_failure(review.attempts())
            except (ValueError, OSError):
                summary = ""
        details = [*_passage_lines(item), *([""] + notes if notes else [])]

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
        self.push_screen(FailureScreen(item, repair_hint(item), actions, details=details, summary=summary), chosen)

    @staticmethod
    def _history_review(review):
        """The history views of a failed passage (``renderer.history_review``), or None without its takes."""
        if review is None or not callable(getattr(review, "_records", None)) or getattr(review, "work", None) is None:
            return None
        from .renderer.history_review import HistoryReview
        return HistoryReview(review)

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
            if outcome["action"] == "avoid":
                self.run_worker(lambda: self._avoid_history(item, history, outcome["rows"]), thread=True,
                                group="history-avoid")
            elif outcome["action"] == "immediate":
                self.run_worker(lambda: self._avoid_history(item, history, history.immediate(key)), thread=True,
                                group="history-avoid")
            elif outcome["action"] == "stream":
                self.run_worker(lambda: self._plan_stream(item, history, outcome["start"], key), thread=True,
                                group="history-stream")
        self.push_screen(HistoryTakesScreen(title, intro, history, loader, self._player, mode=mode,
                                            on_retired=lambda row: self._history_retired(scope, history, row)), chosen)

    def _history_retired(self, scope, history, row):
        """A take marked bad from the history views was in its book: its chapter renders again."""
        if row["work"] != history.work:
            return f"{row['book']} renders it again on its next render."
        chapter = row.get("chapter")
        self.bus.log(f"A take in {row['where']} was marked bad and is no longer used", scope=dict(scope),
                     severity="warning")
        when = self.model.request_rebuild(scope.get("book"), chapter)
        return {"now": f"Chapter {chapter} renders it again, first in line.",
                "after": f"Chapter {chapter} renders it again as soon as it finishes rendering."}.get(
            when, "The next render renders it again.")

    def _avoid_history(self, item, history, rows):
        """The failed passage stops hearing ``rows``; then it is retried with fresh takes."""
        scope = item["scope"]
        try:
            added = history.avoid(rows)
        except (ValueError, OSError) as error:
            self.call_from_thread(self.notify, f"Could not save the change to its history: {error}", severity="error")
            return
        places = ", ".join(sorted({row["where"] for row in rows}))
        self.bus.log(f"The failed passage of chapter {scope.get('chapter')} no longer hears {added} take(s) "
                     f"({places}); nothing else changes", scope=dict(scope), severity="warning")
        self.call_from_thread(self._retry, item, fresh=True)

    def _plan_stream(self, item, history, start, key):
        """Count what rendering the stream again from ``start`` sets aside, then ask before doing it."""
        try:
            rows = history.stream_from(start, key)
        except (ValueError, OSError) as error:
            self.call_from_thread(self.notify, f"Could not read the stream: {error}", severity="error")
            return
        self.call_from_thread(self._confirm_stream, item, history, start, rows)

    def _confirm_stream(self, item, history, start, rows):
        from .tui_widgets import ConfirmScreen
        if not rows:
            self.notify("No take of this voice from there on is saved; retry the chapter instead.", severity="warning")
            return
        message = (f"Render this voice's stream again from {start['where']}, “{start['text'][:60]}”? "
                   f"{len(rows)} take(s) of the voice in this chapter are set aside: never used or heard again "
                   "(kept on disk, not counted as bad). The chapter then renders them again with fresh history; "
                   "other voices' takes are reused.")
        self.push_screen(ConfirmScreen(message, title="Render the stream again?", danger=True, yes="Render again"),
                         lambda yes: yes and self.run_worker(lambda: self._set_aside_stream(item, history, rows),
                                                             thread=True, group="history-stream"))

    def _set_aside_stream(self, item, history, rows):
        scope = item["scope"]
        done = history.set_aside(rows)
        self.bus.log(f"Set aside {len(done)} take(s) of this voice in chapter {scope.get('chapter')} to render its "
                     "stream again", scope=dict(scope), severity="warning")
        if len(done) < len(rows):
            self.call_from_thread(self.notify, f"{len(rows) - len(done)} take(s) could not be set aside.",
                                  severity="warning")
        self.call_from_thread(self._retry, item, fresh=True)

    def _edit_direction(self, item, passage):
        from .tui_widgets import direction_editor
        review = item["repair"]

        def saved(text):
            if text is None:
                return
            self.run_worker(lambda: self._save_direction(item, review, passage, text), thread=True,
                            group="edit-direction")
        current = passage["directions"][0] if passage["directions"] else ""
        self.push_screen(direction_editor(
            current, where=f"Chapter {item['scope'].get('chapter')}",
            note="saved to the book at once · the words are the book's; for a word said wrong, use pronounce"), saved)

    def _save_direction(self, item, review, passage, text):
        from .renderer.passage_edit import save_direction
        chapter = item["scope"].get("chapter")
        try:
            save_direction(review.book, passage["segment_ids"], text)
        except (ValueError, OSError) as error:
            message = f"The direction was not saved: {error}"
            self.bus.log(message, scope=dict(item["scope"]), severity="error")
            self.call_from_thread(self.notify, message, severity="error", timeout=12)
            return
        self.bus.log(f"Saved a new direction for the failed passage of chapter {chapter}: {text!r}",
                     scope=dict(item["scope"]), severity="warning")
        message = (f"Saved to the book. This run renders from the script it loaded, so chapter {chapter} uses the "
                   "new direction when the book renders again: "
                   + ("when this run ends (F ends the wait for retries), R renders it with fresh takes."
                      if self.model.running else "R renders it now with fresh takes."))
        self.call_from_thread(self.notify, message, timeout=15)

    def _retry(self, item, *, fresh=True):
        scope = item["scope"]
        name = self.model.chapter_name(scope.get("book"), scope.get("chapter"))
        if (fresh and callable(getattr(item.get("repair"), "reset_for_fresh_takes", None))
                and item.get("state", "failed") == "failed"):
            try:
                set_aside = item["repair"].reset_for_fresh_takes()
            except (ValueError, OSError) as error:
                self.notify(f"Could not set aside the passage's saved recovery ({error}); retrying the chapter "
                            "as it is.", severity="warning", timeout=10)
            else:
                if set_aside:
                    self.bus.log(f"Set aside the saved recovery of {name}'s failed passage "
                                 f"for fresh takes: {', '.join(set_aside)}", scope=dict(scope), severity="warning")
        route = self.model.retry(item)
        item = self.model.current_failure(item)
        if route == "book" or (route and item["kind"] == "book"):
            self.notify(f"{scope.get('book')} is back in the queue in its command-line place: it goes ahead of "
                        "books listed after it as soon as their current chapters are done; finished chapters are "
                        "restored and failed ones render with fresh takes.")
        elif route == "chapter":
            self.notify(f"Retrying {name} first: its failed passage gets new takes and verified takes are reused; "
                        "other chapters keep going.")
        elif route == "later":
            self.notify(f"{name[0].upper()}{name[1:]} renders again as soon as its book's render can take it: "
                        "when that render ends (in a queue the book goes back in line), or, at the latest, when "
                        "this run ends.", timeout=12)
        elif item.get("state") == "retrying":
            self.notify(f"{'This book' if item['kind'] == 'book' else name[0].upper() + name[1:]} "
                        "is already being rendered again.")
        elif not self.model.running and self.resumable:
            # The run has ended: resuming is how it renders again, so do that.
            self.notify("The run had ended, so this renders the book again: failed passages get fresh takes and "
                        "completed work is reused.")
            self._resume(books=[scope["book"]] if scope.get("book") is not None else None)
            return
        else:
            self.notify("Running this command again would redo finished work, so it is not rerun here; run it "
                        "yourself if you mean to.", severity="warning", timeout=10)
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
        """The used take was marked bad and retired: rebuild its chapter so the passage gets a new take."""
        chapter = scope.get("chapter")
        self.bus.log(f"Take {attempt} of a passage in chapter {chapter} was marked bad and is no longer used",
                     scope=dict(scope), severity="warning")
        when = self.model.request_rebuild(scope.get("book"), chapter)
        return {"now": f"Chapter {chapter} renders this passage again, first in line.",
                "after": f"Chapter {chapter} renders this passage again as soon as it finishes rendering."}.get(
            when, f"R (or the next render) renders this passage of chapter {chapter} again.")

    def _use_take(self, scope, review, choice, failure=None):
        chapter = scope.get("chapter")
        try:
            outcome = review.accept(choice["attempt"], learn=choice["learn"])
        except (ValueError, OSError) as error:
            self.call_from_thread(self.notify, f"Could not use take {choice['attempt']}: {error}", severity="error")
            self.bus.log(f"Could not use take {choice['attempt']} for chapter {chapter}: {error}",
                         scope=dict(scope), severity="error")
            return
        learned = "; ".join(f"{expected} → {heard}" for expected, heard in outcome["learned"])
        self.bus.log(f"Using take {outcome['attempt']} for chapter {chapter} after listening "
                     f"({outcome['basis']})" + (f"; the recognizer learned: {learned}" if learned else ""),
                     scope=dict(scope), severity="warning")
        if failure is None:
            # A failed chapter whose passage this is retries with the take; any other chapter is rebuilt.
            failure = next((item for item in self.model.current_failures()
                            if item["record"].get("request_hash") == review.request_hash), None)
        if failure is not None and self.model.retry(failure):
            message = f"Take {outcome['attempt']} is used; chapter {chapter} renders again with it, first in line."
        else:
            when = self.model.request_rebuild(scope.get("book"), chapter)
            message = {"now": f"Take {outcome['attempt']} is used; chapter {chapter} is rebuilt with it, first in line.",
                       "after": f"Take {outcome['attempt']} is used; chapter {chapter} is rebuilt with it as soon as "
                                "it finishes rendering."}.get(
                when, f"Take {outcome['attempt']} is used; R (or the next render) rebuilds chapter {chapter} with it.")
        self.call_from_thread(self.notify, message)
        self.call_from_thread(self.refresh_view, True)

    # Rejected takes ----------------------------------------------------------------

    def _highlighted_rejection(self):
        table = self.query_one("#rejected", DataTable)
        key = highlighted_key(table)
        return next((item for item in self.model.visible_rejections()
                     if f"{item['request_hash']}:{item['attempt']}" == key), None)

    def _open_rejection(self, item):
        if item.get("review") is None:
            self.notify("This take was reported without its take folder, so it cannot be opened here; its "
                        "passage's failure in Errors (5) lists every attempt.", severity="warning", timeout=10)
            return
        self._open_takes(item["scope"], item["review"], highlight=item["attempt"])

    def action_export_feedback(self):
        works = {}
        for item in self.model.rejections:
            review = item.get("review")
            if review is not None:
                works.setdefault(str(review.work), review.work)
        for failure in self.model.failures:
            review = failure.get("repair")
            if review is not None:
                works.setdefault(str(review.work), review.work)
        if not works:
            self.notify("No reviewed takes yet", severity="warning")
            return
        from .renderer.take_feedback import export
        for work in works.values():
            try:
                path, counts = export(work)
            except (ValueError, OSError) as error:
                self.notify(f"Could not write the feedback review: {error}", severity="error")
                continue
            self.bus.log(f"Feedback review written: {path} ({counts['false_rejection']} wrongly rejected, "
                         f"{counts['false_acceptance']} wrongly passed)", severity="warning")
            self.notify(f"Wrote {path}")

    # More books, and clearing finished ones ---------------------------------------

    def action_add_book(self):
        if not callable(self.model.add_book):
            self.notify("Books can be added while a render on this computer's worker pool runs"
                        + (" (R runs this one again)" if not self.model.running and self.resumable else ""),
                        severity="warning", timeout=8)
            return

        def check(text):
            paths = book_paths(text)
            if not paths:
                raise ValueError("Type or drop the folder of an analyzed book")
            for path in paths:
                folder = Path(path).expanduser()
                if not (folder / "manifest.json").is_file():
                    raise ValueError(f"{path} is not an analyzed book folder (it has no manifest.json)")

        def chosen(text):
            if text:
                self.run_worker(lambda: self._add_books(book_paths(text)), thread=True, group="add-book")
        self.push_screen(TextEditScreen(
            "Add a book to this render", "", single_line=True, validate=check,
            help_text="The folder of an analyzed book (drop it from Finder; several, quoted, are fine). "
                      "Enter adds · Escape cancels"), chosen)

    def _add_books(self, paths):
        """On a worker thread: the queue reads each book's chapter list as it adds it."""
        for path, accepted, message in self.model.add_books(paths):
            try:
                self.call_from_thread(self.notify, message, severity="information" if accepted else "warning",
                                      timeout=8)
            except RuntimeError:
                return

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

    def _change_book(self, book, action):
        def work():
            accepted, message = self.model.change_book(book, action)
            try:
                self.call_from_thread(self.notify, message, severity="information" if accepted else "warning",
                                      timeout=8)
            except RuntimeError:
                return
        self.run_worker(work, thread=True, group="change-book")

    def action_cancel_book(self):
        book, state, why_not = self._target_book()
        if why_not is None and not self.model.changes_books:
            why_not = ("Books can be cancelled while a render on this computer's worker pool runs"
                       if self.model.running else "This render has ended; nothing is rendering to cancel")
        if why_not is None and state in ("done", "cancelled", "stopped", "cancelling", "refreshing"):
            why_not = {"done": f"{book} has already finished", "cancelled": f"{book} is already cancelled",
                       "stopped": f"{book} has already stopped"}.get(state, f"{book} is already stopping")
        if why_not is not None:
            self.notify(why_not, severity="warning", timeout=8)
            return
        if state == "queued":
            message = f"Take {book} out of this render? It has not started, so nothing is lost; a adds it back."
        elif state == "failed":
            message = (f"Cancel {book}? It stays as it is (its accepted work is kept) and no longer counts as a "
                       "failure of this render.")
        else:
            message = (f"Cancel {book}? It stops at safe boundaries: its takes in progress finish and are saved, "
                       "and its accepted work is kept for a later render. The other books carry on.")
        self.push_screen(ConfirmScreen(message, title=f"Cancel {book}?", danger=True, yes="Cancel book",
                                       no="Keep it"),
                         lambda yes: yes and self._change_book(book, "cancel"))

    def action_refresh_book(self):
        book, state, why_not = self._target_book()
        if why_not is None and not self.model.changes_books:
            why_not = ("Books can be refreshed while a render on this computer's worker pool runs"
                       if self.model.running else "This render has ended; R runs it again")
        if why_not is None and state in ("cancelling", "refreshing"):
            why_not = f"{book} is already stopping"
        if why_not is not None:
            self.notify(why_not, severity="warning", timeout=8)
            return
        if state in ("preparing", "rendering", "assembling", None):
            self.push_screen(ConfirmScreen(
                f"Refresh {book}? It stops at safe boundaries (its takes in progress finish and are saved), then "
                "reads its analysis, voices and notes again and starts over in its place; completed work is "
                "reused. The other books carry on.", title=f"Refresh {book}?", danger=True, yes="Refresh"),
                lambda yes: yes and self._change_book(book, "refresh"))
            return
        self._change_book(book, "refresh")

    def action_dismiss_done(self):
        done = self.model.dismiss_done()
        if not done:
            self.notify("No finished book to dismiss", severity="warning")
            return
        self.refresh_view(force=True)
        self.notify(f"Dismissed {len(done)} finished book(s): " + ", ".join(map(str, done))
                    + ". Their audiobooks stay where they were written.", timeout=8)

    def action_finish(self):
        if not self.model.holds:
            self.notify("Nothing is waiting for retries", severity="warning")
            return
        if self.model.idle():
            self.push_screen(ConfirmScreen(
                "Every book has finished. End the render? The screen then closes; a adds a book instead.",
                title="End the render?", yes="End"), lambda yes: yes and self.model.release_holds())
            return
        self.push_screen(ConfirmScreen(
            "Stop waiting for retries? The run then reports the chapters that still failed (no audiobook "
            "is assembled for those books); R resumes them later.", title="Finish the run?", danger=True,
            yes="Finish"), lambda yes: yes and self.model.release_holds())

    def action_switch_node(self):
        """Turn a speech node off or on (``renderer.pool.RenderPool.switch_worker``), chosen in a dialog."""
        nodes, _ = self._node_status()
        choices = self.model.node_switch_choices(nodes) if self.model.running else []
        if not choices:
            self.notify("No speech node can be turned on or off now (only while a render on a worker pool runs)",
                        severity="warning", timeout=8)
            return

        def chosen(value):
            if value is None:
                return
            name, on = value
            if on is None:
                self.notify(f"{name} is changing; try again in a moment", severity="warning")
                return
            self.run_worker(lambda: self._switch_node(name, on), thread=True, group="switch-node")
        self.push_screen(ChoiceScreen("Turn a speech node off or on", choices, filterable=False,
                                      help_text="Enter chooses · Escape cancels"), chosen)

    def _switch_node(self, name, on):
        """On a worker thread: the pool answers at once and finishes the change on its own thread."""
        from .renderer.node_activity import ACTIVITY

        def say(message):
            self.bus.log(message)
            try:
                self.call_from_thread(self.notify, message, timeout=8)
            except RuntimeError:
                pass  # the screen has closed
        try:
            say(ACTIVITY.switch(name, on, notify=say))
        except ValueError as error:
            say(str(error))

    def _draw_pause(self):
        """A bar above every tab while the render is paused (``p``)."""
        banner = self.query_one("#paused-banner", Static)
        text = self.model.pause_banner()
        banner.set_class(text is not None, "on")
        if text is not None:
            banner.update(Text("⏸ " + text))

    def action_pause(self):
        """Pause or resume the render's speech and model requests (``renderer.render_pause``)."""
        from .renderer.render_pause import PAUSE
        paused = PAUSE.toggle()
        self.model.set_paused(paused)
        self.refresh_view(force=True)  # the banner shows (or goes) at once
        if paused:
            self.bus.log("Paused: no new speech or model request starts; requests already running finish, and "
                         "one that loses its connection is sent again on resume. p resumes.", severity="warning")
            self.notify("Paused — p resumes", severity="warning")
        else:
            self.bus.log("Resumed.")
            self.notify("Resumed")

    # Stopping (always confirmed) --------------------------------------------------

    def _stop(self, *, then_exit=False):
        """Ask the running command to stop at safe boundaries (a second request stops at once)."""
        self.exit_when_done = self.exit_when_done or then_exit
        if self.model.holds:
            # Finishing a wait ends a run that only waits; a book waiting while others render needs the stop too.
            waiting = self.model.only_waiting()
            self.model.release_holds()
            if waiting:
                return
        if self.request_stop is None:
            return
        self.model.stopping = True
        self.model.changed.set()
        self.request_stop()

    def action_interrupt(self):
        if not self.model.running:
            self.action_quit_run()
            return
        if self.model.stopping:
            self.push_screen(ConfirmScreen(
                "The run is already stopping at safe boundaries. Stop immediately instead? Takes in progress are "
                "lost; everything verified and saved stays and is reused on resume.",
                title="Stop immediately?", danger=True, yes="Stop now"), lambda yes: yes and self._stop())
            return
        self.push_screen(ConfirmScreen(
            "Stop the run? Active takes finish verification and are saved first; R or rerunning the same "
            "command resumes from there.", title="Stop the run?", danger=True, yes="Stop"),
            lambda yes: yes and (self._stop(), self.notify("Stopping at safe boundaries…", severity="warning")))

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
        if self.model.running:
            self.notify("Still running; resume is for a run that has ended", severity="warning")
            return
        if not self.resumable:
            self.notify("Running this command again would redo finished work; rerun it yourself if you mean to.",
                        severity="warning", timeout=8)
            return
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
        yield RichLog(id="recent", wrap=True, markup=False, highlight=False)

    def _mount_profile(self):
        pass

    def _draw_profile(self):
        pass

    def _glance(self):
        return self.model.task_glance()

    def _draw_summary_extra(self):
        self.query_one("#progress", Static).update(Text(self._progress_text()))
        recent = self.query_one("#recent", RichLog)
        for sequence, event in self.model.visible_logs(after=self._recent_seen)[-500:]:
            recent.write(_log_line(event, self.model.started))
            self._recent_seen = sequence


def _log_line(event, started):
    prefix = ([f"[{event.scope['book']}] "] if event.scope.get("book") else []) + (
        [f"Ch {event.scope['chapter']}: "] if event.scope.get("chapter") is not None else [])
    return log_line(event.time - started, event.severity, event.text, prefix=prefix)


STAGE_NAMES = {"synthesis": "Generating speech", "synthesis_slot": "Waiting for a speech slot",
               "recognition": "Transcribing (verification)", "review": "Reviewing transcripts",
               "preparation": "Preparing audio", "admission": "Waiting to start",
               "review_coordination": "Review coordination", "model_thread": "Model thread"}
BOOK_STYLES = {"rendering": "bold cyan", "assembling": "cyan", "preparing": "cyan", "queued": "dim",
               "done": "green", "failed": "bold red", "stopped": "yellow", "cancelling": "yellow",
               "refreshing": "yellow", "cancelled": "dim yellow"}


CHAPTER_STYLES = {"rendering": "bold cyan", "assembling": "cyan", "retrying": "bold yellow", "queued": "",
                  "not started": "dim", "saved": "green", "done": "green", "failed": "bold red",
                  "blocked": "bold magenta", "stopped": "yellow"}


def _state_label(chapter, *, short=False):
    if chapter["state"] == "done" and chapter["reused"]:
        return "done · earlier run" if short else "done (restored from an earlier run, nothing in it changed)"
    if chapter["state"] == "done" and chapter.get("passages"):
        changed = chapter.get("changed") or 0
        if short:
            return f"done · {changed} changed" if changed else "done · reassembled"
        return (f"done ({changed} of {chapter['passages']} passages sound different)" if changed
                else "done (put together again; no passage sounds different)")
    if chapter["state"] == "saved":
        return "saved earlier" if short else "saved earlier (its checkpoint is checked when it is reached)"
    return chapter["state"]


def _completed_members(chapter):
    if not isinstance(chapter, dict):
        return []
    members = chapter.get("completed")
    return members if isinstance(members, list) else []


def _chapter_cells(chapter):
    """One Chapters row: book, chapter, title, state, blocks, rejected takes, timing and what it is doing."""
    numbers = chapter.get("completed")
    if numbers is not None:
        state = Text(f"{len(numbers)} completed chapters", style="green")
        return (str(chapter["book"] or ""), _members_text(chapter, compact=True), "", state, "",
                Text(str(chapter["rejected"]), style="yellow") if chapter["rejected"] else "",
                "", "", Text("Enter expands", style="dim"))
    snapshot, blocks, done = chapter["snapshot"], chapter["blocks"], chapter["done"]
    if blocks is not None:
        progress = f"{done}/{blocks}" + (f" ({round(100 * done / max(1, blocks))}%)" if blocks else "")
    else:
        progress = str(done) if done else ""
    if snapshot:
        now = _active_text(snapshot)
    elif chapter["error"]:
        now = Text(chapter["error"].splitlines()[0][:160], style="red")
    else:
        now = chapter["text"] or ""
    state = Text(_state_label(chapter, short=True), style=CHAPTER_STYLES.get(chapter["state"], ""))
    rejected = chapter["rejected"]
    # The spoken opening leads its book without a number: its own (after the ending's) is no place in the book.
    shown = "" if chapter["chapter"] is None or chapter.get("first") else str(chapter["chapter"])
    return (str(chapter["book"] or ""), shown,
            chapter["title"][:48], state, progress,
            Text(str(rejected), style="yellow") if rejected else "",
            format_seconds(snapshot.get("elapsed", 0)) if snapshot else "",
            f"~{format_seconds(snapshot['remaining'])}" if snapshot and snapshot.get("remaining") else "", now)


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


def _members_text(chapter, *, compact=False):
    """A completed summary's members: the spoken opening by its title (it has no place number), the rest by number."""
    numbered = chapter.get("completed_numbered", chapter["completed"])
    titled = chapter.get("completed_titled", [])
    parts = ([] if compact else titled) + ([_number_span(numbered, compact=compact)] if numbered else [])
    return ", ".join(parts) or ", ".join(titled)


def _number_span(numbers, *, compact=False):
    """A contiguous range or gapped member list, abbreviated in the table."""
    if numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"{numbers[0]}-{numbers[-1]}"
    if compact:
        return f"{numbers[0]}, …, {numbers[-1]}"
    return ", ".join(str(number) for number in numbers)


def _breakdown_text(tally, shown, flt, collapsed=0):
    """How many chapters are in each state, per book (and for all books when several are shown)."""
    def line(name, total, counts, reused):
        text = Text(f"{name}: ", style="bold")
        text.append(f"{total} chapter{'s' if total != 1 else ''}")
        for state in CHAPTER_STATES:
            if counts.get(state):
                text.append(" · ")
                label = "saved earlier" if state == "saved" else state
                text.append(f"{counts[state]} {label}", style=CHAPTER_STYLES.get(state, ""))
                if state == "done" and reused:
                    text.append(f" ({reused} from an earlier run)", style="dim")
        return text
    if not tally:
        return Text("No chapters planned yet.", style="dim")
    result = Text()
    if len(tally) > 1:
        counts = {}
        for _, _, book_counts, _ in tally:
            for state, count in book_counts.items():
                counts[state] = counts.get(state, 0) + count
        result.append_text(line("All books", sum(item[1] for item in tally), counts, sum(item[3] for item in tally)))
        result.append("\n")
    for index, (book, total, counts, reused) in enumerate(tally):
        if index:
            result.append("\n")
        result.append_text(line(str(book or "this run"), total, counts, reused))
    total = sum(item[1] for item in tally)
    if collapsed:
        result.append(f"\n{collapsed} completed chapter{'s are' if collapsed != 1 else ' is'} collapsed "
                      "(E expands)", style="dim")
    if shown != total:
        result.append(f"\nShowing {shown} of {total} ({flt.describe()}; x clears)", style="dim")
    return result


def _active_text(snapshot):
    return "; ".join(
        f"#{task['block']} {(task.get('worker') + ' ') if task.get('worker') else ''}{task['phase']} "
        f"{format_seconds(task.get('elapsed', 0))}" for task in snapshot.get("active", [])) or "idle"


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
                 resume_command=None, closing_output=None, layout="task", exit_meanings=None):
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
    """
    from .renderer.progress import shell_board
    bus = EventBus()
    model = RunModel(title, exit_meanings=exit_meanings)
    bus.subscribe(model.on_event)
    from .run_events import set_active_bus
    bridge = PromptBridge(None, on_answer=lambda answer: bus.log("> " + (answer or "(no answer)")))
    # A render's dashboard (books, chapters, nodes, rejected takes) or the plainer task layout.
    app_class = RunApp if layout == "render" else TaskApp
    app = app_class(model, bus, command, title=title, interactive_input=interactive_input,
                 resumable=resumable, bridge=bridge, resume_command=resume_command)
    bridge.app = app
    if graceful_render_stop:
        app.interrupt_scope = _render_interrupts(app)
    previous_bus, previous_stdin = set_active_bus(bus), sys.stdin
    try:
        if interactive_input:
            sys.stdin = bridge.input
        with shell_board(bus), prompt_streams(bridge.input, bridge.output), screen_host(bridge.show):
            app.run()
    finally:
        sys.stdin = previous_stdin
        set_active_bus(previous_bus)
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
