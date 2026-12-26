"""``epub-tts-narrator notes BOOK`` on a terminal: the series notes in effect for a book, to add and change.

Every change is saved when its dialog is confirmed (``series_notes``); there
is nothing to save on quitting. Design: ``SERIES_NOTES.md`` §6.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Static

from . import notes_flows
from .notes_flows import NotesModel
from .tui_widgets import BASE_CSS, KeysScreen, VimKeysMixin, flow_bindings, run_flow, sync_table


class NotesApp(VimKeysMixin, App):
    """The notes in effect for one book: a list on the left, the highlighted note in full on the right.

    ``NotesModel`` holds them and ``notes_flows`` does every change, as on the web."""

    TITLE = "Series notes"
    CSS = BASE_CSS + """
    #notes { width: 3fr; }
    #detail-pane { width: 2fr; border: round $accent; padding: 0 1; }
    """
    BINDINGS = [
        *flow_bindings(notes_flows.FLOWS, "add", "edit", "topics", "scope", "narrow", "retire", "move_old",
                       "check_again"),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        Binding("q", "quit_notes", "Quit", tooltip="Quit; every change is already saved (waits for m to finish)"),
        # Textual's own Ctrl-Q would close at once and leave the m worker waiting on a question.
        Binding("ctrl+q", "quit_notes", "Quit", show=False, priority=True),
    ]
    forced_exit = None  # Quit now's exit code (tui_support.quit_now); ``run_notes`` ends the process

    def __init__(self, directory, *, config=None, client_factory=None, model=None):
        super().__init__()
        self.model = model or NotesModel(directory, config=config, client_factory=client_factory)
        self.directory = directory
        self.book = self.model.book

    @property
    def notes(self):
        return self.model.notes

    @property
    def declined(self):
        return self.model.declined

    @property
    def moving(self):
        return self.model.moving

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield DataTable(id="notes", cursor_type="row", zebra_stripes=True)
            with VerticalScroll(id="detail-pane"):
                yield Static("", id="detail")
        yield Footer()

    def on_mount(self):
        self.title = f"Series notes — {self.book['title']}"
        table = self.query_one("#notes", DataTable)
        table.add_columns("From", "Scope", "Topics", "Note")
        table.border_title = "Notes in effect (a adds one)"
        self.query_one("#detail-pane").border_title = "Note"
        self._prompts()
        self.reload()
        table.focus()
        for notice in self.model.opening_notices():
            self.notify(notice, timeout=15)

    def _prompts(self):
        """m's line questions become dialogs while it sorts on a worker; its lines go nowhere (as before)."""
        from .tui_widgets import PromptBridge

        def ask(prompt):
            bridge = PromptBridge(self)
            bridge.output.write(prompt)
            return bridge.ask()
        self.model.ask_line = ask
        self.model.output = lambda line: None

    # Showing ---------------------------------------------------------------

    def reload(self, keep=None):
        """Read the notes again; keep the highlight on ``keep`` (a note ID), else where it was."""
        table = self.query_one("#notes", DataTable)
        current = keep or self.highlighted_id()
        self.model.reload()
        rows = [(note_id, tuple(Text(cell, style="dim" if retired else "") for cell in cells))
                for note_id, cells, retired in self.model.rows()]
        # Rows change in place, so the list stays where the person was looking.
        sync_table(table, rows)
        index = next((index for index, note in enumerate(self.notes) if note["id"] == current), None)
        if index is not None and index != table.cursor_row:
            table.move_cursor(row=index)
        self.show_detail()

    def highlighted(self):
        table = self.query_one("#notes", DataTable)
        if not self.notes or table.cursor_row is None or not 0 <= table.cursor_row < len(self.notes):
            return None
        return self.notes[table.cursor_row]

    def highlighted_id(self):
        note = self.highlighted() if self.notes else None
        return note["id"] if note else None

    def show_detail(self):
        self.query_one("#detail", Static).update(Text(self.model.detail(self.highlighted_id())))

    def on_data_table_row_highlighted(self, event):
        self.show_detail()

    # Changing --------------------------------------------------------------

    def action_flow(self, flow_id):
        self._run(flow_id)

    def _run(self, flow_id):
        spec = notes_flows.FLOWS[flow_id]
        run_flow(self, spec.flow, self.model, {"note": self.highlighted_id()},
                 log=lambda text, severity: self.notify(text, severity={"warning": "warning", "error": "error"}.get(
                     severity, "information"), timeout=10 if severity == "error" else 5),
                 on_end=lambda ending, result: self._ended(flow_id, ending, result))

    def _ended(self, flow_id, ending, result):
        from .ui_flows import Done, Run
        if isinstance(ending, Done) and ending.notice:
            self.notify(ending.notice)
        if not isinstance(ending, Run):
            return
        saved, words, severity = notes_flows.changed(flow_id, result)
        if words:
            self.notify(words, severity="error" if severity == "error" else "information",
                        timeout=10 if severity == "error" else 5)
        if saved:
            self.reload(keep=result if isinstance(result, str) and flow_id != "move_old" else None)
            self._after_change()

    def _after_change(self):
        self.reload()
        if not self.model.declined:
            self._run("check_after")

    def _busy(self):
        return self.model.busy()

    def action_quit_notes(self):
        """Quit; while m sorts old notes, wait for it in a dialog that offers Quit now."""
        from .tui_support import quit_when_idle
        quit_when_idle(self, self._busy, consequence=notes_flows.worded(notes_flows.QUIT_NOW))

    def action_keys(self):
        self.push_screen(KeysScreen(self.BINDINGS, title="Series notes keys"))


def run_notes(directory, *, config=None, client_factory=None):
    """The notes screen: Textual on a terminal, or the running front end's own (a web job)."""
    from .tui_support import active_surface_host
    host = active_surface_host()
    if host is not None:
        model = NotesModel(directory, config=config, client_factory=client_factory)
        return host("notes", model, title=model.book["title"])
    app = NotesApp(directory, config=config, client_factory=client_factory)
    app.run()
    from .tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for m's model request
