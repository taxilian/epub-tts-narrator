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

from . import series_notes
from .tui_widgets import (BASE_CSS, ChoiceScreen, ConfirmScreen, KeysScreen, MultiChoiceScreen, TextEditScreen,
                          VimKeysMixin, sync_table)

_TOPIC_OPTIONS = [(topic, f"{topic}: {about}") for topic, about in series_notes.TOPICS.items()]
_SCOPE_OPTIONS = [("series", "This book and later books"), ("book", "This book only")]


class NotesApp(VimKeysMixin, App):
    """The notes in effect for one book: a list on the left, the highlighted note in full on the right."""

    TITLE = "Series notes"
    CSS = BASE_CSS + """
    #notes { width: 3fr; }
    #detail-pane { width: 2fr; border: round $accent; padding: 0 1; }
    """
    BINDINGS = [
        Binding("a", "add", "Add", tooltip="Write a new note"),
        Binding("e", "edit", "Edit", tooltip="Change the highlighted note's words"),
        Binding("t", "topics", "Topics", tooltip="Change which steps the note concerns"),
        Binding("s", "scope", "Scope", tooltip="This book and later books, or this book only"),
        Binding("n", "narrow", "Narrow", tooltip="Write a note that refines the highlighted one from this book on"),
        Binding("r", "retire", "Retire/Remove", tooltip="Stop an earlier book's note from this book on, remove this "
                                                        "book's own note, or restore one retired here"),
        Binding("m", "move_old", "Move old notes", tooltip="Sort notes saved before series notes (accent guidance, "
                                                           "analyze instructions) into series notes"),
        Binding("c", "check_again", "Check again", tooltip="Have the next analyze of this book and later ones check "
                                                           "every paragraph again under the notes now in effect"),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        Binding("q", "quit_notes", "Quit", tooltip="Quit; every change is already saved (waits for m to finish)"),
        # Textual's own Ctrl-Q would close at once and leave the m worker waiting on a question.
        Binding("ctrl+q", "quit_notes", "Quit", show=False, priority=True),
    ]
    forced_exit = None  # Quit now's exit code (tui_support.quit_now); ``run_notes`` ends the process

    def __init__(self, directory, *, config=None, client_factory=None):
        super().__init__()
        self.directory = directory
        self.config, self.client_factory = config, client_factory
        self.moving = False
        self.notes = []
        self.book = series_notes.series_books(directory)[-1]
        self.declined = False  # the person said no to checking again after a change; c still asks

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
        self.reload()
        table.focus()
        from .old_notes import config_notes, describe, pending
        old = pending(self.directory, include_declined=True)
        if old:
            self.notify("Saved before series notes: " + describe(old) + ". m sorts them into series notes.",
                        timeout=15)
        if config_notes(self.config):
            self.notify("Your configuration also has review notes for every series ("
                        + ", ".join(dict.fromkeys(name for name, _ in config_notes(self.config)))
                        + "); add the ones about this series here and remove them there.", timeout=15)

    # Showing ---------------------------------------------------------------

    def reload(self, keep=None):
        """Read the notes again; keep the highlight on ``keep`` (a note ID), else where it was."""
        table = self.query_one("#notes", DataTable)
        current = keep or self.highlighted_id()
        self.notes = series_notes.in_effect(self.directory, retired_here=True)
        rows = []
        for note in self.notes:
            style = "dim" if "retired" in note else ""
            rows.append((note["id"], tuple(Text(cell, style=style) for cell in series_notes.row(note, self.notes))))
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
        note = self.highlighted()
        text = (series_notes.detail(note, self.notes) if note else
                "No series notes are in effect for this book.\n\nPress a to write one: knowledge about the series "
                "the text alone does not settle, such as who reads system messages or how a group sounds.")
        self.query_one("#detail", Static).update(Text(text))

    def on_data_table_row_highlighted(self, event):
        self.show_detail()

    # Changing --------------------------------------------------------------

    def _apply(self, change, keep=None):
        """Run one saving change; show its error instead of raising."""
        try:
            result = change()
        except ValueError as error:
            self.notify(str(error), severity="error", timeout=10)
            return None
        self.reload(keep=result if isinstance(result, str) else keep)
        if not self.declined:
            self._offer_check(after_change=True)
        return result

    def _offer_check(self, *, after_change=False):
        """Ask whether paragraph checks made under other notes run again on each book's next analyze."""
        found = series_notes.impact(self.directory)
        if not found:
            if not after_change:
                self.notify("Every check of this book and later ones already used the notes now in effect")
            return

        def answered(yes):
            if yes:
                try:
                    series_notes.mark_impact(found)
                except ValueError as error:
                    self.notify(str(error), severity="error", timeout=10)
                    return
                self.notify("The next analyze of each book checks them again under these notes")
            elif after_change:
                self.declined = True
        self.push_screen(ConfirmScreen(
            "Checks made under other notes: " + series_notes.describe_impact(found) + ".\n\nCheck them again "
            "under the notes now in effect, on each book's next analyze? Without it, only paragraphs not yet "
            "checked use them (c asks again later).", title="Check again", yes="Check again"), answered)

    def action_check_again(self):
        self._offer_check()

    def _ask_text(self, title, value, then, help_text=""):
        def check(text):
            series_notes.check_text(text)
        self.push_screen(TextEditScreen(title, value, validate=check, help_text=help_text or
                                        "Plain words; at most 1,000 characters, never cut. "
                                        "Ctrl+S keeps it · Escape cancels"),
                         lambda text: text is not None and then(text.strip()))

    def _ask_topics(self, selected, then):
        def chosen(topics):
            if topics is None:
                return
            if not topics:
                self.notify("A note needs at least one topic", severity="error")
                return
            then(topics)
        self.push_screen(MultiChoiceScreen("Which steps does this note concern? (Space marks several)",
                                           _TOPIC_OPTIONS, selected=selected), chosen)

    def _ask_scope(self, then, current="series"):
        options = sorted(_SCOPE_OPTIONS, key=lambda option: option[0] != current)
        self.push_screen(ChoiceScreen("Which books does it apply to?", options, filterable=False),
                         lambda scope: scope is not None and then(scope))

    def _where(self, note, then):
        """For an earlier book's note: change it from this book on, or where it was written."""
        owner = note["book"]["title"]
        self.push_screen(ChoiceScreen("Where does this change belong?", [
            ("here", f"From this book on ({owner} and the books before this one keep the note as it is)"),
            ("origin", f"In {owner}, where it was written (every book from there on, this one included)"),
        ], filterable=False), lambda answer: answer is not None and then(answer))

    def action_add(self):
        def scoped(text, topics, scope):
            self._apply(lambda: series_notes.add(self.directory, text, topics, scope))
        self._ask_text("New note", "", lambda text: self._ask_topics(
            [], lambda topics: self._ask_scope(lambda scope: scoped(text, topics, scope))))

    def _current(self, *, active=True):
        note = self.highlighted()
        if note is None:
            self.notify("No note is highlighted; a adds one")
        elif active and "retired" in note:
            self.notify("This note is retired here; r restores it first")
            return None
        return note

    def action_edit(self):
        note = self._current()
        if note is None:
            return
        if note["own"]:
            self._ask_text("Edit note", note["text"], lambda text: self._apply(
                lambda: series_notes.edit(self.directory, note["id"], text=text), keep=note["id"]))
            return

        def placed(answer):
            if answer == "origin":
                self._ask_text(f"Edit note (in {note['book']['title']})", note["text"], lambda text: self._apply(
                    lambda: series_notes.edit(self.directory, note["id"], text=text), keep=note["id"]))
            else:
                self._ask_text("Edit note (from this book on)", note["text"], lambda text: self._apply(
                    lambda: series_notes.replace_from_here(self.directory, note["id"], text, note["topics"],
                                                           note["scope"])))
        self._where(note, placed)

    def action_topics(self):
        note = self._current()
        if note is None:
            return

        def save(answer, topics):
            if answer == "here":
                self._apply(lambda: series_notes.replace_from_here(self.directory, note["id"], note["text"],
                                                                   topics, note["scope"]))
            else:
                self._apply(lambda: series_notes.edit(self.directory, note["id"], topics=topics), keep=note["id"])
        if note["own"]:
            self._ask_topics(note["topics"], lambda topics: save("origin", topics))
        else:
            self._where(note, lambda answer: self._ask_topics(note["topics"], lambda topics: save(answer, topics)))

    def action_scope(self):
        note = self._current()
        if note is None:
            return
        if note["own"]:
            self._ask_scope(lambda scope: self._apply(
                lambda: series_notes.edit(self.directory, note["id"], scope=scope), keep=note["id"]),
                current=note["scope"])
            return
        owner = note["book"]["title"]
        self.push_screen(ChoiceScreen("This note was written in an earlier book", [
            ("retire", "Stop it from this book on (earlier books keep it)"),
            ("origin", f"Make it apply to {owner} only (every later book stops using it)"),
        ], filterable=False), lambda answer: answer is not None and (
            self._retire(note) if answer == "retire" else self._apply(
                lambda: series_notes.edit(self.directory, note["id"], scope="book"))))

    def action_narrow(self):
        note = self._current()
        if note is None:
            return

        def scoped(text, topics, scope):
            self._apply(lambda: series_notes.add(self.directory, text, topics, scope, narrows=note["id"]))
        self._ask_text("Narrowing note (both stay in effect, listed together)", "",
                       lambda text: self._ask_topics(note["topics"], lambda topics: self._ask_scope(
                           lambda scope: scoped(text, topics, scope))),
                       help_text=f"Refines: {note['text'].splitlines()[0][:100]}. Ctrl+S keeps it · Escape cancels")

    def _retire(self, note):
        def reasoned(reason):
            if reason is not None:
                self._apply(lambda: series_notes.retire(self.directory, note["id"], reason.strip()),
                            keep=note["id"])
        self.push_screen(TextEditScreen("Why does this note stop here? (optional)", "", single_line=True,
                                        help_text="Earlier books keep it. Enter keeps it · Escape cancels",
                                        validate=lambda text: series_notes.check_text(
                                            text, label="A reason", limit=series_notes.MAX_REASON,
                                            allow_empty=True)), reasoned)

    def action_retire(self):
        note = self._current(active=False)
        if note is None:
            return
        if "retired" in note:
            self.push_screen(ConfirmScreen("Use this note in this book and later ones again?", title="Restore"),
                             lambda yes: yes and self._apply(lambda: series_notes.restore(self.directory, note["id"]),
                                                             keep=note["id"]))
        elif note["own"]:
            later = " and every later book" if note["scope"] == "series" else ""
            self.push_screen(ConfirmScreen(f"Remove this note? This book{later} stop using it.",
                                           title="Remove note", yes="Remove", danger=True),
                             lambda yes: yes and self._apply(lambda: series_notes.remove(self.directory, note["id"])))
        else:
            self._retire(note)

    def action_move_old(self):
        from .old_notes import pending
        if self.moving:
            return
        items = pending(self.directory, include_declined=True)
        if not items:
            self.notify("No notes saved before series notes are waiting to be moved")
            return
        if self.config is None or self.client_factory is None or not self.config["provider"]["model"]:
            self.notify("Sorting old notes needs provider.model in epub-tts-narrator.toml (or --config)",
                        severity="error")
            return
        self.moving = True
        self.run_worker(lambda: self._move(items), thread=True, exclusive=True)

    def _move(self, items):
        """Worker thread: the line questions of ``old_notes.move`` become dialogs."""
        from .old_notes import move
        from .tui_widgets import PromptBridge
        bridge = PromptBridge(self)

        def ask(prompt):
            bridge.output.write(prompt)
            answer = bridge.ask()
            if answer is None:
                raise EOFError
            return answer
        try:
            move(items, self.config, self.client_factory, lambda message: None, input_fn=ask,
                 output=lambda line: bridge.output.write(line + "\n"))
        except ValueError as error:
            self._from_worker(self.notify, str(error), severity="error", timeout=10)
        except EOFError:
            pass  # The question was cancelled, or the screen closed while it was asked.
        finally:
            self.moving = False
            self._from_worker(self.reload)
            if not self.declined:
                self._from_worker(self._offer_check, after_change=True)

    def _from_worker(self, function, *args, **kwargs):
        try:
            self.call_from_thread(function, *args, **kwargs)
        except RuntimeError:
            pass  # The screen has closed.

    def _busy(self):
        return ["Sorting the notes saved before series notes (m)"] if self.moving else []

    def action_quit_notes(self):
        """Quit; while m sorts old notes, wait for it in a dialog that offers Quit now."""
        from .tui_support import quit_when_idle
        quit_when_idle(self, self._busy, consequence="Quit now ends at once: notes not yet sorted stay where they "
                                                     "were (m sorts them later); every note already saved stays.")

    def action_keys(self):
        self.push_screen(KeysScreen(self.BINDINGS, title="Series notes keys"))


def run_notes(directory, *, config=None, client_factory=None):
    app = NotesApp(directory, config=config, client_factory=client_factory)
    app.run()
    from .tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for m's model request
