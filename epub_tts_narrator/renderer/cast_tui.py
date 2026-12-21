"""Full-screen casting (Textual): browse, play, compare, generate, accept, and edit voices.

Only the layout and key handling live here; every decision and action is in
``cast_tui_model.CastController`` so it can be tested without a terminal.
Import this module only after ``tui_support.wants_tui`` said yes.
"""

from __future__ import annotations

import threading
import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Input, Label, SelectionList, Static

from epub_tts_narrator.tui_jobs import described as _described
from epub_tts_narrator.tui_widgets import (
    BASE_CSS, CapturePrintMixin, ChoiceScreen, MultiChoiceScreen, VimKeysMixin, DetailScreen, Dialog, JobsTable, BusyBanner, InlineFilter, KeysScreen, attempt, confirm, from_any_thread, MessageLog, Playback, TextEditScreen, ask_unsaved, highlighted_key, sync_table,
)

from .cast_tui_model import (DESIGNERS, FIELDS, SHARED_MARK, STATUS_FILTERS, CastController, candidate_rows, label,
                             murmur_choices,
                             next_status_filter, share_note)


STATUS_STYLES = {
    "failed": "bold red", "generating": "bold cyan", "queued": "cyan", "needs regeneration": "yellow",
    "missing": "bold black on yellow", "pending": "magenta", "accepted": "green", "shared": "blue",
    "derived": "blue", "inherited": "dim green",
}


def word_changes(before, after):
    """``after`` with the words it added in green and the words it dropped struck through in red."""
    import difflib
    old, new = before.split(), after.split()
    text = Text()
    for tag, first, last, start, end in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            text.append(" ".join(old[first:last]) + " ", style="red strike")
        if tag in ("insert", "replace"):
            text.append(" ".join(new[start:end]) + " ", style="bold green")
        if tag == "equal":
            text.append(" ".join(new[start:end]) + " ")
    return text


class RevisionScreen(Dialog):
    """Review the model's revised descriptions: every change is marked; Space unmarks one; Enter saves the marked.

    Dismisses with ``{voice_id: description}`` to save, or None.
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
            yield Static(Text("Green words are added, red struck words removed · Space unmarks a voice · Enter saves "
                              "the marked descriptions as drafts (recordings are unchanged; regenerate to hear them) · "
                              "Escape discards"), classes="dialog-help")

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
        self.dismiss({voice_id: after for voice_id, (_, after) in self.changes.items() if voice_id in marked})

    def action_cancel(self):
        self.dismiss(None)


# How a clone's change is sent (``workflow.derived_direction``), for the dialogs that edit one.
CLONE_HELP = ("Each comma-separated part becomes its own tag after the voice's accent cue, e.g. \"older, rougher, "
              "slower\" → [accent][older][rougher][slower]. Keep it light: two to four short audible qualities, "
              "no sentences or negations; at most 240 characters.")

REVISE_SCOPES = (("this", "This voice"), ("chosen", "Voices I choose… (revised together)"),
                 ("untaken", "Every voice without an accepted take"), ("all", "Every voice"))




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
        Binding("enter,p", "play", "Play", tooltip="Play the highlighted take in Takes, else the accepted take"),
        Binding("space", "stop", "Stop", show=False, tooltip="Stop playback"),
        Binding("greater_than_sign", "speed", "Speed",
                tooltip="Play at 2x or 1x (pitch unchanged); also in every other listening screen"),
        Binding("g", "generate", "Generate", tooltip="Generate a new voice; choose the designer"),
        Binding("a", "accept", "Accept", tooltip="Accept the highlighted take, a failed one too (Verified \"no\")"),
        Binding("m", "mark", "Mark A", show=False, tooltip="Mark the highlighted take as A for comparison"),
        Binding("x", "compare", "Compare", show=False,
                tooltip="Play the other of take A and the highlighted take"),
        Binding("e", "edit('prompt')", "Description",
                tooltip="Edit the voice description (the clone direction for a derived voice)"),
        Binding("s", "edit('reference_text')", "Script",
                tooltip="Edit the audition scripts the next generation reads, one per clip"),
        Binding("T", "sample_text", "Sample text", show=False,
                tooltip="The words the accepted sample is sent to Drama 3 with: play each clip, correct its words "
                        "or leave it out"),
        Binding("P", "edit('pitch')", "Pitch", show=False,
                tooltip="A changed voice's pitch shift in semitones (e.g. -5 lower), applied to the base recording "
                        "before cloning"),
        Binding("t", "edit('speech_traits')", "Traits", tooltip="Edit speech traits"),
        Binding("E", "effects", "Effects",
                tooltip="This voice's pitch and sound: an effect (robot, ghostly, radio…) with a strength, and a "
                        "space (room, hall); listen to one of its takes with them before saving"),
        Binding("A", "edit('accent')", "Accent",
                tooltip="Edit the accent cue said before every line in this voice (empty means none)"),
        Binding("n", "notes", "Notes",
                tooltip="What you know about this character (later names, gender, origin, notes): used for its "
                        "accent and voice description"),
        Binding("v", "accents", "Accents",
                tooltip="Switch to the book's accent plan (as accents BOOK shows it); v there switches back"),
        Binding("d", "share", "Share", tooltip="Use another voice's recording for this voice"),
        Binding("D", "stop_sharing", "Unshare", show=False, tooltip="Give this voice its own recording"),
        Binding("F", "from_book", "From book", show=False,
                tooltip="This entry is a character another book of the series has (e.g. a disguised "
                        "character a later book names): one character, in that book's voice, which moves here"),
        Binding("K", "clone", "Derive from", show=False,
                tooltip="Derive this voice from another: clone that voice's recording with your direction "
                        "(e.g. older and rougher); K again changes or stops it"),
        Binding("J", "merge", "Same as", show=False,
                tooltip="This character is the same character as another: merge the two cast entries into one"),
        Binding("N", "rename", "Rename", show=False,
                tooltip="Give this character a new name, e.g. to fix a misspelling (later books follow; "
                        "nothing is rendered again)"),
        Binding("L", "lines", "Lines", show=False,
                tooltip="List the voice's lines in the book and how each is heard (a group's mode per line)"),
        Binding("c", "clips", "Clips", tooltip="Reference clip count for the next generation"),
        Binding("C", "ensemble", "Several voices", show=False,
                tooltip="Hear a group (chorus, twins, crowd) as several voices, or keep it as one"),
        Binding("i", "instruct", "Instruct",
                tooltip="Type how descriptions should change; the model revises them for you to review"),
        Binding("r", "refresh_prompt", "Rewrite", show=False,
                tooltip="Rewrite the description and script with the analysis model"),
        Binding("B,M", "bulk", "Bulk",
                tooltip="Generate many voices: every one without a voice, every one without an accepted take, "
                        "or the ones you choose (accents must be decided first)"),
        Binding("w", "pronounce", "Pronounce",
                tooltip="Choose how one of this character's names is said (opens pronounce for it)"),
        Binding("R", "retry", "Retry", tooltip="Retry a failed job (highlighted in Jobs, else this voice's last)"),
        Binding("X", "cancel_job", "Cancel",
                tooltip="Cancel a queued job (highlighted in Jobs, else this voice's queued jobs)"),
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
        if self.run_startup:
            self._accents_first()

    def _accents_first(self):
        """Open on the accent plan while any voice here has no accent decided: voices are designed with theirs."""
        undecided = self.controller.undecided_accents(self.controller.rows)
        if undecided:
            self.controller.log(f"{len(undecided)} voice(s) have no accent decided yet, so the accent plan opens "
                                "first; v switches between it and the cast.", "warning")
            self.action_accents()

    # Updates -------------------------------------------------------------------

    def on_captured_line(self, text, stderr):
        from epub_tts_narrator.run_events import classify
        self.controller.log(text, classify(text))

    def _changed(self):
        """Controller callback from any thread: redraw on the UI thread."""
        from_any_thread(self, self._schedule_reload, ui_thread=self._ui_thread)

    def _schedule_reload(self):
        self.run_worker(self._reload, thread=True, exclusive=True, group="reload")

    def _reload(self):
        try:
            self.controller.refresh()
        except Exception as error:  # noqa: BLE001 - a worker's error would otherwise close the whole screen
            self.call_from_thread(self.controller.log, f"Could not reread the cast: {_described(error)}", "error")
        self.call_from_thread(self.render_all)

    def _tick(self):
        from textual.css.query import NoMatches
        try:
            width = self.query_one("#voices", DataTable).size.width
        except NoMatches:
            return  # The screen is closing; a last timer tick has nothing to draw.
        if width != self._fitted_width:
            # The screen was resized: fit the voice table's columns to its new width.
            self.render_all()
        if self.controller.reopen and self.controller.jobs.running() is None:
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
            detail.update("No voice matches the filter." if self.controller.rows else "This book has no voices.")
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

    def current_row(self):
        key = highlighted_key(self.query_one("#voices", DataTable))
        return self.controller.row(key) if key is not None else None

    def current_take(self):
        takes = self.query_one("#takes", DataTable)
        return highlighted_key(takes) if self.focused is takes else None

    def _require_row(self, *, read_only=False):
        row = self.current_row()
        if row is None:
            self.notify("Select a voice first", severity="warning")
        elif row.get("earlier_book") and not read_only:
            # Listed by H: an earlier book's character this book does not have yet.
            self.notify(f"{label(row)} is not in this book: to use it here, choose it in d (share), K (derive "
                        f"from) or C (several voices) on a voice of this book; to change it, open the cast of "
                        f"{row['earlier_book']}", severity="warning", timeout=10)
            return None
        return row

    def action_show_all(self):
        shown = not self.controller.show_all
        self.controller.show_all = shown
        self.notify("Listing every voice of the series: this book's voices with no line here, then earlier "
                    "books' characters (to listen to)" if shown else "Listing the voices this book uses")
        self._schedule_reload()

    def _attempt(self, action):
        return attempt(self, action, log=self.controller.log)

    # Actions -------------------------------------------------------------------

    def action_keys(self):
        self.push_screen(KeysScreen(self.BINDINGS, title="Casting keys"))

    def action_filter(self):
        self.query_one("#filter", InlineFilter).open()

    def on_input_changed(self, event):
        if event.input.id == "filter":
            self.controller.filter.text = event.value
            self.render_all()

    def action_status_filter(self):
        self.controller.filter.status = next_status_filter(self.controller.filter.status)
        self.render_all()

    def action_sort(self):
        self.controller.filter.by_status = not self.controller.filter.by_status
        self.render_all()

    def action_play(self):
        row = self._require_row(read_only=True)
        if row is None:
            return
        self._play(row, self.current_take())

    def _play(self, row, take):
        """Play a take (or the accepted take); its playback copy is prepared on the worker, never here."""
        self.playback.play(lambda: self.controller.sample(row, take), label(row) + (f" take {take}" if take else ""),
                           key=(row["voice_id"], take))

    def _murmur_choice(self, row, choice):
        """A crowd murmur choice of the group menu (``murmur_choices``): made, heard and looked into here."""
        if choice in {"bed-make", "bed-remake"}:
            if self._attempt(lambda: self.controller.make_murmur(row, fresh=choice == "bed-remake")) is not None:
                self.notify("Recording the murmur; the log says how it went", timeout=6)
        elif choice == "bed-hear":
            self._attempt(lambda: self.controller.hear_bed(
                row, play=lambda path, what, key: self.playback.play(path, what, key=key)))
        elif choice == "bed-why":
            from .cast_tui_model import murmur_text
            self.push_screen(DetailScreen(f"{label(row)}'s crowd murmur", murmur_text(row["murmurs"]).replace("; ", "\n\n")))
        elif choice == "bed-takes":
            takes = self._attempt(lambda: self.controller.murmur_takes(row))
            if not takes:
                if takes is not None:
                    self.notify("No line of its murmur has takes yet", severity="warning")
                return
            if len(takes) == 1:
                return self._murmur_line(row, takes[0])
            self.push_screen(ChoiceScreen(f"Which line of {label(row)}'s murmur?",
                                          [(number, entry["label"]) for number, entry in enumerate(takes)]),
                             lambda number: None if number is None else self._murmur_line(row, takes[number]))

    def _murmur_line(self, row, entry):
        from ..run_shell_screens import TakesScreen
        self.playback.stop()

        def chosen(choice):
            if choice is not None and self._attempt(lambda: entry["review"].accept(choice["attempt"])) is not None:
                self.notify("Take chosen; make the murmur (C) to build it with this take", timeout=8)
                self.controller.refresh()
                self.render_all()
        self.push_screen(TakesScreen(f"Takes — {entry['label']}", entry["review"], self.controller.player), chosen)

    def _play_made(self, path, what, key):
        """From a job that made audio (a group's preview): play it."""
        self.call_from_thread(lambda: self.playback.play(path, what, key=key))

    def action_stop(self):
        self.playback.stop()

    def action_speed(self):
        self.playback.toggle_speed()

    def action_mark(self):
        row, take = self.current_row(), self.current_take()
        if row is None or take is None:
            self.notify("Highlight a take in the takes table (Tab) to mark it", severity="warning")
            return
        self.controller.mark_compare(row, take)
        self.render_detail()

    def action_compare(self):
        row, take = self.current_row(), self.current_take()
        if row is None or take is None:
            self.notify("Highlight a take in the takes table (Tab) to compare", severity="warning")
            return
        partner = self.controller.compare_partner(row, take)
        if partner is None:
            self.notify("Mark another take of this voice with m first", severity="warning")
            return
        other = partner if self.playback.key == (row["voice_id"], take) else take
        self._play(row, other)

    def action_generate(self):
        row = self._require_row()
        if row is None:
            return
        reason = self._attempt(lambda: self.controller.generation_refused(row))
        if reason:
            self.notify(reason, severity="warning", timeout=10)
            return
        if row.get("derived_from") and row.get("pitch") is None:
            # Drama 3 copies pitch from the recording, so a clone with no pitch decided would sound like its base
            # voice whatever its direction says: the person decides how far to shift it first.
            self._ask_pitch(row, then=lambda pitch: self._choose_designer(row, pitch))
            return
        self._choose_designer(row)

    def _ask_pitch(self, row, then):
        help_text = ("No pitch shift is set for this changed voice yet, and Drama 3 copies pitch from the recording, "
                     "so its direction alone cannot make it lower or higher. Semitones to shift the base voice's "
                     "recording before cloning: negative is lower (-4 to -6 turns a woman's voice boyish), positive "
                     "higher, 0 keeps the base voice's pitch. The formants move a third as far and a lowered voice's "
                     "intonation flattens. Ctrl+S saves and clones · Escape cancels")

        def saved(value):
            if value is not None:
                then(value)   # saved by the clone's own job, just before it clones

        self.push_screen(TextEditScreen(f"{FIELDS['pitch']} — {label(row)}", "", help_text=help_text,
                                        single_line=True,
                                        validate=lambda value: self.controller.validate_field(row, "pitch", value)),
                         saved)

    def _choose_designer(self, row, pitch=None):
        default = (getattr(self.controller.session, "config", {}).get("voice_design") or {}).get("type")
        order = ["gemini", "local", "elevenlabs"] if default == "gemini" else ["local", "gemini", "elevenlabs"]
        options = [(name, f"Generate {DESIGNERS[name]}") for name in order]

        def chosen(designer):
            if designer is None:
                return
            warning = self.controller.regenerate_warning(row)
            submit = lambda: self._attempt(lambda: self.controller.regenerate(row, designer, pitch=pitch))  # noqa: E731
            if warning:
                confirm(self, warning, submit, title=f"Generate {label(row)} {DESIGNERS[designer]}?")
            else:
                submit()
        self.push_screen(ChoiceScreen(f"Generate a new voice for {label(row)}", options, filterable=False), chosen)

    def action_accept(self):
        row, take = self.current_row(), self.current_take()
        if row is not None and take is not None and row.get("earlier_book"):
            row = self._require_row()
        if row is None or take is None:
            self.notify("Highlight a take in the takes table (Tab) to accept it", severity="warning")
            return
        rejected = self.controller.rejected_take(row, take)
        if rejected is not None:
            why = rejected["detail"] or ", ".join(rejected["reasons"])
            confirm(self, f"Take {take} failed verification ({why}).\n\nUse it as the voice of {label(row)} anyway? "
                          "It is checked again under the current rules first; if it still fails, it is kept as your "
                          "choice and never rechecked.",
                          lambda: self._attempt(lambda: self.controller.accept(row, take)),
                          title="Accept a failed take?")
            return
        confirm(self, f"Accept take {take} as the voice of {label(row)}?",
                      lambda: self._attempt(lambda: self.controller.accept(row, take)))

    def action_edit(self, field):
        row = self._require_row()
        if row is None:
            return
        if field == "reference_text" and not row.get("derived_from"):
            several = self._attempt(lambda: self.controller.several_clips(row))
            if several:
                return self._edit_scripts(row)
        title = ("Clone direction" if field == "prompt" and row.get("derived_from") else FIELDS[field])
        help_text = "Ctrl+S saves · Escape cancels"
        if field == "speech_traits":
            help_text = "Empty text means no traits for this character. " + help_text
        elif field == "accent":
            help_text = ("A short cue such as \"heavy Brooklyn accent\", said before every line in this voice; "
                         "empty means no cue for this voice. "
                         + ({"assigned": "Now the book's accent for this character's origin. ",
                            "description": "Now taken from the voice description. "}.get(row.get("accent_source"), ""))
                         + ("Pre-filled from the voice description. " if not row.get("accent")
                                                and row.get("accent_suggestion") else "") + help_text)
            if row.get("accent_book"):
                # An earlier book's voice keeps that book's accent: a change is made there, never here alone.
                title = f"{FIELDS[field]} in {row['accent_book']}"
                help_text = (f"This voice is from {row['accent_book']}, so its accent is that book's: saving changes "
                             f"it in {row['accent_book']}, and this book (and any between) follow it. " + help_text)
        elif field == "pitch":
            if not row.get("derived_from"):
                self.notify("Only a changed voice (cloned from another voice) has a pitch shift", severity="warning")
                return
            help_text = ("Semitones to shift the base voice's recording before cloning: negative is lower "
                         "(-4 to -6 turns a woman's voice boyish; the formants move a third as far and a lowered voice's intonation flattens), positive higher, 0 none. Drama 3 copies pitch "
                         "from the recording, so the clone direction alone cannot change it. Applies the next time "
                         "this voice is cloned (g). " + help_text)
        elif field == "prompt" and row.get("derived_from"):
            help_text = CLONE_HELP + " Applies the next time this voice is cloned (g). " + help_text
        elif field in {"prompt", "reference_text"}:
            help_text = "Applies the next time this voice is generated. " + help_text

        current = self.controller.field_value(row, field) if field == "pitch" else row.get(field) or ""

        def saved(value):
            if value is not None and value != current:
                self._attempt(lambda: self.controller.save_field(row, field, value))

        self.push_screen(TextEditScreen(f"{title} — {label(row)}", self.controller.field_value(row, field),
                                        help_text=help_text, single_line=field in {"accent", "pitch"},
                                        validate=lambda value: self.controller.validate_field(row, field, value)),
                         saved)

    def action_effects(self):
        row = self._require_row()
        if row is None:
            return
        from .voice_effects_tui import EffectsScreen
        try:
            screen = EffectsScreen(self.controller, row, self.playback)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return

        def saved(draft):
            if draft is not None and self._attempt(lambda: self.controller.save_effects(row, draft)) is not None:
                self.render_all()
        self.push_screen(screen, saved)

    def _edit_scripts(self, row):
        """Every clip's script for the next generation (s when the voice is made from several clips)."""
        from .sample_text_tui import ScriptsScreen
        try:
            screen = ScriptsScreen(self.controller, row)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return

        def saved(draft):
            if draft is not None and self._attempt(lambda: self.controller.save_next_scripts(row, draft)) is not None:
                self.render_all()
        self.push_screen(screen, saved)

    def action_sample_text(self):
        row = self._require_row()
        if row is None:
            return
        from .sample_text_tui import SampleTextScreen
        try:
            screen = SampleTextScreen(self.controller, row, self.playback)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return

        def saved(draft):
            if draft is not None and self._attempt(lambda: self.controller.save_sample_text(row, draft)) is not None:
                self.notify("Saving the corrected words; the log says how it went", timeout=6)
                self.render_all()
        self.push_screen(screen, saved)

    def action_lines(self):
        row = self._require_row(read_only=True)
        if row is None:
            return
        text = self._attempt(lambda: self.controller.lines_text(row))
        if text is not None:
            self.push_screen(DetailScreen(f"{label(row)}'s lines", text))

    def action_notes(self):
        row = self._require_row()
        if row is None:
            return
        changed = self.controller.changed_owner(row) is not None
        if row.get("member_of"):
            lead = self.controller.row(row["member_of"])
            self.notify(f"Notes are about a character: add them to {label(lead) if lead else 'the group'}. "
                        "To change how this one voice sounds, edit its description (e)", severity="warning")
            return
        current = self.controller.notes_text(row)
        help_text = ("What you know about this changed voice of a character. names: other names the book calls "
                     "it by, comma-separated (a later book's read gives lines by these names to this voice) · "
                     "notes: anything else about it. It is cloned from its main voice and takes its accent. "
                     "Empty clears notes inherited from an earlier book. Ctrl+S saves · Escape cancels"
                     ) if changed else (
                     "What you know about this character, even beyond what this book has revealed so far. "
                     "names: other or later names, comma-separated · gender · origin: where they come from · "
                     "notes: anything else about who they are or how they sound. Used for this character's accent "
                     "and voice description (sent to the analysis model as a description of the character, never "
                     "to the voice designer). Empty clears notes inherited from an earlier book. "
                     "Ctrl+S saves · Escape cancels")

        def saved(text):
            if text is None or text == current:
                return
            record = self._attempt(lambda: self.controller.parse_notes(row, text))
            if record is None or self._attempt(lambda: self.controller.save_notes(row, text)) is None:
                return
            if record and row.get("accent_source") != "chosen" and not changed:
                self.controller.log(f"{label(row)}'s accent is reassigned with your notes: by accents BOOK, or "
                                    "before a render when the voice is already recorded.")
            if record and not row.get("derived_from"):
                confirm(self, "Ask the analysis model to revise this voice's description so it agrees with your "
                              "notes? You review the proposal before anything is saved; recordings are unchanged.",
                              lambda: self._attempt(lambda: self.controller.follow_notes(
                                  row, record, self._revised("follow your notes"))),
                              title="Revise the description?")

        self.push_screen(TextEditScreen(f"Your notes — {label(row)}", current, help_text=help_text,
                                        validate=lambda text: self.controller.parse_notes(row, text)), saved)

    def action_share(self):
        row = self._require_row()
        if row is None:
            return
        # Every voice of the series: this book's, then earlier books' characters this book lacks.
        choices = self._attempt(lambda: self.controller.series_voices(row)) or []
        by_id = {choice["voice_id"]: choice for choice in choices}

        def chosen(target_id):
            if target_id is not None:
                target = by_id[target_id]
                if target["earlier"] and self._refused("take-in"):
                    return
                taken = (f" {label(target)} joins this book's cast first (with no lines of its own)."
                         if target["earlier"] else "")
                confirm(self, f"{label(row)} will use {label(target)}'s recorded voice and, unless you chose "
                              f"{label(row)}'s accent yourself, its accent cue too (A changes it for {label(row)} "
                              f"alone). No new sample is generated; D undoes the sharing.{taken}",
                              lambda: self._attempt(lambda: self.controller.share(row, target)))
        self.push_screen(ChoiceScreen(f"Which voice should {label(row)} use?",
                                      [(choice["voice_id"], choice["text"]) for choice in choices]), chosen)

    def action_from_book(self):
        row = self._require_row()
        if row is None:
            return

        def ready(choices, options):
            def ask():
                if not choices:
                    self.notify("No other book of this series has a voice of its own to give it", severity="warning")
                    return

                def chosen(index):
                    if index is None:
                        return
                    plan = self._attempt(lambda: self.controller.join_plan(row, options[index]))
                    if plan is None or (plan.merge is not None and self._refused("merge", plan.paths)):
                        return
                    confirm(self, plan.text + "\n\nSave this?",
                                  lambda: self._attempt(lambda: self.controller.join(row, plan)),
                                  title=("Make them one character?" if plan.merge is not None
                                         else "Use a voice from another book?"))
                self.push_screen(ChoiceScreen(f"Which voice from another book should {label(row)} use?", choices,
                                              help_text="Same names first · type to filter · Enter chooses · "
                                                        "Escape cancels"), chosen)
            try:
                self.call_from_thread(ask)
            except RuntimeError:
                pass  # The screen closed before the list was ready.
        self._attempt(lambda: self.controller.book_voice_options(row, ready))

    def action_clone(self):
        row = self._require_row()
        if row is None:
            return
        choices = self._attempt(lambda: self.controller.clone_options(row))
        if choices is None:
            return
        by_id = {choice["voice_id"]: choice for choice in choices}
        options = [(choice["voice_id"], choice["text"]) for choice in choices]
        chosen_clone = bool(row.get("derived_from"))  # only a person's clone gets this far
        if chosen_clone:
            options = [("", "Stop cloning: design this voice from its own description")] + options
        if not options:
            self.notify("No voice made on its own to clone from", severity="warning")
            return

        def chosen(base_id):
            if base_id is None:
                return
            if base_id == "":
                confirm(self, f"{label(row)} will be designed from its own description again; "
                              "its current recording stays in use until a new one is accepted.",
                              lambda: self._attempt(lambda: self.controller.stop_cloning(row)))
                return
            base = by_id[base_id]
            if base["earlier"] and self._refused("take-in"):
                return
            start = row["prompt"] if chosen_clone else ""

            def typed(text):
                if text and text.strip():
                    self._attempt(lambda: self.controller.clone(row, base, text))
            self.push_screen(TextEditScreen(
                f"How should {label(row)} differ from {label(base)}'s voice?", start,
                help_text=CLONE_HELP + " g then clones it from that voice's recording; its accent follows "
                          "that voice unless you choose one (A). Ctrl+S saves · Escape cancels"),
                typed)
        self.push_screen(ChoiceScreen(f"Clone {label(row)} from which voice?", options), chosen)

    def _refused(self, action, directories=None):
        """Say why ``action`` could not be saved now, before any of its dialogs opens; True when refused."""
        reason = self._attempt(lambda: self.controller.blocked(action, directories))
        if reason:
            self.notify(reason, severity="warning", timeout=10)
        return bool(reason)

    def action_merge(self):
        row = self._require_row()
        if row is None or self._refused("merge"):
            return
        options = self._attempt(lambda: self.controller.merge_options(row))
        if options is None:
            return
        if not options:
            self.notify("No other character to merge with", severity="warning")
            return

        def chosen(other_id):
            if other_id is None:
                return
            # An earlier book's character has no row here; its ID stands for it (and it is always kept).
            other = self.controller.row(other_id) or other_id
            plan = self._attempt(lambda: self.controller.merge_plan(row, other))
            if plan is None or self._refused("merge", [book.path for book in plan.books]):
                return
            if plan.fixed or getattr(plan, "into", ""):
                # A character from an earlier book, or the owner of the chosen changed voice, is always kept.
                confirm(self, plan.text + "\n\nSave this merge?",
                              lambda: self._attempt(lambda: self.controller.merge(plan)), title="Merge characters?")
                return
            kept = self.controller.row(plan.kept["voice_id"])
            absorbed = self.controller.row(plan.absorbed["voice_id"])
            survivors = [(kept["voice_id"], f"Keep {label(kept)} — {plan.kept_voice}, {plan.kept_lines} line(s) "
                                            f"({kept['voice_id']}; suggested because {plan.reason})"),
                         (absorbed["voice_id"], f"Keep {label(absorbed)} — {plan.absorbed_voice}, "
                                                f"{plan.absorbed_lines} line(s) ({absorbed['voice_id']})")]

            def kept_one(voice_id):
                if voice_id is None:
                    return
                final = (plan if voice_id == kept["voice_id"] else
                         self._attempt(lambda: self.controller.merge_plan(row, other, keep=absorbed)))
                if final is not None:
                    confirm(self, final.text + "\n\nSave this merge?",
                                  lambda: self._attempt(lambda: self.controller.merge(final)),
                                  title="Merge characters?")
            self.push_screen(ChoiceScreen("Which entry is kept, with its voice, description and accent?",
                                          survivors, filterable=False), kept_one)
        self.push_screen(ChoiceScreen(f"Which character is the same character as {label(row)}?", options), chosen)

    def action_rename(self):
        row = self._require_row()
        if row is None or self._refused("rename"):
            return
        current = self._attempt(lambda: self.controller.rename_value(row))
        if current is None:
            return
        changed = self.controller.changed_owner(row) is not None

        def typed(name):
            if not name or not name.strip():
                return
            plan = self._attempt(lambda: self.controller.rename_plan(row, name))
            if plan is not None:
                confirm(self, plan.text + "\n\nSave this name?",
                              lambda: self._attempt(lambda: self.controller.rename(plan)),
                              title="Name the changed voice?" if changed else "Rename character?")
        self.push_screen(TextEditScreen(f"New name — {label(row)}", current, single_line=True,
                                        help_text=("The name the book gives this changed voice (an inner dragon's "
                                                   "name, say); a later book's read gives lines by it to this voice. "
                                                   if changed else "The name as the book spells it. ")
                                                  + "Ctrl+S saves · Escape cancels",
                                        validate=lambda value: self.controller.rename_plan(row, value)), typed)

    def action_ensemble(self):
        row = self._require_row()
        if row is None:
            return
        if row.get("member_of"):
            lead = self.controller.row(row["member_of"])
            self.notify(f"This is one of {label(lead) if lead else 'a group'}'s voices; choose the group to change them",
                        severity="warning")
            return
        shown = self._attempt(lambda: self.controller.ensemble_view(row))
        if shown is None:
            return
        listen = bool(shown["ensemble"] and shown["ensemble"].get("members"))
        # Say why a save would be refused before any menu opens, unless there is something to listen to.
        if not listen and self._refused("ensemble"):
            return
        from .cast_tui_model import MODE_WORDS
        from ..ensembles import DEFAULT_RECIPES
        quote = f" The book: “{shown['evidence'][0]}”." if shown["evidence"] else ""
        # A group is first offered voices of its own: the count and way of speaking the book suggests.
        proposal = " (proposed from the book)" if (shown["group"] or {}).get("proposed_voices") else ""
        start = [("own", f"Give it its own {shown['voices']} voices, {shown['mode']}{proposal}"),
                 ("set", "Choose how many voices and how they speak"), ("single", "Keep it as one voice")]
        if listen:
            start = [("hear", "Listen to a line in all its voices"), ("murmur", "Listen to its murmur"),
                     ("set", "Change its voices"), ("single", "Keep it as one voice")]
        if shown.get("earlier_setup"):
            # How a person set this group up in an earlier book, offered first (book 4's four crones in book 5).
            start.insert(1 if listen else 0, ("earlier", f"As in {shown['earlier_setup']['book']}: "
                                                         f"{shown['earlier_setup']['text']}"))
        start[len(start) - 2:len(start) - 2] = murmur_choices(row.get("murmurs") or [])
        if shown.get("earlier"):
            # A character an earlier book cast in one voice keeps one voice: only undoing a setup is offered.
            start = [choice for choice in start
                     if choice[0] in {"hear", "murmur", "single", "earlier"} or choice[0].startswith("bed-")]
            if not (shown["group"] or shown["ensemble"]):
                self.notify(f"{shown['name']} is one voice in {shown['earlier']}; a character from an earlier "
                            "book of the series keeps one voice", severity="warning", timeout=10)
                return

        def started(choice):
            if choice is not None and choice.startswith("bed-"):
                return self._murmur_choice(row, choice)
            if choice in {"hear", "murmur"}:
                self._attempt(lambda: self.controller.hear_ensemble(row, murmur=choice == "murmur", play=self._play_made))
                return
            if choice is None or self._refused("ensemble"):
                return
            if choice == "own":
                return set_up(shown["voices"], shown["mode"], shown["mix"], [])
            if choice == "earlier":
                plan = self._attempt(lambda: self.controller.ensemble_earlier(row))
                if plan is not None:
                    confirm(self, plan.summary + "\n\nSave?",
                                  lambda: self._attempt(lambda: self.controller.save_ensemble(plan)),
                                  title="As in an earlier book")
                return
            if choice == "single":
                plan = self._attempt(lambda: self.controller.ensemble_decline(row))
                if plan is not None:
                    confirm(self, plan.summary + "\n\nSave?",
                                  lambda: self._attempt(lambda: self.controller.save_ensemble(plan)),
                                  title="One voice")
            elif choice == "set":
                proposed = (shown["group"] or {}).get("proposed_voices")
                counts = [(count, f"{count} voices" + (" (proposed from the book)" if count == proposed else "")
                           + (" (now)" if shown["ensemble"] and count == shown["ensemble_voices"] else ""))
                          for count in range(2, 9)]
                self.push_screen(ChoiceScreen(f"How many voices for {shown['name']}, this one included?", counts,
                                              filterable=False, help_text="Enter chooses · Escape cancels"), counted)

        def counted(voices):
            if voices is None:
                return
            modes = [(mode, f"{mode}: {MODE_WORDS[mode]}") for mode in MODE_WORDS if mode != "single"]
            modes.sort(key=lambda item: item[0] != shown["mode"])
            self.push_screen(ChoiceScreen(f"How do the {voices} voices speak?", modes, filterable=False),
                             lambda mode: moded(voices, mode))

        def moded(voices, mode):
            if mode is None:
                return
            recipes = {"unison": ("tight", "loose", "crowd"), "staggered": ("swell", "babble", "echo"),
                       "layered": ("lead",)}.get(mode)
            if not recipes:
                return named(voices, mode, None)
            options = [("default", f"Default ({DEFAULT_RECIPES[mode]})")] + [(name, name) for name in recipes]
            self.push_screen(ChoiceScreen("How are they mixed?", options, filterable=False),
                             lambda mix: mix is not None and named(voices, mode, None if mix == "default" else mix))

        def named(voices, mode, mix):
            if not shown["choosable"]:
                return set_up(voices, mode, mix, [])

            def pick():
                options = [(None, "None of them: new voices for the group")] + [
                    (voice_id, f"{name} ({voice_id})" + (f"   {shown['notes'][voice_id]}"
                                                          if voice_id in shown.get("notes", {}) else ""))
                    for voice_id, name in shown["choosable"]]
                self.push_screen(MultiChoiceScreen(
                    f"Which characters in the cast are among the {voices} voices? Space marks several; choosing "
                    f"{voices} makes them the whole group, without {shown['name']}'s own voice", options,
                    selected=shown["named_members"]),
                    lambda chosen: chosen is not None and set_up(voices, mode, mix, chosen))
            if shown["named_members"]:
                return pick()
            # Its own voices unless a person says some are characters the cast already has (the twins).
            whose = [("own", f"{voices - 1} new voice(s) of its own, beside this one"),
                     ("named", "Some of them are characters in the cast (e.g. the twins)")]

            def answered(answer):
                if answer == "own":
                    set_up(voices, mode, mix, [])
                elif answer == "named":
                    pick()
            self.push_screen(ChoiceScreen(f"Whose voices are {shown['name']}'s?", whose, filterable=False), answered)

        def set_up(voices, mode, mix, members):
            plan = self._attempt(lambda: self.controller.ensemble_plan(row, voices=voices, mode=mode, mix=mix,
                                                                       named=members))
            if plan is not None:
                confirm(self, plan.summary + ". New voices are added to the cast to design and accept before "
                              "rendering.\n\nSave?",
                              lambda: self._attempt(lambda: self.controller.save_ensemble(plan)),
                              title="Several voices")

        self.push_screen(ChoiceScreen(f"{shown['name']}: one voice or several?{quote}", start, filterable=False),
                         started)

    def action_stop_sharing(self):
        row = self._require_row()
        if row is None:
            return
        try:
            question = self.controller.unshare_question(row)
        except ValueError as exc:
            self.notify(str(exc), severity="warning", timeout=8)
            return
        confirm(self, question, lambda: self._attempt(lambda: self.controller.stop_sharing(row)),
                title="Its own recording")

    def action_clips(self):
        row = self._require_row()
        if row is None:
            return
        default = (getattr(self.controller.session, "config", {}).get("casting") or {}).get("reference_clips", 3)
        # Escape dismisses with None, so "use the default" needs its own value.
        options = [("default", f"Default ({default})")] + [(count, f"{count} clip(s)") for count in (1, 2, 3)]

        def chosen(value):
            if value is not None:
                count = None if value == "default" else value
                self._attempt(lambda: self.controller.set_clips(row, count))
        self.push_screen(ChoiceScreen(f"Reference clips for {label(row)} (applies at the next generation)",
                                      options, filterable=False), chosen)

    def action_refresh_prompt(self):
        row = self._require_row()
        if row is not None:
            confirm(self, "Ask the analysis model to rewrite this voice's description and audition script? "
                          "Book text about this character is sent to the configured endpoint. "
                          "Recordings are unchanged.",
                          lambda: self._attempt(lambda: self.controller.refresh_prompt(row)))

    def action_instruct(self):
        row = self.current_row()
        if self._refused("revise"):
            return

        def instruct(rows):
            rows = self.controller.revisable(rows)
            if not rows:
                self.notify("No voice of its own to revise there (a shared voice is revised through the voice "
                            "it uses)", severity="warning")
                return
            clones = sum(1 for item in rows if item.get("derived_from"))
            self.push_screen(TextEditScreen(
                f"How should {len(rows)} voice(s) change?"
                + (f" ({clones} cloned: their change is revised)" if clones else ""), "",
                help_text="e.g. \"Remove every mention of accent or regional speech; the accent cue adds it\", "
                          "\"make the women's voices lower\", \"make the young versions clearly younger than "
                          "their grown voices\". The voices are sent together, with each one's accent cue and, "
                          "for a clone, the voice it is cloned from. Names and descriptions go to the analysis "
                          "model. Ctrl+S sends · Escape cancels"),
                lambda text: text and text.strip() and self._attempt(
                    lambda: self.controller.revise_descriptions(rows, text, self._revised(text))))

        def scoped(scope):
            if scope is None:
                return
            if scope == "chosen":
                options = [(item["voice_id"], f"{label(item)} — "
                                              + (f"clone: {item.get('prompt') or ''}" if item.get("derived_from")
                                                 else status)[:90])
                           for item, status, _ in self.controller.visible()
                           if item in self.controller.revisable([item])]
                self.push_screen(MultiChoiceScreen(
                    "Revise which voices? (sent together)", options,
                    help_text="Space marks voices · Enter revises the marked ones (or the highlighted one) · "
                              "Escape cancels"),
                    lambda chosen: chosen and instruct([self.controller.row(voice_id) for voice_id in chosen
                                                        if self.controller.row(voice_id) is not None]))
                return
            instruct({"this": [row] if row else [],
                      "untaken": [r for r in self.controller.rows if r.get("selected") is None],
                      "all": list(self.controller.rows)}[scope])
        self.push_screen(ChoiceScreen("Revise which voices?", REVISE_SCOPES, filterable=False), scoped)

    def _revised(self, instructions):
        def ready(changes):
            def review():
                if not changes:
                    self.notify("The model changed no description", severity="information")
                    return
                names = {voice_id: label(self.controller.row(voice_id) or {"voice_id": voice_id})
                         for voice_id in changes}
                self.push_screen(RevisionScreen(changes, names, instructions),
                                 lambda chosen: chosen and self._attempt(
                                     lambda: self.controller.save_descriptions(chosen)))
            try:
                self.call_from_thread(review)
            except RuntimeError:
                pass  # The screen closed before the reply arrived.
        return ready

    # Many voices at once --------------------------------------------------------

    def _designers(self):
        default = (getattr(self.controller.session, "config", {}).get("voice_design") or {}).get("type")
        order = ["gemini", "local", "elevenlabs"] if default == "gemini" else ["local", "gemini", "elevenlabs"]
        return [(name, f"Generate {DESIGNERS[name]}") for name in order]

    def action_bulk(self):
        controller = self.controller
        missing, untaken = controller.bulk_rows("missing"), controller.bulk_rows("untaken")
        scopes = [("missing", f"Every voice with no voice yet ({len(missing)})"),
                  ("untaken", f"Every voice without an accepted take ({len(untaken)}); saved verified takes are "
                              "used first"),
                  ("chosen", "Voices I choose…")]

        def scoped(scope):
            if scope is None:
                return
            if scope == "chosen":
                options = [(row["voice_id"], f"{label(row)} — {status}") for row, status, _ in controller.visible()]
                self.push_screen(MultiChoiceScreen("Generate which voices?", options,
                                                   help_text="Space marks voices · Enter generates the marked ones "
                                                             "(or the highlighted one) · Escape cancels"),
                                 lambda chosen: chosen and self._bulk_designer("chosen", chosen))
            else:
                self._bulk_designer(scope, ())
        self.push_screen(ChoiceScreen("Generate many voices", scopes, filterable=False), scoped)

    def _bulk_designer(self, scope, voice_ids):
        controller = self.controller
        rows = self._attempt(lambda: controller.bulk_rows(scope, voice_ids))
        if not rows:
            if rows is not None:
                self.notify("No voice to generate there", severity="warning")
            return
        undecided = controller.undecided_accents(rows)
        if undecided:
            self.notify(f"Decide accents first ({len(undecided)} without one): press v", severity="warning")
            controller.log(f"Not generated: {', '.join(undecided[:8])} {'has' if len(undecided) == 1 else 'have'} "
                           "no accent yet. Press v to review the accent plan, then generate.", "warning")
            return
        if scope == "untaken":
            confirm(self, f"Prepare {len(rows)} voice(s) without an accepted take? Saved verified takes are used "
                          "first; the rest are generated with the default designer.",
                          lambda: self._attempt(lambda: controller.bulk_generate(scope)),
                          title="Generate many voices?")
            return

        def chosen(designer):
            if designer is None:
                return
            replaced = [label(row) for row in rows if row.get("selected") is not None]
            warning = (f" The accepted take of {len(replaced)} of them ({', '.join(replaced[:4])}"
                       f"{'…' if len(replaced) > 4 else ''}) is replaced by the new one; old takes stay."
                       if replaced else "")
            confirm(self, f"Generate {len(rows)} voice(s) {DESIGNERS[designer]}?{warning}",
                          lambda: self._attempt(lambda: controller.bulk_generate(scope, voice_ids, designer)),
                          title="Generate many voices?")
        self.push_screen(ChoiceScreen(f"Generate {len(rows)} voice(s) with", self._designers(), filterable=False),
                         chosen)

    # Pronunciations ---------------------------------------------------------------

    TYPE_WORD = "\0type"

    def action_pronounce(self):
        row = self._require_row()
        if row is None:
            return
        options = [(word, f"{word} — {reading}") for word, reading in (row.get("pronunciations") or {}).items()]
        options.append((self.TYPE_WORD, "Another word…"))

        def chosen(word):
            if word is None:
                return
            if word == self.TYPE_WORD:
                self.push_screen(TextEditScreen("Which word?", "", single_line=True,
                                                help_text="One word as the book writes it, e.g. Zandramas. "
                                                          "Enter opens it · Escape cancels",
                                                validate=lambda text: self.controller.pronounce_command(row, text)),
                                 lambda text: text and self._pronounce(row, text))
            else:
                self._pronounce(row, word)
        self.push_screen(ChoiceScreen(f"Pronounce a name of {label(row)}", options, filterable=False), chosen)

    def _pronounce(self, row, word):
        argv = self._attempt(lambda: self.controller.pronounce_command(row, word))
        if argv is None:
            return
        self.controller.log(f"Opening pronounce for {word}; the cast comes back when it closes.")
        code = self.run_external(argv)
        self.controller.log(f"Pronounce for {word} closed" + ("." if code == 0 else f" (exit code {code})."),
                            "info" if code in (0, 2) else "error")
        self._schedule_reload()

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

    def action_retry(self):
        jobs = self.query_one("#jobs", JobsTable)
        key = highlighted_key(jobs) if self.focused is jobs else None
        failures = self.controller.failures()
        if key is not None:
            target = next((job for job in failures if str(job.job_id) == key), None)
        else:
            row = self.current_row()
            target = next((job for job in reversed(failures)
                           if row is not None and job.scope.get("voice_id") == row["voice_id"]), None)
            target = target or (failures[-1] if failures else None)
        if target is None:
            self.notify("No failed job to retry", severity="warning")
            return
        self._attempt(lambda: self.controller.retry(target.job_id))

    def action_cancel_job(self):
        jobs = self.query_one("#jobs", JobsTable)
        key = highlighted_key(jobs) if self.focused is jobs else None
        if key is not None:
            cancel = lambda: self.controller.cancel(job_id=int(key))  # noqa: E731
        else:
            row = self._require_row()
            if row is None:
                return
            cancel = lambda: self.controller.cancel(row=row)  # noqa: E731
        cancelled = self._attempt(cancel)
        if cancelled:
            self.notify(f"Cancelled {len(cancelled)} queued job(s)")
            self.render_all()

    # The accent view ---------------------------------------------------------------

    def _accent_view(self):
        from .accent_tui import AccentScreen
        return next((screen for screen in self.screen_stack if isinstance(screen, AccentScreen)), None)

    def check_action(self, action, parameters):
        """While the accent view is open, the cast's own keys do nothing (its keys are the accent view's)."""
        if action in _CAST_ACTIONS and action != "quit_cast" and self._accent_view() is not None:
            return False
        return True

    def action_accents(self):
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
        cancelled = self.controller.jobs.cancel_queued()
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
        quit_now(self, cleanup=[self.controller.jobs.cancel_queued, self.playback.stop_now,
                                *([accents.close] if accents is not None else [])])


# The cast's own actions; vim movement keys keep moving in the accent view.
_CAST_ACTIONS = {binding.action.split("(")[0] for binding in CastApp.BINDINGS} - {"vim_key"}


def run_cast_tui(controller, *, title="Cast"):
    """Open the casting screen; returns after the person quits and jobs settle."""
    from epub_tts_narrator.tui_support import prompt_streams
    from epub_tts_narrator.tui_widgets import PromptBridge
    app = CastApp(controller, title=title)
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


__all__ = ["CastApp", "run_cast_tui", "STATUS_FILTERS"]
