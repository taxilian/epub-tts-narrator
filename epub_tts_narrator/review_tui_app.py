"""The full-screen (Textual) review of a published book: ``review-ui`` in a terminal.

Chapters on the left, the highlighted chapter's passages on the right (each
speaker in its own color) and the highlighted passage's metadata below them;
a log of what happened at the bottom. Every decision is ``review_tui.ReviewApp``'s
(the controller the curses view also drives): reassigning a passage to existing
cast members (several make a simultaneous line), its delivery direction, the
words it reads aloud (a typo fixed; ``text_edits``), its review flag, ignoring chapters, saving through ``revise_directories``. Takes
open in the run shell's ``TakesScreen`` over ``renderer/take_review``, so there
is one take player. No voices are created and no model is called.

Import this module only after ``tui_support.wants_tui`` said yes.
"""

from __future__ import annotations

import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Static

from .review_flows import FLOWS
from .review_tui import _KIND_BADGES, _flat
from .review_tui_model import role_styles
from .tui_widgets import (
    BASE_CSS, CapturePrintMixin, ChoiceScreen, VimKeysMixin, KeysScreen, MessageLog, Playback, ask_unsaved,
    flow_bindings, run_flow, TextEditScreen, highlighted_key, sync_table,
)


PASSAGE_CHARACTERS = 300
CHAPTER_TITLE_CHARACTERS = 28
_FIELD_KEYS = {"speaker": "e", "direction": "d", "voices": "v", "murmur": "m", "review": "r", "takes": "t",
               "text": "x", "ignored": "i", "space": "a", "controls": "u"}
MATCH_STYLE = "bold black on yellow"  # A search match in the passage list and detail.
_TROUBLE = ("Save failed", "Ignore save failed", "Could not", "Playback failed", "Checkpoint archive failed")


def _severity(notice, ok=True):
    if notice.startswith(_TROUBLE):
        return "error"
    return "info" if ok else "warning"


class ReviewTuiApp(VimKeysMixin, CapturePrintMixin, App):
    """Browse and edit a published book. ``controller`` owns all state; this class only displays it."""
    forced_exit = None  # Quit now's exit code (tui_support.quit_now); the launcher ends the process

    TITLE = "Review"
    CSS = BASE_CSS + """
    #main { height: 1fr; }
    #left { width: 36%; min-width: 36; }
    #right { width: 1fr; }
    #chapters, #passages { height: 1fr; }
    #detail-scroll { height: 14; border: round $primary-background; padding: 0 1; }
    #log { height: 7; border: round $primary-background; }
    """
    BINDINGS = [
        Binding("q", "quit_review", "Quit", tooltip="Quit; asks first when edits are unsaved"),
        # Textual's own Ctrl-Q would close at once, discarding unsaved edits.
        Binding("ctrl+q", "quit_review", "Quit", show=False, priority=True),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        *flow_bindings(FLOWS, "save", "speaker", "direction", "text", "review", "voices", "space", "controls",
                       "murmur", "play"),
        Binding("space", "stop", "Stop", show=False, tooltip="Stop playback"),
        Binding("greater_than_sign", "speed", "Speed",
                tooltip="Play at 2x or 1x (pitch unchanged); also in Takes and every other listening screen"),
        *flow_bindings(FLOWS, "takes", "sent"),
        Binding("f,F", "failed", "Failed", tooltip="Go to the chapter's first failed passage"),
        Binding("i", "ignore", "Ignore",
                tooltip="Leave the highlighted line (in the passage list) or chapter (in the chapter list) out of the "
                        "next render and assemble, or restore it"),
        *flow_bindings(FLOWS, "ignore_chapter"),
        Binding("h,H", "show_ignored", "Ignored", show=False, tooltip="Show or hide ignored chapters and lines"),
        Binding("w", "whose", "Voice's lines", tooltip="List only one voice's lines, in every chapter (w again: all)"),
        Binding("slash", "search", "Search",
                tooltip="Search this chapter's passages, speakers and directions (a capital makes it case-sensitive; "
                        "empty repeats the last search); every passage stays listed"),
        Binding("n", "next_match", "Next match", show=False, tooltip="Go to the search's next match (wraps around)"),
        Binding("N", "previous_match", "Previous match", show=False,
                tooltip="Go to the search's previous match (wraps around)"),
        *flow_bindings(FLOWS, "rename_chapter", "book"),
        Binding("escape", "back", "Chapters", show=False, tooltip="Back to the chapter list"),
    ]

    def __init__(self, controller, *, title=None):
        super().__init__()
        self.controller = controller
        self.book_title = title or controller.book()["title"]
        self.messages = []
        self.playback = Playback(self, controller.player, report=self._log, changed=self._subtitle)
        self._started = time.monotonic()
        self._said = ""
        self._chapter_keys = []
        self._passage_keys = []

    # Layout --------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield DataTable(id="chapters", cursor_type="row", zebra_stripes=True)
            with Vertical(id="right"):
                yield DataTable(id="passages", cursor_type="row")
                with VerticalScroll(id="detail-scroll"):
                    yield Static("", id="detail")
        yield MessageLog(id="log")
        yield Footer()

    def on_mount(self):
        self.capture_prints()
        self.title = f"Review — {_flat(self.book_title)}"
        chapters = self.query_one("#chapters", DataTable)
        chapters.add_columns("#", "Chapter", "Passages", "Needs")
        chapters.border_title = "Chapters"
        self.query_one("#passages", DataTable).add_columns("", "Speaker", "Passage")
        self.query_one("#passages", DataTable).border_title = "Passages"
        self.query_one("#detail-scroll").border_title = "Passage"
        self.query_one("#log", MessageLog).border_title = "Log"
        self._say()  # A notice from loading (an unreadable ignore file).
        self.render_chapters()
        chapters.focus()
        if self.controller.stale_lines:
            self.controller.view = "toc"  # The curses view's own question; asked here as a dialog.
            self._ask_drop_stale_lines()

    def _ask_drop_stale_lines(self):
        self.action_flow("drop_stale_lines")

    def on_captured_line(self, text, stderr):
        from .run_events import classify
        self._log(text, classify(text))

    # Drawing -------------------------------------------------------------------

    def _log(self, text, severity="info"):
        self.messages.append((time.monotonic(), severity, _flat(text)))
        self.query_one("#log", MessageLog).sync(self.messages, started=self._started)

    def _say(self, ok=True):
        """Log the controller's latest notice once."""
        notice = self.controller.notice
        if notice and notice != self._said:
            self._log(notice, _severity(notice, ok))
        self._said = notice
        for line in self.controller.progress:
            self._log(line)
        self.controller.progress.clear()
        self._subtitle()

    def _subtitle(self):
        pending = self.controller.unsaved_count()
        parts = [f"{pending} unsaved edit(s) · S saves" if pending else "no unsaved edits"]
        if self.controller.show_ignored:
            parts.append("showing ignored chapters and lines")
        if self.controller.voice_filter is not None:
            parts.append(f"only {_flat(self.controller.voice_name(self.controller.voice_filter))}'s lines · w shows all")
        if self.controller.search_query:
            parts.append(f"search “{_flat(self.controller.search_query)}” · n/N")
        if self.playback.status():
            parts.append(self.playback.status())
        parts.append(self.playback.help())
        self.sub_title = " · ".join(parts)

    def render_chapters(self):
        controller = self.controller
        rows = controller.chapter_rows()
        table = self.query_one("#chapters", DataTable)
        cells = []
        for row in rows:
            needs = []
            if row.get("failure"):
                needs.append(("FAILED", "bold red"))  # Its type and message: the passages title and detail.
            if row.get("ignored"):
                needs.append(("IGNORED", "yellow"))
            if row.get("ignored_lines"):
                needs.append((f"{row['ignored_lines']} ignored", "dim"))
            if row["unassigned_count"]:
                needs.append((f"{row['unassigned_count']} unassigned", "red"))
            if row["review_count"]:
                needs.append((f"{row['review_count']} to review", "yellow"))
            state = Text(" · ").join(Text(text, style=style) for text, style in needs)
            title = _flat(row["title"])
            if len(title) > CHAPTER_TITLE_CHARACTERS:
                title = title[:CHAPTER_TITLE_CHARACTERS - 1] + "…"
            count = (f"{row['voice_count']} of {row['passage_count']}" if "voice_count" in row
                     else str(row["passage_count"]))
            cells.append((str(row["id"]), (str(row["id"] + 1), title, count, state)))
        self._chapter_keys = sync_table(table, cells)
        key = str(controller.chapter_index)
        if key in self._chapter_keys and highlighted_key(table) != key:
            table.move_cursor(row=self._chapter_keys.index(key))
        if not rows and controller.voice_filter is not None:
            self.query_one("#detail", Static).update(Text(
                f"{_flat(controller.voice_name(controller.voice_filter))} has no lines. Press w to show every passage."))
        elif not rows:
            self.query_one("#detail", Static).update(Text(
                "All chapters are ignored. Press H to show them and restore any."
                if controller.ignored_chapters and not controller.show_ignored else "No chapters with passages."))
        self.render_passages()

    def _speakers(self, row, styles):
        """The passage's speakers as every review screen writes them (``speaker_tui.speaker_names``)."""
        from .speaker_tui import speaker_names
        names = dict(zip(row["role_ids"], (_flat(label) for label in row["speaker_labels"])))
        return speaker_names(row["role_ids"], names, styles, piece=self._marked)

    def _marked(self, plain, style=""):
        """``plain`` with the active search's matches highlighted."""
        text = Text(plain, style=style)
        for start, end in self.controller.search_spans(plain):
            text.stylize(MATCH_STYLE, start, end)
        return text

    def render_passages(self):
        controller = self.controller
        table = self.query_one("#passages", DataTable)
        if not self._chapter_keys:
            sync_table(table, [])
            self._passage_keys = []
            return
        rows = controller.passage_rows()
        styles = role_styles(controller.role_order(), controller.main_narrator)
        cells = []
        for row in rows:
            badge = Text(_KIND_BADGES.get(row["kind"], "?"))
            if row["review_required"]:
                badge.append("!", style="bold yellow")
            if row.get("corrected"):
                badge.append("✎", style="dim")  # its words were corrected by a person
            if row.get("failed"):
                badge.append(" FAILED", style="bold red")
            if row.get("ignored"):
                badge.append(" IGNORED", style="yellow")
            passage = _flat(row["text"])
            if len(passage) > PASSAGE_CHARACTERS:
                passage = passage[:PASSAGE_CHARACTERS - 1] + "…"
            cells.append((row["segment_id"], (badge, self._speakers(row, styles),
                                               self._marked(passage, "dim strike" if row.get("ignored") else ""))))
        self._passage_keys = sync_table(table, cells)
        chapter = next((row for row in controller.chapter_rows() if row["id"] == controller.chapter_index), None)
        if chapter is not None:
            title = f"{_flat(chapter['title'])} — {len(rows)} passages"
            if controller.voice_filter is not None:
                title += f" read by {_flat(controller.voice_name(controller.voice_filter))}"
            if chapter.get("failure"):
                title += " — FAILED: " + _flat(chapter["failure"]["error"])
            if chapter.get("ignored_lines") and not controller.show_ignored:
                title += f" — {chapter['ignored_lines']} ignored (H shows them)"
            table.border_title = title
        segment = highlighted_key(table)
        controller.focus(segment_id=segment)
        self.render_detail()

    def render_detail(self):
        controller = self.controller
        if controller.info_segment_id is None or controller.info_segment_id not in self._passage_keys:
            self.query_one("#detail", Static).update("")
            return
        text = Text()
        for field, line in controller.detail_rows():
            if not line:
                text.append("\n")
                continue
            if field is not None:
                text.append_text(self._marked(_flat(line), "bold"))
                text.append(f"  ({_FIELD_KEYS[field]})\n", style="dim")
            else:
                text.append_text(self._marked(_flat(line)))
                text.append("\n")
        self.query_one("#detail", Static).update(text)

    def refresh_all(self, ok=True):
        self._say(ok)
        self.render_chapters()

    # Navigation ----------------------------------------------------------------

    def on_data_table_row_highlighted(self, event):
        key = event.row_key.value if event.row_key is not None else None
        if event.data_table.id == "chapters" and key is not None:
            if int(key) != self.controller.chapter_index:
                self.controller.focus(chapter_index=int(key))
                self.query_one("#passages", DataTable).move_cursor(row=0)
                self.render_passages()
        elif event.data_table.id == "passages" and key is not None:
            self.controller.focus(segment_id=key)
            self.render_detail()

    def on_data_table_row_selected(self, event):
        if event.data_table.id == "chapters":
            self.query_one("#passages", DataTable).focus()
        elif event.data_table.id == "passages":
            self._passage_menu()

    def action_back(self):
        self.query_one("#chapters", DataTable).focus()

    def action_keys(self):
        self.push_screen(KeysScreen(self.BINDINGS, title="Review keys"))

    def _passage(self):
        """The highlighted passage's ID (the controller is focused on it), or None with a hint."""
        if self.controller.info_segment_id is None or self.controller.info_segment_id not in self._passage_keys:
            self._log("Choose a passage first.", "warning")
            return None
        return self.controller.info_segment_id

    def _passage_menu(self):
        if self._passage() is None:
            return
        controller = self.controller
        options = [(spec.id, spec.label_for(controller) if spec.label_for else spec.label)
                   for spec in FLOWS.values() if spec.scope == "passage" and spec.menu
                   and (spec.available is None or spec.available(controller))]

        def chosen(value):
            if value is not None:
                self.action_flow(value)
        self.push_screen(ChoiceScreen("This passage", options, filterable=False), chosen)

    # Actions: every edit is a flow (review_flows), drawn with the shared dialogs ---------

    def action_flow(self, flow_id):
        spec = FLOWS[flow_id]
        if spec.scope == "passage" and self._passage() is None:
            return
        if spec.scope == "chapter" and not self._chapter_keys:
            return
        position = self.query_one("#passages", DataTable).cursor_row
        if flow_id in {"play", "takes"}:
            self.action_stop(quiet=True)
        run_flow(self, spec.flow, self.controller, log=self._log,
                 on_end=lambda ending, result: self._flow_ended(flow_id, ending, result, position),
                 play=self._play_audio, opens={"takes": self._takes_screen})

    def _flow_ended(self, flow_id, ending, result, position):
        from .ui_flows import Run
        if not isinstance(ending, Run):
            return
        ok = result
        if flow_id == "book" and ok:
            self.book_title = self.controller.book()["title"]
            self.title = f"Review — {_flat(self.book_title)}"
        self.refresh_all(ok)
        if flow_id == "ignore_line" and ok and self._passage_keys:
            # A line hidden by the ignore: the cursor stays where it was, on the next passage.
            self.query_one("#passages", DataTable).move_cursor(row=min(position, len(self._passage_keys) - 1))

    def _play_audio(self, audio, label):
        self.playback.play(audio, label)
        return "ended"

    def _takes_screen(self, ask):
        from .run_shell_screens import TakesScreen
        return TakesScreen(ask.title, ask.args["review"], self.controller.player, on_retired=ask.args["retired"])

    def _save(self, then_exit=False):
        ok = self.controller.save()

        def done():
            self.refresh_all(ok)
            if ok and then_exit:
                self.exit()
        self.call_from_thread(done)

    BUSY_WORK = {"save": "Saving your edits", "takes": "Switching the accepted take"}

    def _busy_work(self):
        """What a background save or take switch is still doing; empty when nothing runs."""
        return [self.BUSY_WORK[worker.group] for worker in self.workers
                if worker.group in self.BUSY_WORK and worker.is_running]

    def _quit_when_idle(self):
        """Quit; while a save or take switch runs, wait for it in a dialog that offers Quit now."""
        from .tui_support import quit_when_idle
        self.playback.stop(quiet=True)
        quit_when_idle(self, self._busy_work, cleanup=[self.playback.stop_now],
                       consequence="Quit now ends at once: a save in progress may not finish, so its edits may need "
                                   "saving again; everything saved before stays.")

    def action_quit_review(self):
        if not self.controller.unsaved_count() or self._busy_work():
            self._quit_when_idle()
            return

        def save():
            self._log("Saving…")
            self.run_worker(lambda: self._save(then_exit=True), thread=True, exclusive=True, group="save")
        ask_unsaved(self, f"{self.controller.unsaved_count()} unsaved edit(s).", save=save,
                    discard=self._quit_when_idle)

    # Search --------------------------------------------------------------------

    def _search_row(self, from_top):
        """The passage row a search starts from: the highlighted one, or above the first (-1)."""
        table = self.query_one("#passages", DataTable)
        if from_top or self.controller.info_segment_id not in self._passage_keys:
            return -1
        return table.cursor_row

    def _show_match(self, target):
        """Move to the match (or log why there is none); the list's highlights follow the search."""
        table = self.query_one("#passages", DataTable)
        if target is not None:
            table.focus()
            table.move_cursor(row=target)
        notice = self.controller.notice
        self._log(notice, "info" if target is not None else "warning")
        self._said = notice
        self.render_passages()
        self._subtitle()

    def action_search(self):
        if not self._chapter_keys:
            return
        # From the chapter list, the highlighted chapter is searched from its top.
        from_top = self.focused is self.query_one("#chapters", DataTable)
        last = self.controller.search_query

        def chosen(text):
            if text is not None:
                self._show_match(self.controller.search(text, current=self._search_row(from_top)))
        repeat = f" · empty repeats “{_flat(last)}”" if last else ""
        self.push_screen(TextEditScreen(
            "Search this chapter", "", single_line=True,
            help_text="Passage text, speaker names and directions · a capital letter makes it case-sensitive · "
                      "Enter finds the next match, then n/N go to the next/previous" + repeat + " · Escape cancels"),
            chosen)

    def action_next_match(self):
        if self._chapter_keys:
            self._show_match(self.controller.next_match(current=self._search_row(False)))

    def action_previous_match(self):
        if self._chapter_keys:
            self._show_match(self.controller.previous_match(current=self._search_row(False)))

    # Chapters ------------------------------------------------------------------

    def action_failed(self):
        target = self.controller.failed_passage()
        if target is None:
            self._say(ok=False)
            return
        table = self.query_one("#passages", DataTable)
        table.focus()
        table.move_cursor(row=target)

    def action_ignore(self):
        """``i``: the highlighted line when the passage list has the focus, else the highlighted chapter."""
        if self.focused is self.query_one("#passages", DataTable):
            self.action_flow("ignore_line")
        else:
            self.action_flow("ignore_chapter")

    def action_whose(self):
        """Choose a voice and list only its lines (every chapter), or every passage again."""
        options = [("", "All passages")] + [
            (voice_id, f"{_flat(name)} — {count} line(s)" if count else f"{_flat(name)} — no lines")
            for voice_id, name, count in self.controller.voice_choices()]

        def chosen(value):
            if value is None:  # Escape: the list stays as it is.
                return
            self.controller.set_voice_filter(value or None)
            self.query_one("#passages", DataTable).move_cursor(row=0)
            self.refresh_all()
        self.push_screen(ChoiceScreen("Whose lines?", options,
                                      help_text="Type a name to filter · Enter lists that voice's lines · Escape cancels"),
                         chosen)

    def action_show_ignored(self):
        segment = self.controller.info_segment_id
        self.controller.show_ignored = not self.controller.show_ignored
        self.controller._sync_toc_selection()
        self.refresh_all()
        if segment in self._passage_keys:
            self.query_one("#passages", DataTable).move_cursor(row=self._passage_keys.index(segment))

    # Listening -----------------------------------------------------------------

    def action_stop(self, quiet=False):
        self.playback.stop(quiet=quiet)

    def action_speed(self):
        self.playback.toggle_speed()


def run_review_tui(directory, *, player_command=None):
    """Open a completed book in the full-screen review; never creates voices or calls models."""
    from .review_tui import open_review
    controller = open_review(directory, player_command=player_command)
    app = ReviewTuiApp(controller)
    app.run()
    from .tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for a save in progress
    return controller
