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

from .review_tui import _KIND_BADGES, _flat
from .review_tui_model import palette
from .tui_widgets import (
    BASE_CSS, CapturePrintMixin, ChoiceScreen, VimKeysMixin, ConfirmScreen, DetailScreen, KeysScreen, MessageLog,
    MultiChoiceScreen,
    TextEditScreen, highlighted_key, sync_table,
)


PASSAGE_CHARACTERS = 300
CHAPTER_TITLE_CHARACTERS = 28
_FIELD_KEYS = {"speaker": "e", "direction": "d", "voices": "v", "murmur": "m", "review": "r", "takes": "t",
               "text": "x", "ignored": "i"}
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
        Binding("S,ctrl+s", "save", "Save", tooltip="Publish the edits (backups kept; series books rebound)"),
        Binding("e,f2", "speaker", "Speaker", tooltip="Reassign the passage to existing cast members"),
        Binding("d,f3", "direction", "Direction", tooltip="Edit the delivery direction (at most 240 characters)"),
        Binding("x,f5", "text", "Text",
                tooltip="Correct the words read aloud for the passage (a typo); empty restores the book's words"),
        Binding("r,f4", "review", "Review flag", tooltip="Turn the passage's review flag on or off"),
        Binding("v", "voices", "Voices",
                tooltip="For a group's line or a line said together: how its several voices speak"),
        Binding("m", "murmur", "Murmur", tooltip="Add, change or remove a group's murmur under passages from here"),
        Binding("p", "play", "Play", tooltip="Play the passage's accepted take"),
        Binding("space", "stop", "Stop", show=False, tooltip="Stop playback"),
        Binding("greater_than_sign", "speed", "Speed",
                tooltip="Play at 2x or 1x (pitch unchanged); also in Takes and every other listening screen"),
        Binding("t", "takes", "Takes", tooltip="Listen to every take of the passage and change which one is used"),
        Binding("o", "sent", "Sent", tooltip="Show exactly what Drama 3 was given for the passage's accepted take"),
        Binding("f,F", "failed", "Failed", tooltip="Go to the chapter's first failed passage"),
        Binding("i", "ignore", "Ignore",
                tooltip="Leave the highlighted line (in the passage list) or chapter (in the chapter list) out of the "
                        "next render and assemble, or restore it"),
        Binding("I", "ignore_chapter", "Ignore chapter", show=False,
                tooltip="Ignore the highlighted chapter in the next render and assemble, or restore it"),
        Binding("h,H", "show_ignored", "Ignored", show=False, tooltip="Show or hide ignored chapters and lines"),
        Binding("w", "whose", "Voice's lines", tooltip="List only one voice's lines, in every chapter (w again: all)"),
        Binding("slash", "search", "Search",
                tooltip="Search this chapter's passages, speakers and directions (a capital makes it case-sensitive; "
                        "empty repeats the last search); every passage stays listed"),
        Binding("n", "next_match", "Next match", show=False, tooltip="Go to the search's next match (wraps around)"),
        Binding("N", "previous_match", "Previous match", show=False,
                tooltip="Go to the search's previous match (wraps around)"),
        Binding("c", "rename_chapter", "Rename chapter",
                tooltip="Rename the highlighted chapter (empty: its file's title); saved at once"),
        Binding("b,B", "book", "Title/author",
                tooltip="Change the book's title or author (saved at once; used by the next render or assemble)"),
        Binding("escape", "back", "Chapters", show=False, tooltip="Back to the chapter list"),
    ]

    def __init__(self, controller, *, title=None):
        super().__init__()
        self.controller = controller
        self.book_title = title or controller.book()["title"]
        self.role_colors = palette(len(controller.roles))
        self.messages = []
        self.playing = None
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
        self.set_interval(0.3, self._poll_playback)
        if self.controller.stale_lines:
            self.controller.view = "toc"  # The curses view's own question; asked here as a dialog.
            self._ask_drop_stale_lines()

    def _ask_drop_stale_lines(self):
        count = len(self.controller.stale_lines)

        def chosen(yes):
            if yes:
                self.refresh_all(self.controller.drop_stale_lines())
        self.push_screen(ConfirmScreen(
            f"{count} ignored line(s) no longer match this book's words: their paragraphs changed since they were "
            "ignored. The next render refuses until they are dropped. Drop them? Their passages are then read "
            "again; ignore them again if you still want them left out.",
            title="Ignored lines that changed", yes="Drop", no="Keep"), chosen)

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
        if self.playing is not None:
            parts.append("playing (space stops)")
        from .renderer import playback_speed
        parts.append(playback_speed.help_text(self.controller.player))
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

    def _speakers(self, row):
        if not row["speaker_labels"]:
            return Text("Unassigned", style="bold red")
        text = Text()
        for index, (label, slot) in enumerate(zip(row["speaker_labels"], row["role_indices"])):
            if index:
                text.append(", ")
            text.append_text(self._marked(_flat(label), f"bold color({self.role_colors[slot % len(self.role_colors)]})"
                                          if self.role_colors else "bold"))
        return text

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
            cells.append((row["segment_id"], (badge, self._speakers(row),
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
        options = [("speaker", "Change the speaker (existing cast only)"), ("direction", "Edit the delivery direction"),
                   ("text", "Correct the text read aloud (a typo)"),
                   *([("voices", "How this line's several voices speak")] if self.controller.voices_kind() else []),
                   ("review", "Turn the review flag on or off"),
                ("ignore_line", "Restore this line" if self.controller.line_ignored()
                 else "Leave this line out of the audiobook (ignore it)"),
                ("play", "Play the accepted take"),
                   ("takes", "Listen to every take; change which one is used"),
                   ("sent", "Show exactly what Drama 3 was given")]

        def chosen(value):
            if value is not None:
                getattr(self, "action_" + value)()
        self.push_screen(ChoiceScreen("This passage", options, filterable=False), chosen)

    # Editing -------------------------------------------------------------------

    def action_speaker(self, paragraphs=6):
        """Who speaks the passage, on the shared speaker screen (as in resolve-speakers and verify-attribution)."""
        if self._passage() is None:
            return
        from .speaker_tui import SpeakerScreen
        controller = self.controller
        view = controller.speaker_view(paragraphs)
        # A new character is offered only when the save that adds it would be allowed now.
        blocked = controller.new_character_blocked()
        actions = ("more", "together", "unresolved") if blocked else ("more", "together", "new", "unresolved")
        if blocked:
            self._log(blocked)

        def chosen(answer):
            if isinstance(answer, dict) and answer.get("action") == "more":
                self.action_speaker(paragraphs + 6)
                return
            if answer is not None:
                self.refresh_all(controller.choose_speaker(answer))
        self.push_screen(SpeakerScreen(view, actions=actions, back=True, title="Who speaks this passage?"), chosen)

    def action_direction(self):
        if self._passage() is None:
            return

        def check(text):
            from .attribution_edits import edit_direction
            edit_direction(self.controller._segment(self.controller.info_segment_id), text)

        def chosen(text):
            if text is not None:
                ok = self.controller.set_direction(text)
                self.refresh_all(ok)
        self.push_screen(TextEditScreen("Delivery direction", self.controller.direction(), validate=check,
                                        single_line=True,
                                        help_text="At most 240 characters; empty means none · Enter saves · "
                                                  "Escape cancels"), chosen)

    def action_text(self):
        if self._passage() is None:
            return
        controller = self.controller

        def check(text):
            from .text_edits import edit_spoken_text
            edit_spoken_text(controller._segment(controller.info_segment_id), text)

        def chosen(text):
            if text is not None:
                ok = controller.set_spoken_text(text)
                self.refresh_all(ok)
        book = controller.book_text()
        self.push_screen(TextEditScreen(
            "Text read aloud", controller.spoken_text(), validate=check,
            help_text=("Fix a typo; the book's text is kept and only this passage renders again · empty restores "
                       "the book's words" + (f" (“{_flat(book)}”)" if book is not None else "")
                       + " · Ctrl+S saves · Escape cancels")), chosen)

    def action_voices(self):
        if self._passage() is None:
            return
        controller = self.controller
        kind = controller.voices_kind()
        if kind is None:
            self._log("This line has one voice. A group's voices are set up in the cast screen (C); "
                      "Speaker (e) marks named characters saying it together.", "warning")
            return
        if kind == "simultaneous":
            modes = [("unison", "unison: the same words at once"),
                     ("staggered", "staggered: voices entering one after another"),
                     ("layered", "layered: the first speaker clear, the others under")]

            def mixed(mode):
                if mode is not None:
                    self.refresh_all(controller.set_simultaneous_mode(mode))
            self.push_screen(ChoiceScreen("How do they say it together?", modes, filterable=False), mixed)
            return
        choice = controller.group_choices()
        from .renderer.cast_tui_model import MODE_WORDS
        modes = [("default", f"The group's default ({choice['mode']})")] + [
            (mode, f"{mode}: {MODE_WORDS[mode]}") for mode in MODE_WORDS]

        def moded(mode):
            if mode is None:
                return
            if mode == "default":
                return self.refresh_all(controller.set_line_voices())
            if mode in {"unison", "staggered", "layered", "split"}:
                options = [(None, "All of the group's voices")] + choice["voices"]
                self.push_screen(MultiChoiceScreen(
                    "Which voices say this line? Space marks several", options),
                    lambda members: members is not None and self.refresh_all(
                        controller.set_line_voices(mode=mode, members=members or None)))
            elif mode in {"pool", "alternate"}:
                options = [("auto", "Chosen by the plan")] + choice["voices"]
                self.push_screen(ChoiceScreen("Which voice speaks this line?", options, filterable=False),
                                 lambda voice: voice is not None and self.refresh_all(controller.set_line_voices(
                                     mode=mode, members=None if voice == "auto" else [voice])))
            else:
                self.refresh_all(controller.set_line_voices(mode=mode))
        self.push_screen(ChoiceScreen("How do this line's voices speak?", modes, filterable=False), moded)

    def action_murmur(self):
        if self._passage() is None:
            return
        controller = self.controller
        current = controller.murmur_here()
        groups = controller.murmur_groups()
        if not groups:
            self._log("No character is a group yet; a group is proposed by analysis or set up in the cast screen.",
                      "warning")
            return
        shapes = [("steady", "steady"), ("swell", "swell: it grows"), ("fade", "fade: it dies away"),
                  ("swell_fade", "swell, then fade")]
        levels = [("low", "low (about 24 dB under speech)"), ("medium", "medium (about 18 dB under speech)")]

        def ended(group):
            def chosen(until):
                if until is None:
                    return
                self.push_screen(ChoiceScreen("How does it sound over the span?", shapes, filterable=False),
                                 lambda shape: shape is not None and self.refresh_all(
                                     controller.set_murmur(group=group, until=until, shape=shape)))
            self.push_screen(ChoiceScreen("Where does the murmur end?", controller.murmur_ends()), chosen)

        if current is None:
            self.push_screen(ChoiceScreen("Whose murmur is heard from this passage?", groups, filterable=False),
                             lambda group: group is not None and ended(group))
            return
        options = [("end", "Change where it ends"), ("shape", "Change how it sounds"), ("level", "Change its level"),
                   ("remove", "Remove it")]

        def chosen(action):
            if action == "remove":
                self.refresh_all(controller.set_murmur(remove=True))
            elif action == "end":
                ended(current["group"])
            elif action == "shape":
                self.push_screen(ChoiceScreen("How does it sound?", shapes, filterable=False),
                                 lambda shape: shape is not None and self.refresh_all(controller.set_murmur(shape=shape)))
            elif action == "level":
                self.push_screen(ChoiceScreen("How loud is it?", levels, filterable=False),
                                 lambda level: level is not None and self.refresh_all(controller.set_murmur(level=level)))
        self.push_screen(ChoiceScreen(controller.murmur_text(), options, filterable=False), chosen)

    def action_review(self):
        if self._passage() is not None:
            ok = self.controller.toggle_review()
            self.refresh_all(ok)

    def action_save(self):
        self._log("Saving…")
        self.run_worker(self._save, thread=True, exclusive=True, group="save")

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
        from .tui_widgets import QuitWaitScreen
        self.action_stop()
        if not self._busy_work():
            self.exit()
            return
        if any(isinstance(screen, QuitWaitScreen) for screen in self.screen_stack):
            return

        def chosen(choice):
            if choice == "done":
                self.exit()
            elif choice == "now":
                from .tui_support import quit_now
                quit_now(self, cleanup=[self.action_stop])
        self.push_screen(QuitWaitScreen(
            self._busy_work, waiting="Quitting when this finishes:",
            consequence="Quit now ends at once: a save in progress may not finish, so its edits may need saving "
                        "again; everything saved before stays."), chosen)

    def action_quit_review(self):
        if not self.controller.unsaved_count() or self._busy_work():
            self._quit_when_idle()
            return

        def chosen(value):
            if value == "save":
                self._log("Saving…")
                self.run_worker(lambda: self._save(then_exit=True), thread=True, exclusive=True, group="save")
            elif value == "discard":
                self._quit_when_idle()
        count = self.controller.unsaved_count()
        self.push_screen(ChoiceScreen(
            f"{count} unsaved edit(s). Save them before quitting?",
            [("save", "Save and quit"), ("discard", "Discard the edits and quit"), ("stay", "Keep reviewing")],
            filterable=False), chosen)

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
            self.action_ignore_line()
        else:
            self.action_ignore_chapter()

    def action_ignore_line(self):
        if self._passage() is None:
            return
        table = self.query_one("#passages", DataTable)
        position = table.cursor_row
        ok = self.controller.set_line_ignored()
        self.refresh_all(ok)
        if ok and self._passage_keys:
            # A line hidden by the ignore: the cursor stays where it was, on the next passage.
            table.move_cursor(row=min(position, len(self._passage_keys) - 1))

    def action_ignore_chapter(self):
        if not self._chapter_keys:
            return
        index = self.controller.chapter_index
        ignore = index not in self.controller.ignored_chapters
        action = "Ignore" if ignore else "Restore"

        def chosen(yes):
            if yes:
                ok = self.controller.set_ignored(index, ignore)
                if ok:
                    self.controller._sync_toc_selection()
                self.refresh_all(ok)
        self.push_screen(ConfirmScreen(
            f"{action} chapter {index + 1}? This saves now and applies to the next render and assemble; "
            "unsaved attribution edits are unchanged.", title=f"{action} chapter {index + 1}", yes=action), chosen)

    def action_rename_chapter(self):
        if not self._chapter_keys:
            return
        controller = self.controller
        index = controller.chapter_index
        current, original = controller.chapter_title(index)

        def check(text):
            if text.strip():
                from .chapter_titles import check_title
                check_title(text)

        def chosen(text):
            if text is not None:
                self.refresh_all(controller.set_chapter_title(index, text))
        self.push_screen(TextEditScreen(
            f"Chapter {index + 1}'s title", current, validate=check, single_line=True,
            help_text=f"Saved at once · empty: the title its file gives it (“{_flat(original)}”) · the next render "
                      "or assemble retags its audio, nothing rerenders · Escape cancels"), chosen)

    def action_book(self):
        controller = self.controller
        book = controller.book()

        def edited(field):
            def check(text):
                from .book_details import check_title, split_authors
                check_title(text) if field == "title" else split_authors(text)

            def chosen(text):
                if text is not None:
                    ok = controller.set_book_details(**{field: text})
                    if ok:
                        self.book_title = controller.book()["title"]
                        self.title = f"Review — {_flat(self.book_title)}"
                    self.refresh_all(ok)
            if field == "title":
                self.push_screen(TextEditScreen("The book's title", book["title"], validate=check, single_line=True,
                                                help_text="Saved at once · the next render or assemble uses it "
                                                          "(spoken ending, tags, file name) · Escape cancels"),
                                 chosen)
            else:
                self.push_screen(TextEditScreen(
                    "The book's author(s)", "; ".join(book["authors"]), validate=check, single_line=True,
                    help_text="Separate several with ; · empty: no named author · saved at once · the next render "
                              "or assemble uses it · Escape cancels"), chosen)

        def picked(field):
            if field is not None:
                edited(field)
        self.push_screen(ChoiceScreen(
            "Book title and author",
            [("title", "Title: " + _flat(book["title"])),
             ("authors", "Author(s): " + (_flat("; ".join(book["authors"])) or "(unknown)"))],
            filterable=False), picked)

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

    def action_play(self):
        if self._passage() is None:
            return
        row = self.controller.accepted_take()
        if row is None:
            self._say(ok=False)
            return
        if not row.get("audio_path"):
            self._log(f"Take {row.get('attempt', '?')} has no playable audio file.", "warning")
            return
        self._start(row["audio_path"], f"Playing take {row.get('attempt', '?')} (space stops)")

    def _start(self, path, message):
        self.action_stop(quiet=True)
        try:
            self.controller.player.start(str(path))
        except (ValueError, OSError) as error:
            self._log("Playback failed: " + _flat(error), "error")
            return
        self.playing = path
        self._log(message)
        self._subtitle()

    def action_stop(self, quiet=False):
        if self.playing is None:
            return
        try:
            self.controller.player.stop()
        except (ValueError, OSError):
            pass
        self.playing = None
        if not quiet:
            self._log("Playback stopped")
        self._subtitle()

    def action_speed(self):
        from .renderer import playback_speed
        try:
            playback_speed.toggle(self.controller.player)  # A playing take starts again at the new speed.
        except (ValueError, OSError) as error:
            self.playing = None
            self._log("Playback failed: " + _flat(error), "error")
        self._log(playback_speed.toggled_notice(self.controller.player))
        self._subtitle()

    def _poll_playback(self):
        if self.playing is None:
            return
        try:
            still = self.controller.player.poll()
        except (ValueError, OSError) as error:
            self.playing = None
            self._log("Playback failed: " + _flat(error), "error")
            self._subtitle()
            return
        if not still:
            self.playing = None
            self._log("Playback finished")
            self._subtitle()

    def action_sent(self):
        if self._passage() is None:
            return
        lines = self.controller.sent_to_drama3()
        if lines is None:
            self._say(ok=False)
            return
        self.push_screen(DetailScreen("Sent to Drama 3 (audio shown as «…»)", "\n".join(lines)))

    def action_takes(self):
        if self._passage() is None:
            return
        chapter, clips = self.controller.passage_clips()
        if not clips:
            self._say(ok=False)
            return
        if len(clips) == 1:
            self._open_takes(chapter, clips[0], "")
            return
        def name(index, clip):
            # A line several voices say together lists each voice's own takes.
            if clip.get("voice_id"):
                return f"{self.controller.voice_label(clip['voice_id'])}'s takes"
            return f"Chunk {index + 1}/{len(clips)}  {clip['chunk_id']}"
        options = [(index, name(index, clip)) for index, clip in enumerate(clips)]
        voices = all(clip.get("voice_id") for clip in clips)

        def chosen(index):
            if index is not None:
                part = (f" — {self.controller.voice_label(clips[index]['voice_id'])}" if clips[index].get("voice_id")
                        else f" — chunk {index + 1}/{len(clips)}")
                self._open_takes(chapter, clips[index], part)
        self.push_screen(ChoiceScreen("Several voices say this line. Whose takes?" if voices else
                                      "This passage was rendered in several chunks. Which one?", options,
                                      filterable=False), chosen)

    def _open_takes(self, chapter, clip, part):
        from .run_shell_screens import TakesScreen
        self.action_stop(quiet=True)
        controller = self.controller
        review = controller.take_review(chapter, clip)
        number = controller.chapter_index + 1

        def retired(attempt):
            return controller.rerender_notice(chapter, attempt)

        def chosen(choice):
            if choice is not None:
                self.run_worker(lambda: self._use_take(chapter, clip, review, choice["attempt"]),
                                thread=True, group="takes")
        self.push_screen(TakesScreen(f"Takes — chapter {number}{part}", review, controller.player,
                                     on_retired=retired), chosen)

    def _use_take(self, chapter, clip, review, attempt):
        ok = self.controller.accept_take(chapter, clip, attempt)
        if ok:
            try:
                review.mark(attempt, "good")  # Choosing a take also judges it good.
            except (ValueError, OSError):
                pass
        self.call_from_thread(self.refresh_all, ok)


def run_review_tui(directory, *, player_command=None):
    """Open a completed book in the full-screen review; never creates voices or calls models."""
    from pathlib import Path
    from .analysis_directory import _completed_directory
    from .analysis_revision import related_directories, revise_directories
    from .review_tui import ReviewApp, _audio_player
    directory = Path(directory).resolve()
    document = _completed_directory(directory)[0]
    controller = ReviewApp(directory, document, revise_directories=revise_directories,
                           related_directories=related_directories,
                           player=_audio_player(player_command or ["/usr/bin/afplay"]))
    app = ReviewTuiApp(controller)
    app.run()
    from .tui_support import end_forced_quit
    end_forced_quit(app)  # Quit now: end here, never waiting for a save in progress
    return controller
