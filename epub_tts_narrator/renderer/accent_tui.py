"""Full-screen accent review (Textual): see the plan, edit it, or have the model revise it, then save.

Only the layout and key handling live here; the plan and every change are in
``accent_review.AccentPlanner`` / ``AccentController`` so they can be tested
without a terminal. Import this module only after ``tui_support.wants_tui``
said yes.
"""

from __future__ import annotations

import threading
import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, OptionList, Static
from textual.widgets.option_list import Option

from epub_tts_narrator.tui_widgets import (
    BASE_CSS, CapturePrintMixin, ChoiceScreen, VimKeysMixin, JobsTable, KeysScreen, MessageLog,
    BusyBanner, first_enabled, flow_bindings, from_any_thread, highlighted_key, run_flow, sync_table,
)

from . import accent_catalog as catalog
from .accent_flows import FLOWS, NEW_GROUP, NO_ACCENT, assignment_limit, unsaved_summary
from .accent_review import (KEPT, PICKER_HELP, TYPE_OWN, UNASSIGNED, accent_options, group_detail, group_rows, plan_status,
                            shown)
from epub_tts_narrator.tui_support import matches as filter_matches

# How a piece's tone (``accent_review``) is drawn.
TONE_STYLES = {"warn": "yellow", "dim": "dim", "bold": "bold", "good": "green", "underline": "underline",
               "italic": "italic"}


def styled(pieces):
    """``(text, tone)`` pieces as Rich text."""
    text = Text()
    for part, tone in pieces:
        text.append(part, style=" ".join(TONE_STYLES[word] for word in tone.split()))
    return text


class AccentPickerScreen(ChoiceScreen):
    """Choose an accent from ``accent_catalog``: each row shows its family, its close accents, and the groups using it.

    Filtering matches names, families and close accents, so typing "Scottish"
    lists every accent that sounds near it. The last row types an accent of
    your own (a strength word, or one not on the list): it answers
    ``{"own": text}``, what was typed (else the current accent) to start from.
    The rows' words are ``accent_review.accent_options``.
    """

    def __init__(self, title, current, used, *, own_origin=None):
        self.current = catalog.listed(current)
        self.typed_default = shown(current) or ""
        self.typed = ""
        self.used = used
        self.own_origin = own_origin
        self.rows = accent_options(current, used, own_origin)
        options = [(row["value"], row["search"]) for row in self.rows[:-1]]
        options.append((TYPE_OWN, "Type an accent of your own…"))
        super().__init__(title, options, help_text=PICKER_HELP)

    def _options(self, text):
        words = text.split()
        own = Option(styled(self.rows[-1]["label_pieces"]), id=str(len(self.options) - 1))
        if not words:
            # The whole list under family headings: a family's accents sound related.
            found, family = [], None
            for index, row in enumerate(self.rows[:-1]):
                if row["family"] != family:
                    family = row["family"]
                    found.append(Option(Text(family, style="bold underline"), id=f"family:{family}", disabled=True))
                found.append(Option(styled(row["grouped_pieces"]), id=str(index)))
            return [*found, own]
        matches = [(index, value) for index, (value, label) in enumerate(self.options)
                   if value != TYPE_OWN and filter_matches(text, label)]
        # Accents whose own name matches come first, then those that only sound close to it.
        matches.sort(key=lambda item: not filter_matches(text, item[1]))
        return [*(Option(styled(self.rows[index]["label_pieces"]), id=str(index)) for index, _ in matches), own]

    def on_mount(self):
        super().on_mount()
        choices = self.query_one("#choices", OptionList)
        if self.current is not None:
            choices.highlighted = choices.get_option_index(str(list(catalog.ACCENTS).index(self.current)))
        else:
            choices.highlighted = first_enabled(choices)

    def on_input_changed(self, event):
        self.typed = event.value.strip()  # offered when typing an accent of your own
        super().on_input_changed(event)

    def dismiss(self, result=None):
        if result == TYPE_OWN:
            result = {"own": self.typed or self.typed_default}
        return super().dismiss(result)


class AccentScreen(Screen):
    """The accent review. ``controller`` owns the plan; this screen only displays it.

    It is ``accents BOOK``'s whole app (``AccentApp``, ``on_close`` ends it) and,
    as ``CastAccentScreen``, the cast screen's accent view (``cast_tui``, key ``v``).
    Every action is an ``accent_flows`` flow; its words and the plan's are ``accent_review``'s.
    """

    # Screen CSS applies app-wide: every rule names this screen, so the cast screen's ids are untouched
    # and every property the cast screen sets on a shared id is set here too.
    CSS = """
    AccentScreen #main { height: 1fr; }
    AccentScreen #left { width: 50%; min-width: 40; }
    AccentScreen #right { width: 1fr; }
    AccentScreen #groups { height: 1fr; }
    AccentScreen #detail-scroll { height: 12; border: round $primary-background; padding: 0 1; }
    AccentScreen #members { height: 1fr; border: round $primary-background; }
    AccentScreen #bottom { height: 9; }
    AccentScreen #log { width: 1fr; height: 1fr; border: round $primary-background; }
    AccentScreen #jobs { width: 40%; height: 1fr; border: round $primary-background; }
    """
    BINDINGS = [
        Binding("q", "quit_accents", "Quit"),
        Binding("question_mark", "keys", "Keys", tooltip="Show every key"),
        *flow_bindings(FLOWS, "instruct", "accent", "origin", "why", "move"),
        Binding("tab", "switch", "Groups/Members", show=False, tooltip="Switch between groups and members"),
        *flow_bindings(FLOWS, "propose", "guidance", "save"),
    ]

    def __init__(self, controller, *, title="Accents", instructions=None, on_close=None):
        super().__init__()
        self.controller = controller
        self.initial_instructions = instructions  # revise the saved plan with these on opening
        self.book_title = title
        self._on_close = on_close
        self._ui_thread = None
        self._started = time.monotonic()
        controller._on_change = self._changed

    def compose(self) -> ComposeResult:
        yield Header()
        yield BusyBanner(id="busy", note="The plan appears here when the reply arrives (often a minute or two); "
                                         "editing waits until then. Q quits without saving.")
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield DataTable(id="groups", cursor_type="row", zebra_stripes=True)
            with Vertical(id="right"):
                with VerticalScroll(id="detail-scroll"):
                    yield Static("", id="detail")
                yield DataTable(id="members", cursor_type="row")
        with Horizontal(id="bottom"):
            yield MessageLog(id="log")
            yield JobsTable(id="jobs")
        yield Footer()

    def on_mount(self):
        self._ui_thread = threading.get_ident()
        self.title = f"Accents — {self.book_title}"
        self.query_one("#groups", DataTable).add_columns("Accent", "Origin", "Voices")
        self.query_one("#members", DataTable).add_columns("Character", "About")
        self.query_one("#members", DataTable).border_title = "Characters (m moves one)"
        self.query_one("#log", MessageLog).border_title = "Log"
        self.query_one("#jobs", JobsTable).border_title = "Model requests"
        from .accent_review import opening
        first = opening(self.controller, self.initial_instructions)
        if first:
            self.call_after_refresh(self._run, first, {})
        self.render_all()
        self.query_one("#groups", DataTable).focus()
        self.set_interval(0.25, self._tick)

    # Updates ------------------------------------------------------------------

    def _changed(self):
        if not self.is_attached:
            return  # Closed: a job finishing later has nothing to draw.
        from_any_thread(self.app, self._render_if_open, ui_thread=self._ui_thread)

    def _render_if_open(self):
        if self.is_attached:
            self.render_all()

    def _tick(self):
        if self.controller.busy():
            self.query_one("#jobs", JobsTable).show(self.controller.jobs.jobs())
        self.render_busy()

    def render_busy(self):
        """A banner across the screen while a model request runs, so it cannot be missed."""
        from textual.css.query import NoMatches
        try:
            banner = self.query_one("#busy", BusyBanner)
            groups = self.query_one("#groups", DataTable)
        except NoMatches:
            return  # The screen is closing; a last timer tick has nothing to draw.
        busy = banner.show(self.controller.jobs.jobs())
        # No plan to show yet: the groups table itself says it is waiting.
        groups.loading = busy and not self.controller.planner.groups

    def render_all(self):
        self.sub_title = plan_status(self.controller)
        sync_table(self.query_one("#groups", DataTable),
                   [(key, tuple(styled(cell) for cell in cells)) for key, cells in group_rows(self.controller.planner)])
        self.render_detail()
        self.query_one("#log", MessageLog).sync(self.controller.messages, started=self._started)
        self.query_one("#jobs", JobsTable).show(self.controller.jobs.jobs())
        self.render_busy()

    def render_detail(self):
        shown_detail = group_detail(self.controller, highlighted_key(self.query_one("#groups", DataTable)))
        text = Text()
        for position, line in enumerate(shown_detail["lines"]):
            if position:
                text.append("\n")
            text.append_text(styled(line))
        self.query_one("#detail", Static).update(text)
        sync_table(self.query_one("#members", DataTable),
                   [(voice_id, (Text(name, style=TONE_STYLES.get(tone, "")) if tone else name, about))
                    for voice_id, name, about, tone in shown_detail["members"]])

    def on_data_table_row_highlighted(self, event):
        if event.data_table.id == "groups":
            self.render_detail()

    # Actions: every change is a flow (accent_flows), drawn with the shared dialogs -----------------

    def action_keys(self):
        self.app.push_screen(KeysScreen(self.BINDINGS, title="Accent keys"))

    def action_switch(self):
        members = self.query_one("#members", DataTable)
        groups = self.query_one("#groups", DataTable)
        (groups if self.focused is members else members).focus()

    def _target(self):
        members = self.query_one("#members", DataTable)
        return {"group": highlighted_key(self.query_one("#groups", DataTable)),
                "voice_id": highlighted_key(members) if self.focused is members else None}

    def action_flow(self, flow_id):
        self._run(flow_id, self._target())

    def _run(self, flow_id, target, after=None, **kwargs):
        """Run an ``accent_flows`` flow; ``after(ending, result)`` once it ended (a refused change: result None)."""
        flow = FLOWS[flow_id].flow

        def guarded(controller, target, **kwargs):
            import inspect
            from epub_tts_narrator.ui_flows import Run
            made = flow(controller, target, **kwargs)
            ending = (yield from made) if inspect.isgenerator(made) else made
            if not isinstance(ending, Run):
                return ending
            work = ending.work

            def attempt():
                try:
                    return work()
                except (ValueError, OSError) as error:  # refused: the controller logged it
                    self.notify(str(error), severity="error")
                    return error
            return Run(attempt, lane=ending.lane)

        def ended(ending, result):
            self._ended(flow_id, ending, result)
            if after is not None:
                after(ending, None if isinstance(result, Exception) else result)
        run_flow(self.app, guarded, self.controller, target, log=self._say, on_end=ended,
                 opens={"accent_picker": lambda ask: AccentPickerScreen(
                     ask.args["title"], ask.args["current"], ask.args["used"], own_origin=ask.args["own_origin"])},
                 **kwargs)

    def _say(self, text, severity):
        self.notify(text, severity={"info": "information"}.get(severity, severity))

    def _ended(self, flow_id, ending, result):
        from epub_tts_narrator.ui_flows import Cancelled, Done, Run
        if isinstance(ending, Cancelled) and flow_id in {"first_plan", "propose"}:
            self.controller.log("No plan was asked for; press n when you want one.")
        elif isinstance(ending, Done) and ending.notice:
            self.notify(ending.notice, timeout=10)
        if isinstance(ending, Run) and isinstance(result, Done) and result.value == "saved":
            self._saved()
        if self.is_attached:
            self.render_all()

    def _saved(self):
        """A plan was saved (the cast's accent view tells the cast)."""

    def _save(self):
        """Save the plan; True when it was saved (leaving the cast while its accent view is unsaved)."""
        from .accent_flows import _save
        try:
            _save(self.controller)()
        except (ValueError, OSError) as error:
            self.notify(str(error), severity="error")
            self.render_all()
            return False
        self.render_all()
        self._saved()
        return True

    @staticmethod
    def _left(ending, result):
        """Whether a ``leave`` flow left the plan (nothing unsaved, discarded, or saved)."""
        from epub_tts_narrator.ui_flows import Done, Run
        if isinstance(ending, Done):
            return ending.value
        if isinstance(ending, Run) and isinstance(result, Done):
            return result.value
        return None

    def action_quit_accents(self):
        leave = "quit" if self._on_close is not None else "close the accents"
        self._run("leave", {}, after=lambda ending, result: self._left(ending, result) and self.close(), leave=leave)

    def _unsaved_summary(self):
        return unsaved_summary(self.controller.planner)

    def close(self):
        if self._on_close is not None:
            self._on_close()
        else:
            self.dismiss(self.controller.planner.saved)



class CastAccentScreen(AccentScreen):
    """The accent view of the cast screen: v switches to the cast and back, keeping the plan; q quits casting.

    The cast screen keeps this screen (``App.install_screen``), so leaving it
    loses nothing: an unsaved plan or a running model request carries on, and
    quitting asks about them. ``on_saved()`` tells the cast a plan was saved.
    """

    BINDINGS = [AccentScreen.BINDINGS[0],
                Binding("v", "to_cast", "Cast", tooltip="Switch to the cast; v there comes back to this plan"),
                *AccentScreen.BINDINGS[1:]]

    def __init__(self, controller, *, title="Accents", on_saved=None):
        super().__init__(controller, title=title)
        self._on_saved = on_saved or (lambda: None)

    def action_to_cast(self):
        if self.app.screen is not self:
            return

        def left(ending, result):
            # Unsaved changes are never left silently: the cast would go on using the saved accents. Nothing to
            # save (or a running model request, which carries on and is waited for when quitting) leaves at once.
            how = self._left(ending, result)
            if not how or self.app.screen is not self:
                return
            self.app.pop_screen()
            if how == "discard":
                self.controller.log("Discarded the unsaved accent plan; the saved accents stay.")
                close = getattr(self.app, "close_accents", None)
                if close is not None:
                    close()  # v reads the saved plan again
        self._run("leave", {}, after=left, leave="show the cast", quiet=True)

    def action_quit_accents(self):
        self.app.action_quit_cast()

    def _saved(self):
        self._on_saved()


class AccentApp(VimKeysMixin, CapturePrintMixin, App):
    """``accents BOOK`` on a terminal: the accent screen as the whole app."""

    TITLE = "Accents"
    forced_exit = None  # Quit now's exit code (tui_support.quit_now); the launcher ends the process
    CSS = BASE_CSS
    BINDINGS = [Binding("ctrl+q", "quit_accents", "Quit", show=False, priority=True)]

    def __init__(self, controller, *, title="Accents", instructions=None):
        super().__init__()
        self.controller = controller
        self.accent_screen = AccentScreen(controller, title=title, instructions=instructions, on_close=self._close)

    def _close(self):
        """Quit; a model request still running is not waited for, since its plan is not kept (quit already asked)."""
        if self.controller.busy():
            from epub_tts_narrator.tui_support import quit_now
            quit_now(self, cleanup=[self.controller.close])
        else:
            self.exit()

    def get_default_screen(self):
        return self.accent_screen

    def on_mount(self):
        self.capture_prints()

    def on_captured_line(self, text, stderr):
        from epub_tts_narrator.run_events import classify
        self.controller.log(text, classify(text))

    def action_quit_accents(self):
        self.accent_screen.action_quit_accents()


# Kept importable from here (the accent review's names, shared with ``accent_flows`` and the web).
__all__ = ["AccentApp", "AccentPickerScreen", "AccentScreen", "CastAccentScreen", "KEPT", "NEW_GROUP", "NO_ACCENT",
           "TYPE_OWN", "UNASSIGNED", "assignment_limit", "shown", "styled"]
