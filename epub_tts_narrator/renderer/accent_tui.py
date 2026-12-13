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
    BASE_CSS, CapturePrintMixin, ChoiceScreen, VimKeysMixin, ConfirmScreen, JobsTable, KeysScreen, MessageLog, TextEditScreen,
    ask_unsaved, highlighted_key, sync_table,
)

from . import accent_catalog as catalog

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
TYPE_OWN = "type-own"
UNASSIGNED = "unassigned"


def shown(accent):
    """An accent as the screen shows it: "broad Scottish", not "broad Scottish accent" on every row."""
    if accent and accent.casefold().endswith(" accent"):
        return accent[:-len(" accent")]
    return accent
NEW_GROUP = "new"
NO_ACCENT = "none"
KEPT = "kept:"


def _close_accents(name, used, unused_style=""):
    """Text for an accent's close neighbours, the ones some group already uses marked with its origin."""
    text = Text()
    for position, other in enumerate(catalog.near(name)):
        if position:
            text.append(", ", style=unused_style)
        origins = used.get(other.casefold())
        text.append(other + ("*" if catalog.ACCENTS[other]["rare"] else ""), style="yellow" if origins else unused_style)
        if origins:
            text.append(f" ({', '.join(origins)})", style="yellow")
    return text


class AccentPickerScreen(ChoiceScreen):
    """Choose an accent from ``accent_catalog``: each row shows its family, its close accents, and the groups using it.

    Filtering matches names, families and close accents, so typing "Scottish"
    lists every accent that sounds near it. The last row types an accent of
    your own (a strength word, or one not on the list).
    """

    def __init__(self, title, current, used, *, own_origin=None):
        self.current = catalog.listed(current)
        self.typed_default = shown(current) or ""
        self.typed = ""
        self.used = used
        self.own_origin = own_origin
        options = [(name, self._plain(name)) for name in catalog.ACCENTS]
        options.append((TYPE_OWN, "Type an accent of your own…"))
        super().__init__(title, options, help_text=(
            "Type to filter by accent, family or close accent · Enter chooses · Escape cancels\n"
            "Accents of one family sound related; yellow ones are already used (by the origin shown). "
            "* seldom heard in recordings: Drama 3 may blur it into its family."))

    def _origins(self, name):
        return [origin for origin in self.used.get(name.casefold(), []) if origin != self.own_origin]

    def _plain(self, name):
        return " ".join([name, catalog.ACCENTS[name]["family"], *catalog.near(name), *self._origins(name)])

    def _label(self, name, *, grouped=False):
        """One accent's row. Under its family heading (``grouped``) only links to other families are listed."""
        entry = catalog.ACCENTS[name]
        origins = self._origins(name)
        text = Text("  " if grouped else "")
        text.append(name + ("*" if entry["rare"] else ""), style="bold yellow" if origins else "bold")
        if name == self.current:
            text.append("  (current)", style="green")
        if origins:
            text.append(f"  used: {', '.join(origins)}", style="yellow")
        used = {key: [o for o in value if o != self.own_origin] for key, value in self.used.items()}
        if grouped:
            links = [other for other in catalog.near(name) if catalog.ACCENTS[other]["family"] != entry["family"]]
            for position, other in enumerate(links):
                text.append("  ≈ " if not position else ", ", style="dim")
                text.append(other, style="yellow" if used.get(other.casefold()) else "dim")
            return text
        text.append(f"  {entry['family']}", style="dim")
        close = _close_accents(name, used, "dim")
        if close:
            text.append("  ≈ ", style="dim")
            text.append_text(close)
        return text

    def _options(self, text):
        words = text.casefold().split()
        own = Option(Text(self.options[-1][1], style="italic"), id=str(len(self.options) - 1))
        if not words:
            # The whole list under family headings: a family's accents sound related.
            found, family = [], None
            for index, (value, _) in enumerate(self.options[:-1]):
                if catalog.ACCENTS[value]["family"] != family:
                    family = catalog.ACCENTS[value]["family"]
                    found.append(Option(Text(family, style="bold underline"), id=f"family:{family}", disabled=True))
                found.append(Option(self._label(value, grouped=True), id=str(index)))
            return [*found, own]
        matches = [(index, value) for index, (value, label) in enumerate(self.options)
                   if value != TYPE_OWN and all(word in label.casefold() for word in words)]
        # Accents whose own name matches come first, then those that only sound close to it.
        matches.sort(key=lambda item: not all(word in item[1].casefold() for word in words))
        return [*(Option(self._label(value), id=str(index)) for index, value in matches), own]

    def _first_choice(self, start=0, step=1):
        choices = self.query_one("#choices", OptionList)
        index = start
        while 0 <= index < choices.option_count:
            if not choices.get_option_at_index(index).disabled:
                return index
            index += step
        return None

    def on_mount(self):
        super().on_mount()
        choices = self.query_one("#choices", OptionList)
        if self.current is not None:
            choices.highlighted = choices.get_option_index(str(list(catalog.ACCENTS).index(self.current)))
        else:
            choices.highlighted = self._first_choice()

    def on_input_changed(self, event):
        self.typed = event.value.strip()  # offered when typing an accent of your own
        super().on_input_changed(event)
        self.query_one("#choices", OptionList).highlighted = self._first_choice()

    def action_move(self, delta):
        choices = self.query_one("#choices", OptionList)
        current = choices.highlighted if choices.highlighted is not None else -1
        target = self._first_choice(current + delta, 1 if delta > 0 else -1)
        if target is not None:
            choices.highlighted = target


def assignment_limit():
    from .accent_assignment import MAX_NOTES
    return MAX_NOTES


class AccentScreen(Screen):
    """The accent review. ``controller`` owns the plan; this screen only displays it.

    It is ``accents BOOK``'s whole app (``AccentApp``, ``on_close`` ends it) and,
    as ``CastAccentScreen``, the cast screen's accent view (``cast_tui``, key ``v``).
    """

    # Screen CSS applies app-wide: every rule names this screen, so the cast screen's ids are untouched
    # and every property the cast screen sets on a shared id is set here too.
    CSS = """
    AccentScreen #busy { display: none; height: auto; padding: 0 1; background: $warning 25%; color: $text;
                         text-style: bold; border: heavy $warning; }
    AccentScreen #busy.running { display: block; }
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
        Binding("i", "instruct", "Instruct", tooltip="Type what to change; the model revises the whole plan"),
        Binding("a", "edit('accent')", "Accent", tooltip="Change the highlighted group's accent"),
        Binding("o", "edit('origin')", "Origin", tooltip="Rename the highlighted group's origin"),
        Binding("w", "edit('why')", "Why", tooltip="Edit the reason for the highlighted group's accent"),
        Binding("m", "move", "Move", tooltip="Move a character to another group or a new one"),
        Binding("tab", "switch", "Groups/Members", show=False, tooltip="Switch between groups and members"),
        Binding("n", "propose", "New plan", show=False, tooltip="Ask the model for a fresh plan"),
        Binding("e", "edit_guidance", "Guidance", show=False,
                tooltip="Edit the accent guidance saved with the plan (later books in the series inherit it)"),
        Binding("s", "save", "Save", tooltip="Save the accents, groups and reasons"),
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
        yield Static("", id="busy")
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
        if not self.controller.planner.groups and self.controller.planner.pending:
            # No saved plan yet: instructions given on the command line, else asked for first.
            if self.initial_instructions:
                self.controller.propose()
            else:
                self.call_after_refresh(self._ask_then_propose)
        elif self.initial_instructions:
            self.controller.revise(self.initial_instructions)
        else:
            self.controller.log("This is the saved plan; nothing is asked of the model until you press i or n.")
        self.render_all()
        self.query_one("#groups", DataTable).focus()
        self.set_interval(0.25, self._tick)

    # Updates ------------------------------------------------------------------

    def _changed(self):
        if not self.is_attached:
            return  # Closed: a job finishing later has nothing to draw.
        if threading.get_ident() == self._ui_thread:
            self.render_all()
        else:
            try:
                self.app.call_from_thread(self._render_if_open)
            except RuntimeError:
                pass  # The app is closing.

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
            banner = self.query_one("#busy", Static)
            groups = self.query_one("#groups", DataTable)
        except NoMatches:
            return  # The screen is closing; a last timer tick has nothing to draw.
        jobs = [job for job in self.controller.jobs.jobs() if job.active]
        busy = bool(jobs)
        banner.set_class(busy, "running")
        # No plan to show yet: the groups table itself says it is waiting.
        groups.loading = busy and not self.controller.planner.groups
        if not busy:
            return
        job = next((job for job in jobs if job.started is not None), jobs[0])
        now = time.monotonic()
        seconds = int(job.elapsed(now)) if job.started is not None else 0
        frame = SPINNER[int(now * 8) % len(SPINNER)]
        text = Text(f"{frame} Asking the model: {job.label} — {seconds} s", style="bold")
        text.append("\nThe plan appears here when the reply arrives (often a minute or two); editing waits until "
                    "then. Q quits without saving.", style="")
        banner.update(text)

    def render_all(self):
        planner = self.controller.planner
        status = f"{len(planner.groups)} group(s) · {planner.changed()} voice(s) would change"
        if self.controller.busy():
            status += " · asking the model…"
        elif (planner.saved or planner.from_saved) and not planner.dirty:
            status += " · saved"
        elif planner.dirty:
            status += " · not saved"
        self.sub_title = status
        rows = []
        for index, group in enumerate(planner.groups):
            origin = Text(group["origin"])
            if planner.continues_series(group):
                origin.append("  (series)", style="dim")
            count = len(group["voice_ids"]) + len(planner.carried(index))
            rows.append((str(index), (self._accent_cell(str(index), group), origin, str(count))))
        missing = planner.unassigned()
        if missing:
            rows.append((UNASSIGNED, (Text("no accent", style="yellow"), "left out of the plan", str(len(missing)))))
        for index, group in enumerate(planner.kept_groups()):
            # Decided elsewhere; shown so every character can be found and moved.
            rows.append((f"{KEPT}{index}", (Text(shown(group["accent"]) or "no accent", style="dim"),
                                           Text(f"{group['origin']} (kept)", style="dim"),
                                           str(len(group["voice_ids"])))))
        sync_table(self.query_one("#groups", DataTable), rows)
        self.render_detail()
        self.query_one("#log", MessageLog).sync(self.controller.messages, started=self._started)
        self.query_one("#jobs", JobsTable).show(self.controller.jobs.jobs())
        self.render_busy()

    def _accent_cell(self, key, group):
        """The accent, yellow when another origin has the same one, with "≈" when another's is close."""
        relations = {relation for relation, _ in self.controller.planner.neighbours(key)}
        text = Text(shown(group["accent"]), style="yellow" if "same" in relations else "")
        if "near" in relations:
            text.append(" ≈", style="dim")
        return text

    def _likeness(self, key, group, text):
        """Which other groups sound the same or close, and the accents near this one to tell them apart."""
        planner = self.controller.planner
        neighbours = planner.neighbours(key)
        same = [other["origin"] for relation, other in neighbours if relation == "same"]
        near = [f"{shown(other['accent'])} ({other['origin']})" for relation, other in neighbours if relation == "near"]
        if same:
            text.append("\nSame accent as: ", style="bold yellow")
            text.append(", ".join(same), style="yellow")
        if near:
            text.append("\nClose to: ", style="bold")
            text.append(", ".join(near))
        name = catalog.listed(group["accent"])
        if name is not None:
            text.append("\nSimilar accents (a chooses): ", style="bold")
            used = {k: [o for o in v if o != group["origin"]] for k, v in planner.used_by().items()}
            text.append_text(_close_accents(name, used))
        else:
            text.append("\nNot on the accent list (a chooses one)", style="dim")

    def render_detail(self):
        planner = self.controller.planner
        key = highlighted_key(self.query_one("#groups", DataTable))
        detail = self.query_one("#detail", Static)
        text = Text()
        if key is None:
            text.append("Waiting for the model's plan…" if self.controller.busy() else "No plan yet; press n.")
            members = []
        elif key == UNASSIGNED:
            text.append("Left out of the plan\n", style="bold")
            text.append("These characters get no assigned accent. Press m to place one, or i to ask the model.")
            members = planner.unassigned()
        elif key.startswith(KEPT):
            group = planner.kept_groups()[int(key[len(KEPT):])]
            text.append(shown(group["accent"]) or "no accent", style="bold")
            text.append(f" — {group['origin']}\n")
            text.append("Decided elsewhere, so the model keeps it. Tab to a character and press m to give them "
                        "another accent in this book (or none); saving makes it this book's choice.", style="dim")
            if group["accent"]:
                self._likeness(key, group, text)
            members = group["voice_ids"]
        else:
            group = planner.groups[int(key)]
            text.append(f"{shown(group['accent'])}", style="bold")
            text.append(f" — {group['origin']}\n")
            if planner.continues_series(group):
                text.append("Continues this origin from an earlier book in the series.\n", style="dim")
            carried = planner.carried(int(key))
            if carried:
                text.append(f"{len(carried)} character(s) from earlier books keep this accent from there "
                            "(marked below).\n", style="dim")
            text.append("Why (w): ", style="bold")
            text.append(group.get("why") or "(no reason given)")
            self._likeness(key, group, text)
            members = group["voice_ids"] + carried
        detail.update(text)
        fixed = {voice_id for voice_id, kept in planner.locked.items() if kept["source"] == "inherited"}
        sync_table(self.query_one("#members", DataTable),
                   [(voice_id, (Text(planner.label(voice_id) + " (earlier book)", style="dim")
                                if voice_id in fixed and not (key or "").startswith(KEPT) else planner.label(voice_id),
                                planner.about(voice_id)[:160]))
                    for voice_id in members])

    def on_data_table_row_highlighted(self, event):
        if event.data_table.id == "groups":
            self.render_detail()

    # Helpers ------------------------------------------------------------------

    def _group_index(self):
        key = highlighted_key(self.query_one("#groups", DataTable))
        if key is None or key == UNASSIGNED:
            self.notify("Highlight a group first", severity="warning")
            return None
        if key.startswith(KEPT):
            self.notify("This accent was decided elsewhere; move a character (m) to change theirs",
                        severity="warning")
            return None
        return int(key)

    def _idle(self):
        if self.controller.busy():
            self.notify("Wait for the model to finish", severity="warning")
            return False
        return True

    # Actions ------------------------------------------------------------------

    def action_keys(self):
        self.app.push_screen(KeysScreen(self.BINDINGS, title="Accent keys"))

    def action_switch(self):
        members = self.query_one("#members", DataTable)
        groups = self.query_one("#groups", DataTable)
        (groups if self.focused is members else members).focus()

    def action_instruct(self):
        if not self._idle():
            return

        def submitted(text):
            if text and text.strip():
                self.controller.revise(text)
                self.render_all()
        self.app.push_screen(TextEditScreen(
            "What should change?", "",
            help_text="e.g. \"the imperial court should sound Italian\", \"Marn is from the north, keep him with his uncle\", "
                      "\"no upper-class English\". The model revises the whole plan. Ctrl+S sends · Escape cancels"),
            submitted)

    def action_edit_guidance(self):
        if not self._idle():
            return
        planner = self.controller.planner
        if not planner.legacy:
            from .accent_review import NOTES_GUIDANCE
            self.notify(NOTES_GUIDANCE, timeout=10)
            return
        limit = assignment_limit()

        def check(text):
            if len(text.strip()) > limit:
                raise ValueError(f"At most {limit} characters; this has {len(text.strip())}")

        def saved(text):
            if text is not None:
                error = self.controller.edit(planner.set_guidance, text)
                if error:
                    self.notify(error, severity="error")
                elif planner.dirty:
                    self.controller.log("Guidance changed: s saves it with the plan; the next i or n request uses it.")
                    self.render_all()
        self.app.push_screen(TextEditScreen(
            f"Accent guidance (at most {limit} characters; later books inherit it)", planner.guidance(),
            help_text="Your notes and instructions so far, one per line. Remove what no longer applies or repeats. "
                      "Ctrl+S keeps the edit · Escape cancels", validate=check), saved)

    def action_propose(self):
        if not self._idle():
            return
        self._confirm("Ask the model for a fresh plan? The current plan and your edits are replaced.",
                      self._ask_then_propose)

    def _ask_then_propose(self):
        """Ask for optional instructions, then for a plan; Escape asks for nothing."""
        saved = self.controller.planner.base_notes

        def submitted(text):
            if text is None:
                self.controller.log("No plan was asked for; press n when you want one.")
            else:
                self.controller.propose(text.strip() or None)
            self.render_all()
        self.app.push_screen(TextEditScreen(
            "Instructions for the accent plan (optional)", "",
            help_text="e.g. \"the imperial court should sound Italian\", \"no upper-class English\", "
                      "\"keep the twins together\". Leave it empty for none"
                      + (". The book's saved accent guidance is used too" if saved else "")
                      + ". Ctrl+S asks for the plan · Escape cancels"),
            submitted)

    def action_edit(self, field):
        if not self._idle():
            return
        index = self._group_index()
        if index is None:
            return
        planner = self.controller.planner
        group = planner.groups[index]
        action = {"accent": planner.set_accent, "origin": planner.set_origin, "why": planner.set_why}[field]
        title = {"accent": "Accent (one or two words, e.g. Scottish, Cockney, upper-class English)", "origin": "Origin",
                 "why": "Why this accent fits"}[field]

        def check(text):
            if field == "accent":
                from .accent_assignment import accent_cue
                accent_cue(catalog.canonical(text), planner.terms)

        def saved(text):
            if text is not None:
                error = self.controller.edit(action, index, text)
                if error:
                    self.notify(error, severity="error")
        value = shown(group[field]) if field == "accent" else group[field]
        if field == "accent":
            self._pick_accent(f"Accent for {group['origin']}", group["accent"], saved, check, own_origin=group["origin"])
            return
        self.app.push_screen(TextEditScreen(title, value or "", single_line=field != "why", validate=check), saved)

    def _pick_accent(self, title, current, then, check, *, own_origin=None):
        """The accent list first; its last row (or a filter matching nothing listed) types one instead."""
        picker = AccentPickerScreen(title, current, self.controller.planner.used_by(), own_origin=own_origin)

        def picked(name):
            if name is None:
                return
            if name != TYPE_OWN:
                then(name)
                return
            typed = picker.typed or picker.typed_default
            self.app.push_screen(TextEditScreen(
                title, typed, single_line=True, validate=check,
                help_text="An accent in one or two words, optionally after a strength word (light, broad, heavy). "
                          "Enter saves · Escape cancels"), then)
        self.app.push_screen(picker, picked)

    def action_move(self):
        if not self._idle():
            return
        planner = self.controller.planner
        members = self.query_one("#members", DataTable)
        voice_id = highlighted_key(members) if self.focused is members else None
        if voice_id is None:
            self.app.push_screen(ChoiceScreen("Move which character?",
                                          [(v, planner.label(v)) for v in planner.entries]), self._move_to)
        else:
            self._move_to(voice_id)

    def _move_to(self, voice_id):
        if voice_id is None:
            return
        planner = self.controller.planner
        options = [(index, f"{shown(group['accent'])} — {group['origin']}") for index, group in enumerate(planner.groups)]
        options.append((NEW_GROUP, "A new group…"))
        options.append((NO_ACCENT, "No accent"))

        def chosen(target):
            if target is None:
                return
            if target == NO_ACCENT:
                target = None
            elif target == NEW_GROUP:
                self.app.push_screen(TextEditScreen("New group's origin", "", single_line=True),
                                 lambda origin: origin and self._new_group(voice_id, origin))
                return
            error = self.controller.edit(planner.move, voice_id, target)
            if error:
                self.notify(error, severity="error")
        self.app.push_screen(ChoiceScreen(f"Move {planner.label(voice_id)} to", options), chosen)

    def _new_group(self, voice_id, origin):
        planner = self.controller.planner

        def check(text):
            from .accent_assignment import accent_cue
            accent_cue(catalog.canonical(text), planner.terms)

        def chosen(accent):
            if accent:
                error = self.controller.edit(planner.move, voice_id, (origin, accent))
                if error:
                    self.notify(error, severity="error")
        self._pick_accent(f"Accent for {origin}", "", chosen, check, own_origin=origin)

    def action_save(self):
        if not self._idle():
            return
        planner = self.controller.planner
        if not planner.groups:
            self.notify("There is no plan to save yet", severity="warning")
            return
        self._confirm(f"Save accents for {len(planner.pending)} voice(s)? {planner.changed()} voice(s) change "
                      "accent, and their lines render again on the next render of this book.",
                      self._save, title="Save accents")

    def _save(self):
        """Save the plan; True when it was saved."""
        try:
            self.controller.save()
        except (ValueError, OSError) as error:
            self.controller.log(f"Could not save: {error}", "error")
            self.notify(str(error), severity="error")
            self.render_all()
            return False
        self.render_all()
        return True

    def action_quit_accents(self):
        planner = self.controller.planner
        leave = "quit" if self._on_close is not None else "close the accents"
        if self.controller.busy():
            # Its answer would change the plan: nothing can be saved until it is back.
            ask_unsaved(self.app, "A model request for the accent plan is still running.", leave=leave,
                        discard=self.close)
        elif planner.dirty:
            ask_unsaved(self.app, self._unsaved_summary(), leave=leave, discard=self.close,
                        save=(lambda: self._save() and self.close()) if planner.groups else None)
        else:
            self.close()

    def _unsaved_summary(self):
        planner = self.controller.planner
        return (f"The accent plan has unsaved changes: {planner.changed()} voice(s) change accent "
                "(their lines render again on the next render of this book).")

    def close(self):
        if self._on_close is not None:
            self._on_close()
        else:
            self.dismiss(self.controller.planner.saved)

    def _confirm(self, message, then, *, title="Confirm"):
        self.app.push_screen(ConfirmScreen(message, title=title), lambda yes: yes and then())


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
        planner = self.controller.planner
        if not planner.dirty or self.controller.busy() or not planner.groups:
            # Nothing to save (a running model request carries on and is waited for when quitting).
            self.app.pop_screen()
            return
        # Unsaved changes are never left silently: the cast would go on using the saved accents.
        def save():
            if self.app.screen is self and self._save():
                self.app.pop_screen()

        def discard():
            if self.app.screen is not self:
                return
            self.app.pop_screen()
            self.controller.log("Discarded the unsaved accent plan; the saved accents stay.")
            close = getattr(self.app, "close_accents", None)
            if close is not None:
                close()  # v reads the saved plan again
        ask_unsaved(self.app, self._unsaved_summary(), leave="show the cast", save=save, discard=discard)

    def action_quit_accents(self):
        self.app.action_quit_cast()

    def _save(self):
        if super()._save():
            self._on_saved()
            return True
        return False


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
        self.controller.log(text, "error" if stderr and "rror" in text else "info")

    def action_quit_accents(self):
        self.accent_screen.action_quit_accents()
