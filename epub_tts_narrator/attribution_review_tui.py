"""Full-screen review of ``verify-attribution`` findings.

Opened by ``attribution_verification_command`` inside the run shell
(``tui_support.active_screen_host``) over an
``attribution_manual_review.FindingReview``. The findings list on the left
shows each finding's decision; the story around the selected one scrolls on
the right in each voice's colour with the passage highlighted, above what
the verifier proposes, its evidence and what will be saved. Accept, leave,
choose another speaker (an existing voice, several together, unresolved or
a new character), change the direction or the review flag, then save.
Dismisses with ``"save"`` or ``"leave"``; nothing is published here.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from . import finding_flows
from .finding_flows import STATUS, finding_detail, finding_view, heading, speakers_of
from .review_tui_model import role_styles
from .speaker_tui import StoryPane, speaker_names, speaker_styles
from .tui_widgets import BASE_CSS, Dialog, flow_bindings, run_flow


MARK_STYLES = {"undecided": "dim", "accept": "green", "leave": "red", "edit": "yellow", "new": "magenta"}


class FindingsScreen(Dialog):
    """Decide each attribution finding, then save or leave."""

    DEFAULT_CSS = BASE_CSS + """
    FindingsScreen #review-frame { width: 100%; height: 100%; background: $surface; padding: 0 1; }
    FindingsScreen #review-heading { text-style: bold; height: auto; }
    FindingsScreen #review-body { height: 1fr; }
    FindingsScreen #review-list { width: 2fr; min-width: 34; }
    FindingsScreen #review-right { width: 3fr; padding-left: 1; }
    FindingsScreen #review-story { height: 1fr; }
    FindingsScreen #review-detail { height: auto; max-height: 14; border: round $primary-background; padding: 0 1; }
    FindingsScreen #review-help { color: $text-muted; height: auto; }
    """
    BINDINGS = [
        *flow_bindings(finding_flows.FLOWS, priority=("accept",)),
        Binding("pageup", "scroll_story(-1)", show=False), Binding("pagedown", "scroll_story(1)", show=False),
        Binding("c", "center", "Back to the passage", show=False),
    ]

    def __init__(self, review, *, book=""):
        super().__init__()
        self.review, self.book = review, book
        self.error = ""

    def compose(self) -> ComposeResult:
        with Vertical(id="review-frame"):
            yield Static(id="review-heading")
            with Horizontal(id="review-body"):
                yield OptionList(*self._options(), id="review-list")
                with Vertical(id="review-right"):
                    yield StoryPane(id="review-story")
                    yield Static(id="review-detail")
            yield Static(Text("↑↓ finding · Enter/A accept · L leave as saved · S another speaker · N new character · "
                              "D direction · V review flag · U undo · Y accept the rest · W save · Q quit · "
                              "PgUp/PgDn scroll · C back to the passage"), id="review-help")

    def _options(self):
        review, options = self.review, []
        styles = role_styles(review.roles)
        for index, finding in enumerate(review.found):
            status = review.status(index)
            label = Text()
            label.append(f"{finding_flows.MARKS[status]} ", style=f"bold {MARK_STYLES[status]}")
            label.append(f"{index + 1}. ")
            if finding["review_only"]:
                label.append("needs review", style="yellow")
            else:
                segment_id = review.segment_id(index)
                label.append_text(self._voices(review.originals[segment_id], styles))
                label.append(" → ")
                label.append_text(self._voices(review.proposals[segment_id], styles))
            label.append("\n   " + finding["text"][:70], style="dim")
            options.append(Option(label, id=str(index)))
        return options

    @property
    def index(self):
        menu = self.query_one("#review-list", OptionList)
        return menu.highlighted if menu.highlighted is not None else 0

    def on_mount(self):
        menu = self.query_one("#review-list", OptionList)
        menu.focus()
        if menu.option_count:
            menu.highlighted = 0
        self.refresh_finding()

    def on_option_list_option_highlighted(self, event):
        self.error = ""
        self.refresh_finding()

    def view(self, index):
        return finding_view(self.review, index)

    def refresh_finding(self):
        review = self.review
        self.query_one("#review-heading", Static).update(Text(heading(review, self.book)))
        if not review.found:
            return
        index = self.index
        view = self.view(index)
        styles = speaker_styles(view)
        self.query_one(StoryPane).show(view, styles)
        shown = finding_detail(review, index)
        names = lambda role_ids: speaker_names(role_ids, review.names, styles)  # noqa: E731
        detail = Text()
        detail.append(f"Finding {shown['number']} of {shown['total']} · chapter {shown['chapter']}\n", style="bold")
        detail.append("Saved: ")
        detail.append_text(names(shown["saved"]))
        detail.append("   Verification proposes: ")
        if shown["review_only"]:
            detail.append("a review flag", style="yellow")
        else:
            detail.append_text(names(shown["proposed"]))
        detail.append("\n")
        for quote in shown["evidence"]:
            detail.append(f"Evidence: “{quote}”\n", style="dim")
        status = shown["status"]
        detail.append(f"{shown['mark']} Decision: {STATUS[status]}", style=f"bold {MARK_STYLES[status]}")
        if status != "undecided":
            detail.append(" — will save ")
            if shown["new"]:
                detail.append(f"{shown['new']['name']} (new: {shown['new']['description']})", style="bold magenta")
            else:
                detail.append_text(names(shown["will_save"]))
        detail.append(f"\nDirection: {shown['direction'] or '(none)'}   Review flag: "
                      f"{'yes' if shown['review_flag'] else 'no'}")
        if self.error:
            detail.append(f"\n{self.error}", style="bold red")
        self.query_one("#review-detail", Static).update(detail)

    def _voices(self, segment, styles):
        return speaker_names(speakers_of(segment), self.review.names, styles)

    def _refresh_list(self, advance=False):
        menu = self.query_one("#review-list", OptionList)
        index = self.index
        menu.clear_options()
        menu.add_options(self._options())
        menu.highlighted = min(index + (1 if advance else 0), menu.option_count - 1)
        self.refresh_finding()

    def action_flow(self, flow_id):
        """Run one of ``finding_flows.FLOWS`` on the highlighted finding."""
        index = self.index if self.review.found else 0

        def report(text, severity):
            if severity == "warning":
                self.error = text
                self.refresh_finding()

        def ended(ending, result):
            from .ui_flows import Done, Run
            if isinstance(ending, Done) and ending.value in {"save", "leave"}:
                self.dismiss(ending.value)
            elif isinstance(ending, Run):
                self.error = ""
                self._refresh_list(advance=flow_id in finding_flows.ADVANCE)

        def guarded(review, index):
            # A refused change (a speaker the review cannot take) is said under the finding.
            import inspect
            from .ui_flows import Run
            made = finding_flows.FLOWS[flow_id].flow(review, index)
            ending = (yield from made) if inspect.isgenerator(made) else made
            if isinstance(ending, Run):
                work = ending.work

                def attempt():
                    try:
                        return work()
                    except ValueError as error:
                        self.error = str(error)
                        return error
                return Run(attempt)
            return ending

        def done(ending, result):
            if isinstance(result, ValueError):
                self.refresh_finding()
                return
            ended(ending, result)
        run_flow(self.app, guarded, self.review, index, log=report, on_end=done)

    def action_scroll_story(self, direction):
        self.query_one(StoryPane).page(direction)

    def action_center(self):
        self.query_one(StoryPane).center()
