"""Full-screen speaker chooser for passages automatic assignment could not settle.

Opened by ``speaker_decisions.prompt_speaker_decisions`` inside the run shell
(``tui_support.active_screen_host``). It shows a ``passage_view``: the story
around the passage scrolls on the left, every voice in its own colour (the
colours ``review-ui`` uses), and the passage itself highlighted in the middle;
the menu on the right lists the likely speakers with their reasons, then
the groups heard together earlier in the chapter (``view["groups"]``, one
choice each), then every voice, then the other choices, including Back (``B``) to the previous
passage when the view has one, to change an answer given by mistake. It
dismisses with the answer ``prompt_speaker_decisions`` expects; nothing here
changes the book.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from .review_tui_model import JOINER, NARRATION_STYLE, UNASSIGNED, UNASSIGNED_STYLE, role_styles
from .tui_support import matches
from .tui_widgets import BASE_CSS, Dialog, FilterBox, MultiChoiceScreen, first_enabled


TARGET_STYLE = "bold black on yellow"


def speaker_styles(view):
    """Rich styles by role ID, as every review screen colours speakers (``review_tui_model.role_styles``)."""
    return role_styles(view["roles"], view.get("main_narrator"))


def speaker_names(role_ids, names, styles, *, piece=None):
    """Speakers as every review screen writes them: each name bold in its voice's style, several joined by
    ``JOINER``, none ``UNASSIGNED``. ``piece(name, style)`` makes one name's text (a search's matches marked)."""
    piece = piece or (lambda name, style: Text(name, style=style))
    if not role_ids:
        return piece(UNASSIGNED, UNASSIGNED_STYLE)
    text = Text()
    for number, role_id in enumerate(role_ids):
        if number:
            text.append(JOINER)
        text.append_text(piece(names.get(role_id, role_id), ("bold " + styles.get(role_id, "")).strip()))
    return text


def paragraph_text(paragraph, view, styles):
    """One paragraph as styled text: a character's short name where their speech starts, the passage highlighted.

    Narration is italic and unlabelled; unassigned text is marked as such.
    """
    names, kinds = view.get("names") or view["labels"], {role["role_id"]: role["kind"] for role in view["roles"]}
    text, previous = Text(), None
    for run in paragraph["runs"]:
        speakers = tuple(run["speakers"])
        body = run["text"]
        lead = body[:len(body) - len(body.lstrip())]
        if run["target"]:
            text.append(lead)
            text.append(" ▶ ", style="reverse bold yellow")
            text.append(body.strip(), style=TARGET_STYLE)
            text.append(body[len(body.rstrip()):])
            previous = None
            continue
        style = (styles.get(speakers[0], "") if len(speakers) == 1 else
                 "bold " + styles.get(speakers[0], "") if speakers else UNASSIGNED_STYLE)
        text.append(lead)
        narration = len(speakers) == 1 and kinds.get(speakers[0]) == "narration"
        if speakers != previous and not narration:
            name = JOINER.join(names.get(role_id, role_id) for role_id in speakers) or UNASSIGNED
            text.append(f"{name} ", style=f"{style} reverse" if style else "reverse")
            text.append(" ")
        previous = speakers
        text.append(body.lstrip(), style=style)
    return text


class StoryPane(VerticalScroll):
    """The story around a passage: its paragraphs with speakers coloured, the passage marked and centred.

    Shared by the speaker screen and verify-attribution's findings: ``show``
    draws another passage's view (updating the paragraphs in place when their
    number is unchanged), ``center`` brings the passage back after scrolling,
    ``page`` scrolls a page either way.
    """

    DEFAULT_CSS = """
    StoryPane { border: round $primary-background; padding: 0 1; }
    StoryPane Static { margin-bottom: 1; }
    """

    def __init__(self, view=None, styles=None, **kwargs):
        super().__init__(**kwargs)
        self.view, self.voice_styles = view, styles

    def compose(self) -> ComposeResult:
        if self.view is not None:
            yield from (Static(text) for text in self._texts())

    def _texts(self):
        view = self.view
        return [paragraph_text(paragraph, view, self.voice_styles) for paragraph in view["paragraphs"]]

    def on_mount(self):
        self.call_after_refresh(self.center)

    def show(self, view, styles):
        self.view, self.voice_styles = view, styles
        texts, shown = self._texts(), list(self.query(Static))
        if len(shown) == len(texts):
            for widget, text in zip(shown, texts):
                widget.update(text)
        else:
            self.remove_children()
            self.mount_all([Static(text) for text in texts])
        self.call_after_refresh(self.center)

    def center(self):
        shown = list(self.query(Static))
        if self.view is not None and 0 <= self.view["target"] < len(shown):
            self.scroll_to_center(shown[self.view["target"]], animate=False)

    def page(self, direction):
        self.scroll_page_down(animate=False) if direction > 0 else self.scroll_page_up(animate=False)


class NewVoiceScreen(Dialog):
    """Name and voice description for a character the cast lacks; Escape goes back."""

    DEFAULT_CSS = BASE_CSS + """
    NewVoiceScreen .dialog { width: 80%; height: auto; }
    NewVoiceScreen Input { margin-bottom: 1; }
    """
    BINDINGS = [Binding("escape", "cancel", "Back", priority=True)]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("New character", classes="dialog-title")
            yield Static("It joins this book's cast and carries into later books in the series.")
            yield Input(placeholder="Name", id="new-name")
            yield Input(placeholder="How the voice should sound", id="new-description")
            yield Static(Text("Enter moves on, then saves · Escape goes back"), classes="dialog-help")

    def on_mount(self):
        self.query_one("#new-name", Input).focus()

    def on_input_submitted(self, event):
        name = self.query_one("#new-name", Input).value.strip()
        description = self.query_one("#new-description", Input).value.strip()
        if event.input.id == "new-name" or not description:
            self.query_one("#new-description" if name else "#new-name", Input).focus()
            return
        if name:
            self.dismiss({"action": "new", "name": name, "description": description})

    def action_cancel(self):
        self.dismiss(None)


class TogetherScreen(MultiChoiceScreen):
    """Several characters saying the same words at once: the shared marking dialog, two or more.

    Voices heard most recently before the passage come first (``since``); marks
    are kept while the filter hides a voice.
    """

    def __init__(self, view):
        speakers = sorted((role for role in view["roles"] if role["kind"] == "dialogue"),
                          key=lambda role: (role.get("since") is None, role.get("since") or 0))
        super().__init__("Who says these words together?", [(role["role_id"], role["label"]) for role in speakers],
                         minimum=2, too_few="Mark at least two speakers, or go back and choose one.",
                         help_text="Type to filter · Space marks a speaker · Enter confirms two or more · "
                                   "Escape goes back")

    def finish(self, values):
        self.dismiss({"action": "assign", "roles": values})


ACTIONS = {"more": "Show more of the story around it", "together": "Several speak these words together…",
           "new": "New character…",
           "unresolved": "Leave the speaker unresolved", "skip": "Skip this passage for now",
           "stop": "Save and stop"}


class SpeakerScreen(Dialog):
    """Choose who speaks one passage.

    ``actions`` lists the other choices offered (default: together, new,
    skip, stop). With ``back=True`` (choosing a speaker inside another
    review) Escape returns ``None`` instead of stopping, and ``unresolved``
    dismisses with ``{"action": "unresolved"}``.
    """

    DEFAULT_CSS = BASE_CSS + """
    SpeakerScreen { align: center middle; }
    SpeakerScreen #speaker-frame { width: 100%; height: 100%; background: $surface; padding: 0 1; }
    SpeakerScreen #speaker-heading { text-style: bold; height: auto; }
    SpeakerScreen #speaker-body { height: 1fr; }
    SpeakerScreen #speaker-story { width: 3fr; }
    SpeakerScreen #speaker-side { width: 2fr; min-width: 36; padding-left: 1; }
    SpeakerScreen #speaker-filter { margin-bottom: 1; }
    SpeakerScreen #speaker-menu { height: 1fr; }
    SpeakerScreen #speaker-error { color: $error; height: auto; }
    SpeakerScreen #speaker-help { color: $text-muted; height: auto; }
    SpeakerScreen #speaker-later { color: $text-muted; height: auto; }
    """
    BINDINGS = [
        Binding("escape", "leave", "Save and stop", priority=True),
        Binding("slash", "filter", "Filter voices"),
        Binding("pageup", "scroll_story(-1)", "Scroll story up", show=False),
        Binding("pagedown", "scroll_story(1)", "Scroll story down", show=False),
        Binding("c", "center", "Back to the passage", show=False),
        Binding("t", "together", "Together"), Binding("n", "new", "New character"),
        Binding("s", "skip", "Skip"), Binding("q", "stop", "Save and stop"), Binding("u", "unresolved", "Unresolved"),
        Binding("b", "previous", "Previous passage"), Binding("m", "more", "More context"),
        *[Binding(str(number), f"suggestion({number})", show=False) for number in range(1, 10)],
    ]

    def __init__(self, view, *, actions=("more", "together", "new", "skip", "stop"), back=False, title=None):
        super().__init__()
        self.view = view
        self.voice_styles = speaker_styles(view)
        self.actions, self.back, self.title_text = tuple(actions), back, title

    def compose(self) -> ComposeResult:
        view = self.view
        with Vertical(id="speaker-frame"):
            yield Static(Text(self.title_text or f"Passage {view['number']} of {view['total']} · {view['book']} · "
                              f"{view['chapter']} · {view['characters']} characters"), id="speaker-heading")
            with Horizontal(id="speaker-body"):
                yield StoryPane(view, self.voice_styles, id="speaker-story")
                with Vertical(id="speaker-side"):
                    yield FilterBox(placeholder="/ to filter voices", id="speaker-filter", target="#speaker-menu")
                    yield OptionList(*self._options(""), id="speaker-menu")
                    yield Static(Text(view.get("error") or ""), id="speaker-error")
            keys = {"more": "M more context", "together": "T together", "new": "N new character", "skip": "S skip",
                    "stop": "Q or Escape save and stop", "unresolved": "U unresolved"}
            previous = view.get("previous")
            yield Static(Text(" · ".join(["↑↓ choose", "Enter assigns", "1–9 a likely speaker", "/ filter",
                                          *(keys[action] for action in self.actions),
                                          *([f"B back to passage {previous['number']}"] if previous else []),
                                          *(["Escape goes back"] if self.back else []),
                                          "PgUp/PgDn scroll", "C back to the passage"])), id="speaker-help")
            if view.get("later"):
                yield Static(Text("Chose a speaker by mistake? B goes back while choosing; after this run: "
                                  + view["later"] + "."), id="speaker-later")

    def _options(self, text):
        """Menu entries: likely speakers (numbered), groups heard earlier, every voice, then the other choices."""
        words = text.split()

        def fits(label):
            return matches(text, label)

        options, suggested = [], set()
        together_first = bool(self.view.get("together_first"))
        if together_first:
            self._group_options(options, words, fits)
        likely = [row for row in self.view["suggestions"] if fits(row["label"])]
        if likely and not words:
            options.append(Option(Text("Likely speakers", style="bold"), disabled=True))
        for number, row in enumerate(self.view["suggestions"], 1):
            suggested.add(row["role_id"])
            if not fits(row["label"]):
                continue
            label = Text(f"{number}. ")
            label.append_text(self._voice_label(row["role_id"], row["label"]))
            if number == 1 and not together_first:
                label.append("  best guess", style="dim")
            if row["reason"]:
                label.append("\n   " + row["reason"], style="dim")
            options.append(Option(label, id=f"role:{row['role_id']}"))
        if not together_first:
            self._group_options(options, words, fits)
        # Every other voice, the ones heard most recently before the passage first (``since``).
        others = sorted((role for role in self.view["roles"] if role["role_id"] not in suggested
                         and fits(role["label"])),
                        key=lambda role: (role.get("since") is None, role.get("since") or 0))
        if others and not words:
            options.append(Option(Text("All voices, most recently heard first", style="bold"), disabled=True))
        for role in others:
            label = self._voice_label(role["role_id"], role["label"])
            since = role.get("since")
            if since is not None:
                label.append("  this paragraph" if since == 0
                             else f"  {since} paragraph{'s' if since != 1 else ''} back", style="dim")
            options.append(Option(label, id=f"role:{role['role_id']}"))
        if not words:
            options.append(Option(Text("Other choices", style="bold"), disabled=True))
            for key in self.actions:
                options.append(Option(Text(ACTIONS[key]), id=f"action:{key}"))
            previous = self.view.get("previous")
            if previous:
                label = Text(f"Back to passage {previous['number']} — change its answer ({previous['answer']})")
                if previous.get("text"):
                    label.append("\n   " + previous["text"], style="dim")
                options.append(Option(label, id="action:previous"))
        return options

    def _group_options(self, options, words, fits):
        """Groups offered together (``offered_groups``), nearest first: one choice assigns them all. First, with
        the best guess, when the line's tag says several speak."""
        first = bool(self.view.get("together_first"))
        groups = [(index, group) for index, group in enumerate(self.view.get("groups") or [])
                  if fits(group["label"])]
        if groups and not words:
            read = any(group.get("read") for _, group in groups)
            options.append(Option(Text("The scene reads as several saying it together" if read
                                       else "The tag says several speak — together" if first
                                       else "Heard together earlier in this chapter", style="bold"), disabled=True))
        for position_in_list, (index, group) in enumerate(groups):
            label = Text()
            for position, role_id in enumerate(group["roles"]):
                if position:
                    label.append(" & ")
                label.append_text(self._voice_label(role_id, (self.view.get("names") or {}).get(role_id, role_id)))
            since = group["since"]
            label.append("  together, " + ("as the scene reads" if group.get("read") else "named in its tag" if group.get("named")
                                           else "this paragraph" if since == 0
                                           else f"{since} paragraph{'s' if since != 1 else ''} back"), style="dim")
            if first and position_in_list == 0:
                label.append("  best guess", style="dim")
            options.append(Option(label, id=f"group:{index}"))

    def _voice_label(self, role_id, label):
        """The short name in the voice's colour; the rest of a disambiguated label dimmed after it."""
        name = (self.view.get("names") or {}).get(role_id, label)
        text = Text()
        text.append(name, style="bold " + self.voice_styles.get(role_id, ""))  # A span: the list's own style keeps it.
        rest = label[len(name):].lstrip(" —") if label.startswith(name) else ""
        if rest:
            text.append(" — " + rest, style="dim")
        return text

    def on_mount(self):
        menu = self.query_one("#speaker-menu", OptionList)
        menu.focus()
        first = first_enabled(menu)
        if first is not None:
            menu.highlighted = first

    def action_center(self):
        self.query_one(StoryPane).center()

    def action_scroll_story(self, direction):
        self.query_one(StoryPane).page(direction)

    def action_filter(self):
        self.query_one("#speaker-filter", Input).focus()

    def on_input_changed(self, event):
        menu = self.query_one("#speaker-menu", OptionList)
        menu.clear_options()
        menu.add_options(self._options(event.value))
        first = first_enabled(menu)
        if first is not None:
            menu.highlighted = first

    def on_input_submitted(self, event):
        menu = self.query_one("#speaker-menu", OptionList)
        if menu.highlighted is not None:
            self._choose(menu.get_option_at_index(menu.highlighted).id)
        else:
            menu.focus()

    def check_action(self, action, parameters):
        # Letters and digits are shortcuts only while the menu, not the filter box, has focus.
        if isinstance(self.focused, Input) and action in {"together", "new", "skip", "stop", "suggestion", "filter",
                                                           "center", "unresolved", "previous", "more"}:
            return False
        if action == "previous" and not self.view.get("previous"):
            return False
        if action in ACTIONS and action not in self.actions:
            return False
        return True

    def on_option_list_option_selected(self, event):
        self._choose(event.option.id)

    def _choose(self, identifier):
        if not identifier:
            return
        kind, _, value = identifier.partition(":")
        if kind == "role":
            self.dismiss({"action": "assign", "roles": [value]})
        elif kind == "group":
            self.dismiss({"action": "assign", "roles": list(self.view["groups"][int(value)]["roles"])})
        else:
            getattr(self, f"action_{value}")()

    def action_suggestion(self, number):
        suggestions = self.view["suggestions"]
        if 1 <= number <= len(suggestions):
            self.dismiss({"action": "assign", "roles": [suggestions[number - 1]["role_id"]]})

    def action_together(self):
        self.app.push_screen(TogetherScreen(self.view), self._answered)

    def action_new(self):
        self.app.push_screen(NewVoiceScreen(), self._answered)

    def _answered(self, answer):
        if answer is not None:
            self.dismiss(answer)

    def action_skip(self):
        self.dismiss({"action": "skip"})

    def action_more(self):
        """Ask for the passage again with more of the story on each side."""
        self.dismiss({"action": "more"})

    def action_stop(self):
        self.dismiss({"action": "stop"})

    def action_unresolved(self):
        self.dismiss({"action": "unresolved"})

    def action_previous(self):
        """Back to the previous passage: its answer is cleared and it is asked again."""
        if self.view.get("previous"):
            self.dismiss({"action": "back"})

    def action_leave(self):
        """Escape: out of the filter box first, else back (inside a review) or save and stop."""
        if isinstance(self.focused, Input):
            self.query_one("#speaker-menu", OptionList).focus()
        elif self.back:
            self.dismiss(None)
        else:
            self.action_stop()
