"""Flows: every interactive action written once, drawn by any front end (stdlib; WEB_DESIGN.md §3).

A flow is a generator over a Textual-free model. It *yields* questions (``Ask``s) and *returns* how
it ends (an ending). It changes nothing until it returns ``Run``, whose work is the one step that
acts. A driver answers the questions with its own dialogs: ``tui_widgets.run_flow`` with the
terminal's dialogs, ``web/flows.py`` over HTTP, ``line_flow`` with plain prompts.

    def direction(app):
        if (why := app.cannot_edit()):
            return Refused(why)
        text = yield Text("How is this passage spoken?", app.direction(), validate=check_direction)
        return Run(lambda: app.set_direction(text))

Cancelling a question ends the flow (``Cancelled``); a flow never sees a cancel. Every word a
person reads (titles, help, option labels, refusals) comes from the flow, never from a driver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

# Naming actions ----------------------------------------------------------------------------

_ACTION_NAMES = {}


def act(key, screen="cast"):
    """What a sentence calls an action of a ``screen``: its key, or its button's name where the front end has buttons."""
    return _ACTION_NAMES.get(screen, {}).get(key, key)


def name_actions(names, screen="cast"):
    """For the rest of this process, call a screen's keys by these names (a web worker's ``button_names``)."""
    _ACTION_NAMES[screen] = dict(names)


def button_names(flows, more=None):
    """``{key: “label”}`` of a registry's flows, and ``more`` of a front end's own."""
    names = {key: f"“{flow.button or flow.label}”" for flow in flows.values() for key in flow.keys.split(",") if key}
    return {**names, **(more or {})}


# Questions ---------------------------------------------------------------------------------


@dataclass
class Option:
    value: Any
    label: str
    detail: str = ""
    disabled: bool = False


def options(pairs) -> list[Option]:
    """``[(value, label)]`` or ``Option``s as ``Option``s."""
    return [pair if isinstance(pair, Option) else Option(pair[0], pair[1]) for pair in pairs]


class Ask:
    """A question. ``check(answer)`` returns the answer the flow receives, or raises ValueError."""

    kind = "ask"
    title = ""
    help = ""

    def check(self, answer):
        return answer


@dataclass
class Choice(Ask):
    title: str
    choices: list = field(default_factory=list)
    help: str = ""
    filterable: bool = True
    filter: str = ""              # the filter box's words when the list opens
    kind = "choice"

    def __post_init__(self):
        self.choices = options(self.choices)

    def check(self, answer):
        for option in self.choices:
            if option.value == answer and not option.disabled:
                return answer
        raise ValueError("Choose one of the options")


@dataclass
class Multi(Ask):
    """Several options; ``minimum`` of them at least. The answer is the chosen values, in ``order``
    ("marked": as chosen, "options": as listed)."""
    title: str
    choices: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    minimum: int | None = None
    order: str = "marked"
    help: str = ""
    too_few: str | None = None
    kind = "multi"

    def __post_init__(self):
        self.choices = options(self.choices)

    def check(self, answer):
        if not isinstance(answer, list):
            raise ValueError("Choose from the options")
        values = [option.value for option in self.choices if not option.disabled]
        if any(value not in values for value in answer) or len(set(map(repr, answer))) != len(answer):
            raise ValueError("Choose from the options")
        if self.minimum is not None and len(answer) < self.minimum:
            raise ValueError(self.too_few or f"Choose at least {self.minimum}")
        if self.order == "options":
            answer = [value for value in values if value in answer]
        return answer


@dataclass
class Text(Ask):
    title: str
    initial: str = ""
    help: str = ""
    validate: Callable[[str], Any] | None = None
    single_line: bool = False
    limit: int | None = None
    send: str = "Save"   # what sending the text does, for a front end that draws a button
    kind = "text"

    def check(self, answer):
        if not isinstance(answer, str):
            raise ValueError("Type the text")
        if self.single_line:
            answer = " ".join(answer.splitlines())
        if self.limit is not None and len(answer.strip()) > self.limit:
            raise ValueError(f"At most {self.limit} characters")
        if self.validate is not None:
            self.validate(answer)
        return answer


@dataclass
class Confirm(Ask):
    message: str
    title: str = "Confirm"
    yes: str = "Yes"
    no: str = "No"
    danger: bool = False
    kind = "confirm"

    def check(self, answer):
        if answer is not True:
            raise ValueError("Answer yes, or cancel")
        return True


@dataclass
class NewCharacter(Ask):
    """A character the cast lacks: a name and how the voice should sound (``speaker_decisions.SPEAKER_WORDS``)."""
    title: str = ""
    kind = "new_character"

    def check(self, answer):
        if not isinstance(answer, dict):
            raise ValueError("A new character needs a name and a voice description")
        name, description = answer.get("name"), answer.get("description")
        if not isinstance(name, str) or not isinstance(description, str) or not name.strip() or not description.strip():
            raise ValueError("A new character needs a name and a voice description")
        return {"name": name.strip(), "description": description.strip()}


@dataclass
class Speaker(Ask):
    """Who speaks a passage, on the shared speaker screen (``speaker_decisions`` views and answers)."""
    view: dict
    actions: tuple = ("more", "together", "new", "unresolved")
    title: str = "Who speaks this passage?"
    note: str = ""                     # said beside the screen (why a choice is not offered)
    kind = "speaker"

    def check(self, answer):
        from .speaker_decisions import NEW
        if not isinstance(answer, dict):
            raise ValueError("Choose who speaks")
        action = answer.get("action")
        if action in {"more", "unresolved"} and action in self.actions:
            return {"action": action}
        if action == "new" and "new" in self.actions:
            name, description = answer.get("name"), answer.get("description")
            if not isinstance(name, str) or not isinstance(description, str):
                raise ValueError("A new character needs a name and a voice description")
            return {"action": "new", "name": name, "description": description}
        if action == "assign":
            known = {role["role_id"] for role in self.view.get("roles", [])}
            known |= {role_id for role_id in self.view.get("labels", {}) if role_id.startswith(NEW)}
            roles = answer.get("roles")
            if (not isinstance(roles, list) or not roles or not all(isinstance(role, str) and role in known
                                                                     for role in roles)):
                raise ValueError("Choose voices from the list")
            if len(roles) > 1 and "together" not in self.actions:
                raise ValueError("Choose one voice")
            return {"action": "assign", "roles": list(dict.fromkeys(roles))}
        raise ValueError("Choose who speaks")


@dataclass
class Wait(Ask):
    """Slow options: ``compute()`` runs on ``lane`` without holding the model; its result is the answer."""
    compute: Callable[[], Any]
    title: str = ""
    lane: str = "main"
    kind = "wait"


@dataclass
class Play(Ask):
    """Play one audio file; the answer is how it ended ("ended", "stopped", "interrupted")."""
    audio: str
    title: str = ""
    kind = "play"

    def check(self, answer):
        return answer if answer in {"ended", "stopped", "interrupted"} else "stopped"


@dataclass
class Open(Ask):
    """A screen that stays open with actions of its own (``what``: "takes", …); the answer is its result."""
    what: str
    args: dict = field(default_factory=dict)
    title: str = ""
    kind = "open"


# Endings -----------------------------------------------------------------------------------


class Ending:
    pass


@dataclass
class Run(Ending):
    """The one step that changes anything: ``work()`` on ``lane`` ("now" runs it where the flow runs)."""
    work: Callable[[], Any]
    lane: str = "now"
    busy: str = ""                     # what it does while it runs ("Saving your edits")
    starting: str = ""                 # said as it starts ("Saving…")


@dataclass
class Done(Ending):
    notice: str = ""
    detail: str | None = None      # a long text to show (what Drama 3 was sent, …)
    detail_title: str = ""
    value: Any = None              # what the flow chose, for the screen that opened it (a take to use, …)


@dataclass
class Refused(Ending):
    reason: str


@dataclass
class Cancelled(Ending):
    pass


# Running a flow ------------------------------------------------------------------------------


class Flow:
    """One running flow: its generator and the question it is waiting on."""

    def __init__(self, generator):
        self.generator = generator
        self.ask: Ask | None = None
        self.ending: Ending | None = None

    def start(self):
        return self._step(lambda: next(self.generator))

    def answer(self, value):
        """The next question or the ending; ValueError (the same question stays) when ``check`` refuses."""
        if self.ask is None:
            raise ValueError("This flow is not waiting for an answer")
        value = self.ask.check(value)
        return self._step(lambda: self.generator.send(value))

    def cancel(self):
        self.generator.close()
        self.ask, self.ending = None, Cancelled()
        return self.ending

    def _step(self, step):
        try:
            item = step()
        except StopIteration as stop:
            ending = stop.value if stop.value is not None else Done()
            if not isinstance(ending, Ending):
                raise TypeError(f"A flow must return an ending, not {ending!r}")
            self.ask, self.ending = None, ending
            return ending
        if not isinstance(item, Ask):
            raise TypeError(f"A flow must yield a question, not {item!r}")
        self.ask = item
        return item


def begin(flow_function, *args, **kwargs) -> tuple[Flow, Ask | Ending]:
    """Start a flow function (a generator function, or a plain function returning an ending)."""
    result = flow_function(*args, **kwargs)
    if isinstance(result, Ending):
        flow = Flow(iter(()))
        flow.ending = result
        return flow, result
    flow = Flow(result)
    return flow, flow.start()


# The registry --------------------------------------------------------------------------------


@dataclass(frozen=True)
class FlowSpec:
    """One action: its ID, label, keys (Textual key names), what it acts on and its flow."""
    id: str
    label: str
    flow: Callable
    scope: str = "passage"             # passage · chapter · book · take
    keys: str = ""                     # Textual binding keys, e.g. "d,f3"
    help: str = ""
    show: bool = True                  # shown in the terminal's footer
    menu: bool = True                  # offered in a passage's or chapter's menu
    label_for: Callable | None = None  # the label as it reads now (``label_for(model)``), e.g. "Restore this line"
    # Its name for what it would act on (``label_on(model, target)``), or None for the usual one.
    label_on: Callable | None = None
    available: Callable | None = None  # whether a menu offers it now (``available(model)``)
    button: str = ""                   # its name where there is room and no key to know it by (a web page)


def registry(*specs: FlowSpec) -> dict[str, FlowSpec]:
    found = {}
    for spec in specs:
        if spec.id in found:
            raise ValueError(f"Two flows are called {spec.id}")
        found[spec.id] = spec
    return found


def unsaved_options(*, leave="quit", can_save=True, save_note=""):
    """Leaving unsaved work, the same words on every screen: save, discard or stay."""
    return ([("save", f"Save{save_note}, then {leave}")] if can_save else []) + [
        ("discard", f"Discard the changes and {leave}"), ("stay", "Stay")]


def unsaved_choice(summary, *, leave="quit", can_save=True, save_note=""):
    """The question before leaving unsaved work; answers ``"save"``, ``"discard"`` or ``"stay"``."""
    return Choice(summary, unsaved_options(leave=leave, can_save=can_save, save_note=save_note), filterable=False,
                  help=("s saves · " if can_save else "") + "d discards · Enter chooses · Escape stays")


# The line driver -------------------------------------------------------------------------------


def line_flow(flow_function, *args, input_fn=input, print_fn=print, play=None, open_fn=None, **kwargs):
    """Drive a flow with plain prompts (one per question); returns the ending (``Run`` already run)."""
    flow, item = begin(flow_function, *args, **kwargs)
    while isinstance(item, Ask):
        try:
            answer = _line_answer(item, input_fn, print_fn, play, open_fn)
        except EOFError:
            return flow.cancel()
        if answer is _CANCEL:
            return flow.cancel()
        try:
            item = flow.answer(answer)
        except ValueError as error:
            print_fn(str(error))
    if isinstance(item, Run):
        item.work()
    return item


_CANCEL = object()


def _line_answer(ask, input_fn, print_fn, play, open_fn):
    if isinstance(ask, Wait):
        return ask.compute()
    if isinstance(ask, Play):
        return play(ask.audio, ask.title) if play else "stopped"
    if isinstance(ask, Open):
        return open_fn(ask) if open_fn else _CANCEL
    print_fn(ask.title or getattr(ask, "message", ""))
    if ask.help:
        print_fn(ask.help)
    if isinstance(ask, Confirm):
        print_fn(ask.message)
        return True if input_fn(f"{ask.yes}? [y/N] ").strip().lower() in {"y", "yes"} else _CANCEL
    if isinstance(ask, (Choice, Multi)):
        for number, option in enumerate(ask.choices, 1):
            print_fn(f"  {number}. {option.label}")
        typed = input_fn("Number(s), empty cancels: ").replace(",", " ").split()
        if not typed:
            return _CANCEL
        picked = [ask.choices[int(word) - 1].value for word in typed if word.isdigit()
                  and 1 <= int(word) <= len(ask.choices)]
        return picked if isinstance(ask, Multi) else (picked[0] if picked else None)
    if isinstance(ask, Text):
        typed = input_fn(f"[{ask.initial}] ")
        return typed if typed else ask.initial
    return _CANCEL
