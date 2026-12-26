"""``notes BOOK``'s actions as flows, for every front end (stdlib; ``SERIES_NOTES.md`` §6).

``NotesModel`` is the notes in effect for one book (``series_notes.in_effect``); every flow
asks its questions (``ui_flows``) and ends in ``Run``, whose work is the one saving change.
The terminal's ``notes_tui.NotesApp`` runs them with its dialogs, the web's notes job with
its own. After a change, the screen offers ``check_after`` (whether paragraph checks made
under other notes run again) unless the person already declined it this session.

A flow's ``target`` is ``{"note": ID}``: the note the list has highlighted, or none.
"""

from __future__ import annotations

from . import series_notes
from .ui_flows import Choice, Confirm, Done, FlowSpec, Multi, Refused, Run, Text, act, registry

TOPIC_OPTIONS = [(topic, f"{topic}: {about}") for topic, about in series_notes.TOPICS.items()]
SCOPE_OPTIONS = [("series", "This book and later books"), ("book", "This book only")]
TEXT_HELP = "Plain words; at most 1,000 characters, never cut. Ctrl+S keeps it · Escape cancels"
EMPTY = ("No series notes are in effect for this book.\n\n{a} writes one: knowledge about the series the text "
         "alone does not settle, such as who reads system messages or how a group sounds.")
MOVING = "Sorting the notes saved before series notes"
QUIT_NOW = ("Quit now ends at once: notes not yet sorted stay where they were ({m} sorts them later); every note already "
            "saved stays.")


def worded(text):
    """``EMPTY`` or ``QUIT_NOW`` with its actions named as this front end names them."""
    return text.format(a=act("a", "notes"), m=act("m", "notes"))


class Failed(str):
    """A change refused: its reason, said instead of saving."""


class NotesModel:
    """The notes in effect for one book, and what the screen remembers while it is open."""

    def __init__(self, directory, *, config=None, client_factory=None):
        self.directory = directory
        self.config, self.client_factory = config, client_factory
        self.book = series_notes.series_books(directory)[-1]
        self.notes = []
        self.moving = False
        self.declined = False            # the person said no to checking again after a change; c still asks
        self.ask_line = None             # ask_line(prompt) -> answer, for m's questions (None: standard input)
        self.output = print              # m's lines
        self.reload()

    def reload(self):
        self.notes = series_notes.in_effect(self.directory, retired_here=True)
        return self.notes

    def note(self, note_id):
        return next((note for note in self.notes if note["id"] == note_id), None)

    def rows(self):
        """``[(note ID, cells, retired)]`` as the list shows them."""
        return [(note["id"], series_notes.row(note, self.notes), "retired" in note) for note in self.notes]

    def detail(self, note_id):
        note = self.note(note_id)
        return series_notes.detail(note, self.notes) if note else worded(EMPTY)

    def opening_notices(self):
        """What the screen says on opening: old notes waiting to be sorted, review notes in the configuration."""
        from .old_notes import config_notes, describe, pending
        notices = []
        old = pending(self.directory, include_declined=True)
        if old:
            notices.append("Saved before series notes: " + describe(old) + ". m sorts them into series notes.")
        if config_notes(self.config):
            notices.append("Your configuration also has review notes for every series ("
                           + ", ".join(dict.fromkeys(name for name, _ in config_notes(self.config)))
                           + "); add the ones about this series here and remove them there.")
        return notices

    def apply(self, change):
        """One saving change; the note to keep highlighted (its ID) when it names one, or ``Failed`` with the
        reason the change was refused (nothing saved)."""
        try:
            result = change()
        except ValueError as error:
            return Failed(str(error))
        self.reload()
        return result if isinstance(result, str) else None

    def offers_check(self):
        """Whether a change should be followed by ``check_after`` (the person has not declined it)."""
        return not self.declined and bool(series_notes.impact(self.directory))

    def busy(self):
        return [MOVING] if self.moving else []

    def move_old(self, items):
        """Sort the notes saved before series notes (``old_notes.move``); its line questions go to ``ask_line``.
        Returns what to say when it fails, else None."""
        from .old_notes import move
        ask = self.ask_line or input

        def asked(prompt):
            answer = ask(prompt)
            if answer is None:
                raise EOFError
            return answer
        self.moving = True
        try:
            move(items, self.config, self.client_factory, lambda message: None, input_fn=asked,
                 output=lambda line: self.output(line))
        except ValueError as error:
            return str(error)
        except EOFError:
            return None  # The question was cancelled, or the screen closed while it was asked.
        finally:
            self.moving = False
            self.reload()
        return None


# Questions shared by several flows ---------------------------------------------------------------

def _text(title, value="", help_text=""):
    return Text(title, value, help=help_text or TEXT_HELP, validate=series_notes.check_text)


def _topics(selected):
    return Multi("Which steps does this note concern? (Space marks several)", TOPIC_OPTIONS, selected=list(selected),
                 minimum=1, too_few="A note needs at least one topic")


def _scope(current="series"):
    return Choice("Which books does it apply to?", sorted(SCOPE_OPTIONS, key=lambda option: option[0] != current),
                  filterable=False)


def _where(note):
    owner = note["book"]["title"]
    return Choice("Where does this change belong?", [
        ("here", f"From this book on ({owner} and the books before this one keep the note as it is)"),
        ("origin", f"In {owner}, where it was written (every book from there on, this one included)"),
    ], filterable=False)


def _current(model, target, *, active=True):
    """The highlighted note, or the refusal that says why there is none to change."""
    note = model.note((target or {}).get("note"))
    if note is None:
        return None, Refused(f"No note is highlighted; {act('a', 'notes')} adds one")
    if active and "retired" in note:
        return None, Refused("This note is retired here; r restores it first")
    return note, None


def _change(model, change, *, keep=None):
    return Run(lambda: model.apply(change) or keep)


def changed(flow_id, result):
    """Whether a flow's ending saved a change (so ``check_after`` is offered), and what to say about it."""
    if isinstance(result, Failed):
        return False, str(result), "error"
    if flow_id in {"check_again", "check_after"}:
        return False, result if isinstance(result, str) else "", "info"
    if flow_id == "move_old":
        return True, result or "", "error"
    return True, "", "info"


# The flows -------------------------------------------------------------------------------------

def add(model, target=None):
    text = yield _text("New note")
    topics = yield _topics([])
    scope = yield _scope()
    return _change(model, lambda: series_notes.add(model.directory, text.strip(), topics, scope))


def edit(model, target=None):
    note, refused = _current(model, target)
    if refused:
        return refused
    directory = model.directory
    if note["own"]:
        text = yield _text("Edit note", note["text"])
        return _change(model, lambda: series_notes.edit(directory, note["id"], text=text.strip()), keep=note["id"])
    answer = yield _where(note)
    if answer == "origin":
        text = yield _text(f"Edit note (in {note['book']['title']})", note["text"])
        return _change(model, lambda: series_notes.edit(directory, note["id"], text=text.strip()), keep=note["id"])
    text = yield _text("Edit note (from this book on)", note["text"])
    return _change(model, lambda: series_notes.replace_from_here(directory, note["id"], text.strip(), note["topics"],
                                                                 note["scope"]))


def topics(model, target=None):
    note, refused = _current(model, target)
    if refused:
        return refused
    directory = model.directory
    answer = "origin" if note["own"] else (yield _where(note))
    chosen = yield _topics(note["topics"])
    if answer == "here":
        return _change(model, lambda: series_notes.replace_from_here(directory, note["id"], note["text"], chosen,
                                                                     note["scope"]))
    return _change(model, lambda: series_notes.edit(directory, note["id"], topics=chosen), keep=note["id"])


def scope(model, target=None):
    note, refused = _current(model, target)
    if refused:
        return refused
    directory = model.directory
    if note["own"]:
        chosen = yield _scope(note["scope"])
        return _change(model, lambda: series_notes.edit(directory, note["id"], scope=chosen), keep=note["id"])
    owner = note["book"]["title"]
    answer = yield Choice("This note was written in an earlier book", [
        ("retire", "Stop it from this book on (earlier books keep it)"),
        ("origin", f"Make it apply to {owner} only (every later book stops using it)"),
    ], filterable=False)
    if answer == "retire":
        return (yield from _retire(model, note))
    return _change(model, lambda: series_notes.edit(directory, note["id"], scope="book"))


def narrow(model, target=None):
    note, refused = _current(model, target)
    if refused:
        return refused
    text = yield _text("Narrowing note (both stay in effect, listed together)", "",
                       f"Refines: {note['text'].splitlines()[0][:100]}. Ctrl+S keeps it · Escape cancels")
    chosen = yield _topics(note["topics"])
    where = yield _scope()
    return _change(model, lambda: series_notes.add(model.directory, text.strip(), chosen, where, narrows=note["id"]))


def _retire(model, note):
    reason = yield Text("Why does this note stop here? (optional)", "", single_line=True,
                        help="Earlier books keep it. Enter keeps it · Escape cancels",
                        validate=lambda text: series_notes.check_text(text, label="A reason", limit=series_notes.MAX_REASON,
                                                                     allow_empty=True))
    return _change(model, lambda: series_notes.retire(model.directory, note["id"], reason.strip()), keep=note["id"])


def retire(model, target=None):
    note, refused = _current(model, target, active=False)
    if refused:
        return refused
    if "retired" in note:
        yield Confirm("Use this note in this book and later ones again?", title="Restore")
        return _change(model, lambda: series_notes.restore(model.directory, note["id"]), keep=note["id"])
    if note["own"]:
        later = " and every later book" if note["scope"] == "series" else ""
        yield Confirm(f"Remove this note? This book{later} stop using it.", title="Remove note", yes="Remove",
                      danger=True)
        return _change(model, lambda: series_notes.remove(model.directory, note["id"]))
    return (yield from _retire(model, note))


def retire_label(model, target=None):
    note = model.note((target or {}).get("note"))
    if note is None:
        return "Retire/Remove"
    return "Restore" if "retired" in note else "Remove" if note["own"] else "Retire"


def check_again(model, target=None, *, after_change=False):
    """Ask whether paragraph checks made under other notes run again on each book's next analyze."""
    found = series_notes.impact(model.directory)
    if not found:
        if after_change:
            return Done()
        return Done(notice="Every check of this book and later ones already used the notes now in effect")
    if after_change:
        model.declined = True  # a no (which cancels) is remembered for the rest of the session; c still asks
    yield Confirm("Checks made under other notes: " + series_notes.describe_impact(found) + ".\n\nCheck them again "
                  "under the notes now in effect, on each book's next analyze? Without it, only paragraphs not yet "
                  f"checked use them ({act('c', 'notes')} asks again later).", title="Check again", yes="Check again")
    if after_change:
        model.declined = False

    def mark():
        series_notes.mark_impact(found)
        return "The next analyze of each book checks them again under these notes"
    return Run(mark)


def check_after(model, target=None):
    """``check_again`` after a change: a no is remembered for the rest of the session."""
    return (yield from check_again(model, target, after_change=True))


def move_old(model, target=None):
    from .old_notes import pending
    if model.moving:
        return Refused(MOVING + " already")
    items = pending(model.directory, include_declined=True)
    if not items:
        return Refused("No notes saved before series notes are waiting to be moved")
    if model.config is None or model.client_factory is None or not model.config["provider"]["model"]:
        return Refused("Sorting old notes needs provider.model in epub-tts-narrator.toml (or --config)")
    return Run(lambda: model.move_old(items), lane="ask", busy=MOVING)


FLOWS = registry(
    FlowSpec("add", "Add", add, button="Write a note", scope="book", keys="a", help="Write a new note"),
    FlowSpec("edit", "Edit", edit, scope="note", keys="e", help="Change the highlighted note's words"),
    FlowSpec("topics", "Topics", topics, scope="note", keys="t", help="Change which steps the note concerns"),
    FlowSpec("scope", "Scope", scope, scope="note", keys="s", help="This book and later books, or this book only"),
    FlowSpec("narrow", "Narrow", narrow, scope="note", keys="n",
             help="Write a note that refines the highlighted one from this book on"),
    FlowSpec("retire", "Retire/Remove", retire, scope="note", keys="r", label_for=retire_label,
             help="Stop an earlier book's note from this book on, remove this book's own note, or restore one retired "
                  "here"),
    FlowSpec("move_old", "Move old notes", move_old, scope="book", keys="m",
             help="Sort notes saved before series notes (accent guidance, analyze instructions) into series notes"),
    FlowSpec("check_again", "Check again", check_again, scope="book", keys="c",
             help="Have the next analyze of this book and later ones check every paragraph again under the notes now "
                  "in effect"),
    FlowSpec("check_after", "Check again", check_after, scope="book", show=False, menu=False),
)
