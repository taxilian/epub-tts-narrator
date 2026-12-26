"""A book's chosen pronunciations as they are saved, and what can be done with them (stdlib).

``pronounce BOOK --list`` prints these rows (``line``) and the web's Pronunciations page shows them; neither
loads a model. ``FLOWS`` are the page's actions: listening to and choosing a reading, and labelling uses, run
the ``pronounce`` command (``SavedWords.start``), whose own screen then does the work.
"""

from __future__ import annotations

from pathlib import Path

from ..name_pronunciations import (describe_parts, describe_reading, effective_definitions, name_key, reading_of,
                                   remove_definition, tagging_state)
from ..ui_flows import Cancelled, Confirm, Done, FlowSpec, Refused, Run, Text, registry

EMPTY = ("No pronunciations are chosen for this book or the earlier books of its series. The voices read every name "
         "their own way until you choose how one is said.")


def rows(directory, source):
    """Every confirmed pronunciation in effect: ``{word, reading, parts, inherited, origin, uses, tagged, pending,
    unsure, ready}``, by word."""
    found = []
    for key, definition in sorted(effective_definitions(directory).items()):
        state = tagging_state(directory, source, definition["name"], definition["parts_of_speech"])
        found.append({"key": key, "word": definition["name"], "reading": describe_reading(reading_of(definition)),
                      "parts": describe_parts(definition["parts_of_speech"]), "inherited": definition["inherited"],
                      "origin": definition["origin_directory"], "uses": len(state["occurrences"]),
                      "tagged": sum(bool(item["use"]) for item in state["decided"]),
                      "pending": len(state["pending"]), "unsure": len(state["unsure"]), "ready": state["ready"]})
    return found


def status(row):
    return "tagged" if row["ready"] else f"{row['pending']} untagged, {row['unsure']} unsure"


def status_words(row):
    """The same for someone who never saw the command line."""
    if row["ready"]:
        return "ready" if row["uses"] else "not in this book"
    parts = [f"{row[key]} use{'' if row[key] == 1 else 's'} {words}" for key, words in
             (("pending", "to label"), ("unsure", "to decide")) if row[key]]
    return ", ".join(parts)


def line(row):
    origin = f"inherited from {row['origin']}" if row["inherited"] else "this book"
    return (f"{row['word']}: {row['reading']} for {row['parts']} ({origin}); {row['tagged']} tagged uses; "
            f"{status(row)}")


class SavedWords:
    """What the flows act on: a book's saved pronunciations. ``start(word, sound)`` opens ``pronounce`` for a word,
    or (``word`` None) labels the uses not labelled yet; ``older`` opens the older listening queue, when the book
    has entries for it."""

    def __init__(self, directory, source, *, start, older=None):
        from ..pronunciations import load_pronunciations
        self.directory, self.source = Path(directory), source
        self.start, self.open_older = start, older
        self.rows = rows(self.directory, source)
        self.older = len(load_pronunciations(self.directory))

    def row(self, target):
        word = (target or {}).get("word")
        return next((row for row in self.rows if word is not None and row["word"] == word), None)

    @property
    def unlabelled(self):
        return [row for row in self.rows if not row["ready"]]


def _word(text):
    name_key(text)   # one word as written; refused with its reason


def choose(words, target=None):
    word = yield Text("Which word?", "", single_line=True, validate=_word,
                      help="One name or invented word as the book writes it, e.g. Zandramas")
    if not (word or "").strip():
        return Cancelled()
    return (yield from _listen(words, " ".join(word.split())))


def change(words, target=None):
    row = words.row(target)
    if row is None:
        return Refused("Choose a word first")
    return (yield from _listen(words, row["word"]))


def _listen(words, word):
    sound = yield Text(f"How is {word} said?", "", single_line=True,
                       help="In your own words, e.g. sal-vuh-TORE, no ee at the end. Leave it empty and the model "
                            "guesses. You hear it before anything is kept, and can change it as often as you like.")
    if sound is None:
        return Cancelled()
    return Run(lambda: words.start(word, " ".join(sound.split()) or None))


def label(words, target=None):
    waiting = words.unlabelled
    if not waiting:
        return Refused("Every use of every chosen word is labelled already")
    yield Confirm("The model reads each use of " + ", ".join(row["word"] for row in waiting[:8])
                  + (" and others" if len(waiting) > 8 else "")
                  + " and says which of them get the chosen reading; you decide the ones it is unsure about. A render "
                    "waits until this is done.", title="Label the uses?", yes="Label them", no="Not now")
    return Run(lambda: words.start(None, None))


def remove(words, target=None):
    row = words.row(target)
    if row is None:
        return Refused("Choose a word first")
    if row["inherited"]:
        return Refused(f"{row['word']} was chosen in an earlier book of the series. Remove it there, or choose another "
                       "reading here for this book and later ones.")
    yield Confirm(f"{row['word']} is no longer read as {row['reading']} in this book and the books after it. The "
                  "chapters that say it are read again by the next render.", title=f"Remove {row['word']}?",
                  yes="Remove", no="Keep it")

    def run():
        remove_definition(words.directory, row["word"])
        return Done(f"Removed the chosen reading of {row['word']}")
    return Run(run)


def older(words, target=None):
    if not words.older:
        return Refused("This book has no entries of the older kind")
    return Run(words.open_older)
    yield   # a flow, though it asks nothing


FLOWS = registry(
    FlowSpec("choose", "Choose how a word is said", choose, scope="book",
             help="Hear a name or invented word, and correct it until it is right"),
    FlowSpec("label", "Label the uses", label, scope="book", available=lambda words: bool(words.unlabelled),
             help="Decide which uses of the chosen words get their reading"),
    FlowSpec("older", "Older entries", older, scope="book", available=lambda words: bool(words.older),
             help="Listen to the pronunciations an earlier version of the program found"),
    FlowSpec("change", "Hear or change it", change, scope="word", help="Hear this word in a sentence and change how it is said"),
    FlowSpec("remove", "Remove", remove, scope="word", help="Go back to the voices' own reading",
             available=lambda words, target=None: target is None or not (words.row(target) or {}).get("inherited")),
)
