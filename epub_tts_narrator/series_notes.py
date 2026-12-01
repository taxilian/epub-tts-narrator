"""A person's notes about a series, saved with the book where they are written (``series-notes.json``).

Design: ``SERIES_NOTES.md``. A note is knowledge the text alone does not
settle: who reads which kind of passage, how a recurring speaker is
recognised, which groups share a kind of voice. Each note has

- a **scope**: ``"series"`` (this book and every later book of the series)
  or ``"book"`` (this book only);
- **topics**: which analysis steps it concerns (``TOPICS``);
- optionally **narrows**: the ID of a note in effect here that it refines
  from this book on (both stay in effect, listed together).

A book's ``retired`` list stops inherited notes from that book on; earlier
books keep them. The notes in effect for a book (``in_effect``) are the
series notes of every earlier book in its continuation chain and of the
book itself, plus its own book-only notes, less those retired in it or an
earlier book, in book order (a narrowing note right after the note it
narrows).

Only a person's actions write these files; each change rereads the file
under the book's ``.series-notes.lock`` and replaces it atomically. Notes
are never cut: a note or topic past its limit is refused.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import unicodedata
import uuid

FILENAME = "series-notes.json"
LOCK = ".series-notes.lock"
FORMAT = "audiobook-series-notes"
VERSION = 1
TOPICS = {
    "narration": "who reads the narration and other non-dialogue text",
    "speakers": "who says a line, and how to tell",
    "cast": "who the characters are: names, identities, groups",
    "voices": "how characters and groups sound: voices and accents",
    "delivery": "how lines are performed",
}
SCOPES = {"series": "this book and later books", "book": "this book only"}
MAX_NOTE = 1000
MAX_TOPIC = 4000
MAX_REASON = 300
_NOTE_FIELDS = {"id", "text", "topics", "scope", "narrows", "written"}


# Book identity -----------------------------------------------------------

def book(directory):
    """``{"directory", "book_id", "series_id", "title"}`` of the saved book at ``directory``."""
    from .book_details import effective_book
    from .renderer.common import read_json, regular_file
    directory = Path(directory).resolve()
    manifest = read_json(regular_file(directory / "manifest.json"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("book"), dict):
        raise ValueError(f"Not a saved book directory: {directory}")
    book_id = manifest["book"].get("id")
    if not isinstance(book_id, str) or not book_id:
        raise ValueError(f"The book at {directory} has no ID")
    provenance = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
    series = provenance.get("series") if isinstance(provenance.get("series"), dict) else {}
    series_id = series.get("series_id") or (manifest.get("continuation") or {}).get("series_id") or book_id
    title = effective_book(manifest["book"], provenance).get("title") or directory.name
    return {"directory": directory, "book_id": book_id, "series_id": series_id, "title": title}


def series_books(directory):
    """The book at ``directory`` and its earlier books, earliest first."""
    from .analysis_directory import continuation_directories
    earlier = continuation_directories(directory)
    return [book(path) for path in reversed(earlier)] + [book(directory)]


# Validation ----------------------------------------------------------------

def check_text(text, *, label="A note", limit=MAX_NOTE, allow_empty=False):
    """The note text, trimmed; ``ValueError`` saying what is wrong."""
    if not isinstance(text, str):
        raise ValueError(f"{label} must be text")
    text = text.strip()
    if not text and not allow_empty:
        raise ValueError(f"{label} must not be empty")
    if len(text) > limit:
        raise ValueError(f"{label} must be at most {limit} characters; it has {len(text)}. Notes are never cut")
    for character in text:
        if character not in "\n\t" and unicodedata.category(character) in {"Cc", "Cf", "Cs"}:
            raise ValueError(f"{label} must not contain control characters")
    return text


def check_topics(topics):
    if (not isinstance(topics, (list, tuple)) or not topics or any(topic not in TOPICS for topic in topics)
            or len(set(topics)) != len(topics)):
        raise ValueError(f"A note needs one or more topics from: {', '.join(TOPICS)}")
    return [topic for topic in TOPICS if topic in topics]


def check_scope(scope):
    if scope not in SCOPES:
        raise ValueError(f"A note's scope must be one of: {', '.join(SCOPES)}")
    return scope


def _check_note(note):
    if not isinstance(note, dict) or set(note) != _NOTE_FIELDS:
        raise ValueError(f"Every note must have exactly {', '.join(sorted(_NOTE_FIELDS))}")
    if not isinstance(note["id"], str) or not note["id"].startswith("note_"):
        raise ValueError("A note ID must start with note_")
    if check_text(note["text"]) != note["text"]:
        raise ValueError("A note's text must not start or end with spaces")
    if check_topics(note["topics"]) != note["topics"]:
        raise ValueError("A note's topics must be listed once each, in the usual order")
    check_scope(note["scope"])
    if note["narrows"] is not None and (not isinstance(note["narrows"], str) or note["narrows"] == note["id"]):
        raise ValueError("A note's narrows must be another note's ID or null")
    if not isinstance(note["written"], str) or not note["written"]:
        raise ValueError("A note must record when it was written")


def validate(record, identity):
    """Raise ``ValueError`` unless ``record`` is a valid notes file of the book ``identity``; return it."""
    if (not isinstance(record, dict)
            or set(record) != {"format", "version", "series_id", "book_id", "notes", "retired"}
            or record["format"] != FORMAT or record["version"] != VERSION):
        raise ValueError(f"Invalid {FILENAME} in {identity['directory']}")
    if record["series_id"] != identity["series_id"] or record["book_id"] != identity["book_id"]:
        raise ValueError(f"{FILENAME} in {identity['directory']} belongs to another book or series")
    if not isinstance(record["notes"], list) or not isinstance(record["retired"], list):
        raise ValueError(f"{FILENAME} in {identity['directory']}: notes and retired must be lists")
    for note in record["notes"]:
        _check_note(note)
    ids = [note["id"] for note in record["notes"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{FILENAME} in {identity['directory']} repeats a note ID")
    for entry in record["retired"]:
        if (not isinstance(entry, dict) or set(entry) != {"note", "reason"}
                or not isinstance(entry["note"], str) or entry["note"] in ids):
            raise ValueError(f"{FILENAME} in {identity['directory']}: a retirement names an earlier book's note "
                             "and a reason")
        check_text(entry["reason"], label="A retirement's reason", limit=MAX_REASON, allow_empty=True)
    if len({entry["note"] for entry in record["retired"]}) != len(record["retired"]):
        raise ValueError(f"{FILENAME} in {identity['directory']} retires a note twice")
    return record


def _empty(identity):
    return {"format": FORMAT, "version": VERSION, "series_id": identity["series_id"],
            "book_id": identity["book_id"], "notes": [], "retired": []}


def read(identity):
    """The book's own notes file (an empty one when it has none)."""
    from .renderer.common import read_json, regular_file
    path = Path(identity["directory"]) / FILENAME
    if not (path.exists() or path.is_symlink()):
        return _empty(identity)
    return validate(read_json(regular_file(path)), identity)


# Notes in effect -----------------------------------------------------------

def in_effect(directory, *, books=None, retired_here=False, records=None):
    """The notes in effect for the book at ``directory``, earliest book first.

    Each is the saved note plus ``book`` (the identity of the book that wrote
    it) and ``own`` (written in this book). ``retired_here`` also lists the
    inherited notes this book retired, marked ``"retired": reason``.
    ``records`` (``{book_id: record}``) stands in for saved files, to check a change before it is written.
    """
    books = series_books(directory) if books is None else books
    current = books[-1]
    active, retired = {}, {}
    for position, identity in enumerate(books):
        record = (records or {}).get(identity["book_id"]) or read(identity)
        for entry in record["retired"]:
            if entry["note"] in active:
                note = active.pop(entry["note"])
                if identity is current:
                    retired[note["id"]] = dict(note, retired=entry["reason"])
        for note in record["notes"]:
            if note["scope"] == "series" or identity is current:
                active[note["id"]] = dict(note, book=identity, own=identity is current, position=position)
    notes = list(active.values())
    if retired_here:
        notes += list(retired.values())
    return _ordered(notes)


def _ordered(notes):
    """Book order, then written order, each narrowing note right after the note it narrows."""
    notes = sorted(notes, key=lambda note: (note["position"], note["written"], note["id"]))
    by_id = {note["id"]: note for note in notes}
    children = {}
    for note in notes:
        if note["narrows"] in by_id:
            children.setdefault(note["narrows"], []).append(note)
    result, placed = [], set()

    def place(note):
        if note["id"] in placed:
            return
        placed.add(note["id"])
        result.append(note)
        for child in children.get(note["id"], []):
            place(child)
    for note in notes:
        if note["narrows"] not in by_id:
            place(note)
    for note in notes:  # a narrowing cycle (only possible in a hand-edited file) still lists everything
        place(note)
    return result


def summary(directory, *, books=None):
    """One line saying which notes are in effect, or ``None`` when there are none."""
    notes = in_effect(directory, books=books)
    if not notes:
        return None
    counts = {}
    for note in notes:
        counts.setdefault(note["book"]["title"], 0)
        counts[note["book"]["title"]] += 1
    shown = ", ".join(f"{title}: {count}" for title, count in counts.items())
    return (f"Series notes in effect: {len(notes)} ({shown}); "
            f"epub-tts-narrator notes {Path(directory).name} lists and edits them.")


def announce(directory, write=print):
    """Print ``summary`` for a command's book; a notes file that cannot be read is reported, never fatal.

    A directory that is not a saved book (or whose chain cannot be read) prints nothing: the command
    itself reports what is wrong with it.
    """
    try:
        books = series_books(directory)
    except (ValueError, OSError):
        return
    try:
        line = summary(directory, books=books)
    except (ValueError, OSError) as error:
        write(f"Series notes could not be read: {error}")
        return
    if line:
        write(line)


def announce_new_book(previous_directory, write=print):
    """Before a new book continuing ``previous_directory`` is read: the series notes it will inherit."""
    try:
        books = series_books(previous_directory)
    except (ValueError, OSError):
        return
    try:
        notes = [note for note in in_effect(previous_directory, books=books) if note["scope"] == "series"]
    except (ValueError, OSError) as error:
        write(f"Series notes could not be read: {error}")
        return
    if notes:
        books = list(dict.fromkeys(note["book"]["title"] for note in notes))
        write(f"Series notes this book inherits: {len(notes)} (from {', '.join(books)}); "
              "list and edit them with epub-tts-narrator notes BOOK once it is saved.")


# Changes -------------------------------------------------------------------

def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _change(identity, change, check=None):
    """Apply ``change(record)`` to the book's notes under its lock, then ``check(record)``; write and return it."""
    from .renderer.common import write_json
    from .renderer.run_locks import acquire_directory_lock
    directory = Path(identity["directory"])
    try:
        lock = acquire_directory_lock(directory / LOCK)
    except FileExistsError as error:
        raise ValueError(f"The series notes of {identity['title']} are being changed elsewhere; try again when "
                         "that finishes. Nothing was saved") from error
    try:
        record = read(identity)
        change(record)
        validate(record, identity)
        if check is not None:
            check(record)
        write_json(directory / FILENAME, record)
        return record
    finally:
        lock.rmdir()


def _topic_room(directory, books, records):
    """Refuse a change that would leave a topic's notes in effect past ``MAX_TOPIC`` characters here."""
    totals = {}
    for note in in_effect(directory, books=books, records=records):
        for topic in note["topics"]:
            totals[topic] = totals.get(topic, 0) + len(note["text"])
    for topic, total in totals.items():
        if total > MAX_TOPIC:
            raise ValueError(f"The {topic} notes in effect here would be {total} characters, more than "
                             f"{MAX_TOPIC}; shorten or retire one first. Notes are never cut")


def add(directory, text, topics, scope, *, narrows=None):
    """Write a new note in the book at ``directory``; return its ID."""
    books = series_books(directory)
    current = books[-1]
    text, topics, scope = check_text(text), check_topics(topics), check_scope(scope)
    if narrows is not None and narrows not in {note["id"] for note in in_effect(directory, books=books)}:
        raise ValueError("A note can only narrow a note in effect for this book")
    note = {"id": "note_" + uuid.uuid4().hex, "text": text, "topics": topics, "scope": scope,
            "narrows": narrows, "written": _now()}
    _guarded(directory, books, current, lambda record: record["notes"].append(note))
    return note["id"]


def edit(directory, note_id, *, text=None, topics=None, scope=None):
    """Change a note in the book that wrote it (every book from there on uses the change)."""
    books = series_books(directory)
    note = _find(directory, books, note_id)
    owner = note["book"]
    changes = {}
    if text is not None:
        changes["text"] = check_text(text)
    if topics is not None:
        changes["topics"] = check_topics(topics)
    if scope is not None:
        changes["scope"] = check_scope(scope)

    def apply(record):
        saved = next(item for item in record["notes"] if item["id"] == note_id)
        saved.update(changes)
    _guarded(directory, books, owner, apply)


def replace_from_here(directory, note_id, text, topics, scope, *, reason=""):
    """Retire an earlier book's note from this book on and write its replacement here; return the new ID."""
    books = series_books(directory)
    current = books[-1]
    note = _find(directory, books, note_id)
    if note["own"]:
        raise ValueError("This book wrote that note: edit it instead")
    reason = check_text(reason, label="A retirement's reason", limit=MAX_REASON, allow_empty=True)
    new = {"id": "note_" + uuid.uuid4().hex, "text": check_text(text), "topics": check_topics(topics),
           "scope": check_scope(scope), "narrows": None, "written": _now()}

    def apply(record):
        record["retired"].append({"note": note_id, "reason": reason or "Replaced in this book"})
        record["notes"].append(new)
    _guarded(directory, books, current, apply)
    return new["id"]


def retire(directory, note_id, reason=""):
    """Stop an earlier book's note from this book on; the earlier books keep it."""
    books = series_books(directory)
    current = books[-1]
    note = _find(directory, books, note_id)
    if note["own"]:
        raise ValueError("This book wrote that note: remove it instead")
    reason = check_text(reason, label="A retirement's reason", limit=MAX_REASON, allow_empty=True)
    _guarded(directory, books, current, lambda record: record["retired"].append({"note": note_id, "reason": reason}))


def restore(directory, note_id):
    """Undo this book's retirement of an earlier book's note."""
    books = series_books(directory)
    current = books[-1]

    def apply(record):
        kept = [entry for entry in record["retired"] if entry["note"] != note_id]
        if len(kept) == len(record["retired"]):
            raise ValueError("This book has not retired that note")
        record["retired"] = kept
    _guarded(directory, books, current, apply)


def remove(directory, note_id):
    """Delete a note this book wrote."""
    books = series_books(directory)
    current = books[-1]

    def apply(record):
        kept = [note for note in record["notes"] if note["id"] != note_id]
        if len(kept) == len(record["notes"]):
            raise ValueError("This book did not write that note")
        record["notes"] = kept
    _guarded(directory, books, current, apply, check_room=False)


def _find(directory, books, note_id):
    for note in in_effect(directory, books=books):
        if note["id"] == note_id:
            return note
    raise ValueError("That note is not in effect for this book")


def _guarded(directory, books, owner, apply, *, check_room=True):
    """Change ``owner``'s notes, refusing (before writing) a change that leaves a topic here past its limit."""
    def check(record):
        if check_room:
            _topic_room(directory, books, {owner["book_id"]: record})
    _change(owner, apply, check)


# Showing notes -------------------------------------------------------------

def where(note):
    """Which book a listed note comes from."""
    return "this book" if note["own"] else note["book"]["title"]


def scope_label(note):
    if "retired" in note:
        return "retired here"
    return "series" if note["scope"] == "series" else "this book only"


def row(note, notes):
    """``(from, scope, topics, first line)`` for one listed note; a narrowing note is marked ``↳``."""
    first = note["text"].splitlines()[0]
    narrowing = note["narrows"] in {item["id"] for item in notes}
    return (where(note), scope_label(note), ", ".join(note["topics"]),
            ("↳ " if narrowing else "") + (first if len(first) <= 90 else first[:89] + "…"))


def detail(note, notes):
    """Every fact about one listed note, as lines of text."""
    lines = [note["text"], "",
             f"Written in: {note['book']['title']}" + (" (this book)" if note["own"] else ""),
             f"Applies to: {'that book only' if note['scope'] == 'book' else 'that book and later books'}",
             "Topics: " + "; ".join(f"{topic} ({TOPICS[topic]})" for topic in note["topics"])]
    narrowed = next((item for item in notes if item["id"] == note["narrows"]), None)
    if narrowed is not None:
        lines.append(f"Narrows: {narrowed['text'].splitlines()[0][:120]}")
    if "retired" in note:
        lines.append("Retired in this book" + (f": {note['retired']}" if note["retired"] else "")
                     + ". Earlier books still use it; later books do not.")
    return "\n".join(lines)


def print_notes(directory, write=print):
    """List the notes in effect for the book at ``directory`` (and those it retired)."""
    notes = in_effect(directory, retired_here=True)
    identity = series_books(directory)[-1]
    if not notes:
        write(f"{identity['title']} has no series notes in effect.")
        return
    write(f"Series notes for {identity['title']}:")
    for number, note in enumerate(notes, 1):
        source, scope, topics, _ = row(note, notes)
        write(f"{number}. [{source}; {scope}; {topics}]")
        for line in note["text"].splitlines():
            write(f"   {line}")
