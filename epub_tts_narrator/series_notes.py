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
# Notes saved before series notes existed (``old_notes``): what a person answered when offered to move them.
OLD_KINDS = {"accents": "accent guidance", "narrator": "notes given to analyze --instructions"}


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
            or set(record) - {"moved"} != {"format", "version", "series_id", "book_id", "notes", "retired"}
            or record["format"] != FORMAT or record["version"] != VERSION):
        raise ValueError(f"Invalid {FILENAME} in {identity['directory']}")
    moved = record.get("moved", {})
    if (not isinstance(moved, dict) or any(
            kind not in OLD_KINDS or not isinstance(entry, dict) or set(entry) != {"digest", "answer"}
            or not isinstance(entry["digest"], str) or entry["answer"] not in {"moved", "declined"}
            for kind, entry in moved.items())):
        raise ValueError(f"{FILENAME} in {identity['directory']}: moved must map {', '.join(OLD_KINDS)} to "
                         '{"digest", "answer": "moved" or "declined"}')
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
    earlier = stale(directory, books=books)
    return (f"Series notes in effect: {len(notes)} ({shown}); "
            f"epub-tts-narrator notes {Path(directory).name} lists and edits them."
            + (" Made under earlier notes: " + ", ".join(PARAGRAPH_STEPS[step] for step in earlier)
               + " (c on that screen checks them again)." if earlier else ""))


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


def print_notes(directory, write=print, *, config=None):
    """List the notes in effect for the book at ``directory`` (and those it retired), then notes saved before
    series notes that were not moved, and the configuration's notes for every series."""
    from .old_notes import config_notes, describe, pending
    notes = in_effect(directory, retired_here=True)
    identity = series_books(directory)[-1]
    if not notes:
        write(f"{identity['title']} has no series notes in effect.")
    else:
        write(f"Series notes for {identity['title']}:")
    for number, note in enumerate(notes, 1):
        source, scope, topics, _ = row(note, notes)
        write(f"{number}. [{source}; {scope}; {topics}]")
        for line in note["text"].splitlines():
            write(f"   {line}")
    old = pending(directory, include_declined=True)
    if old:
        write("Saved before series notes, not moved: " + describe(old) + " (m on the notes screen moves them).")
    for setting, text in config_notes(config):
        write(f"From your configuration, every series ({setting}): {text}")


# Notes given to the checks -------------------------------------------------
#
# Each rerun check of ``analyze BOOK`` (and ``verify-attribution`` /
# ``refresh-directions``) receives the notes in effect whose topics it
# concerns, with any instructions typed for that run only. The checks that
# look at the whole cast each run (cast, names, genders, groups, joint lines,
# known speakers) use changed notes on their next run; the paragraph checks
# (speakers, directions) check only paragraphs not yet checked, so after notes
# change a person is asked whether every paragraph should be checked again
# under them (``stale``, ``mark_due``). ``series-notes-checks.json`` records
# the notes digest each paragraph check last covered the whole book under.

# The rerun checks and the topics of the notes each receives.
STEP_TOPICS = {
    "cast": ("cast",), "names": ("cast",), "character-splits": ("cast",), "genders": ("cast",),
    "narrators": ("narration",), "group-tags": ("cast",), "joint-lines": ("speakers",),
    "attribution": ("speakers",), "known-speakers": ("speakers",), "directions": ("delivery",),
    "verify-attribution": ("speakers",), "refresh-directions": ("delivery",), "voice-changes": ("voices",),
}
# Checks that look only at paragraphs not checked since they changed: notes that changed after they ran
# reach every paragraph only when a person asks for it.
PARAGRAPH_STEPS = {"attribution": "every paragraph's speakers", "directions": "every line's direction"}
CHECKS_FILENAME = "series-notes-checks.json"
CHECKS_FORMAT = "audiobook-series-notes-checks"


def text_for(directory, topics, *, run=(), books=None):
    """The notes in effect whose topics meet ``topics``, then ``run`` pieces (``[(text, topics)]``; topics
    ``None`` reaches every check) meeting them; one string, "" when there are none."""
    wanted = set(topics)
    texts = [note["text"] for note in in_effect(directory, books=books) if wanted & set(note["topics"])]
    texts += [text for text, piece_topics in run if piece_topics is None or wanted & set(piece_topics)]
    return "\n".join(text.strip() for text in texts if text.strip())


def step_notes(directory, step, *, run=(), books=None):
    """``text_for`` the topics ``step`` receives."""
    return text_for(directory, STEP_TOPICS[step], run=run, books=books)


def digest(text):
    import hashlib
    text = (text or "").strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None


def _checks_path(identity):
    return Path(identity["directory"]) / CHECKS_FILENAME


def read_checks(identity):
    """``{"checked": {step: digest or None}, "due": [step]}`` of the book (empty without a file)."""
    from .renderer.common import read_json, regular_file
    path = _checks_path(identity)
    if not path.exists():
        return {"checked": {}, "due": []}
    record = read_json(regular_file(path))
    if (not isinstance(record, dict) or record.get("format") != CHECKS_FORMAT or record.get("version") != VERSION
            or record.get("book_id") != identity["book_id"] or not isinstance(record.get("checked"), dict)
            or not isinstance(record.get("due"), list)
            or any(step not in PARAGRAPH_STEPS for step in [*record["checked"], *record["due"]])
            or any(value is not None and not isinstance(value, str) for value in record["checked"].values())):
        raise ValueError(f"{path} is not this book's record of the notes its checks used")
    return {"checked": dict(record["checked"]), "due": list(record["due"])}


def _change_checks(identity, change):
    from .renderer.common import write_json
    from .renderer.run_locks import acquire_directory_lock
    directory = Path(identity["directory"])
    try:
        lock = acquire_directory_lock(directory / LOCK)
    except FileExistsError as error:
        raise ValueError(f"The series notes of {identity['title']} are being changed elsewhere; try again when "
                         "that finishes") from error
    try:
        record = read_checks(identity)
        result = change(record)
        write_json(_checks_path(identity), {"format": CHECKS_FORMAT, "version": VERSION,
                                            "book_id": identity["book_id"], "checked": record["checked"],
                                            "due": record["due"]})
        return result
    finally:
        lock.rmdir()


def record_checked(directory, steps):
    """Remember that ``steps`` (paragraph checks) just covered the whole book under the notes now in effect."""
    books = series_books(directory)
    digests = {step: digest(step_notes(directory, step, books=books)) for step in steps if step in PARAGRAPH_STEPS}
    if not digests or (not any(digests.values()) and not _checks_path(books[-1]).exists()):
        return  # no file means no notes were in effect

    def change(record):
        record["checked"].update(digests)
        record["due"] = [step for step in record["due"] if step not in digests]
    _change_checks(books[-1], change)


def stale(directory, *, books=None):
    """Paragraph checks of this book last made under other notes than those now in effect, not yet asked for."""
    books = books or series_books(directory)
    record = read_checks(books[-1])
    return [step for step in PARAGRAPH_STEPS if step not in record["due"]
            and record["checked"].get(step) != digest(step_notes(directory, step, books=books))]


def mark_due(directory, steps):
    """Ask the book's next ``analyze`` to check ``steps`` again over every paragraph."""
    steps = [step for step in steps if step in PARAGRAPH_STEPS]
    if steps:
        _change_checks(book(directory), lambda record: record.update(
            due=[*record["due"], *(step for step in steps if step not in record["due"])]))


def take_due(directory):
    """The steps a person asked to check again (``mark_due``), now handed to the run; they leave the record."""
    identity = book(directory)
    if not _checks_path(identity).exists() or not read_checks(identity)["due"]:
        return []

    def change(record):
        due, record["due"] = record["due"], []
        return due
    return _change_checks(identity, change)


def later_books(directory):
    """The saved books that continue this one, directly or through others (empty when none can be read)."""
    from .analysis_revision import related_directories
    directory = Path(directory).resolve()
    try:
        return [path for path in sorted(related_directories([directory])) if path != directory]
    except (ValueError, OSError):
        return []


def impact(directory):
    """``[(identity, [step])]``: this book and later ones whose paragraph checks used other notes."""
    found = []
    for path in [Path(directory).resolve(), *later_books(directory)]:
        try:
            books = series_books(path)
            steps = stale(path, books=books)
        except (ValueError, OSError):
            continue
        if steps:
            found.append((books[-1], steps))
    return found


def describe_impact(found):
    return "; ".join(f"{identity['title']}: " + ", ".join(PARAGRAPH_STEPS[step] for step in steps)
                     for identity, steps in found)


def mark_impact(found):
    for identity, steps in found:
        mark_due(identity["directory"], steps)


def ask_impact(directory, *, input_fn=input, output=print, this_run=False):
    """After notes changed: ask whether the paragraph checks they now concern run again; True when marked."""
    found = impact(directory)
    if not found:
        return False
    output("Checks made before your notes changed: " + describe_impact(found) + ". Without checking again, only "
           "paragraphs not yet checked use the notes.")
    when = "this run for this book, the next analyze for the others" if this_run else "on each book's next analyze"
    try:
        answer = input_fn(f"Check those again under the notes ({when})? [y/N]: ")
    except EOFError:
        return False
    if (answer or "").strip().casefold()[:1] != "y":
        return False
    mark_impact(found)
    return True


def for_read(directory, *, new_book=False):
    """``[(text, topics)]``: the notes a read of the book at ``directory`` uses (``narrated_analyze``), or with
    ``new_book`` those a new book continuing it inherits (its series notes, not its book-only ones)."""
    return [(note["text"], list(note["topics"])) for note in in_effect(directory)
            if not (new_book and note["scope"] == "book")]


# Notes saved before series notes ------------------------------------------

def old_answer(directory, kind, text):
    """"moved" or "declined" when a person answered for exactly this old ``text``; else None."""
    entry = read(book(directory)).get("moved", {}).get(kind)
    return entry["answer"] if entry and entry["digest"] == digest(text) else None


def record_old_answer(directory, kind, text, answer):
    identity = book(directory)
    _change(identity, lambda record: record.setdefault("moved", {}).update(
        {kind: {"digest": digest(text), "answer": answer}}))
