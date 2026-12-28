"""Put right a save of a book that was stopped partway: finish it, or undo it.

Every save of a published book (``analysis_revision._revise_directories``,
``book_update.publish_update``) prepares complete new files and backs up the old
ones under ``.analysis-revisions/ID/``, records both in ``revision.json``, and only
then replaces the book's files one by one, the manifest last. A program killed
while it does that leaves some files old and some new, in one book or across the
books of a series. The record says exactly which, so the next command that reads
the book settles it here and goes on; nobody is ever asked to.

* The save was being applied and all its prepared files are intact: it is finished.
* It was already being undone, or a prepared file is damaged: the old files are put back.

A file that is neither the old nor the new one was changed since. When it is one
the manifest vouches for, nothing is touched, because its owner is not this save;
when it is a file beside the book (a voice setting), it is left as it is and the
rest is settled.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

UNFINISHED = frozenset({"prepared", "applying", "rollback_incomplete"})
REVISIONS = ".analysis-revisions"
# How long a save another program is making right now is waited for before the book is left to it.
LOCK_WAITS = (0, 0.05, 0.1, 0.2, 0.4, 0.8)
settled_count = 0  # settled saves in this process: a read that failed around one is made again
_ALWAYS = ("analysis.json", "series-cast.json", "manifest.json")


def _say(message):
    print(message, file=sys.stderr)


def _hash_or_none(path):
    from .analysis_revision import _hash
    return _hash(path) if path.is_file() and not path.is_symlink() else None


def _earlier_books(directory):
    """The books ``directory`` continues, by its manifests' links alone (the books themselves may be broken)."""
    from .analysis_directory import _read_json
    found, current = [], directory
    while True:
        try:
            link = _read_json(current / "manifest.json").get("continuation")
            current = (current / link["path"]).resolve()
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return found
        if current == directory or current in found:
            return found
        found.append(current)


class _Book:
    """One book of an interrupted save: its files before and after."""

    def __init__(self, entry, transaction, number):
        # The copies beside the record, and the book's place relative to the one holding it: a series that was
        # moved since is settled where it is now.
        base = transaction / f"book-{number:04d}"
        self.before, self.after = base / "before", base / "after"
        recorded_home = Path(entry["backup"]).parents[3]
        self.directory = (transaction.parents[1] / os.path.relpath(entry["directory"], recorded_home)).resolve()
        self.old = dict(entry["before_sha256"])
        self.added = list(entry.get("added", ()))
        self.new = (dict(entry["after_sha256"]) if "after_sha256" in entry
                    else {name: _hash_or_none(self.after / name) for name in [*self.old, *self.added]})
        for name in {*self.old, *self.new}:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid file name in an interrupted save's record: {name}")

    def vouched(self):
        """The names the prepared manifest vouches for (the others are settings beside the book)."""
        from .analysis_directory import _bundle_files, _read_json
        try:
            return {*_ALWAYS, *_bundle_files(_read_json(self.after / "manifest.json"))}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return set(self.new)

    def now(self):
        """``{name: "old" | "new" | "same" | "changed"}`` for every file of the save."""
        states = {}
        for name in self.new:
            current = _hash_or_none(self.directory / name)
            old, new = self.old.get(name), self.new[name]
            states[name] = ("same" if old == new == current else "new" if current == new
                            else "old" if current == old else "changed")
        return states

    def intact(self, side):
        folder, hashes = (self.after, self.new) if side == "new" else (self.before, self.old)
        return all(checksum is not None and _hash_or_none(folder / name) == checksum
                   for name, checksum in hashes.items())

    def put(self, side, states):
        """Make every file of the save the ``side`` one, the manifest last; files changed since stay."""
        from .analysis_revision import _install
        folder = self.after if side == "new" else self.before
        for name in sorted(self.new, key=lambda name: name == "manifest.json"):
            if states[name] in (side, "same", "changed"):
                continue
            target = self.directory / name
            if side == "old" and name in self.added:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                _install(folder / name, target)
        for folder in (self.directory, self.directory / "scripts"):
            for path in folder.glob(".analysis-replace-*"):  # ``_install``'s half-written copies
                path.unlink(missing_ok=True)


def _unfinished(directory):
    """``(record path, record)`` of each interrupted save that touches ``directory``.

    A save is recorded in the first book it rewrote: this one, one it continues, or one beside it."""
    from .analysis_directory import _read_json
    homes = [directory, *_earlier_books(directory)]
    for home in [directory.parent, *(path.parent for path in homes[1:])]:
        try:
            homes += [path for path in sorted(home.iterdir()) if path not in homes and (path / REVISIONS).is_dir()]
        except OSError:
            pass
    for home in homes:
        for path in sorted((home / REVISIONS).glob("*/revision.json")):
            try:
                record = _read_json(path)
                if record.get("status") not in UNFINISHED or path.is_symlink() or path.parent.is_symlink():
                    continue
                books = [_Book(entry, path.parent, number) for number, entry in enumerate(record["books"], 1)]
            except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
                continue
            if any(book.directory == directory for book in books):
                yield path, record, books


def _agree(books):
    """Whether every book of the save is whole and matches the books around it."""
    from .analysis_directory import _check_completed_directory, _continuation_chain
    try:
        for book in books:
            document, registry, _ = _check_completed_directory(book.directory)
            _continuation_chain(book.directory, document, registry)
        return True
    except (OSError, ValueError):
        return False


def _settle_one(path, record, books, say):
    """Settle one interrupted save under its books' locks; whether the books are whole now."""
    from .pipeline import write_json
    states = {book.directory: book.now() for book in books}
    vouched = {book.directory: book.vouched() for book in books}

    def close(status):
        write_json(path, dict(record, status=status, settled=True), overwrite=True)
        return True

    held = {state for book in books for name, state in states[book.directory].items()
            if name in vouched[book.directory]} - {"same"}
    if "changed" in held:
        # Saved again since, or edited: not this save's to touch. Whole books mean it is simply over.
        return _agree(books) and close("superseded")
    for side, status in (("new", "complete"), ("old", "rolled_back")):
        if held <= {side}:
            for book in books:
                if book.intact(side):
                    book.put(side, states[book.directory])  # a setting beside the book it had not reached
            return _agree(books) and close(status)
    names = ", ".join(book.directory.name for book in books)
    if record["status"] == "applying" and all(book.intact("new") for book in books):
        for book in books:
            book.put("new", states[book.directory])
        if _agree(books):
            say(f"Finished a save of {names} that had been stopped partway.")
            return close("complete")
        states = {book.directory: book.now() for book in books}
    if not all(book.intact("old") for book in books):
        return False
    for book in books:
        book.put("old", states[book.directory])
    if not _agree(books):
        return False
    say(f"Undid a save of {names} that had been stopped partway; the book is as it was before it.")
    return close("rolled_back")


def settle(directory, say=None):
    """Finish or undo the interrupted saves of ``directory``; whether anything was settled.

    Nothing is touched while a running program holds one of the books' locks: that save is not interrupted, and
    is waited for a moment (``LOCK_WAITS``) before the book is left to it."""
    global settled_count
    say = say or _say
    from .analysis_directory import PUBLISH_DIRNAME, _read_json, settle_publication
    from .analysis_revision import UPDATE_LOCK
    from .renderer.run_locks import acquire_briefly
    directory = Path(directory).resolve()
    if not (directory / "manifest.json").exists():
        try:
            return (directory / PUBLISH_DIRNAME).is_dir() and settle_publication(directory)
        except (OSError, ValueError):
            return False  # the run that is saving it is still at it
    done = False
    for path, record, books in list(_unfinished(directory)):
        if not all(book.directory.is_dir() for book in books):
            continue
        locks = []
        try:
            for folder in sorted({book.directory for book in books}):
                locks.append(acquire_briefly(folder / UPDATE_LOCK, waits=LOCK_WAITS))
            record = _read_json(path)
            if record.get("status") not in UNFINISHED or _settle_one(path, record, books, say):
                done = True  # by the program that was making it, or here
                settled_count += 1
        except FileExistsError:
            continue
        finally:
            for lock in reversed(locks):
                lock.rmdir()
    return done
