"""Persistent, reversible, book-local ignores of single lines (passages).

``review-ui`` can leave single passages out of the audiobook (a repeated
heading, a junk line) as it can leave out whole chapters
(``chapter_ignores``). The choice lives in a book-local ``line-ignores.json``
sidecar beside ``chapter-ignores.json``. Every entry binds the passage's
segment ID, its paragraph's block ID and the SHA-256 of its exact source
words, so a choice never moves to other words:

* the entry's own segment, when its block and words are unchanged;
* else the one segment of the same paragraph with exactly those words (a
  re-split elsewhere in the paragraph gave it a new ID);
* else the entry is stale: its words changed or are no longer one passage.
  Rendering fails closed until a person drops it in ``review-ui`` (which
  asks), never reading out or ignoring different words silently.

The render plan (``renderer.bundle.make_plan``) leaves ignored rows out as if
the book did not hold them: they make no chunks, need no speaker, voice,
accent or name tagging, and are never heard as another line's history. Other
lines keep their chunk IDs, so only the chapter holding the line is composed
again from its saved takes; other chapters are untouched. A chapter whose
every passage is ignored is planned like an ignored chapter. The sidecar never
propagates to series descendants and never rewrites analysis, manifest or
source.
"""

import hashlib
from pathlib import Path

from .renderer.common import digest, read_json, regular_file, write_json

FILENAME = "line-ignores.json"
SNAPSHOT_KEY = "_line_ignore_snapshot"
UPDATE_LOCK = ".analysis-update.lock"
_FORMAT = "epub-audiobook-line-ignores"
_VERSION = 1


def text_hash(text):
    """The SHA-256 of a passage's exact source words (what an entry binds)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _book_id(document):
    book = document["source"].get("book") if isinstance(document.get("source"), dict) else None
    value = book.get("id") if isinstance(book, dict) else None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{FILENAME}: the book source carries no ID to bind line ignores to")
    return value


def _entry(value):
    if (not isinstance(value, dict) or set(value) != {"segment_id", "block_id", "text_sha256"}
            or any(not isinstance(value[key], str) or not value[key] for key in value)
            or len(value["text_sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in value["text_sha256"])):
        raise ValueError(f"{FILENAME}: every ignore entry must bind exactly segment_id, block_id and the "
                         "lowercase hexadecimal text_sha256 of the passage's words; fix or remove it")
    return {key: value[key] for key in ("segment_id", "block_id", "text_sha256")}


def _load(directory, book_id):
    path = Path(directory) / FILENAME
    if not (path.exists() or path.is_symlink()):
        return None
    if path.is_symlink():
        raise ValueError(f"{FILENAME} must be a regular file, not a symlink")
    record = read_json(regular_file(path))
    if not isinstance(record, dict):
        raise ValueError(f"{FILENAME} must contain a JSON object")
    if set(record) != {"format", "version", "book_id", "ignored"}:
        raise ValueError(f"{FILENAME} fields must be exactly format, version, book_id, and ignored; fix or remove it")
    if (record["format"] != _FORMAT or type(record["version"]) is not int
            or record["version"] != _VERSION):
        raise ValueError(f"{FILENAME} is not a version-{_VERSION} line-ignore sidecar; fix or remove it")
    if record["book_id"] != book_id:
        raise ValueError(f"{FILENAME} belongs to book {record['book_id']!r}, not {book_id!r}; "
                         "line ignores are book-local and never inherited")
    if not isinstance(record["ignored"], list):
        raise ValueError(f"{FILENAME} ignored must be a list of line locators; fix or remove it")
    entries = [_entry(entry) for entry in record["ignored"]]
    if len({entry["segment_id"] for entry in entries}) != len(entries):
        raise ValueError(f"{FILENAME} lists a line twice; fix or remove it")
    return dict(record, ignored=entries)


def entry_for(segment):
    """The locator saved for one segment (``{segment_id, block_id, text_sha256}``)."""
    return {"segment_id": segment["id"], "block_id": segment["block_id"], "text_sha256": text_hash(segment["text"])}


def resolve(entries, document):
    """``(segment IDs, stale entries)``: each saved entry's current segment, or the entry when none fits.

    ``document`` is an analysis document or the renderer's locator view
    (``chapter_ignores.bundle_document``): only ``segments`` with ``id``,
    ``block_id`` and ``text`` are read.
    """
    by_id = {segment["id"]: segment for segment in document["segments"]}
    by_block = {}
    for segment in document["segments"]:
        by_block.setdefault(segment["block_id"], []).append(segment)
    found, stale = [], []
    for entry in entries:
        segment = by_id.get(entry["segment_id"])
        if (segment is None or segment["block_id"] != entry["block_id"]
                or text_hash(segment["text"]) != entry["text_sha256"]):
            same = [candidate for candidate in by_block.get(entry["block_id"], [])
                    if text_hash(candidate["text"]) == entry["text_sha256"]]
            segment = same[0] if len(same) == 1 else None
        if segment is None or segment["id"] in found:
            stale.append(entry)
        else:
            found.append(segment["id"])
    return frozenset(found), stale


def state(directory, document):
    """``(ignored segment IDs, stale entries)`` saved for this book; nothing saved → empty."""
    record = _load(directory, _book_id(document))
    if record is None or not record["ignored"]:
        return frozenset(), []
    return resolve(record["ignored"], document)


def stale_message(stale):
    """Why a render refuses: how many choices and which paragraphs (IDs only, never book text)."""
    blocks = ", ".join(dict.fromkeys(entry["block_id"] for entry in stale))
    return (f"{FILENAME}: {len(stale)} ignored line(s) no longer match this book's words (paragraph(s) "
            f"{blocks} changed since they were ignored), so it is unclear what to leave out. Open "
            "review-ui BOOK: it offers to drop them, and you can ignore the lines again; nothing was rendered")


def ignored_segments(directory, document):
    """Segment IDs this book ignores; fails closed while any saved choice is stale."""
    found, stale = state(directory, document)
    if stale:
        raise ValueError(stale_message(stale))
    return found


def _check_unchanged(directory, document, expected_manifest_hash):
    manifest = read_json(regular_file(directory / "manifest.json"))
    if digest(manifest) != expected_manifest_hash:
        raise ValueError("This book changed after it was loaded; reload it and retry the line ignore. "
                         "Nothing was saved")
    if read_json(regular_file(directory / "source.json")) != document["source"]:
        raise ValueError("This book's source changed after it was loaded; reload it and retry the line ignore. "
                         "Nothing was saved")


def save(directory, document, *, ignore=(), restore=(), drop_stale=False, expected_manifest_hash):
    """Ignore and restore passages now; return ``(ignored segment IDs, stale entries)`` as saved.

    ``expected_manifest_hash`` is the canonical digest of ``manifest.json``
    (the ``bundle_hash`` ``renderer.bundle.load_bundle`` reports); a caller
    working from a stale view of the book writes nothing. The change runs
    under the book's ``.analysis-update.lock``, rereads the latest sidecar
    there so concurrent changes are never lost, rewrites every entry that
    still fits with its current segment, and replaces the sidecar atomically.
    Stale entries are kept, unless ``drop_stale`` (a person was asked).
    """
    directory = Path(directory)
    segments = {segment["id"]: segment for segment in document["segments"]}
    unknown = [segment_id for segment_id in [*ignore, *restore] if segment_id not in segments]
    if unknown:
        raise ValueError(f"Unknown passage {unknown[0]}; reload the book and retry the line ignore")
    book_id = _book_id(document)
    from .renderer.run_locks import acquire_directory_lock
    lock_path = directory / UPDATE_LOCK
    try:
        lock = acquire_directory_lock(lock_path)
    except FileExistsError as exc:
        raise ValueError(f"An analysis revision of this book is already active; retry the "
                         f"line ignore when it finishes: {lock_path}") from exc
    try:
        _check_unchanged(directory, document, expected_manifest_hash)
        record = _load(directory, book_id)
        found, stale = resolve(record["ignored"] if record is not None else [], document)
        wanted = (set(found) | set(ignore)) - set(restore)
        if drop_stale:
            stale = []
        # In reading order, with each passage's current locator.
        entries = [entry_for(segment) for segment in document["segments"] if segment["id"] in wanted] + stale
        write_json(directory / FILENAME,
                   {"format": _FORMAT, "version": _VERSION, "book_id": book_id, "ignored": entries})
    finally:
        lock.rmdir()
    return frozenset(wanted), stale


def freeze(bundle, config):
    """Freeze this invocation's ignored segment IDs into ``config`` (like ``chapter_ignores.freeze``).

    A choice saved while a render runs applies to the next invocation, never
    mid-run. Stale choices refuse the render (``ValueError``).
    """
    from .chapter_ignores import bundle_document
    config[SNAPSHOT_KEY] = ignored_segments(Path(bundle["directory"]), bundle_document(bundle))
    return config[SNAPSHOT_KEY]


def planned(bundle, config):
    """The frozen ignored segment IDs, else this book's live choices (standalone planning)."""
    ignored = config.get(SNAPSHOT_KEY)
    if ignored is None:
        from .chapter_ignores import bundle_document
        ignored = ignored_segments(Path(bundle["directory"]), bundle_document(bundle))
    return ignored


def kept_rows(rows, ignored):
    """A chapter's rows without the ignored ones."""
    return [row for row in rows if row["id"] not in ignored] if ignored else rows


def included_bundle(bundle, ignored_chapters=frozenset(), ignored_lines=frozenset()):
    """The bundle restricted to what the plan still renders, for readiness checks only.

    Accent readiness and assignment then never wait on a voice only ignored
    chapters or lines use.
    """
    if not ignored_chapters and not ignored_lines:
        return bundle
    chapters = [dict(chapter, rows=kept_rows(chapter["rows"], ignored_lines))
                for index, chapter in enumerate(bundle["chapters"]) if index not in ignored_chapters]
    return dict(bundle, chapters=[chapter for chapter in chapters if chapter["rows"]])


def skipped_ranges(bundle, ignored):
    """``{block_id: [(start, end)]}`` of ignored lines, so name-tagging readiness skips their words."""
    ranges = {}
    if ignored:
        for chapter in bundle["chapters"]:
            for row in chapter["rows"]:
                if row["id"] in ignored:
                    ranges.setdefault(row["block_id"], []).append((row["start"], row["end"]))
    return ranges


def whole_blocks(bundle, ignored):
    """Block IDs every one of whose passages is ignored (legacy block-level readiness scans)."""
    if not ignored:
        return frozenset()
    rows = [row for chapter in bundle["chapters"] for row in chapter["rows"]]
    blocks = {row["block_id"] for row in rows if row["id"] in ignored}
    blocks -= {row["block_id"] for row in rows if row["id"] not in ignored}
    return frozenset(blocks)


def anchor_murmurs(spans, rows, ignored):
    """Murmur spans of a chapter moved off ignored lines: start at the first kept line, end at the last.

    A span all of whose lines are ignored is left out.
    """
    if not ignored or not spans:
        return spans
    order = [row["id"] for row in rows]
    kept = []
    for span in spans:
        if span["start"] not in order or span["until"] not in order:
            kept.append(span)
            continue
        inside = order[order.index(span["start"]):order.index(span["until"]) + 1]
        heard = [segment_id for segment_id in inside if segment_id not in ignored]
        if heard:
            kept.append(dict(span, start=heard[0], until=heard[-1]))
    return kept
