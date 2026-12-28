"""Editable voice-sharing choices belong to a book, never global settings."""

from pathlib import Path

from .common import read_json
from .voice_bindings import validate_aliases


def _read_record(path):
    """The book's alias file as saved, format checked, or None when there is none.

    Version 1 holds the voices a person made share another's recording
    (``aliases``); version 2 adds ``own_voices``: voices a person gave their
    own recording although something ties them to another voice (the cast
    ties a character's narration to that character's voice,
    ``voice_bindings.canonical_aliases``; an earlier book may have saved a
    link). A file with no own voices is written as version 1, as before.
    """
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError("Book voice-aliases.json must be a regular, nonsymlink file")
    record = read_json(path)
    version = record.get("version") if isinstance(record, dict) else None
    fields = {"format", "version", "series_id", "book_id", "aliases"} | ({"own_voices"} if version == 2 else set())
    if (not isinstance(record, dict) or set(record) != fields
            or record.get("format") != "audiobook-book-voice-aliases"
            or type(version) is not int or version not in (1, 2)):
        raise ValueError("Invalid book voice aliases or aliases belong to another book/series")
    own = record.get("own_voices", [])
    if (not isinstance(own, list) or len(set(own)) != len(own)
            or any(not isinstance(item, str) or not item.strip() for item in own)
            or (version == 2 and not own) or set(own) & set(record["aliases"] if isinstance(record["aliases"], dict) else {})):
        raise ValueError("Book voice-aliases.json own_voices must list distinct voice IDs that share no recording here")
    return record


def _book_record(path, series_id, book_id, allowed_ids):
    record = _read_record(path)
    if record is None:
        return None
    if record.get("series_id") != series_id or record.get("book_id") != book_id:
        raise ValueError("Invalid book voice aliases or aliases belong to another book/series")
    aliases = validate_aliases(record["aliases"])
    if (set(aliases) | set(aliases.values()) | set(record.get("own_voices", []))) - set(allowed_ids):
        raise ValueError("Book voice aliases must use exact voice IDs from this book or its ancestors")
    return record


def read_book_aliases(path, series_id, book_id, allowed_ids):
    record = _book_record(path, series_id, book_id, allowed_ids)
    return {} if record is None else validate_aliases(record["aliases"])


def read_book_own_voices(path, series_id, book_id, allowed_ids):
    """The voices a person gave their own recording in this book (``own_voices``)."""
    record = _book_record(path, series_id, book_id, allowed_ids)
    return frozenset() if record is None else frozenset(record.get("own_voices", []))


def own_voices(directories):
    """Every voice given its own recording by a person in any of ``directories`` (a book and its earlier books)."""
    found = set()
    for directory in directories:
        record = _read_record(Path(directory) / "voice-aliases.json")
        if record is not None:
            found.update(record.get("own_voices", []))
    return frozenset(found)


def book_own_voices(bundle, config=None):
    """``own_voices`` of ``bundle``'s book and its earlier books (``config["_voice_parents"]``)."""
    directory = bundle.get("directory") if isinstance(bundle, dict) else None
    if directory is None:
        return frozenset()
    return own_voices([directory, *((config or {}).get("_voice_parents") or [])])


def alias_record(bundle, config, aliases, own_voices=()):
    record = {"format": "audiobook-book-voice-aliases", "version": 1,
              "series_id": config["voices"]["series_id"], "book_id": bundle["source"]["book"]["id"],
              "aliases": validate_aliases(aliases)}
    if own_voices:
        record.update(version=2, own_voices=sorted(set(own_voices)))
    return record


def edit_book_aliases(bundle, config, *, assignments=(), removals=(), own=(), store_held=False):
    """Validate a proposed local policy against the chain before publishing it.

    ``assignments`` make voices share another's recording, ``removals`` drop
    this book's own such links, and ``own`` gives voices their own recording
    although something else ties them to another voice (``own_voices``). A
    voice a person makes share again leaves ``own_voices``. ``store_held``: the
    caller already holds the voice store's lock (an open cast does while a voice is made).
    """
    from .book_context import voice_store
    from .run_locks import BRIEF_WAITS, holding
    path = Path(bundle["directory"]) / "voice-aliases.json"
    store = voice_store(bundle, config)
    if not assignments and not removals and not own:
        return {"path": str(path), "local": store.alias_loader(), "own": sorted(store.own_voices(local=True)),
                "effective": store._alias_mapping()}
    # Serialize policy commands in this book; no ancestor file is changed.
    with holding(path.with_name(".voice-aliases.lock"),
                 busy="Book voice aliases are being edited; retry after the current edit",
                 waits=BRIEF_WAITS):
        return _edit_aliases(bundle, config, store, path, assignments, removals, own, store_held)


def _edit_aliases(bundle, config, store, path, assignments, removals, own=(), store_held=False):
    from .book_context import voice_store
    from .common import write_json
    voice_lock = None
    try:
        voice_lock = None if store_held else store.lock()
        original = store.alias_loader()
        original_own = store.own_voices(local=True)
        aliases, own_now = dict(original), set(original_own)
        for source in removals:
            aliases.pop(source, None)
        for source in own:
            aliases.pop(source, None)
            own_now.add(source)
        for source, target in assignments:
            aliases[source] = target
            own_now.discard(source)
        record = alias_record(bundle, config, aliases, own_now)
        # Build a fresh local store with the candidate policy without writing it.
        proposed = voice_store(bundle, config, local_aliases=record["aliases"],
                               local_own=record.get("own_voices", []))
        effective = proposed._alias_mapping()
        # Reject a symlink, malformed identity, or concurrent manual file change
        # by reading the current policy again before replacing its regular file.
        ids = (config["voices"]["series_id"], bundle["source"]["book"]["id"], proposed.book_voice_ids)
        if original != read_book_aliases(path, *ids) or original_own != read_book_own_voices(path, *ids):
            raise ValueError("Book voice aliases changed during editing; retry")
        write_json(path, record)
        return {"path": str(path), "local": record["aliases"], "own": list(record.get("own_voices", [])),
                "effective": effective}
    finally:
        if voice_lock is not None:
            voice_lock.rmdir()
