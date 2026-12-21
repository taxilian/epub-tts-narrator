"""Unsaved review edits kept across a server restart (stdlib; WEB_DESIGN.md §5).

Journaled to ``state_dir/review-edits/`` (private folder: it holds book text), keyed by the book ID
and the manifest hash the edits were made on. A journal is offered back, never applied by itself;
it is dropped on Save or Discard, or when it no longer matches the book.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def _path(state_dir: Path, book_id: str) -> Path:
    return Path(state_dir) / "review-edits" / (hashlib.sha256(book_id.encode()).hexdigest()[:32] + ".json")


def save(state_dir, book_id, manifest_sha256, edits: dict):
    """Keep ``edits`` (pending, new characters, taken-in characters); nothing to keep removes the journal."""
    path = _path(state_dir, book_id)
    if not any(edits.values()):
        drop(state_dir, book_id)
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = {"book_id": book_id, "manifest_sha256": manifest_sha256, "edits": edits}
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".journal-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load(state_dir, book_id, manifest_sha256):
    """The journaled edits made on this very book version, else None (a journal of another version is dropped)."""
    path = _path(state_dir, book_id)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(record, dict) or record.get("book_id") != book_id
            or record.get("manifest_sha256") != manifest_sha256 or not isinstance(record.get("edits"), dict)):
        drop(state_dir, book_id)
        return None
    return record["edits"]


def drop(state_dir, book_id):
    _path(state_dir, book_id).unlink(missing_ok=True)
