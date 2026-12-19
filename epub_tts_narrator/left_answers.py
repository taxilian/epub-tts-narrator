"""A person's "leave it as it is" answers to a rerun question, kept beside the book so it is not asked again.

Each check names its own book-local file and its own key (a digest of what it
proposed), so a changed proposal is asked about again. Written under the book's
update lock (``analysis_revision.update_book_file``).
"""

import json
from pathlib import Path


def left(directory, filename):
    """The keys a person left alone in ``filename`` beside the book."""
    file = Path(directory) / filename
    if not file.is_file() or file.is_symlink():
        return set()
    return {key for key in json.loads(file.read_text(encoding="utf-8")).get("left", []) if isinstance(key, str)}


def leave(directory, filename, key):
    """Remember that a person left the proposal ``key`` as it is."""
    from .analysis_revision import update_book_file

    def change(record):
        return dict(record, left=sorted(set(record.get("left", [])) | {key}))
    update_book_file(directory, filename, change, default={"version": 1, "left": []})
