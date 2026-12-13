"""Digests that records of "checked since it last changed" keep, computed one way.

The stored values never change with this module: ``text_digest`` is the full
SHA-256 hex of a text's UTF-8 bytes (``split_check`` records it whole,
``narration_spans`` its first 16 characters, ``voice_changes`` of its own
line keys), and ``notes_digest`` the digest a check made under a person's
notes is recorded with (None without notes; ``attribution_recheck``,
``series_notes``, ``voice_changes``).
"""

import hashlib


def text_digest(text):
    """The SHA-256 hex digest of ``text``'s UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def notes_digest(notes):
    """The digest of a person's notes, stripped; None when there are none."""
    notes = (notes or "").strip()
    return text_digest(notes) if notes else None
