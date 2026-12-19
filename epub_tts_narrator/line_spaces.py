"""The space a spoken line is heard in, when the narration says its voice rings there.

A line's ``voice_space`` (``{"space": small_room|hall|vast, "evidence": [...]}``)
comes only from the text: the narration beside the line says that its own
speaker's voice echoes, reverberates or rings out in a place
(``speech_cues.line_space``). It is one rule, used by the fresh narrator read
(``narrator_read.build_segments``) and on every ``analyze BOOK``
(``review_line_spaces``, no model), so a book read before the rule, or one
whose speakers changed since, gets the same spaces as a fresh read. The
renderer adds the space while the chapter is put together, after the voice's
own sound and before a line's equipment effect, so no take is rendered again
for it (``renderer/voice_sound.py``).
"""

from copy import deepcopy
from pathlib import Path

from .speech_cues import line_cues, speakers


def space_record(cue, block_id, block_text):
    """A line's ``voice_space`` from its ``speech_cues`` cue, or None."""
    clause = (cue or {}).get("space_clause")
    if not (cue or {}).get("space") or not clause or clause not in block_text:
        return None
    return {"space": cue["space"], "evidence": [{"block_id": block_id, "quote": clause}]}


def spaces(document):
    """segment id -> the ``voice_space`` the text gives it, for every dialogue line."""
    people = speakers(document["cast"])
    texts = {block["id"]: block["text"] for block in document["source"]["blocks"]}
    by_block = {}
    for segment in document["segments"]:
        by_block.setdefault(segment["block_id"], []).append(segment)
    found = {}
    for block_id, rows in by_block.items():
        cues = line_cues(rows, texts[block_id], people)
        for row in rows:
            record = space_record(cues.get(id(row)), block_id, texts[block_id]) if row["kind"] == "dialogue" else None
            if record is not None:
                found[row["id"]] = record
    return found


def with_spaces(document):
    """``(revised, added, removed)``: ``document`` with every line's space as the text gives it (None: unchanged).

    A person's choice (``basis: "user"``, review-ui ``a``) stays as it is.
    """
    wanted = spaces(document)
    revised, added, removed = deepcopy(document), 0, 0
    for segment in revised["segments"]:
        if (segment.get("voice_space") or {}).get("basis") == "user":
            continue
        value = wanted.get(segment["id"])
        if segment.get("voice_space") == value:
            continue
        if value is None:
            del segment["voice_space"]
            removed += 1
        else:
            added += "voice_space" not in segment
            segment["voice_space"] = value
    if not added and not removed and revised["segments"] == document["segments"]:
        return None, 0, 0
    return revised, added, removed


def set_space(document, segment_id, choice):
    """A person's choice for one line: a space (``LINE_SPACES``), ``none`` (the voice's own sound), or ``None`` to
    give the line back to the text's rule. Returns the revised document."""
    from .contracts import LINE_SPACES
    if choice is not None and choice not in (*LINE_SPACES, "none"):
        raise ValueError(f"Unknown space {choice!r}")
    revised = deepcopy(document)
    segment = next(row for row in revised["segments"] if row["id"] == segment_id)
    if segment.get("kind") != "dialogue":
        raise ValueError("Only a spoken line can be heard in a space of its own")
    segment.pop("voice_space", None)
    if choice is None:
        found = spaces(revised).get(segment_id)
        if found is not None:
            segment["voice_space"] = found
    else:
        segment["voice_space"] = {"space": choice, "basis": "user", "evidence": []}
    return revised


def review_line_spaces(directory, progress=print):
    """``analyze BOOK``: give every line the space the text gives it; True when saved. No model, no question."""
    from .analysis_revision import publish, read_for_revision
    directory = Path(directory).resolve()
    document, _, receipt = read_for_revision(directory)
    revised, added, removed = with_spaces(document)
    if revised is None:
        return False
    publish({directory: revised}, "attribution", receipt, progress=progress, label="the lines' spaces")
    changed = sum(1 for old, new in zip(document["segments"], revised["segments"])
                  if old.get("voice_space") != new.get("voice_space"))
    progress(f"Lines heard in a space the text describes: {added} added, {removed} removed, "
             f"{changed - added - removed} changed.")
    return True
