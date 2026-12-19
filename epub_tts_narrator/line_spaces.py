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

    A person's choice (``basis: "user"``, review-ui ``a``) stays as it is (``line_rules``).
    """
    from .line_rules import apply_rule
    return apply_rule(document, "voice_space", spaces(document))


def set_space(document, segment_id, choice):
    """A person's choice for one line: a space (``LINE_SPACES``), ``none`` (the voice's own sound), or ``None`` to
    give the line back to the text's rule. Returns the revised document."""
    from .contracts import LINE_SPACES
    from .line_rules import person_choice
    if choice is not None and choice not in (*LINE_SPACES, "none"):
        raise ValueError(f"Unknown space {choice!r}")
    return person_choice(document, segment_id, "voice_space", None if choice is None else {"space": choice}, spaces)


def review_line_spaces(directory, progress=print):
    """``analyze BOOK``: give every line the space the text gives it; True when saved. No model, no question."""
    from .line_rules import review
    return review(directory, "voice_space", spaces, "the lines' spaces",
                  "Lines heard in a space the text describes", progress)
