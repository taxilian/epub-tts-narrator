"""A person's corrections of the words a passage says (review-ui ``x``), kept across reruns.

A correction is an ordinary speech edit (``speech_normalization`` with its derived
``spoken_text``, ``spoken_text.build_spoken``) marked ``basis: "user"`` and carrying
no delivery direction of its own. The book's text (``segment["text"]``, the source)
never changes, so citations, offsets and the source fingerprint stay as they are;
only the spoken form differs, so only the corrected passage gets a new chunk
identity and renders again.

Words. A model's spelling edit may only respell: it must keep every source word in
order (``speech_normalization._guard_edit``). Fixing a typo changes a word, so a
person's correction may replace words; what it may not do is remove all the words
of the span it changes or add words from nothing. Each edit replaces words with
words: an inserted or deleted word, a punctuation-only change and a whitespace
change are each widened to the neighbouring word (deleting the doubled "the" in
"the the cat" is the edit "the the" -> "the"), and a passage can never be left
without words. The book's own wording stays in the source and is shown beside the
correction, and the rendered take is verified against the corrected words.

Reruns. Every publication puts a person's corrections back where a rebuild of the
passage lost them (``carry``): ``analysis_revision._revise_directories`` for every
revision scope (attribution rechecks, direction review and refresh, speaker and cast
checks, ``verify-attribution``, ``recheck``) and ``book_update.merge_update`` for
updates from a new EPUB and split re-reads. A correction moves with its words: into
the same paragraph when its text is unchanged, into the piece of a paragraph the
EPUB now divides, and into an edited paragraph only where the corrected words still
occur once (or once with the same words around them). A correction that no longer
fits is reported by paragraph ID, never guessed.
"""

from __future__ import annotations

from copy import deepcopy
from difflib import SequenceMatcher
import re

from .inline_performance import _DropAudit, _annotations, _row_controls
from .performance_plan import PERFORMANCE_VERSION, text_sha256, validate_performance
from .spoken_text import build_spoken, effective_delivery


BASIS = "user"
REASON = "Corrected by a person in review-ui."
CONTEXT_CHARACTERS = 24
_TOKENS = re.compile(r"\w+(?:['’]\w+)*|\s+|[^\w\s]")


def person_edits(segment):
    """The person's corrections of this passage's words (row-local speech edits)."""
    return [edit for edit in segment.get("speech_normalization", {}).get("edits", []) if edit.get("basis") == BASIS]


def corrected(segment):
    """Whether a person changed the words this passage says."""
    return bool(person_edits(segment))


def _rebuild(row, edits):
    """``row`` saying ``edits`` (row-local, ordered); controls re-anchored through the source.

    Returns ``(row, dropped)``: a control inside words that changed has no place in
    the new spoken form and is dropped (counted), the rest keep their source position.
    """
    audit = _DropAudit([])
    controls = [item for item in _annotations(row, row["block_id"], audit) if item["kind"] != "edit"]
    result = deepcopy(row)
    had_controls = "performance_controls" in result
    for key in ("speech_normalization", "performance_controls", "spoken_text"):
        result.pop(key, None)
    if edits:
        result["speech_normalization"] = {"version": 1, "edits": deepcopy(edits)}
    spoken, spans = build_spoken(result)
    if edits or "performance" in result:
        # The contract keeps the derived spoken form beside edits and bracket metadata.
        result["spoken_text"] = spoken
    placed = _row_controls(0, [result], spoken, spans, controls, row["block_id"], audit)
    if placed or had_controls:
        result["performance_controls"] = validate_performance(
            {"version": row.get("performance_controls", {}).get("version", PERFORMANCE_VERSION),
             "text_sha256": text_sha256(spoken), "controls": placed}, spoken)
    effective_delivery(result)
    return result, len(audit.drops)


def book_words(segment):
    """What the passage would say without the person's corrections (the book's own wording)."""
    if not corrected(segment):
        return build_spoken(segment)[0]
    others = [edit for edit in segment["speech_normalization"]["edits"] if edit.get("basis") != BASIS]
    return build_spoken(_rebuild(segment, others)[0])[0]


def restore(segment):
    """The passage without the person's corrections: it says the book's words again."""
    others = [edit for edit in segment.get("speech_normalization", {}).get("edits", []) if edit.get("basis") != BASIS]
    return _rebuild(segment, others)[0]


def _has_word(text):
    return any(character.isalnum() for character in text)


def _hunks(old, new, replaced):
    """Token hunks ``[old_start, old_end, new_start, new_end]`` widened to the rules above."""
    old_tokens, new_tokens = _TOKENS.findall(old), _TOKENS.findall(new)
    offsets = [0]
    for token in old_tokens:
        offsets.append(offsets[-1] + len(token))
    hunks = [[i1, i2, j1, j2] for tag, i1, i2, j1, j2 in
             SequenceMatcher(None, old_tokens, new_tokens, autojunk=False).get_opcodes() if tag != "equal"]

    def need(hunk):
        i1, i2, j1, j2 = hunk
        before, after = "".join(old_tokens[i1:i2]), "".join(new_tokens[j1:j2])
        if not before.strip() or not after.strip() or _has_word(before) != _has_word(after):
            return "word"
        x, y = offsets[i1], offsets[i2]
        for start, end in replaced:
            if start < y and x < end and not (x <= start and end <= y):
                # Part of an earlier spelling edit: the whole of it is rewritten together.
                return "left" if start < x else "right"
        return None

    changed = True
    while changed:
        changed = False
        for index, hunk in enumerate(hunks):
            wanted = need(hunk)
            if wanted is None:
                continue
            low = hunks[index - 1][1] if index else 0
            high = hunks[index + 1][0] if index + 1 < len(hunks) else len(old_tokens)
            if wanted in ("word", "left") and hunk[0] > low:
                hunk[0] -= 1
                hunk[2] -= 1
            elif wanted in ("word", "left") and index:
                previous = hunks.pop(index - 1)
                hunk[0], hunk[2] = previous[0], previous[2]
            elif hunk[1] < high:
                hunk[1] += 1
                hunk[3] += 1
            elif index + 1 < len(hunks):
                following = hunks.pop(index + 1)
                hunk[1], hunk[3] = following[1], following[3]
            else:
                raise ValueError("A passage can't be left without words; empty the text to restore the book's words")
            changed = True
            break
    new_offsets = [0]
    for token in new_tokens:
        new_offsets.append(new_offsets[-1] + len(token))
    return [(offsets[i1], offsets[i2], new_offsets[j1], new_offsets[j2]) for i1, i2, j1, j2 in hunks]


def _source_bounds(spans, start, end):
    """Row-local source bounds of the spoken range ``[start, end)`` (widened to whole replacements)."""
    first = next(span for span in spans if span["spoken_start"] <= start < span["spoken_end"])
    last = next(span for span in spans if span["spoken_start"] < end <= span["spoken_end"])
    a = (first["source_start"] + start - first["spoken_start"] if first["kind"] == "source"
         else first["source_start"])
    b = last["source_start"] + end - last["spoken_start"] if last["kind"] == "source" else last["source_end"]
    return a, b


def edit_spoken_text(segment, text):
    """Return the passage saying ``text``; empty ``text`` restores the book's words.

    Raises ``ValueError`` (shown to the person) when the text cannot be said as an
    edit of this passage. Leading and trailing spaces of the passage are kept.
    """
    if not isinstance(text, str):
        raise ValueError("The passage's text must be a string")
    if not text.strip():
        return restore(segment)
    current, spans = build_spoken(segment)
    if "\n" not in current:
        # One paragraph: a line break typed in the editor is a space.
        text = re.sub(r"\s*[\r\n]+\s*", " ", text)
    lead = current[:len(current) - len(current.lstrip())]
    trail = current[len(current.rstrip()):]
    wanted = lead + text.strip() + trail
    if wanted == current:
        return deepcopy(segment)
    if _has_word(current) and not _has_word(wanted):
        raise ValueError("A passage can't be left without words; empty the text to restore the book's words")
    if any(character in wanted for character in "[]<>"):
        raise ValueError("Square and angle brackets are control syntax; leave them out of the passage's text")
    existing = segment.get("speech_normalization", {}).get("edits", [])
    row_start = segment["start"]
    replaced = [(span["spoken_start"], span["spoken_end"]) for span in spans if span["kind"] == "replacement"]
    edits, absorbed = [], set()
    for x, y, nx, ny in _hunks(current, wanted, replaced):
        a, b = _source_bounds(spans, x, y)
        a, b = a - row_start, b - row_start
        directions = []
        for index, edit in enumerate(existing):
            if edit["start"] < b and a < edit["end"]:
                absorbed.add(index)
                if edit["direction"].strip() and edit["direction"] not in directions:
                    directions.append(edit["direction"])
        replacement, original = wanted[nx:ny], segment["text"][a:b]
        if replacement == original:
            continue  # The book's own words typed back: no correction here.
        direction = "; ".join(directions)
        edits.append({"start": a, "end": b, "original": original, "replacement": replacement,
                      "direction": direction if len(direction) <= 240 else directions[0],
                      "reason": REASON, "basis": BASIS})
    kept = [edit for index, edit in enumerate(existing) if index not in absorbed]
    try:
        result, _ = _rebuild(segment, sorted(kept + edits, key=lambda edit: edit["start"]))
    except ValueError as exc:
        raise ValueError(f"This text can't be said as an edit of the passage: {exc}") from None
    if build_spoken(result)[0] != wanted:
        raise ValueError("This passage's bracketed text can't be corrected here; its spoken form would change "
                         "beyond the words typed")
    return result


def _occurrences(text, word):
    found, at = [], text.find(word)
    while at != -1:
        found.append(at)
        at = text.find(word, at + 1)
    return found


def _boundary(text, start, end):
    """Whether a word continues across either end of ``text[start:end]``."""
    return (start > 0 and text[start - 1].isalnum() and text[start].isalnum(),
            end < len(text) and text[end - 1].isalnum() and text[end].isalnum())


def _locate(block_id, start, end, original, old_texts, new_texts, block_map, split_blocks):
    """Where the block-relative ``[start, end)`` of an old paragraph is in the new source, or None."""
    old = old_texts.get(block_id)
    if old is None:
        return None
    if new_texts.get(block_id) == old:
        return block_id, start, end
    if block_id in split_blocks:
        # The pieces are the old paragraph divided (``epub.piece_offsets``, as ``book_update._split_segments``).
        from .epub import piece_offsets
        pieces = split_blocks[block_id]
        offsets = piece_offsets(old, [new_texts[piece] for piece in pieces]) or []
        for piece, low in zip(pieces, offsets):
            high = low + len(new_texts[piece])
            if low <= start and end <= high:
                return piece, start - low, end - low
        return None
    candidates = block_map.get(block_id, [block_id] if block_id in new_texts else [])
    shape = _boundary(old, start, end)
    found = [(piece, at) for piece in candidates if piece in new_texts
             for at in _occurrences(new_texts[piece], original)
             if _boundary(new_texts[piece], at, at + len(original)) == shape]
    if len(found) != 1:
        before, after = old[max(0, start - CONTEXT_CHARACTERS):start], old[end:end + CONTEXT_CHARACTERS]
        found = [(piece, at) for piece, at in found if new_texts[piece][:at].endswith(before)
                 and new_texts[piece][at + len(original):].startswith(after)]
    if len(found) != 1:
        return None
    piece, at = found[0]
    return piece, at, at + len(original)


def carry(before, after, *, block_map=None, split_blocks=None):
    """``after`` with ``before``'s corrections put back where a rebuild lost them.

    Returns ``(document, report)``; ``report`` has ``restored`` (how many were put
    back) and ``lost`` (paragraph IDs whose correction no longer fits). A correction
    already there, or a newer correction of the same words, is left as it is. The
    input documents are not changed.
    """
    people = [(row["block_id"], row["start"] + edit["start"], row["start"] + edit["end"], edit)
              for row in before.get("segments", []) for edit in person_edits(row)]
    report = {"restored": 0, "lost": []}
    if not people:
        return after, report
    old_texts = {block["id"]: block["text"] for block in before["source"]["blocks"]}
    new_texts = {block["id"]: block["text"] for block in after["source"]["blocks"]}
    result = deepcopy(after)
    for block_id, start, end, edit in people:
        target = _locate(block_id, start, end, edit["original"], old_texts, new_texts,
                         block_map or {}, split_blocks or {})
        index = None if target is None else next(
            (position for position, row in enumerate(result["segments"]) if row["block_id"] == target[0]
             and row["start"] <= target[1] and target[2] <= row["end"]), None)
        if index is None:
            report["lost"].append(block_id)
            continue
        row = result["segments"][index]
        a, b = target[1] - row["start"], target[2] - row["start"]
        current = row.get("speech_normalization", {}).get("edits", [])
        if any(other.get("basis") == BASIS and other["start"] < b and a < other["end"] for other in current):
            continue
        moved = dict(deepcopy(edit), start=a, end=b)
        try:
            rebuilt, _ = _rebuild(row, sorted([other for other in current if not (other["start"] < b and a < other["end"])]
                                              + [moved], key=lambda item: item["start"]))
        except ValueError:
            report["lost"].append(block_id)
            continue
        result["segments"][index] = rebuilt
        report["restored"] += 1
    return result, report


def describe(report):
    """Log lines for a ``carry`` report: counts and paragraph IDs, never book text."""
    lines = []
    if report["restored"]:
        lines.append(f"Kept {report['restored']} text correction(s) you made in review-ui.")
    if report["lost"]:
        shown = sorted(set(report["lost"]))
        lines.append(f"{len(report['lost'])} text correction(s) you made in review-ui no longer fit their "
                     f"paragraph's new text and were left out (paragraphs {', '.join(shown[:8])}"
                     f"{' and more' if len(shown) > 8 else ''}); check them in review-ui.")
    return lines
