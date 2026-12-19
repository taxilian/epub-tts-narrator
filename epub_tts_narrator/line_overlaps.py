"""Lines different characters say at the same moment: heard over each other, as the text shows.

By the speaker rules (``voice_rules.SPEAKER_RULES``), the same words said
together are everyone's (``simultaneous_speakers``), and different words at
the same moment overlap or interrupt, as the text shows. A line's ``overlap``
(``{"mode", "basis", "evidence"}``) says how it meets the spoken line just
before it:

* ``together``: it starts with that line ("They spoke at the same moment.",
  "both shouted at once");
* ``interrupt``: it cuts in before that line ends (`"No," Lena cut in.`,
  "she interrupted").

The text decides, by one rule in code beside the other speech cues, used by
the fresh narrator read and on every ``analyze BOOK`` (``review_line_overlaps``,
no model), so every pass gives a book the same overlaps. Only two lines that
follow each other with no words between them can overlap (a tag read between
them must be heard), said by different speakers in different words; the
narration right after the later line (the rest of its paragraph, or the next
paragraph's first sentence when its paragraph ends with it) says so. For an
interruption its subject is the later line's own speaker; for "together" it
names several people. Negated words ("without interrupting") give nothing.

A person's choice (``basis: "user"``, mode ``none`` to keep two lines apart)
is never replaced; ``review-ui`` sets it. The renderer mixes the later line
over the earlier one while the chapter is put together (``renderer/bundle.make_plan``
moves the mode onto the chapter, ``line_overlaps``), so no take is rendered again.
"""

import re
from copy import deepcopy
from pathlib import Path

from .contracts import LINE_OVERLAPS
from .speech_cues import _about, _NEGATION, _SENTENCES, speakers

_TOGETHER = re.compile(r"\b(?:at\s+the\s+(?:same|very\s+same)\s+(?:time|moment|instant)|at\s+once|simultaneously|"
                       r"in\s+the\s+same\s+breath|over\s+(?:each\s+other|one\s+another|the\s+top\s+of\s+each\s+other)|"
                       r"in\s+chorus\s+with\s+different)\b", re.IGNORECASE)
_SEVERAL = re.compile(r"^\W*(?:(?i:they|both|we|the\s+two|the\s+pair|all\s+(?:of\s+them|three|four)|everyone)|"
                      r"[A-Z][\w'’-]*\s+and\s+[A-Z][\w'’-]*)\b")
_SPEAKING = re.compile(r"\b(?:sp(?:oke|eak\w*)|said|say\w*|talk\w*|answer\w*|repl\w*|shout\w*|yell\w*|cr(?:ied|y\w*)|"
                       r"call\w*|blurt\w*|exclaim\w*|ask\w*|burst\s+out)\b", re.IGNORECASE)
_INTERRUPT = re.compile(r"\b(?:cut(?:s|ting)?\s+(?:in|across|(?:him|her|them|me|us|you|[A-Z][\w'’-]*)\s+off|off)|"
                        r"interrupt(?:s|ed|ing)?|br(?:oke|eaks?|eaking)\s+in|talk(?:s|ed|ing)?\s+over|"
                        r"sp(?:oke|eaks?|eaking)\s+over|overr(?:ode|ides?|iding))\b", re.IGNORECASE)


def overlap_record(mode, block_id, quote):
    return {"mode": mode, "basis": "analysis", "evidence": [{"block_id": block_id, "quote": quote}]}


def _first_sentence(text):
    pieces = [piece.strip() for piece in _SENTENCES.split(text) if piece.strip(" ,;:—–-\"“”")]
    return pieces[0] if pieces else None


def _mode(clause, speaker):
    """``interrupt``/``together`` when ``clause`` says the line it follows was said over the one before."""
    for match in _INTERRUPT.finditer(clause):
        if not _NEGATION.search(clause[:match.start()]) and _about(clause, speaker):
            return "interrupt"
    for match in _TOGETHER.finditer(clause):
        if (not _NEGATION.search(clause[:match.start()]) and _SEVERAL.search(clause)
                and _SPEAKING.search(clause)):
            return "together"
    return None


def overlaps(document):
    """segment id -> the ``overlap`` the text gives that line, for every line the text says meets the one before."""
    people = speakers(document["cast"])
    blocks = document["source"]["blocks"]
    position = {block["id"]: index for index, block in enumerate(blocks)}
    ordered = sorted(document["segments"], key=lambda row: (position[row["block_id"]], row["start"]))
    found = {}
    for index in range(1, len(ordered)):
        before, line = ordered[index - 1], ordered[index]
        if (before.get("kind") != "dialogue" or line.get("kind") != "dialogue"
                or before.get("simultaneous_speakers") or line.get("simultaneous_speakers")
                or not before.get("role_id") or not line.get("role_id") or before["role_id"] == line["role_id"]
                or line.get("role_id") not in people
                or before["text"].strip(" “”\"'‘’").casefold() == line["text"].strip(" “”\"'‘’").casefold()):
            continue
        first, second = blocks[position[before["block_id"]]], blocks[position[line["block_id"]]]
        if first["chapter_id"] != second["chapter_id"]:
            continue
        if first["id"] == second["id"]:
            between = first["text"][before["end"]:line["start"]]
        elif position[second["id"]] == position[first["id"]] + 1:
            between = first["text"][before["end"]:] + second["text"][:line["start"]]
        else:
            continue
        if re.search(r"\w", between):
            continue  # a tag read between them must be heard
        after_block, after = second, second["text"][line["end"]:]
        clause = _first_sentence(after)
        if clause is None and position[second["id"]] + 1 < len(blocks):
            following = blocks[position[second["id"]] + 1]
            spoken_first = any(row["block_id"] == following["id"] and row.get("kind") != "narration"
                               and row["start"] == 0 for row in document["segments"])
            if following["chapter_id"] == second["chapter_id"] and not spoken_first:
                after_block, clause = following, _first_sentence(following["text"])
        if not clause or clause not in after_block["text"]:
            continue
        mode = _mode(clause, people[line["role_id"]])
        if mode is not None:
            found[line["id"]] = overlap_record(mode, after_block["id"], clause)
    return found


def with_overlaps(document):
    """``(revised, added, removed)``: ``document`` with every line's overlap as the text gives it (None: unchanged).

    A person's choice stays as it is.
    """
    wanted = overlaps(document)
    revised, added, removed = deepcopy(document), 0, 0
    for segment in revised["segments"]:
        current = segment.get("overlap")
        if (current or {}).get("basis") == "user":
            continue
        value = wanted.get(segment["id"])
        if current == value:
            continue
        if value is None:
            del segment["overlap"]
            removed += 1
        else:
            added += current is None
            segment["overlap"] = value
    if not added and not removed and revised["segments"] == document["segments"]:
        return None, 0, 0
    return revised, added, removed


def set_overlap(document, segment_id, mode):
    """A person's choice for one line: ``together``, ``interrupt`` or ``none`` (kept apart); ``None`` gives the
    line back to the text's rule. Returns the revised document."""
    if mode is not None and mode not in (*LINE_OVERLAPS, "none"):
        raise ValueError(f"Unknown overlap {mode!r}")
    revised = deepcopy(document)
    segment = next(row for row in revised["segments"] if row["id"] == segment_id)
    if segment.get("kind") != "dialogue":
        raise ValueError("Only a spoken line can overlap the line before it")
    if mode is None:
        segment.pop("overlap", None)
        found = overlaps(revised).get(segment_id)
        if found is not None:
            segment["overlap"] = found
    else:
        segment["overlap"] = {"mode": mode, "basis": "user", "evidence": []}
    return revised


def review_line_overlaps(directory, progress=print):
    """``analyze BOOK``: give every line the overlap the text gives it; True when saved. No model, no question."""
    from .analysis_revision import publish, read_for_revision
    directory = Path(directory).resolve()
    document, _, receipt = read_for_revision(directory)
    revised, added, removed = with_overlaps(document)
    if revised is None:
        return False
    publish({directory: revised}, "attribution", receipt, progress=progress, label="the lines said over each other")
    changed = sum(1 for old, new in zip(document["segments"], revised["segments"])
                  if old.get("overlap") != new.get("overlap"))
    progress(f"Lines said over the line before them: {added} added, {removed} removed, "
             f"{changed - added - removed} changed.")
    return True
