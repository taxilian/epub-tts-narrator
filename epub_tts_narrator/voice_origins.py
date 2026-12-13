"""Where each voice came from: the passage that made the analysis (or a person) create it.

A voice record may carry ``origin``: ``{"kind", "evidence": [{block_id, quote}], "reason"?}``
(FORMAT.md). ``kind`` names the path that created it (``KINDS``); ``evidence`` cites the
passage it was created from, so a person meeting an unfamiliar voice in the cast list can
find it in the book. Each creation path records it as it makes the voice; a fresh analysis
fills the voices its own read made (``fill``). It cites this book's text only: a voice an
earlier book gave this one (``series_origin``) carries none (``without_origin``), and a
book update moves its citations like every other one (``book_update.rebind_citations``).
Books saved before origins were kept have none; ``describe`` then shows the voice's first
line instead.
"""

from __future__ import annotations

from copy import deepcopy

from .contracts import SPOKEN_KINDS as _SPOKEN

# What made each kind of voice, in the words the cast screen shows.
KINDS = {
    "narrator_read": "the narrator read found this character speaking here",
    "casting": "casting found this character here",
    "known_speaker": "a check gave this line to a character the book already knew, who had no voice yet",
    "split": "a check found this character's lines under another entry and split them off",
    "person": "you made it while choosing who says this passage",
    "changed_voice": "the character's voice changes here",
    "group_voice": "one of a group's several voices",
    "narration": "this character tells this part of the narration",
}
QUOTE_LIMIT = 160
MAX_REASON = 240


def citation(text, block_id, start=0, end=None, *, limit=QUOTE_LIMIT):
    """``{block_id, quote}``: the words of ``text[start:end]`` from its first word, cut at a word near
    ``limit`` characters, so the quote stays an exact piece of the paragraph. None when it has no words."""
    end = len(text) if end is None else end
    while start < end and text[start].isspace():
        start += 1
    piece = text[start:end].rstrip()
    if len(piece) > limit:
        cut = piece.rfind(" ", 0, limit)
        piece = piece[:cut if cut > limit // 2 else limit].rstrip()
    return {"block_id": block_id, "quote": piece} if piece else None


def segment_citation(document, segment):
    """The citation of one line, from its paragraph's own text."""
    blocks = {block["id"]: block["text"] for block in document["source"]["blocks"]}
    text = blocks.get(segment["block_id"])
    if text is None:
        return None
    return citation(text, segment["block_id"], segment["start"], segment["end"])


def make(kind, evidence, reason=""):
    """An origin record; ``evidence`` drops empty citations."""
    if kind not in KINDS:
        raise ValueError(f"Unknown voice origin kind {kind!r}")
    record = {"kind": kind, "evidence": [deepcopy(item) for item in evidence if item]}
    reason = " ".join((reason or "").split())[:MAX_REASON]
    if reason:
        record["reason"] = reason
    return record


def _speakers(segment):
    if "simultaneous_speakers" in segment:
        return [(item.get("role_id"), item.get("voice_id")) for item in segment["simultaneous_speakers"]]
    return [(segment.get("role_id"), segment.get("voice_id"))] if segment.get("role_id") else []


def first_line(document, *, voices=(), roles=()):
    """The first line (spoken lines before narration) on any of ``voices`` or ``roles``, or None."""
    voices, roles = set(voices), set(roles)
    lines = [segment for segment in document["segments"]
             if any(voice in voices or role in roles for role, voice in _speakers(segment))]
    lines.sort(key=lambda segment: segment.get("kind") not in _SPOKEN)
    for segment in lines:
        found = segment_citation(document, segment)
        if found is not None:
            return found
    return None


def _valid(document, item):
    blocks = {block["id"]: block["text"] for block in document["source"]["blocks"]}
    return (isinstance(item, dict) and isinstance(item.get("quote"), str) and item["quote"]
            and item["quote"] in blocks.get(item.get("block_id"), ""))


def derive(document, voice_id, kind):
    """The origin a fresh analysis records for one of its own voices (``kind``: its path for a
    character's own voice), from what made it: a changed voice's change, a pool voice's group,
    a narration voice's first narration, a character's first line (or, for ``casting``, the
    quotation casting found it by). None for a voice no character, role or group owns."""
    cast = document["cast"]
    voice = next(item for item in cast["voices"] if item["id"] == voice_id)
    characters = cast["characters"]
    own = next((item for item in characters if item.get("voice_id") == voice_id), None)
    roles = [role for role in cast["roles"] if role.get("voice_id") == voice_id]
    names = {item["id"]: item["name"] for item in characters}
    derived = voice.get("derived_from")
    if isinstance(derived, dict):
        owner = next((item for item in characters if item.get("voice_id") == derived.get("voice_id")), None)
        evidence = [item for item in derived.get("evidence", []) if _valid(document, item)][:1]
        return make("changed_voice", evidence or [first_line(document, voices=[voice_id])],
                    f"{owner['name'] if owner else 'A character'}'s voice changes ({derived.get('kind')}).")
    if voice.get("member_of"):
        group = next((item for item in characters if item.get("voice_id") == voice["member_of"]), None)
        evidence = [item for item in ((group or {}).get("group") or {}).get("evidence", [])
                    if _valid(document, item)][:1]
        name = group["name"] if group else voice["member_of"]
        return make("group_voice", evidence or [first_line(document, voices=[voice["member_of"]])],
                    f"One of the voices {name} is heard as.")
    if own is not None:
        quoted = [item for item in own.get("evidence", []) if _valid(document, item)][:1]
        own_roles = [role["id"] for role in cast["roles"] if role.get("character_id") == own["id"]]
        # Its first line, else the first narration it tells (a first-person teller who never speaks).
        line = first_line(document, voices=[voice_id]) or first_line(document, roles=own_roles)
        evidence = (quoted or [line]) if kind == "casting" else ([line] if line else quoted)
        return make(kind, evidence, f"New character {own['name']}.")
    if roles and all(role.get("kind") == "narration" for role in roles):
        teller = next((names[role["character_id"]] for role in roles if role.get("character_id") in names), None)
        return make("narration", [first_line(document, voices=[voice_id])],
                    f"Narration told by {teller}." if teller else "The book's narration.")
    return None


def fill(document, kind, *, voice_ids=None):
    """``document`` with an origin on each of its voices that has none and is this book's own
    (no ``series_origin``); ``voice_ids`` limits it to those voices."""
    result = deepcopy(document)
    for voice in result["cast"]["voices"]:
        if "origin" in voice or "series_origin" in voice or (voice_ids is not None and voice["id"] not in voice_ids):
            continue
        found = derive(result, voice["id"], kind)
        if found is not None:
            voice["origin"] = found
    return result


def without_origin(voice):
    """A copy of ``voice`` for another book, which its citations do not belong to."""
    voice = deepcopy(voice)
    voice.pop("origin", None)
    return voice


def validate(checker, voice, path):
    """``contracts`` validation of a voice's ``origin``."""
    origin = checker.object(voice["origin"], path)
    if set(origin) - {"kind", "evidence", "reason"}:
        checker.error(path, "may contain only kind, evidence and reason")
    checker.choice(origin.get("kind"), set(KINDS), f"{path}.kind")
    checker.evidence(origin.get("evidence"), f"{path}.evidence")
    if "reason" in origin and checker.string(origin["reason"], f"{path}.reason") and len(origin["reason"]) > MAX_REASON:
        checker.error(f"{path}.reason", f"must be at most {MAX_REASON} characters")


def places(document):
    """``{block_id: (chapter number, chapter title, paragraph number)}``, numbered as review-ui and the
    renderer number display chapters (``chapter_partitions``)."""
    from .chapter_partitions import script_partitions
    return {block_id: (number, part["title"], index)
            for number, part in enumerate(script_partitions(document), 1)
            for index, block_id in enumerate(part["block_ids"], 1)}


def _shorten(quote, limit=100):
    quote = " ".join(quote.split())
    return quote if len(quote) <= limit else quote[:limit - 1].rstrip() + "…"


def where(document, item, found=None):
    """'Chapter 7 “Title”, paragraph 4: “quote”' for one citation (``found``: ``places(document)``)."""
    place = (places(document) if found is None else found).get(item["block_id"])
    if place is None:
        return f"“{_shorten(item['quote'])}”"
    number, title, paragraph = place
    title = " ".join(str(title or "").split())
    return (f"Chapter {number}" + (f" “{title}”" if title else "")
            + f", paragraph {paragraph}: “{_shorten(item['quote'])}”")


def describe(document, voice_id, found=None, *, earlier_book=None):
    """What the cast details say about where a voice came from (one line; ``found``: ``places(document)``;
    ``earlier_book``: the title of the earlier book a carried voice comes from, when known)."""
    voice = next((item for item in document["cast"]["voices"] if item["id"] == voice_id), None)
    if voice is None:
        return ""
    if "series_origin" in voice:
        return (f"An earlier book of the series ({earlier_book})" if earlier_book
                else "An earlier book of the series") + ": its voice, carried into this book"
    origin = voice.get("origin")
    if isinstance(origin, dict) and origin.get("kind") in KINDS:
        how = KINDS[origin["kind"]]
        reason = f" — {origin['reason']}" if origin.get("reason") else ""
        evidence = origin.get("evidence") or []
        if not evidence:
            return f"No passage (it has since left the book): {how}{reason}"
        return where(document, evidence[0], found) + f" ({how}){reason}"
    # A voice made before origins were kept: what most likely made it.
    made = derive(document, voice_id, "narrator_read")
    if made is None or not made["evidence"]:
        return "Not recorded (made before origins were kept)"
    what = "its first line" if made["kind"] == "narrator_read" else KINDS[made["kind"]]
    return f"Not recorded (made before origins were kept); {where(document, made['evidence'][0], found)} ({what})"
