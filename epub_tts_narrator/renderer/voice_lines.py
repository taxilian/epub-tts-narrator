"""What a voice says in the book: its lines, and how each is heard (cast ``L``).

A group's lines show how each is heard (``ensemble_plan.resolve_chapter``, as
the render plans them): together in unison, taking turns, one of a pool's
voices, with the line's own mode when it has one, so a person can see whether
the group's mode fits what the book says. A pool or member voice lists the
group lines it is heard in, a voice saying a line with others names them.
Each line comes with its paragraph, where the speech tag says who speaks.
Long lists are spread across the book. Read-only, no model, stdlib only.
"""

from __future__ import annotations

from collections import Counter

from ..character_merge import spread
from ..contracts import SPOKEN_KINDS
from ..ensembles import MODE_WORDS, ensemble, lanes_of

LIMIT = 200          # lines listed; more are spread evenly across the book
PARAGRAPH = 420      # characters of a line's paragraph shown around it


def _resolutions(rows, voices, number):
    from .ensemble_plan import resolve_chapter
    try:
        return resolve_chapter(rows, voices, f"chapter-{number:04d}")
    except (KeyError, ValueError, TypeError):
        return {}  # a group the cast does not resolve yet: its lines are listed without how they are heard


def _paragraph(block_text, row):
    """The line's paragraph, cut around the line when long."""
    text = " ".join(str(block_text or "").split())
    if len(text) <= PARAGRAPH:
        return text
    line = " ".join(str(row.get("text") or "").split())
    at = max(text.find(line[:40]) if line else -1, 0)
    start = max(0, min(at - PARAGRAPH // 3, len(text) - PARAGRAPH))
    return ("…" if start else "") + text[start:start + PARAGRAPH].strip() + ("…" if start + PARAGRAPH < len(text) else "")


def _how(row, resolution, voice_id, voices, name):
    """How the line is heard, in words, for ``voice_id``'s list; '' for one voice saying its own line."""
    together = row.get("simultaneous_speakers") or []
    if together:
        heard = [row.get("voice_id"), *(speaker.get("voice_id") for speaker in together)]
        others = [name(other) for other in dict.fromkeys(heard) if other and other != voice_id]
        return "said together with " + ", ".join(others) if others else ""
    if not resolution:
        return ""
    mode = resolution["mode"]
    performers = [performer["voice_id"] for performer in resolution["performers"]]
    group = resolution["voice_id"]
    chosen = ensemble(voices.get(group)) or {}
    own_mode = " (this line's own mode)" if mode != chosen.get("mode") else ""
    if mode in {"pool", "alternate", "single"} or len(performers) == 1:
        who = name(performers[0]) if performers else "?"
        words = {"pool": f"one of the group: {who}", "alternate": f"taking turns: {who} this time",
                 "single": "one voice, the group's own"}.get(mode, f"{mode}: {who}")
        if resolution.get("slot") is not None:
            words += f" (the same individual as other lines of slot {resolution['slot']})"
    else:
        words = f"{MODE_WORDS.get(mode, mode)}: {len(performers)} voices, " + ", ".join(map(name, performers))
    prefix = "" if group == voice_id else f"as one of {name(group)}'s voices — "
    return prefix + words + own_mode


def voice_lines(bundle, voice_id, names=None, *, limit=LIMIT):
    """``{"count", "chapters", "modes", "own_modes", "lines", "shown"}`` for one voice of ``bundle``.

    ``lines``: ``[{"chapter", "kind", "text", "speaker", "how", "mode", "paragraph"}]`` in book order (at most
    ``limit``, spread evenly). ``modes`` counts how its group lines are heard; ``own_modes`` how many of them
    carry the line's own mode. ``names``: voice ID → label."""
    names = names or {}
    name = lambda voice: names.get(voice) or str(voice)
    voices = {voice["id"]: voice for voice in bundle.get("cast", {}).get("voices", [])}
    blocks = {block["id"]: block.get("text", "") for block in (bundle.get("source") or {}).get("blocks", [])}
    found, chapters, modes, own_modes = [], set(), Counter(), 0
    for number, chapter in enumerate(bundle.get("chapters", []), 1):
        rows = chapter.get("rows", [])
        resolved = _resolutions(rows, voices, number)
        title = chapter.get("entry", {}).get("title") or f"Chapter {number}"
        for row in rows:
            resolution = resolved.get(row.get("id"))
            heard = {row.get("voice_id"), *(speaker.get("voice_id") for speaker in row.get("simultaneous_speakers") or [])}
            if resolution:
                heard.update(performer["voice_id"] for performer in resolution["performers"])
            if voice_id not in heard or row.get("kind") == "heading":
                continue
            chapters.add(number)
            if resolution:
                modes[resolution["mode"]] += 1
                chosen = ensemble(voices.get(resolution["voice_id"])) or {}
                own_modes += resolution["mode"] != chosen.get("mode")
            found.append({"chapter": title, "block_id": row.get("block_id"), "kind": row.get("kind"),
                          "text": row.get("text", ""),
                          "speaker": name(row.get("voice_id")),
                          "how": _how(row, resolution, voice_id, voices, name) if row.get("kind") in SPOKEN_KINDS else "",
                          "mode": resolution["mode"] if resolution else None,
                          "paragraph": _paragraph(blocks.get(row.get("block_id")), row)})
    return {"count": len(found), "chapters": len(chapters), "modes": dict(modes), "own_modes": own_modes,
            "lines": spread(found, limit), "shown": min(len(found), limit)}


def _group_words(bundle, voice_id, names):
    """The group's setup and, when the analysis proposed it, the tags it went by."""
    voices = {voice["id"]: voice for voice in bundle.get("cast", {}).get("voices", [])}
    chosen = ensemble(voices.get(voice_id))
    character = next((item for item in bundle.get("cast", {}).get("characters", [])
                      if item.get("voice_id") == voice_id), None)
    group = (character or {}).get("group")
    parts = []
    if chosen:
        by = "the analysis" if chosen.get("basis") == "analysis" else "you"
        parts.append(f"Set up by {by} as {len(lanes_of(voices[voice_id]))} voices, {chosen['mode']}: "
                     f"{MODE_WORDS.get(chosen['mode'], '')}. C changes it; review-ui v changes one line.")
    if group:
        quotes = "; ".join(f"“{quote}”" for quote in dict.fromkeys(
            item["quote"] for item in group.get("evidence", []) if item.get("quote")))
        parts.append(f"Proposed by the analysis as {group.get('proposed_mode') or 'unison'}"
                     + (f" from: {quotes}" if quotes else ""))
    return parts


def describe(bundle, voice_id, names=None, *, limit=LIMIT):
    """The cast ``L`` text for one voice."""
    found = voice_lines(bundle, voice_id, names, limit=limit)
    if not found["count"]:
        return "This voice says no line of this book."
    head = [f"{found['count']} line{'s' if found['count'] != 1 else ''} in {found['chapters']} "
            f"chapter{'s' if found['chapters'] != 1 else ''}"
            + (f"; {found['shown']} shown, spread across the book" if found["shown"] < found["count"] else "")]
    head += _group_words(bundle, voice_id, names or {})
    if found["modes"]:
        counts = ", ".join(f"{mode} {count}" for mode, count in sorted(found["modes"].items(), key=lambda item: -item[1]))
        head.append(f"Heard as: {counts}"
                    + (f" ({found['own_modes']} with the line's own mode)" if found["own_modes"] else ""))
    body = []
    chapter = paragraph = None
    own = (names or {}).get(voice_id, voice_id)
    for line in found["lines"]:
        if line["chapter"] != chapter:
            chapter, paragraph = line["chapter"], None
            body += ["", f"— {chapter} —"]
        alone = line["paragraph"] == " ".join(str(line["text"]).split())
        if line["block_id"] != paragraph:
            # Each paragraph once (it holds the speech tags), then each of the voice's lines in it.
            paragraph = line["block_id"]
            body += ["", f"  {line['paragraph']}"]
        what = line["how"] or (f"speaker: {line['speaker']}" if line["speaker"] != own else "")
        if alone:
            if what:
                body.append(f"      {what}")
            continue
        body.append(f"    • {_short(line['text'])}" + (f" — {what}" if what else ""))
    return "\n".join(head + body)


def _short(text, limit=70):
    """A line named by its opening words (the paragraph above holds all of it)."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"
