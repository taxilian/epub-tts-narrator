"""Terminal speaker choices after automatic assignment is exhausted."""

from __future__ import annotations

from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
import json
import os
import re
import shlex
import sys
import textwrap
import uuid

from .attribution_edits import speaker_kind
from .contracts import has_assigned_speakers, readiness, validate_document
from .pipeline import fingerprint, write_json
from .speaker_completion import ATTRIBUTION_ISSUE_KINDS, unassigned_segments
from .speaker_suggestions import rank_speakers
from .narration_identity import author_narrator_name


def _display(value):
    # Book text and model explanations are display data, never terminal controls.
    text = re.sub(r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c|$)", "", str(value))
    text = re.sub(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]", "", text)
    return "".join(char for char in text if char in "\n\t" or char.isprintable())


def _context_runs(block, segments, labels, start, end, *, tail=False, limit=1000):
    """Clip context in source coordinates, then label each contiguous voice run."""
    text = block["text"]
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    truncated = end - start > limit
    if truncated:
        if tail:
            start = end - limit
        else:
            end = start + limit
    runs = []
    for segment in segments:
        left, right = max(start, segment["start"]), min(end, segment["end"])
        if right <= left:
            continue
        role_ids = (tuple(speaker["role_id"] for speaker in segment["simultaneous_speakers"])
                    if segment.get("simultaneous_speakers") else
                    (segment["role_id"],) if has_assigned_speakers(segment) else ())
        if runs and runs[-1][0] == role_ids:
            runs[-1][1] += text[left:right]
        else:
            runs.append([role_ids, text[left:right]])
    visible = []
    for role_ids, excerpt in runs:
        if excerpt.strip():
            name = "; ".join(labels[role_id] for role_id in role_ids) if role_ids else "Unassigned"
            if len(role_ids) > 1:
                name += " together"
            visible.append([name, excerpt.strip()])
    if truncated and visible:
        if tail:
            visible[0][1] = "[context truncated] … " + visible[0][1]
        else:
            visible[-1][1] += " … [context truncated]"
    return visible


VIEW_PARAGRAPHS = 8  # on each side of the passage in the full-screen chooser; M adds as many again
LINE_PARAGRAPHS = 2  # on each side in the line prompt; M adds twice as many


def _view_runs(block, segments, start, end, *, target=False):
    """``[{"speakers", "text", "target"}]`` for text[start:end]: contiguous runs of one voice, exact text."""
    text = block["text"]
    runs = []
    for segment in segments:
        left, right = max(start, segment["start"]), min(end, segment["end"])
        if right <= left:
            continue
        role_ids = ([speaker["role_id"] for speaker in segment["simultaneous_speakers"]]
                    if segment.get("simultaneous_speakers") else
                    [segment["role_id"]] if has_assigned_speakers(segment) else [])
        if runs and runs[-1]["speakers"] == role_ids:
            runs[-1]["text"] += text[left:right]
        else:
            runs.append({"speakers": role_ids, "text": text[left:right], "target": target})
    return [dict(run, text=_display(run["text"])) for run in runs if run["text"].strip()]


def paragraphs_since(document, item):
    """``{voice_id: paragraphs back}``: how far before ``item`` each voice last spoke (0: earlier in its paragraph).

    Counted over the book as it stands, this run's answers included; a voice
    that has not spoken before the passage is left out.
    """
    positions = {block["id"]: index for index, block in enumerate(document["source"]["blocks"])}
    here, last = positions[item["block_id"]], {}
    for segment in document["segments"]:
        if segment["id"] == item["id"]:
            break
        speakers = segment.get("simultaneous_speakers") or [{"voice_id": segment.get("voice_id")}]
        for speaker in speakers:
            if speaker.get("voice_id"):
                last[speaker["voice_id"]] = positions[segment["block_id"]]
    return {voice_id: here - position for voice_id, position in last.items()}


def by_recency(roles, since):
    """``roles`` with the voices that spoke most recently first; the rest after them, in their own order."""
    return sorted(roles, key=lambda role: (role["voice_id"] not in since, since.get(role["voice_id"], 0)))


def chapter_groups(document, item, roles):
    """Speaker groups already heard together earlier in ``item``'s chapter, nearest first, each group once.

    Read from the chapter's lines before the passage that have
    ``simultaneous_speakers``: the saved ones and, during a run, the groups
    chosen for earlier passages (``assign`` has already written them into the
    document). Each is ``{"roles": [role IDs in saved order], "since":
    paragraphs back}``; the same members in another order count as the same
    group. A group is left out when a member is not among ``roles`` (role
    records), is not a dialogue role, or shares a voice with another member,
    since choosing it would be refused.
    """
    blocks = document["source"]["blocks"]
    positions = {block["id"]: index for index, block in enumerate(blocks)}
    here = positions[item["block_id"]]
    chapter = blocks[here]["chapter_id"]
    by_id = {role["id"]: role for role in roles}
    earlier = sorted((segment for segment in document["segments"]
                      if segment.get("simultaneous_speakers") and segment["id"] != item["id"]
                      and blocks[positions[segment["block_id"]]]["chapter_id"] == chapter
                      and (positions[segment["block_id"]], segment["start"]) < (here, item["start"])),
                     key=lambda segment: (positions[segment["block_id"]], segment["start"]), reverse=True)
    groups, seen = [], set()
    for segment in earlier:
        members = [speaker.get("role_id") for speaker in segment["simultaneous_speakers"]]
        key = frozenset(members)
        if key in seen or len(key) < 2 or len(key) != len(members):
            continue
        seen.add(key)
        records = [by_id.get(role_id) for role_id in members]
        if (any(role is None or role["kind"] != "dialogue" for role in records)
                or len({role["voice_id"] for role in records}) != len(records)):
            continue
        groups.append({"roles": members, "since": here - positions[segment["block_id"]]})
    return groups


def offered_groups(document, item, roles, suggestions):
    """``(groups, first)``: the groups a chooser offers for ``item`` and whether they come before the single
    likely speakers.

    By the speaker rules the likely speakers may include several speaking together when the text shows it:
    when the line's own tag says several people speak it (``group_cues.several_speak``), the likely speakers
    that tag names are offered together first (``since`` 0, ``named``), then the groups heard together earlier
    in the chapter (``chapter_groups``), and all of them come first. Otherwise, when the analysis model read
    the scene as several of the likely speakers saying the line together (a suggestion's ``together``,
    ``speaker_suggestions.rank_speakers``), that group comes first (``read``); else only the chapter's groups
    are offered, after the single likely speakers.
    """
    from .group_cues import several_speak
    groups = chapter_groups(document, item, roles)
    by_id = {role["id"]: role for role in roles}
    if not several_speak(document, item):
        read = next((row["together"] for row in suggestions if row.get("together")), None)
        if (read and all(by_id.get(role_id, {}).get("kind") == "dialogue" for role_id in read)
                and len({by_id[role_id]["voice_id"] for role_id in read}) == len(read)):
            return [{"roles": list(read), "since": 0, "named": True, "read": True},
                    *(group for group in groups if frozenset(group["roles"]) != frozenset(read))], True
        return groups, False
    named = [row["role_id"] for row in suggestions if row.get("tag") and by_id.get(row["role_id"], {}).get("kind") == "dialogue"]
    if len(named) >= 2 and len({by_id[role_id]["voice_id"] for role_id in named}) == len(named):
        groups = [{"roles": named, "since": 0, "named": True},
                  *(group for group in groups if frozenset(group["roles"]) != frozenset(named))]
    return groups, bool(groups)


def passage_view(document, item, *, number, total, labels, suggestions, roles, paragraphs=VIEW_PARAGRAPHS,
                 previous=None):
    """What a full-screen chooser shows for one passage, as plain data.

    ``paragraphs`` are the passage's own paragraph with up to ``paragraphs``
    on each side in the same chapter, each as voice runs (the passage itself
    is the run marked ``target``); ``target`` is the index of the passage's
    paragraph. ``suggestions`` are the likely speakers with the reason for
    each, best first; ``roles`` every voice in cast order. ``labels`` tell
    voices apart in the menu; ``names`` are the short names for the story.
    ``previous`` is the passage before it in this run (``number``, its
    ``answer`` so far, a short ``text``), offered as Back; None at the first.
    Each role carries ``since``: how many paragraphs back its voice last spoke
    (``paragraphs_since``; None when it has not), which orders the list of
    every voice; ``roles`` itself stays in cast order, which fixes each voice's colour.
    ``groups`` are the speaker groups offered (``offered_groups``: the ones heard
    together earlier in the chapter, nearest first, and, when the line's tag
    says several speak, the likely speakers it names together, ``named``), each
    with its members' ``label``s joined by " & ": choosing one assigns those
    roles together. ``together_first``: the groups come before the single
    likely speakers, since the tag says several speak.
    """
    since = paragraphs_since(document, item)
    groups, together_first = offered_groups(document, item, roles, suggestions)
    blocks = document["source"]["blocks"]
    characters = {row["id"]: row for row in document["cast"]["characters"]}
    position = next(index for index, block in enumerate(blocks) if block["id"] == item["block_id"])
    block = blocks[position]
    chapter = next(row for row in document["source"]["chapters"] if row["id"] == block["chapter_id"])
    rows = {}
    for segment in document["segments"]:
        rows.setdefault(segment["block_id"], []).append(segment)
    # More context than usual (the chooser's M) reaches into the chapters around it.
    nearby = [index for index in range(max(0, position - paragraphs), min(len(blocks), position + paragraphs + 1))
              if paragraphs > VIEW_PARAGRAPHS or blocks[index]["chapter_id"] == block["chapter_id"]]
    shown, target = [], 0
    for index in nearby:
        neighbor = blocks[index]
        if index == position:
            target = len(shown)
            runs = (_view_runs(neighbor, rows[neighbor["id"]], 0, item["start"])
                    + [{"speakers": [], "text": _display(item["text"]), "target": True}]
                    + _view_runs(neighbor, rows[neighbor["id"]], item["end"], len(neighbor["text"])))
        else:
            runs = _view_runs(neighbor, rows.get(neighbor["id"], []), 0, len(neighbor["text"]))
        shown.append({"block_id": neighbor["id"], "runs": runs})
    return {"segment_id": item["id"], "number": number, "total": total, "book": _display(document["source"]["book"]["title"]),
            "chapter": _display(chapter["title"]), "paragraphs": shown, "target": target,
            "characters": item["end"] - item["start"],
            "suggestions": [{"role_id": row["role_id"], "label": _display(labels[row["role_id"]]),
                             "reason": _display(row.get("reason") or "")} for row in suggestions],
            "roles": [{"role_id": role["id"], "label": _display(labels[role["id"]]), "kind": role["kind"],
                       "voice_id": role["voice_id"], "since": since.get(role["voice_id"])} for role in roles],
            "groups": [{"roles": group["roles"], "since": group["since"], **({"named": True} if group.get("named") else {}),
                        **({"read": True} if group.get("read") else {}),
                        "label": " & ".join(_display(labels.get(role_id, role_id)) for role_id in group["roles"])}
                       for group in groups],
            "together_first": together_first,
            "labels": {role_id: _display(label) for role_id, label in labels.items()},
            "names": {role["id"]: _display(_role_label(role, characters, document["source"]["book"],
                                                       document["cast"]["voices"]))
                      for role in roles if role["id"] in labels},
            "previous": previous, "error": None}


# The speaker screen's menu, as every front end draws it (``speaker_tui.SpeakerScreen``, the web page) --------

SPEAKER_ACTIONS = {"more": "Show more of the story around it", "together": "Several speak these words together…",
                   "new": "New character…", "unresolved": "Leave the speaker unresolved",
                   "skip": "Skip this passage for now", "stop": "Save and stop"}
SPEAKER_WORDS = {
    "together_title": "Who says these words together?",
    "too_few": "Mark at least two speakers, or go back and choose one.",
    "new_title": "New character",
    "new_note": "It joins this book's cast and carries into later books in the series.",
    "name": "Name",
    "description": "How the voice should sound",
}


def together_choices(view):
    """Who may say a line together: the dialogue voices, heard most recently before the passage first."""
    return sorted((role for role in view["roles"] if role["kind"] == "dialogue"),
                  key=lambda role: (role.get("since") is None, role.get("since") or 0))


def _since_words(since):
    return "this paragraph" if since == 0 else f"{since} paragraph{'s' if since != 1 else ''} back"


def speaker_menu(view, actions, text=""):
    """The speaker screen's rows for ``view``, narrowed by ``text`` (``tui_support.matches``).

    ``[{"kind": "heading", "text"}, {"kind": "role", "role_id", "label", "number", "note", "best"},
    {"kind": "group", "index", "roles", "note", "best"}, {"kind": "action", "action", "label", "detail"}]``:
    likely speakers (numbered), the groups heard together, every other voice heard most recently first, then
    the other choices. Headings and other choices show only while nothing is typed.
    """
    from .tui_support import matches
    typing = bool(str(text or "").split())

    def fits(label):
        return matches(text, label)

    rows, suggested = [], set()
    together_first = bool(view.get("together_first"))
    if together_first:
        rows += _group_rows(view, typing, fits)
    if any(fits(row["label"]) for row in view["suggestions"]) and not typing:
        rows.append({"kind": "heading", "text": "Likely speakers"})
    for number, row in enumerate(view["suggestions"], 1):
        suggested.add(row["role_id"])
        if fits(row["label"]):
            rows.append({"kind": "role", "role_id": row["role_id"], "label": row["label"], "number": number,
                         "note": row["reason"] or "", "best": number == 1 and not together_first})
    if not together_first:
        rows += _group_rows(view, typing, fits)
    others = sorted((role for role in view["roles"] if role["role_id"] not in suggested and fits(role["label"])),
                    key=lambda role: (role.get("since") is None, role.get("since") or 0))
    if others and not typing:
        rows.append({"kind": "heading", "text": "All voices, most recently heard first"})
    for role in others:
        since = role.get("since")
        rows.append({"kind": "role", "role_id": role["role_id"], "label": role["label"], "number": None,
                     "note": _since_words(since) if since is not None else "", "best": False})
    if not typing:
        rows.append({"kind": "heading", "text": "Other choices"})
        rows += [{"kind": "action", "action": key, "label": SPEAKER_ACTIONS[key], "detail": ""} for key in actions]
        previous = view.get("previous")
        if previous:
            rows.append({"kind": "action", "action": "previous",
                         "label": f"Back to passage {previous['number']} — change its answer ({previous['answer']})",
                         "detail": previous.get("text") or ""})
    return rows


def _group_rows(view, typing, fits):
    """Groups offered together (``offered_groups``), nearest first: one choice assigns them all; first, with the
    best guess, when the line's tag says several speak."""
    first = bool(view.get("together_first"))
    groups = [(index, group) for index, group in enumerate(view.get("groups") or []) if fits(group["label"])]
    rows = []
    if groups and not typing:
        read = any(group.get("read") for _, group in groups)
        rows.append({"kind": "heading", "text": "The scene reads as several saying it together" if read
                     else "The tag says several speak — together" if first
                     else "Heard together earlier in this chapter"})
    for position, (index, group) in enumerate(groups):
        note = "together, " + ("as the scene reads" if group.get("read") else "named in its tag" if group.get("named")
                               else _since_words(group["since"]))
        rows.append({"kind": "group", "index": index, "roles": list(group["roles"]), "label": group["label"],
                     "note": note, "best": first and position == 0})
    return rows


# Choosing a speaker inside another review (verify-attribution's findings, review-ui) ------------
# The review stages its edits and publishes later, so a new character is staged too: its passage is
# left unresolved and the character joins the cast through ``prompt_speaker_decisions`` on saving
# (``staged_chooser``), the same receipt-bound path the speaker-decisions run takes.

def likely_speakers(document, item, *, earlier, roles_by_id, model_client=None, limit=3):
    """The likely speakers of ``item``, best first: ``[{"role_id", "reason"}]``, at most ``limit``.

    An earlier book's character (``earlier``: ``earlier_choices``) named in the passage's paragraph or
    the ones just before it comes first (at most two), since nothing else can rank it; then the cast's
    ranked speakers (``rank_speakers``). Every speaker chooser offers these.
    """
    suggestions = []
    if earlier:
        from .known_speakers import BEFORE, named_in
        blocks = document["source"]["blocks"]
        index = next(position for position, block in enumerate(blocks) if block["id"] == item["block_id"])
        text = "\n".join(block["text"] for block in blocks[max(0, index - BEFORE):index + 1]
                         if block["chapter_id"] == blocks[index]["chapter_id"])
        for role_id, records in earlier.items():
            if role_id not in roles_by_id and named_in(text, records["character"]) and len(suggestions) < 2:
                suggestions.append({"role_id": role_id, "reason": f"Named here; a character from {records['book']} "
                                                                  "who is not yet in this book's cast."})
    for suggestion in rank_speakers(document, item, model_client=model_client):
        if suggestion["role_id"] in roles_by_id and suggestion["role_id"] not in {
                existing["role_id"] for existing in suggestions}:
            suggestions.append(suggestion)
        if len(suggestions) == limit:
            break
    return suggestions


def review_view(document, segment, *, labels, roles, earlier=None, first=(), number=1, total=1, paragraphs=6):
    """The speaker screen's view of one passage inside a review (review-ui ``e``, verify-attribution ``s``).

    ``first`` are the review's own suggestions (verify-attribution: what it
    proposes, then the line as saved), ahead of the likely speakers every
    chooser offers (``likely_speakers``); ``earlier`` (``earlier_choices``)
    adds earlier books' characters this cast lacks, labelled with their book.
    ``roles`` fixes the voices' order and colours. New characters staged in
    the review are added by the caller (``offer_new_names``).
    """
    earlier = dict(earlier or {})
    cast = {role["id"]: role for role in document["cast"]["roles"]}
    labels = {**labels, **{role_id: earlier_label(records) for role_id, records in earlier.items()}}
    suggestions = [dict(row) for row in first]
    for row in likely_speakers(document, segment, earlier={key: value for key, value in earlier.items()
                                                           if key not in cast}, roles_by_id=cast):
        if row["role_id"] not in {existing["role_id"] for existing in suggestions}:
            suggestions.append(row)
    view = passage_view(document, segment, number=number, total=total, labels=labels, suggestions=suggestions,
                        roles=roles, paragraphs=paragraphs)
    view["names"].update({role_id: _display(records["character"]["name"]) for role_id, records in earlier.items()})
    return view


NEW = "new:"


def offer_new_names(view, names):
    """``view`` with the new characters made earlier in this review offered like any voice (``new:NAME``)."""
    for name in names:
        role_id = NEW + name
        view["roles"].append({"role_id": role_id, "label": f"{name} (new)", "kind": "dialogue",
                              "voice_id": role_id, "since": None})
        view["labels"][role_id] = view["names"][role_id] = f"{name} (new)"
    return view


def staged_answer(answer):
    """A speaker screen's answer inside a review, read the same way everywhere.

    ``("assign", role_ids)`` (several: said together), ``("new", name, description)``,
    ``("unresolved",)``, or None for no change; ValueError when the answer is refused.
    A new character made earlier in the review (``new:NAME``) is ``("new", NAME, None)``:
    the review reuses the description it was given.
    """
    if not answer:
        return None
    action = answer.get("action")
    if action == "new":
        return ("new", answer["name"], answer["description"])
    if action == "unresolved":
        return ("unresolved",)
    if action != "assign":
        return None
    roles = list(answer["roles"])
    fresh = [role_id for role_id in roles if role_id.startswith(NEW)]
    if fresh and len(roles) == 1:
        return ("new", fresh[0].removeprefix(NEW), None)
    if fresh:
        raise ValueError("A new character speaks alone here; choose them without others.")
    return ("assign", roles)


def check_new_character(document, staged, name, description, *, taken_names=()):
    """``(name, description)`` for a new character a review stages; ValueError if refused.

    ``staged`` are the new characters staged so far (``{"name", "description"}``): one of the
    same name is reused with its description, so a new character can speak several passages.
    ``taken_names`` are further names a new character may not take (earlier books' characters).
    """
    name = " ".join(str(name or "").split())
    earlier = next((row for row in staged if row["name"].casefold() == name.casefold()), None)
    if earlier is not None:
        return earlier["name"], earlier["description"]
    description = " ".join(str(description or "").split())
    if not name or not description:
        raise ValueError("A new character needs a name and a voice description")
    if any(row["name"].casefold() == name.casefold() for row in document["cast"]["characters"]):
        raise ValueError(f"{name} is already in the cast; choose them from the list instead")
    if any(taken.casefold() == name.casefold() for taken in taken_names):
        raise ValueError(f"{name} is a character from an earlier book; choose them from the list instead")
    return name, description


def staged_chooser(new):
    """A ``prompt_speaker_decisions`` chooser that answers only the staged passages.

    ``new`` is ``{segment_id: {"name", "description"}}``; every other unassigned passage is skipped.
    A name the cast has by then (made for an earlier passage of this run) is assigned, not made twice.
    """
    def chooser(view):
        decision = new.get(view["segment_id"])
        if decision is None:
            return {"action": "skip"}
        known = next((role["role_id"] for role in view["roles"]
                      if view["names"].get(role["role_id"], "").casefold() == decision["name"].casefold()), None)
        if known is not None:
            return {"action": "assign", "roles": [known]}
        return {"action": "new", "name": decision["name"], "description": decision["description"]}
    return chooser


def _screen_chooser():
    """A chooser on the open full-screen UI, or None for the line prompt."""
    from .tui_support import active_screen_host
    show = active_screen_host()
    if show is None:
        return None

    def choose(view):
        from .speaker_tui import SpeakerScreen
        return show(lambda: SpeakerScreen(view))
    return choose


_STATE_CHARACTERS = 60


def _role_label(role, characters, book, voices=()):
    """A person's name for a role. ``voices`` (the cast's voice records) lets a
    character's changed-voice state (aging, a condition) read as that state,
    e.g. "Arlen (condition: weakened from exhaustion)", not as the character, or
    by its own name when it has one: "Teeth (Wes Malcolm's changed voice)"."""
    character = characters.get(role.get("character_id"))
    author = author_narrator_name(role, book)
    if author is not None:
        return f"{author} (author)"
    name = character["name"] if character else "Narrator" if role["kind"] == "narration" else role["description"]
    if character and role["kind"] == "narration":
        return f"{name} (narrator)"
    voice = next((row for row in voices if row.get("id") == role.get("voice_id")), None)
    derived = voice.get("derived_from") if isinstance(voice, dict) else None
    if character and isinstance(derived, dict):
        # A changed voice with a name of its own reads as "Teeth (Wes's changed voice)".
        from .changed_voices import label
        return label(name, voice, state_characters=_STATE_CHARACTERS)
    return name


def _role_labels(roles, characters, book, voices=()):
    labels = {role["id"]: _role_label(role, characters, book, voices) for role in roles}
    for describe in (lambda role: role.get("description", ""),
                     lambda role: characters.get(role.get("character_id"), {}).get("description", "")):
        groups = {}
        for role in roles:
            groups.setdefault(_display(labels[role["id"]]).casefold(), []).append(role)
        for group in groups.values():
            if len(group) > 1:
                for role in group:
                    description = describe(role).strip()
                    if description:
                        labels[role["id"]] += " — " + description
    groups = {}
    for role in roles:
        groups.setdefault(_display(labels[role["id"]]).casefold(), []).append(role)
    for group in groups.values():
        if len(group) > 1:
            # Distinct cast records can have completely identical human metadata.
            for role in group:
                labels[role["id"]] += f" [{role['id']}]"
    return labels


def _terminal_width(output_stream):
    try:
        columns = os.get_terminal_size(output_stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 88
    return max(32, min(columns, 100))


def _resume_command(book_path):
    if book_path is None:
        return "epub-tts-narrator resolve-speakers BOOK_DIRECTORY"
    path = Path(book_path)
    command = "review" if path.suffix.lower() == ".json" else "resolve-speakers"
    return shlex.join(["epub-tts-narrator", command, str(path)])


def _review_command(book_path):
    """How to change a speaker choice after the run: ``review-ui`` on the saved book (``e`` reassigns a passage)."""
    if book_path is None or Path(book_path).suffix.lower() == ".json":
        return "epub-tts-narrator review-ui BOOK_DIRECTORY, then e on the passage"
    return shlex.join(["epub-tts-narrator", "review-ui", str(book_path)]) + ", then e on the passage"


def _mint_series_ids(document, name):
    """Series-stable IDs for a prompt-defined character, so it recurs in future books.

    Mirrors reconcile_series_cast: same series namespace and source hash, so
    redefining the same name on a cache replay reproduces the same records.
    """
    from .series import document_series_hex
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-") or "character"
    return ("series_char_" + document_series_hex(document, f"prompt:{slug}:character"),
            "series_voice_" + document_series_hex(document, f"prompt:{slug}:voice"),
            "role_prompt_" + document_series_hex(document, f"prompt:{slug}:role")[:16])


def person_origin(document, block_id, start, end):
    """The origin of a voice a person made while choosing who says ``block_id[start:end]``."""
    from .voice_origins import citation, make
    text = next((block["text"] for block in document["source"]["blocks"] if block["id"] == block_id), "")
    return make("person", [citation(text, block_id, start, end)], "Made while choosing who says this passage.")


def _create_voice_records(document, name, description, origin=None):
    """Append a prompt-defined character, voice, and dialogue role to the cast.

    ``origin`` (``voice_origins``) records where the voice came from: the passage it was made for."""
    character_id, voice_id, role_id = _mint_series_ids(document, name)
    character = {"id": character_id, "name": name, "aliases": [], "description": description,
                 "evidence": [], "voice_id": voice_id}
    voice = {"id": voice_id, "description": description, "traits": []}
    if origin is not None:
        voice["origin"] = deepcopy(origin)
    role = {"id": role_id, "kind": "dialogue", "character_id": character_id,
            "voice_id": voice_id, "description": name + " speaking."}
    document["cast"]["characters"].append(character)
    document["cast"]["voices"].append(voice)
    document["cast"]["roles"].append(role)
    return character, voice, role


DECISION_CHECKPOINT_VERSION = 1


def _decision_checkpoint_scope(document):
    return {"source_fingerprint": fingerprint(document["source"]),
            "cast_fingerprint": fingerprint(document["cast"]),
            "input_script_fingerprint": fingerprint(document["segments"])}


def decision_checkpoint_key(document):
    """Fingerprint the pre-prompt state a speaker-decisions journal applies to."""
    return fingerprint({"scope": "speaker-decisions", "version": DECISION_CHECKPOINT_VERSION,
                        **_decision_checkpoint_scope(document)})


def _decision_checkpoint_path(cache_dir, key):
    return Path(cache_dir) / "speaker-decisions" / f"{key}.json"


def _load_decision_checkpoint(cache_dir, key):
    """Return a stored decisions journal, or None when absent, malformed, or foreign."""
    try:
        record = json.loads(_decision_checkpoint_path(cache_dir, key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("scope") != "speaker-decisions":
        return None
    if record.get("version") != DECISION_CHECKPOINT_VERSION or not isinstance(record.get("decisions"), list):
        return None
    return record


def _save_decision_checkpoint(cache_dir, document, decisions, status):
    """Durably checkpoint decisions so an interrupted run resumes instead of re-asking."""
    record = {"scope": "speaker-decisions", "version": DECISION_CHECKPOINT_VERSION,
              **_decision_checkpoint_scope(document), "status": status,
              "decisions": deepcopy(decisions)}
    path = _decision_checkpoint_path(cache_dir, decision_checkpoint_key(document))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record, overwrite=True)


def earlier_label(records):
    """How a choice of an earlier book's character reads in the menus and in its decision."""
    return f"{records['character']['name']} (from {records['book']})"


def earlier_choices(document, registry):
    """``{role_id: records}``: characters earlier books (or this book's reading) know who are not in the cast,
    each with the records that bring it in (``known_speakers.earlier_records``)."""
    if not registry:
        return {}
    from .known_speakers import absent_characters
    return {row["records"]["role"]["id"]: row["records"] for row in absent_characters(document, registry)
            if row["records"] is not None}


def prompt_speaker_decisions(document, *, book_path=None, input_stream=None, output_stream=None,
                             model_client=None, decisions_cache=None, chooser=None, registry=None):
    """Ask for every remaining speaker, preserving progress if input ends.

    This function is deliberately called only by the CLI after automatic review.
    Redirected standard input does not prevent use of the controlling terminal.
    Explicit input streams never fall back to a different input source.

    Inside the full-screen run shell each passage is chosen on its own screen
    (``speaker_tui.SpeakerScreen``); ``chooser(view)`` stands in for it, taking
    a ``passage_view`` and returning ``{"action": "assign", "roles": [...]}``,
    ``{"action": "new", "name", "description"}``, ``{"action": "skip"}``,
    ``{"action": "back"}`` or ``{"action": "stop"}`` (also ``None``). A refused
    answer is asked again with ``view["error"]`` set.

    Back (``B`` on the screen and the line prompt) returns to the previous
    passage of the run, answered or not, also one replayed from an
    interrupted run's journal: its answer is cleared (journal rewritten, a
    character made only for it dropped) and it is asked again.

    ``registry`` (the book's series registry) adds the characters earlier
    books have and this one does not to the choices (``earlier_choices``); one
    named beside the passage is offered first. Choosing one brings its
    earlier records and voice into the cast (the decision's ``taken_in``).
    """
    errors = validate_document(document)
    if errors:
        raise ValueError("Invalid analysis before speaker decisions: " + "; ".join(errors[:12]))
    result = deepcopy(document)
    pending = unassigned_segments(result)
    if not pending:
        return result
    if chooser is None and input_stream is None:
        chooser = _screen_chooser()
    if chooser is None and input_stream is None and not getattr(sys.stdin, "isatty", lambda: False)():
        # Shell loops and pipelines can redirect stdin even when a person is
        # using a terminal. Ask on that terminal instead of consuming the pipe
        # or silently skipping the required speaker choices.
        with ExitStack() as stack:
            try:
                terminal_input = stack.enter_context(open("/dev/tty", "r", encoding="utf-8"))
                terminal_output = (output_stream if output_stream is not None else
                                   stack.enter_context(open("/dev/tty", "w", encoding="utf-8")))
            except OSError:
                pass
            else:
                return prompt_speaker_decisions(
                    document, book_path=book_path, input_stream=terminal_input,
                    output_stream=terminal_output, model_client=model_client, decisions_cache=decisions_cache,
                    registry=registry)
    input_stream = sys.stdin if input_stream is None else input_stream
    output_stream = sys.stderr if output_stream is None else output_stream
    color = (getattr(output_stream, "isatty", lambda: False)()
             and os.environ.get("TERM") != "dumb" and "NO_COLOR" not in os.environ)
    styles = {"context": "\x1b[36m", "target": "\x1b[1;33m"}
    def say(message="", *, style=None):
        rendered = _display(message)
        # Add only our own terminal controls, after sanitizing untrusted content.
        if color and style and rendered:
            rendered = styles[style] + rendered + "\x1b[0m"
        print(rendered, file=output_stream, flush=True)
    width = _terminal_width(output_stream)
    def prose(message, indent="", *, style=None):
        # Display wrapping only: saved source text and character offsets remain exact.
        for paragraph in _display(message).splitlines() or [""]:
            wrapped = textwrap.fill(paragraph, width=width, initial_indent=indent,
                                    subsequent_indent=indent, replace_whitespace=False)
            for line in wrapped.splitlines() or [""]:
                say(line, style=style)

    characters = {row["id"]: row for row in result["cast"]["characters"]}
    roles = result["cast"]["roles"]
    roles_by_id = {role["id"]: role for role in roles}
    labels = _role_labels(roles, characters, result["source"]["book"], result["cast"]["voices"])
    # Earlier books' characters this book lacks; one joins the cast when it is chosen.
    earlier = earlier_choices(result, registry)
    labels.update({role_id: earlier_label(records) for role_id, records in earlier.items()})
    blocks = result["source"]["blocks"]
    positions = {block["id"]: index for index, block in enumerate(blocks)}
    segments_by_block = {}
    for segment in result["segments"]:
        segments_by_block.setdefault(segment["block_id"], []).append(segment)

    def choosable(role_id):
        """The cast role, or the role an earlier book's character would bring; None for neither."""
        if role_id in roles_by_id:
            return roles_by_id[role_id]
        return earlier[role_id]["role"] if role_id in earlier else None

    def all_roles():
        return [*roles, *(records["role"] for role_id, records in earlier.items() if role_id not in roles_by_id)]

    def take_in(choices):
        """Bring the earlier books' characters among ``choices`` into the cast; their records, for the decision."""
        taken = []
        for role in choices:
            if role["id"] in roles_by_id:
                continue
            from .earlier_cast import append_records
            records = {key: deepcopy(earlier[role["id"]][key]) for key in ("character", "voice", "role", "group")
                       if key in earlier[role["id"]]}
            append_records(result["cast"], records)
            characters[records["character"]["id"]] = next(row for row in result["cast"]["characters"]
                                                          if row["id"] == records["character"]["id"])
            roles_by_id[records["role"]["id"]] = next(row for row in result["cast"]["roles"] if row["id"] == records["role"]["id"])
            taken.append(deepcopy(records))
        return taken

    def context(entries, *, tail=False):
        for neighbor, start, end in entries:
            for name, excerpt in _context_runs(neighbor, segments_by_block[neighbor["id"]],
                                              labels, start, end, tail=tail):
                prose(name, indent="  ", style="context")
                prose(excerpt, indent="  ", style="context")
                say()
    decisions = []

    def assign(item, choices, *, quiet=False):
        taken = take_in(choices)
        choices = [roles_by_id[role["id"]] for role in choices]
        before = deepcopy(item)
        if len(choices) == 1:
            role = choices[0]
            item.update(role_id=role["id"], voice_id=role["voice_id"])
            item.pop("simultaneous_speakers", None)
        else:
            item.update(role_id=None, voice_id=None,
                        simultaneous_speakers=[{"role_id": role["id"], "voice_id": role["voice_id"]} for role in choices])
        item["kind"] = speaker_kind(item["kind"], [role["kind"] for role in choices])
        selected = "; ".join(labels[role["id"]] for role in choices)
        item["attribution"] = {"basis": "user", "reason": "User selected " + selected + ".",
                               "evidence": deepcopy(before["attribution"]["evidence"]),
                               "candidates": [], "review_required": False}
        decisions.append({"segment_id": item["id"], "block_id": item["block_id"],
                          "start": item["start"], "end": item["end"], "text_fingerprint": fingerprint(item["text"]),
                          "selected_roles": [role["id"] for role in choices],
                          "selected_voices": [role["voice_id"] for role in choices],
                          "previous_attribution": before["attribution"], "previous_kind": before["kind"],
                          "kind": item["kind"], "simultaneous": len(choices) > 1})
        if taken:
            decisions[-1]["taken_in"] = taken
        if not quiet:
            say("Assigned to " + selected + (" together." if len(choices) > 1 else "."))

    def define_new_voice(item):
        prose("Define a new character and voice. It joins this book's cast and carries into the series.")
        print("New character name: ", end="", file=output_stream, flush=True)
        try:
            name = _display(input_stream.readline()).strip()
        except (EOFError, KeyboardInterrupt, OSError):
            name = ""
        if not name:
            say("No name given; passage left unchanged.")
            return None
        if name_taken(name):
            say(f"{name} is already defined; choose it from the list instead.")
            return None
        print("Voice description — how it should sound: ", end="", file=output_stream, flush=True)
        try:
            description = _display(input_stream.readline()).strip()
        except (EOFError, KeyboardInterrupt, OSError):
            description = ""
        if not description:
            say("No description given; passage left unchanged.")
            return None
        character, voice, role = _create_voice_records(
            result, name, description, origin=person_origin(result, item["block_id"], item["start"], item["end"]))
        characters[character["id"]] = character
        roles_by_id[role["id"]] = role
        labels[role["id"]] = name
        say(f"Defined new voice: {name}.")
        return character, voice, role

    def save_journal(status):
        if decisions_cache is not None:
            _save_decision_checkpoint(decisions_cache, document, decisions, status)

    def replay_journal(journal, *, quiet=False):
        """Reapply saved decisions through the same assign path; False leaves state untouched."""
        available = set(roles_by_id) | set(earlier)
        seen = set()
        for entry in journal["decisions"]:
            if not isinstance(entry, dict):
                return False
            segment = next((row for row in result["segments"] if row["id"] == entry.get("segment_id")), None)
            selected = entry.get("selected_roles")
            if (segment is None or segment["id"] in seen or has_assigned_speakers(segment)
                    or not isinstance(selected, list) or not selected):
                return False
            if (segment["block_id"] != entry.get("block_id") or segment["start"] != entry.get("start")
                    or segment["end"] != entry.get("end")
                    or fingerprint(segment["text"]) != entry.get("text_fingerprint")):
                return False
            seen.add(segment["id"])
            defined = entry.get("defined_voice")
            if defined is not None:
                created = defined.get("created")
                name = defined.get("name")
                if not isinstance(created, dict) or not isinstance(name, str):
                    return False
                character, voice, role = created.get("character"), created.get("voice"), created.get("role")
                if not all(isinstance(row, dict) for row in (character, voice, role)):
                    return False
                if _mint_series_ids(result, name)[0] != character.get("id") or role.get("id") in available:
                    return False
                available.add(role["id"])
            if not all(role_id in available for role_id in selected):
                return False
        for entry in journal["decisions"]:
            segment = next(row for row in result["segments"] if row["id"] == entry["segment_id"])
            defined = entry.get("defined_voice")
            if defined is not None:
                created = defined["created"]
                character, voice, role = (deepcopy(created["character"]), deepcopy(created["voice"]),
                                          deepcopy(created["role"]))
                result["cast"]["characters"].append(character)
                result["cast"]["voices"].append(voice)
                result["cast"]["roles"].append(role)
                characters[character["id"]] = character
                roles_by_id[role["id"]] = role
                labels[role["id"]] = defined["name"]
            assign(segment, [choosable(role_id) for role_id in entry["selected_roles"]], quiet=quiet)
            if defined is not None:
                decisions[-1]["defined_voice"] = deepcopy(defined)
        return True

    def name_taken(name):
        """A character this book already has, by name or by a prompt-made ID, or an earlier book's on the list."""
        return (_mint_series_ids(result, name)[0] in characters
                or any(_display(row["name"]).casefold() == name.casefold() for row in characters.values())
                or any(_display(records["character"]["name"]).casefold() == name.casefold()
                       for records in earlier.values()))

    def refused(choices):
        if len({role["id"] for role in choices}) != len(choices):
            return "Choose each speaker only once."
        if len(choices) > 1 and (any(role["kind"] != "dialogue" for role in choices)
                                or len({role["voice_id"] for role in choices}) != len(choices)):
            return ("Simultaneous speech requires distinct dialogue roles with distinct voices; "
                    "narration cannot be a group member.")
        return None

    order = [item["id"] for item in pending]  # every passage this run asks about, in book order

    def segment(segment_id):
        return next(row for row in result["segments"] if row["id"] == segment_id)

    def decision_for(segment_id):
        return next((row for row in decisions if row["segment_id"] == segment_id), None)

    def rebuild(kept):
        """The run's state from the original document plus ``kept`` decisions, as replaying a journal makes it."""
        nonlocal result, characters, roles, roles_by_id, labels, blocks, positions, segments_by_block, decisions
        result = deepcopy(document)
        characters = {row["id"]: row for row in result["cast"]["characters"]}
        roles = result["cast"]["roles"]
        roles_by_id = {role["id"]: role for role in roles}
        labels = _role_labels(roles, characters, result["source"]["book"], result["cast"]["voices"])
        labels.update({role_id: earlier_label(records) for role_id, records in earlier.items()})
        blocks = result["source"]["blocks"]
        positions = {block["id"]: index for index, block in enumerate(blocks)}
        segments_by_block = {}
        for row in result["segments"]:
            segments_by_block.setdefault(row["block_id"], []).append(row)
        decisions = []
        if kept and not replay_journal({"decisions": kept}, quiet=True):
            raise ValueError("The remaining speaker decisions could not be reapplied after going back")

    def take_back(segment_id):
        """Clear the answer saved for ``segment_id`` (journal too); a reason when it cannot be cleared alone."""
        row = decision_for(segment_id)
        if row is None:
            return None
        kept = [deepcopy(entry) for entry in decisions if entry is not row]
        defined = row.get("defined_voice")
        if defined is not None:
            # The new character stays when another answer still uses it: that answer defines it now.
            role_id = defined["created"]["role"]["id"]
            users = [entry for entry in kept if role_id in entry["selected_roles"]]
            if users:
                if users[0]["selected_roles"] != [role_id]:
                    return (f"{defined['name']} was made for that passage, and another passage has them speaking "
                            "together with others; change that passage first.")
                users[0]["defined_voice"] = deepcopy(defined)
        rebuild(kept)
        save_journal("running")
        return None

    def previous_answer(index):
        """The passage before ``index`` and its answer, for the Back choice; None at the first passage."""
        if index == 0:
            return None
        segment_id = order[index - 1]
        row = decision_for(segment_id)
        answer = ("; ".join(labels[role_id] for role_id in row["selected_roles"]) if row is not None
                  else "not answered")
        text = " ".join(_display(segment(segment_id)["text"]).split())
        return {"number": index, "answer": _display(answer),
                "text": text if len(text) <= 80 else text[:79].rstrip() + "…"}

    def go_back(index):
        """Back from passage ``index``: clear the previous passage's answer; an error message when it cannot."""
        if index == 0:
            return "This is the first passage; there is no earlier answer to change."
        return take_back(order[index - 1])

    def likely(item):
        return likely_speakers(result, item, earlier=earlier, roles_by_id=roles_by_id, model_client=model_client)

    def choose_on_screen(item, index, total, suggestions):
        """One passage on the full-screen chooser: "done", "skip", "back" or "stop"."""
        number, error, around = index + 1, None, VIEW_PARAGRAPHS
        while True:
            view = passage_view(result, item, number=number, total=total, labels=labels,
                                suggestions=suggestions, roles=all_roles(), paragraphs=around,
                                previous=previous_answer(index))
            view["names"].update({role_id: _display(records["character"]["name"]) for role_id, records in earlier.items()
                                  if role_id not in roles_by_id})
            view["error"] = error
            view["later"] = _review_command(book_path)
            answer = chooser(view)
            action = answer.get("action") if isinstance(answer, dict) else "stop"
            if action == "more":
                around += VIEW_PARAGRAPHS
                error = None
                continue
            if action == "back":
                error = go_back(index)
                if error:
                    continue
                return "back"
            if action == "skip":
                say(f"Passage {number}/{total} skipped; it stays unassigned.")
                return "skip"
            if action == "new":
                name = _display(answer.get("name") or "").strip()
                description = _display(answer.get("description") or "").strip()
                if not name or not description:
                    error = "A new character needs a name and a voice description."
                    continue
                if name_taken(name):
                    error = f"{name} is already defined; choose it from the list instead."
                    continue
                character, voice, role = _create_voice_records(
                    result, name, description,
                    origin=person_origin(result, item["block_id"], item["start"], item["end"]))
                characters[character["id"]] = character
                roles_by_id[role["id"]] = role
                labels[role["id"]] = name
                say(f"Defined new voice: {name}.")
                assign(item, [role])
                decisions[-1]["defined_voice"] = {"character_id": role["character_id"], "voice_id": role["voice_id"],
                                                  "name": name, "created": {"character": deepcopy(character),
                                                                            "voice": deepcopy(voice),
                                                                            "role": deepcopy(role)}}
                save_journal("running")
                return "done"
            if action == "assign":
                selected = answer.get("roles")
                if (not isinstance(selected, list) or not selected
                        or any(choosable(role_id) is None for role_id in selected)):
                    error = "Choose a voice from the list."
                    continue
                choices = [choosable(role_id) for role_id in selected]
                error = refused(choices)
                if error:
                    continue
                assign(item, choices)
                save_journal("running")
                return "done"
            say("Speaker selection stopped; progress is saved.")
            return "stop"

    def choose_on_line(item, index, total):
        """One passage on the numbered line prompt: "done", "back" or "stop"."""
        number = index + 1
        block_index = positions[item["block_id"]]
        block = blocks[block_index]

        def show_passage(around):
            """The passage with ``around`` paragraphs on each side (past the chapter's edges once widened with M)."""
            say()
            say("─" * width)
            prose(f"Passage {number}/{total} — {result['source']['book']['title']}")
            chapter = next(row for row in result["source"]["chapters"] if row["id"] == block["chapter_id"])
            prose(chapter["title"])

            def near(neighbor):
                return around > LINE_PARAGRAPHS or neighbor["chapter_id"] == block["chapter_id"]
            before = [(neighbor, 0, len(neighbor["text"]))
                      for neighbor in blocks[max(0, block_index - around):block_index] if near(neighbor)]
            after = [(neighbor, 0, len(neighbor["text"]))
                     for neighbor in blocks[block_index + 1:block_index + 1 + around] if near(neighbor)]
            if block["text"][:item["start"]]:
                before.append((block, 0, item["start"]))
            if block["text"][item["end"]:]:
                after.insert(0, (block, item["end"], len(block["text"])))
            say()
            context(before, tail=True)
            prose(f"PASSAGE TO ASSIGN — {item['end'] - item['start']} characters", style="target")
            prose(item["text"], indent="> ", style="target")
            say()
            context(after)
            prose("Your choice changes only the marked passage; surrounding assignments stay as shown.")
        around = LINE_PARAGRAPHS
        show_passage(around)
        if model_client is not None:
            say("\nAsking the analysis model who is likely to speak…")
        suggestions = likely(item)
        shortlist = [choosable(suggestion["role_id"]) for suggestion in suggestions]
        previous = previous_answer(index)
        expanded = False
        # Every voice, the ones that spoke most recently before this passage first.
        since = paragraphs_since(result, item)
        everyone = by_recency(all_roles(), since)
        # Groups heard together earlier in the chapter, numbered after the likely speakers; numbered first
        # when the line's tag says several speak (``offered_groups``).
        heard_together, together_first = offered_groups(result, item, all_roles(), suggestions)
        groups = [[choosable(role_id) for role_id in group["roles"]] for group in heard_together]
        group_since = [group["since"] for group in heard_together]
        group_named = [("read" if group.get("read") else bool(group.get("named"))) for group in heard_together]
        read_together = any(group.get("read") for group in heard_together)

        def show_menu():
            say()
            if expanded:
                say("All voices, most recently heard first")
                for choice, role in enumerate(everyone, 1):
                    back = since.get(role["voice_id"])
                    heard = ("" if back is None else " — this paragraph" if back == 0
                             else f" — {back} paragraph{'s' if back != 1 else ''} back")
                    prose(f"{choice}. {labels[role['id']]}{heard}", indent="  ")
                say("  B. Back to likely speakers")
            else:
                def show_groups(first_number):
                    say("The scene reads as several saying it together" if read_together
                        else "The tag says several speak — together" if together_first
                        else "Heard together earlier in this chapter")
                    for choice, (group, back, named) in enumerate(zip(groups, group_since, group_named), first_number):
                        heard = ("as the scene reads" if named == "read" else "named in its tag" if named
                                 else "this paragraph" if back == 0
                                 else f"{back} paragraph{'s' if back != 1 else ''} back")
                        best = " — best guess (Enter)" if choice == 1 else ""
                        prose(f"{choice}. {' & '.join(labels[role['id']] for role in group)} — together, {heard}{best}",
                              indent="  ")

                if groups and together_first:
                    show_groups(1)
                if shortlist:
                    say("Most likely speakers")
                    offset = len(groups) if together_first else 0
                    for choice, (role, suggestion) in enumerate(zip(shortlist, suggestions), offset + 1):
                        best = " — best guess (Enter)" if choice == 1 else ""
                        prose(f"{choice}. {labels[role['id']]}{best}", indent="  ")
                        if suggestion.get("reason"):
                            prose(suggestion["reason"], indent="     ")
                elif not groups:
                    say("No likely speaker found. Choose O to see all voices.")
                if groups and not together_first:
                    show_groups(len(shortlist) + 1)
            if not expanded:
                say(f"  O. Other — show all {len(all_roles())} voices")
            say("  N. New voice — define a new character")
            prose("M. More context — show more of the story around it", indent="  ")
            if previous is not None and not expanded:
                prose(f"B. Back to passage {previous['number']} (now: {previous['answer']}) — change that answer",
                      indent="  ")
            say("  Q. Save and stop")
        show_menu()
        while True:
            back = "" if previous is None else ", B = previous passage"
            controls = "B = back, N = new voice, M = more context, Q = save and stop" if expanded else (
                f"Enter = 1, O = Other, N = new voice, M = more context{back}, Q = save and stop"
                if shortlist or (together_first and groups)
                else f"O = Other, N = new voice, M = more context{back}, Q = save and stop")
            print(f"Speaker number(s), {controls}: ", end="", file=output_stream, flush=True)
            try:
                answer = input_stream.readline()
            except (EOFError, KeyboardInterrupt, OSError):
                answer = ""
            if answer == "":
                say("\nInput ended before speaker selection finished. Progress will be saved; this run is incomplete.")
                return "stop"
            answer = answer.strip().casefold()
            if answer == "q":
                return "stop"
            if answer in {"o", "other"}:
                expanded = True
                show_menu()
                continue
            if answer in {"m", "more"}:
                around += 2 * LINE_PARAGRAPHS
                show_passage(around)
                show_menu()
                continue
            if answer == "b" and expanded:
                expanded = False
                show_menu()
                continue
            if answer in {"b", "back"} and previous is not None:
                error = go_back(index)
                if error:
                    prose(error)
                    continue
                return "back"
            if answer in {"n", "new"}:
                created = define_new_voice(item)
                if created is None:
                    continue
                character, voice, role = created
                assign(item, [role])
                decisions[-1]["defined_voice"] = {"character_id": role["character_id"],
                                                  "voice_id": role["voice_id"],
                                                  "name": characters[role["character_id"]]["name"],
                                                  "created": {"character": deepcopy(character),
                                                              "voice": deepcopy(voice),
                                                              "role": deepcopy(role)}}
                save_journal("running")
                return "done"
            # Each number is one voice, or a group heard earlier (its voices together).
            visible_roles = ([[role] for role in everyone] if expanded
                             else groups + [[role] for role in shortlist] if together_first
                             else [[role] for role in shortlist] + groups)
            if answer == "" and not expanded and (shortlist or (together_first and groups)):
                answer = "1"
            parts = [part.strip() for part in answer.split(",")]
            if (not all(part.isdecimal() and len(part) <= 8 for part in parts)
                    or any(not 1 <= int(part) <= len(visible_roles) for part in parts)):
                prose("Choose a displayed number or " + ("B to return to likely speakers." if expanded else "O for other voices.")
                      + " Q saves and stops.")
                prose("Enter selects a voice only from the likely-speaker list.")
                continue
            choices = [role for part in parts for role in visible_roles[int(part) - 1]]
            if len({role["id"] for role in choices}) != len(choices):
                say("Choose each speaker only once.")
                continue
            if len(choices) > 1 and (any(role["kind"] != "dialogue" for role in choices)
                                    or len({role["voice_id"] for role in choices}) != len(choices)):
                say("Simultaneous speech requires distinct dialogue roles with distinct voices; narration cannot be a group member.")
                continue
            assign(item, choices)
            save_journal("running")
            return "done"

    if decisions_cache is not None:
        journal = _load_decision_checkpoint(decisions_cache, decision_checkpoint_key(document))
        if journal is not None:
            if replay_journal(journal):
                say(f"Replaying {len(decisions)} saved speaker decision(s) from the interrupted run.")
            else:
                rebuild([])
            pending = unassigned_segments(result)
    if pending and chooser is None and not getattr(input_stream, "isatty", lambda: False)():
        say(f"Speaker selection incomplete: {len(pending)} spoken passage(s) need a voice, but no interactive terminal is available. Progress will be saved.")
        say("Finish speaker selection from a terminal with: " + _resume_command(book_path))
        return result
    if pending and chooser is not None:
        say(f"Automatic speaker assignment is finished. {len(pending)} passage(s) still need a voice; "
            "choosing them on screen.")
    elif pending:
        prose(f"Automatic speaker assignment is finished. {len(pending)} passage(s) still need a voice.")
        prose("Enter accepts the best guess. O shows all voices. N defines a new voice. B goes back to the "
              "previous passage to change its answer. Q saves progress and stops.")
        prose("Comma-separated numbers mean those characters speak these SAME words together; a group heard "
              "together earlier in the chapter is offered as one number.")
        prose(f"A choice saved by mistake can also be changed after this run: {_review_command(book_path)}")
    index = 0
    while pending and index < len(order):
        if decision_for(order[index]) is not None:
            index += 1  # answered in an interrupted run (replayed); Back still reaches it
            continue
        item = segment(order[index])
        if chooser is not None:
            outcome = choose_on_screen(item, index, len(order), likely(item))
        else:
            outcome = choose_on_line(item, index, len(order))
        if outcome == "stop":
            break
        if outcome == "back":
            index -= 1
            say(f"Back to passage {index + 1}/{len(order)}; its answer is cleared.")
            continue
        index += 1

    remaining = unassigned_segments(result)
    save_journal("complete" if not remaining else "interrupted")
    if decisions:
        covered = {row["segment_id"] for row in decisions}
        covered.update(row["block_id"] for row in decisions
                       if not any(item["block_id"] == row["block_id"] for item in remaining))
        for issue in result["issues"]:
            if not issue["resolved"] and issue["kind"] in ATTRIBUTION_ISSUE_KINDS and issue["target"] in covered:
                issue.update(resolved=True, resolution={"method": "speaker_decision", "basis": "user"})
        provenance = result["provenance"]
        if "speaker_decisions" in provenance:
            provenance.setdefault("speaker_decision_history", []).append(deepcopy(provenance["speaker_decisions"]))
        provenance["speaker_decisions"] = {"version": 1, "source_fingerprint": fingerprint(result["source"]),
                                          "cast_fingerprint": fingerprint(result["cast"]),
                                          "input_script_fingerprint": fingerprint(document["segments"]),
                                          "output_script_fingerprint": fingerprint(result["segments"]),
                                          "decisions": decisions, "remaining_unassigned_segments": len(remaining)}
    result["readiness"] = readiness(result)
    if result["readiness"]["errors"]:
        raise ValueError("Invalid speaker decisions: " + "; ".join(result["readiness"]["errors"][:12]))
    say(f"Speaker decisions: {len(decisions)} assigned; {len(remaining)} unassigned spoken passage(s) remain.")
    if decisions:
        say("To change one of these choices later: " + _review_command(book_path))
    if remaining:
        say("Speaker selection incomplete. Finish from a terminal with: " + _resume_command(book_path))
    return result
