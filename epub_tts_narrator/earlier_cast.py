"""Every voice of the series, offered wherever a person may choose any voice.

A book's cast holds only the characters it has; the series registry holds
every earlier book's. Wherever a person chooses a voice for something (a
group's voices, a voice to share or clone from), the characters only
earlier books have are offered too, labelled with the nearest book that has
them (the name stays the character's; the book goes in the note beside it,
``note``). Choosing one takes it into this
book with that book's records and voice (``known_speakers.earlier_records``,
as a merge or a speaker choice takes one in): its character, voice and a
dialogue role, appended after the saved cast, so nothing saved changes. A
group set up as several voices comes with every voice it is heard as: its
own extra (pool) voices and the characters it is heard as
(``known_speakers.group_records``, ``append_records``). It
speaks no line of this book until something gives it one, so the cast list
(which shows the voices this book uses) lists it only once it is used.

``validate_taken_in`` checks a revision's appended records against the
registry; a revision scope that allows taking characters in calls it and
validates the rest of the revision without them (``trimmed``).
"""

from __future__ import annotations

from copy import deepcopy


def earlier_choices(document, registry):
    """``[records]``: one per character only earlier books have, nearest book first.

    Each is ``known_speakers.earlier_records``: ``{"character", "voice", "role", "book"}``. Groups'
    ensembles and pool voices are not characters, so they are never among them.
    """
    from .known_speakers import earlier_books, earlier_records
    if not registry:
        return []
    here = {row["id"] for row in document["cast"]["characters"]}
    voices = {row["id"] for row in document["cast"]["voices"]}
    found, seen = [], set(here)
    for book in reversed(earlier_books(registry, document)):
        for row in book["cast"]["characters"]:
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            records = earlier_records(registry, document, row["id"])
            if records is not None and records["voice"]["id"] not in voices:
                found.append(records)
    return found


def note(records):
    """Where a character only earlier books have comes from, for the note beside its name."""
    return f"from {records['book']}"


def by_voice(document, registry):
    """``{voice_id: records}`` of ``earlier_choices``."""
    return {records["voice"]["id"]: records for records in earlier_choices(document, registry)}


def append_records(cast, records):
    """Append one earlier character's records to ``cast`` (in place): its character, voice and role, then, for a
    group set up as several voices, its group's voices and the characters it is heard as (``group``,
    ``known_speakers.group_records``). Records already in the cast are not appended again."""
    if not any(row["id"] == records["character"]["id"] for row in cast["characters"]):
        cast["characters"].append(deepcopy(records["character"]))
        if not any(row["id"] == records["voice"]["id"] for row in cast["voices"]):
            cast["voices"].append(deepcopy(records["voice"]))
        if "role" in records and not any(row["id"] == records["role"]["id"] for row in cast["roles"]):
            cast["roles"].append(deepcopy(records["role"]))
    group = records.get("group") or {}
    for voice in group.get("voices", []):
        if not any(row["id"] == voice["id"] for row in cast["voices"]):
            cast["voices"].append(deepcopy(voice))
    for member in group.get("characters", []):
        append_records(cast, member)


def take_in(document, chosen):
    """``document`` with each of ``chosen`` (``earlier_choices`` records) appended to its cast."""
    candidate = deepcopy(document)
    for records in chosen:
        append_records(candidate["cast"], records)
    return candidate


def validate_taken_in(document, candidate, registry):
    """``(trimmed, voice IDs)``: ``candidate`` without the earlier books' characters it takes in.

    Refuses taken-in records that are not exactly the nearest earlier book's (``earlier_records``).
    The trimmed candidate is the rest of the revision, for its own scope's checks.
    """
    from .known_speakers import earlier_books, earlier_records
    before = {row["id"] for row in document["cast"]["characters"]}
    # Only characters earlier books have are checked here; any other new character is left in the
    # trimmed candidate for the revision scope's own check to refuse.
    earlier = {row["id"] for book in earlier_books(registry, document) for row in book["cast"]["characters"]}
    new = [row for row in candidate["cast"]["characters"] if row["id"] not in before and row["id"] in earlier]
    if not new:
        return candidate, []
    voices = {row["id"]: row for row in candidate["cast"]["voices"]}
    roles = {row["id"]: row for row in candidate["cast"]["roles"]}
    taken_voices, taken_roles = set(), set()
    for character in new:
        records = earlier_records(registry, document, character["id"])
        if (records is None or records["character"] != character
                or voices.get(records["voice"]["id"]) != records["voice"]
                or roles.get(records["role"]["id"]) != records["role"]):
            raise ValueError(f"{character.get('name')} must be taken in with its earlier book's records")
        taken_voices.add(records["voice"]["id"])
        taken_roles.add(records["role"]["id"])
        # A group's own extra voices come with it (the characters it is heard as are checked above as new ones).
        for voice in (records.get("group") or {}).get("voices", []):
            if voices.get(voice["id"]) != voice:
                raise ValueError(f"{character.get('name')} must be taken in with its group's voices")
            taken_voices.add(voice["id"])
    trimmed = deepcopy(candidate)
    cast = trimmed["cast"]
    taken = {row["id"] for row in new}
    cast["characters"] = [row for row in cast["characters"] if row["id"] not in taken]
    cast["voices"] = [row for row in cast["voices"] if row["id"] not in taken_voices]
    cast["roles"] = [row for row in cast["roles"] if row["id"] not in taken_roles]
    return trimmed, sorted(taken_voices)


def validate_take_in_revision(document, candidate, registry):
    """Scope ``earlier-characters``: only earlier books' characters appended; returns their voice IDs."""
    trimmed, added = validate_taken_in(document, candidate, registry)
    if trimmed != document:
        raise ValueError("Taking characters in from earlier books may change nothing else")
    return added
