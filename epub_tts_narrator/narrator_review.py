"""Who reads each part of a book's narration, by the rules every read of it shares (``voice_rules.NARRATION_RULES``).

Narration is attributed like speech, stretch by stretch with evidence
(``narration_spans``), and saved in ``provenance.narrator_review``
(``{"version": "spans-4", "kind": "tellers", "notes", "spans", "checked", "main_voices"}``).

Every book is checked on every ``analyze BOOK`` and after a fresh read, notes
or not: paragraphs whose text the saved readers do not cover are read in order
(the fresh read's own readers cover a new book; a book saved under
earlier rules, ``spans-1`` to ``spans-3`` (before which a third-person stretch was
read by the character it follows, or its viewpoint was not recorded), is read again once), the text's own signs
of a wrong teller are read again, and each stretch is read by its teller: an
"I", a "we" group, a "you" guide, or the book's narrator for all third person. A person's notes are leads to check, never a switch.

When every narration paragraph is read by a character, the one who reads the
most becomes the main narrator (``narrator_main.character_id``) on a voice of
its own for that character (``main_voice_id``; a voice ID's character never
changes in the voice store, ``main_voice_owner``). Other tellers' parts get
their narration role ``narrator_<character id>``, a voice linked to the
character's recording. When any narration is the book's narrator's (an
third-person chapter, a document with no known writer, a third-person story
between an author's notes), the main narration is nobody's: it leaves its
character for a designed narrator voice of its own
(``narrator_voice_id(document, MAIN)``, ``design_narrator_voice``), and the
voice it had goes to that character's own parts. Ignored chapters and
headings do not count.

Third person is the book's narrator's, unless it has several main viewpoints
(``narration_spans.narration_style``: no first person inside the story, and
two or more characters each followed for at least a third of the largest
share): then each viewpoint character's stretches are read by a narrator voice
of its own (``viewpoint_<character id>``, ``character_id`` null), designed in
that character's gender (``design_viewpoint_voices``).

Headings and narration a person chose keep their reader. A person who kept one
narrator for a book (``[K]`` on the question, remembered in
``narration-style.json``) keeps it. Saved readers, and the fresh read's, apply
without asking; only what this run's own answers change beyond them is shown
and asked about (A/L/K; the run shell's ``rerun_review_tui.NarratorScreen``),
and without a terminal those answers are not saved. Publication goes through the ``narrators`` revision scope
(backups, later books follow).
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

MAIN = "narrator_main"


VIEWPOINT = "viewpoint_"


def narrator_role_id(character_id):
    return f"narrator_{character_id}"


def viewpoint_role_id(character_id):
    """The role of the narrator voice that reads the third-person stretches following ``character_id``."""
    return f"{VIEWPOINT}{character_id}"


def viewpoint_of(role):
    """The character a viewpoint narrator's role follows, else None."""
    if role.get("kind") == "narration" and role.get("character_id") is None and role["id"].startswith(VIEWPOINT):
        return role["id"][len(VIEWPOINT):]
    return None


def narrator_voice_id(document, role_id):
    """A series-stable voice ID for a narration role of a character (linked to its own voice by the renderer)."""
    from .series import document_series_hex
    return "series_voice_" + document_series_hex(document, f"narrator:{role_id}:voice")


def sections(document):
    """The book's sections in order: ``{"title", "blocks"}``, split at chapters, headings and scene breaks."""
    from .narrator_read import HEADING_TAGS
    result, current, title = [], None, ""
    for block in document["source"]["blocks"]:
        heading = block["source"].get("tag") in HEADING_TAGS
        if heading:
            title = block["text"].strip()
        breaker = not re.search(r"\w", block["text"])
        if current is None or heading or breaker or block["chapter_id"] != current["chapter_id"]:
            if current is not None and current["chapter_id"] != block["chapter_id"] and not heading:
                title = ""
            current = {"chapter_id": block["chapter_id"], "title": title, "blocks": []}
            result.append(current)
        if not breaker:
            current["blocks"].append(block)
    counts = {}
    for section in result:
        counts[section["title"]] = counts.get(section["title"], 0) + 1
        section["part"] = counts[section["title"]]
        section["key"] = hashlib.sha256(json.dumps([[block["id"], block["text"]] for block in section["blocks"]],
                                                   ensure_ascii=False).encode()).hexdigest()
    return [section for section in result if section["blocks"]]


STYLE_FILENAME = "narration-style.json"
STYLE_FORMAT = "audiobook-narration-style"
# Narrator proposals a person left as they are ([L]), by digest of what was proposed (``left_answers``).
LEFT_FILENAME = "narrator-review.json"


def _proposal_key(record, main):
    return hashlib.sha256(json.dumps([record["spans"], main], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def kept_one_narrator(directory):
    """True when a person kept one narrator for this book instead of an earlier book's point-of-view narration."""
    path = Path(directory) / STYLE_FILENAME
    if path.is_symlink() or not path.is_file():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != STYLE_FORMAT or record.get("style") != "single":
        raise ValueError(f"{path} is not a narration style choice")
    return True


def keep_one_narrator(directory):
    """Remember that a person keeps one narrator for this book: later narrator checks leave its narration alone."""
    from .analysis_revision import update_book_file
    update_book_file(directory, STYLE_FILENAME, lambda _: {"format": STYLE_FORMAT, "version": 1, "style": "single",
                                                            "basis": "user"}, default=None)


def main_voice_owner(document):
    """The character the main narration's voice was made for, else None.

    A voice ID belongs to one character for good (the renderer's voice store
    records it), so a main narration moved to another character needs a voice
    of its own. Recorded in ``provenance.narrator_review.main_voices``; a book
    saved before that records it through the narrator read's own narrator
    (its ledger and the series ID maps) while the main narration still has the
    read's voice.
    """
    main = next((role for role in document["cast"]["roles"] if role["id"] == MAIN), None)
    if main is None:
        return None
    recorded = (document["provenance"].get("narrator_review") or {}).get("main_voices") or {}
    if main["voice_id"] in recorded:
        return recorded[main["voice_id"]]
    narrator = (((document["provenance"].get("narrator_read") or {}).get("ledger") or {}).get("narration")
                or {}).get("narrator")
    series = document["provenance"].get("series") or {}
    made_by_read = main["voice_id"] in {*series.get("voice_id_map", {}).values(), "voice_narrator_main"}
    if narrator and made_by_read:
        return series.get("character_id_map", {}).get(f"char_{narrator}", f"char_{narrator}")
    return main.get("character_id")


def main_voice_id(document, character_id):
    """The main narration's own voice when it is ``character_id``'s (a series-stable linked voice)."""
    return narrator_voice_id(document, f"{MAIN}:{character_id}")


UNTOLD = "The book's narrator, who is none of its characters."


def design_narrator_voice(document, requests, client, progress=lambda message: None):
    """The main narration's own voice when no character tells it (``narrator_voice_id(document, MAIN)``), designed like the narrator read's narrator."""
    from .narrator_read import Meter, design_voices
    record = {"id": narrator_voice_id(document, MAIN), "description": "Voice pending design.", "traits": []}
    ledger = {"characters": [], "narration": {"mode": "third", "narrator": None}, "questions": []}
    cast = {"characters": [], "voices": [record],
            "roles": [{"id": MAIN, "kind": "narration", "character_id": None, "voice_id": record["id"],
                       "description": UNTOLD}]}
    meter = Meter(client)
    try:
        designed, _, _ = design_voices(document["source"], requests, meter, ledger, cast, {}, progress=progress)
    finally:
        meter.close()
    return next(voice for voice in designed["voices"] if voice["id"] == record["id"])


def design_viewpoint_voices(document, requests, client, character_ids, progress=lambda message: None):
    """``{character_id: voice record without id}``: a narrator voice for each viewpoint, of its character's gender.

    Designed together, so each sounds unlike the others; each is told the character's own voice to
    sound unlike it (the character's lines keep that voice). The designer never sees a book's name.
    """
    from .narrator_read import Meter, design_voices
    from .voice_gender import voice_gender
    characters = {row["id"]: row for row in document["cast"]["characters"]}
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    rows, cast_characters, cast_voices, by_row = [], [], [], {}
    for number, character_id in enumerate(character_ids, 1):
        own = " ".join(str(voices.get(characters[character_id]["voice_id"], {}).get("description", "")).split())
        gender = voice_gender(own)
        row_id = f"vp{number}"
        by_row[f"pending_{row_id}"] = character_id
        rows.append({"id": row_id, "name": "viewpoint narrator", "aliases": [], "series": None, "voice": [],
                     "changes": [], "sex": {"Male": "m", "Female": "f"}.get(gender, "?"),
                     "note": (f"A {gender.lower() or 'storyteller'} narrator who reads the third-person chapters "
                              f"that follow one {('man' if gender == 'Male' else 'woman' if gender == 'Female' else 'character')}"
                              "; a storyteller's voice of the same gender, clearly unlike that character's own voice"
                              + (f" ({own[:200]})" if own else "") + " and unlike the other narrators.")})
        cast_characters.append({"id": f"char_{row_id}", "voice_id": f"pending_{row_id}"})
        cast_voices.append({"id": f"pending_{row_id}", "description": "Voice pending design.", "traits": []})
    ledger = {"characters": rows, "narration": {"mode": "third", "narrator": None}, "questions": []}
    cast = {"characters": cast_characters, "voices": cast_voices,
            "roles": [{"id": MAIN, "kind": "narration", "character_id": None, "voice_id": "", "description": UNTOLD}]}
    meter = Meter(client)
    try:
        designed, _, _ = design_voices(document["source"], requests, meter, ledger, cast, {}, progress=progress)
    finally:
        meter.close()
    return {by_row[voice["id"]]: {key: value for key, value in voice.items() if key != "id"}
            for voice in designed["voices"] if voice["id"] in by_row}


def apply_narrators(document, chosen, main=None):
    """``document`` with each section's narration read by ``chosen[section key]`` (a character ID, or None for the main narrator)."""
    readers = {}
    for section in sections(document):
        if section["key"] in chosen:
            readers.update(dict.fromkeys((block["id"] for block in section["blocks"]), chosen[section["key"]]))
    return apply_readers(document, readers, main=main)


def apply_readers(document, readers, main=None, narrator_voice=None, viewpoints=None, viewpoint_voices=None):
    """``document`` with each paragraph's narration read by ``readers[block_id]`` (a character, or None for the main narration).

    ``viewpoints``: for paragraphs the book's narrator reads, the character whose viewpoint narrator
    voice reads them instead (``viewpoint_role_id``; ``viewpoint_voices`` gives each new one's
    designed voice record).

    ``main``: a first-person book's main narrator, when the main narration is that character's; it
    then moves to a voice of its own for that character (``main_voice_id``). ``narrator_voice``: the
    main narration's own voice record when no character tells it (``design_narrator_voice``); a main
    narration that was a character's moves to it, and the voice it had goes to that character's own
    parts. Headings, paragraphs not in ``readers`` and narration a person chose keep their reader.
    """
    from .narrator_read import HEADING_TAGS
    revised = deepcopy(document)
    cast = revised["cast"]
    characters = {row["id"]: row for row in cast["characters"]}
    roles = {role["id"]: role for role in cast["roles"]}
    narration_roles = {role["id"] for role in cast["roles"] if role["kind"] == "narration"}
    if MAIN not in roles:
        raise ValueError("The book has no main narrator role (narrator_main)")
    owner = main_voice_owner(document)
    freed = {}
    if narrator_voice is not None and roles[MAIN].get("character_id") is not None:
        # Most of the narration is told by no character: the main narration is nobody's, on a voice of its own.
        own_voices = {row["voice_id"] for row in characters.values()}
        if owner is not None and roles[MAIN]["voice_id"] not in own_voices:
            freed[owner] = roles[MAIN]["voice_id"]
        if all(voice["id"] != narrator_voice["id"] for voice in cast["voices"]):
            cast["voices"].append(deepcopy(narrator_voice))
        roles[MAIN].update(character_id=None, voice_id=narrator_voice["id"], description=UNTOLD)
        for segment in revised["segments"]:
            if segment.get("role_id") == MAIN:
                segment["voice_id"] = narrator_voice["id"]
    if main is not None and roles[MAIN].get("character_id") != main:
        if main not in characters:
            raise ValueError(f"The main narrator {main} is not a character of the cast")
        if any(roles[MAIN]["voice_id"] == row["voice_id"] for row in characters.values()):
            raise ValueError("The main narration is on a character's own voice; it cannot change narrator")
        roles[MAIN]["character_id"] = main
        roles[MAIN]["description"] = "First-person narration by the narrating character."
    target = roles[MAIN].get("character_id")
    moved_main = None
    if target is not None and owner != target:
        # Its voice was made for another character, or for no character (the book's narrator): the narration
        # gets its own voice, linked to the new one.
        own = next(voice for voice in cast["voices"] if voice["id"] == characters[target]["voice_id"])
        moved_main = main_voice_id(document, target)
        cast["voices"].append(linked_record(own, moved_main))
        roles[MAIN]["voice_id"] = moved_main
        for segment in revised["segments"]:
            if segment.get("role_id") == MAIN:
                segment["voice_id"] = moved_main
        review = revised["provenance"].setdefault("narrator_review", {})
        review["main_voices"] = {**review.get("main_voices", {}), moved_main: target}

    def linked_voice(character, role_id):
        own = next(voice for voice in cast["voices"] if voice["id"] == character["voice_id"])
        voice_id = narrator_voice_id(document, role_id)
        cast["voices"].append(linked_record(own, voice_id))
        return voice_id
    # Narration voices made without their character's speech traits get them (a later book may refine them).
    missing = traitless_narration_voices(document)
    for voice in cast["voices"]:
        if voice["id"] in missing:
            voice["speechTraits"] = deepcopy(missing[voice["id"]])
    # Narrator roles saved on the character's own voice (before linked voices) move to a linked voice.
    upgraded = {}
    for role_id in upgradable_roles(document):
        roles[role_id]["voice_id"] = upgraded[role_id] = linked_voice(characters[roles[role_id]["character_id"]], role_id)
    for segment in revised["segments"]:
        if segment.get("role_id") in upgraded:
            segment["voice_id"] = upgraded[segment["role_id"]]
    def narration_role(character_id):
        """The character's narration role: one it has (other than the main narration), else a new one."""
        existing = next((role for role in cast["roles"] if role["kind"] == "narration" and role["id"] != MAIN
                         and role.get("character_id") == character_id), None)
        if existing is not None:
            return existing
        # Its own voice ID, which the renderer links to the character's recording
        # (voice_bindings.canonical_aliases): the narration sounds like the character,
        # keeps its own continuity, and may later take its own accent or recording.
        role_id = narrator_role_id(character_id)
        character = characters[character_id]
        # The voice the main narration had when it was this character's stays this character's.
        roles[role_id] = {"id": role_id, "kind": "narration", "character_id": character_id,
                          "voice_id": freed.pop(character_id, None) or linked_voice(character, role_id),
                          "description": f"Narration of the sections told from {character['name']}'s point of view."}
        cast["roles"].append(roles[role_id])
        narration_roles.add(role_id)
        return roles[role_id]
    def viewpoint_role(character_id):
        """The narrator voice of the third-person stretches that follow ``character_id``: one it has, else a new one."""
        role_id = viewpoint_role_id(character_id)
        if role_id in roles:
            return roles[role_id]
        if character_id not in characters:
            raise ValueError(f"The viewpoint {character_id} is not a character of the cast")
        voice_id = narrator_voice_id(document, role_id)
        if all(voice["id"] != voice_id for voice in cast["voices"]):
            record = (viewpoint_voices or {}).get(character_id)
            if record is None:
                raise ValueError(f"No narrator voice was designed for {characters[character_id]['name']}'s viewpoint")
            cast["voices"].append({"id": voice_id, **deepcopy(record)})
        roles[role_id] = {"id": role_id, "kind": "narration", "character_id": None, "voice_id": voice_id,
                          "description": f"The narrator of the third-person stretches that follow "
                                         f"{characters[character_id]['name']}."}
        cast["roles"].append(roles[role_id])
        narration_roles.add(role_id)
        return roles[role_id]
    headings = {block["id"] for block in revised["source"]["blocks"] if block["source"].get("tag") in HEADING_TAGS}
    viewpoints = viewpoints or {}
    narrator_of = {}
    for block_id, character_id in readers.items():
        if block_id in headings:
            continue
        if character_id is not None and character_id not in characters:
            raise ValueError(f"The narrator {character_id} is not a character of the cast")
        if character_id is None and viewpoints.get(block_id) is not None:
            narrator_of[block_id] = viewpoint_role(viewpoints[block_id])
            continue
        narrator_of[block_id] = (roles[MAIN] if character_id is None or character_id == roles[MAIN].get("character_id")
                                 else narration_role(character_id))
    for segment in revised["segments"]:
        role = narrator_of.get(segment["block_id"])
        if (role is None or segment["kind"] != "narration" or segment.get("role_id") not in narration_roles
                or segment["attribution"].get("basis") == "user"):
            continue
        segment["role_id"], segment["voice_id"] = role["id"], role["voice_id"]
    # Where each narration voice made here came from: the first narration it reads.
    from .voice_origins import fill
    before = {voice["id"] for voice in document["cast"]["voices"]}
    revised = fill(revised, "narration", voice_ids={voice["id"] for voice in cast["voices"]} - before)
    samples = revised["provenance"].get("voice_samples")
    if isinstance(samples, dict) and "cast_fingerprint" in samples:
        from .pipeline import fingerprint
        samples["cast_fingerprint"] = fingerprint(revised["cast"])
    return revised


def linked_record(own, voice_id):
    """A narration voice of its own for a character: its voice's description and speech traits.

    The speech traits go with it: a later book that refines them may change them only where
    they were first defined (``series.link_analysis``), so a narration voice without them
    could never take a later book's."""
    record = {"id": voice_id, "description": own["description"], "traits": []}
    if "speechTraits" in own:
        record["speechTraits"] = deepcopy(own["speechTraits"])
    return record


def narration_voice_ids(document):
    """Voices this check made for narration: linked ``narrator_<id>`` voices and the main narration's own."""
    made = set((document["provenance"].get("narrator_review") or {}).get("main_voices") or {})
    for role in document["cast"]["roles"]:
        if role["kind"] == "narration" and role.get("character_id"):
            if role["voice_id"] in {narrator_voice_id(document, role["id"]),
                                    main_voice_id(document, role["character_id"])}:
                made.add(role["voice_id"])
    return made


def traitless_narration_voices(document):
    """``{voice_id: speechTraits}``: narration voices made without the speech traits their character's voice has."""
    cast = document["cast"]
    voices = {voice["id"]: voice for voice in cast["voices"]}
    characters = {row["id"]: row for row in cast["characters"]}
    made = narration_voice_ids(document)
    missing = {}
    for role in cast["roles"]:
        character = characters.get(role.get("character_id"))
        voice = voices.get(role["voice_id"])
        own = voices.get((character or {}).get("voice_id"))
        if (role["kind"] == "narration" and voice is not None and own is not None and voice is not own
                and voice["id"] in made and "speechTraits" in own and "speechTraits" not in voice):
            missing[voice["id"]] = own["speechTraits"]
    return missing


def upgradable_roles(document):
    """Narration roles of a character still on that character's own voice; a narrator gets a linked voice of its own."""
    characters = {row["id"]: row for row in document["cast"]["characters"]}
    return [role["id"] for role in document["cast"]["roles"]
            if role["kind"] == "narration" and role.get("character_id") in characters
            and role["voice_id"] == characters[role["character_id"]]["voice_id"]]


def validate_narrator_revision(document, candidate):
    """The ``narrators`` scope: narration moves between narration roles; only narration roles and their linked voices are added.

    Returns the added voice IDs."""
    from .analysis_revision import appended_cast
    if candidate["source"] != document["source"] or candidate["issues"] != document["issues"]:
        raise ValueError("Narrator revisions must preserve the source and issues")
    # An upgraded role keeps its record apart from its new linked voice.
    before_cast = deepcopy(document["cast"])
    # A narration voice made without its character's speech traits may take them.
    missing = traitless_narration_voices(document)
    after_voices = {voice["id"]: voice for voice in candidate["cast"]["voices"]}
    for voice in before_cast["voices"]:
        if voice["id"] in missing and after_voices.get(voice["id"], {}).get("speechTraits") == missing[voice["id"]]:
            voice["speechTraits"] = deepcopy(missing[voice["id"]])
    # A first-person book's main narration may move to another character (its own voice stays).
    main_before = next((role for role in before_cast["roles"] if role["id"] == MAIN), None)
    main_after = next((role for role in candidate["cast"]["roles"] if role["id"] == MAIN), None)
    # Or, told by no character, it leaves its character for a narrator voice of its own (``UNTOLD``),
    # and the voice it had may narrate that character's own parts.
    untold = (main_before is not None and main_after is not None and main_before.get("character_id") is not None
              and main_after.get("character_id") is None)
    freed = main_before["voice_id"] if untold else None
    if (main_before is not None and main_after is not None and main_after != main_before
            and {key: value for key, value in main_after.items() if key not in {"character_id", "description", "voice_id"}}
            == {key: value for key, value in main_before.items() if key not in {"character_id", "description", "voice_id"}}):
        own_voices = {row["voice_id"] for row in document["cast"]["characters"]}
        if untold:
            if main_after["description"] != UNTOLD or main_after["voice_id"] != narrator_voice_id(document, MAIN):
                raise ValueError("A main narration no character tells must be the book's narrator, on its own "
                                 "narrator voice")
        elif (main_after.get("character_id") not in {row["id"] for row in document["cast"]["characters"]}
                or main_before["voice_id"] in own_voices):
            raise ValueError("A narrator revision may give the main narration only to a cast character, on its own voice")
        main_before.update(character_id=main_after["character_id"], description=main_after["description"])
    upgraded = {}
    if (main_before is not None and main_after is not None and main_after["voice_id"] != main_before["voice_id"]):
        if not untold and (main_after.get("character_id") is None
                           or main_after["voice_id"] != main_voice_id(document, main_after["character_id"])):
            raise ValueError("A narrator revision may move the main narration only to its own voice for its character")
        main_before["voice_id"] = upgraded[MAIN] = main_after["voice_id"]
    for role in before_cast["roles"]:
        if role["id"] in upgradable_roles(document):
            role["voice_id"] = upgraded[role["id"]] = narrator_voice_id(document, role["id"])
    added_voices = appended_cast(before_cast, candidate["cast"])
    if added_voices is None or candidate["cast"]["characters"] != document["cast"]["characters"]:
        raise ValueError("Narrator revisions may only add narration roles and their voices")
    characters = {row["id"]: row for row in candidate["cast"]["characters"]}
    new_roles = candidate["cast"]["roles"][len(document["cast"]["roles"]):]
    reused = [role for role in new_roles if freed is not None and role.get("voice_id") == freed
              and role.get("character_id") == main_voice_owner(document)]
    viewpoint_voices = set()
    for role in new_roles:
        character = characters.get(role.get("character_id"))
        if role in reused and role.get("kind") == "narration" and len(reused) == 1:
            continue
        followed = viewpoint_of(role)
        if followed is not None:
            if (followed not in characters or role.get("voice_id") not in added_voices
                    or role["voice_id"] != narrator_voice_id(document, role["id"])):
                raise ValueError("A viewpoint narrator's role must follow a cast character, in a new voice of its own")
            viewpoint_voices.add(role["voice_id"])
            continue
        if (role.get("kind") != "narration" or character is None or role.get("voice_id") not in added_voices
                or role["voice_id"] != narrator_voice_id(document, role["id"])):
            raise ValueError("A narrator revision's new role must narrate in a new voice linked to an existing "
                             "character")
    voices = {voice["id"]: voice for voice in candidate["cast"]["voices"]}
    # A new linked voice carries its character's speech traits, or none when its character has none.
    traits_of = {}
    for role in candidate["cast"]["roles"]:
        character = characters.get(role.get("character_id"))
        own = voices.get((character or {}).get("voice_id"))
        if role["kind"] == "narration" and own is not None:
            traits_of[role["voice_id"]] = own.get("speechTraits")
    designed = {upgraded.get(MAIN)} if untold else set()
    designed |= viewpoint_voices
    expected = [voice_id for voice_id in [*upgraded.values(), *(role["voice_id"] for role in new_roles if role not in reused)]
                if voice_id not in {voice["id"] for voice in document["cast"]["voices"]}]
    if sorted(added_voices) != sorted(expected) or any(
            not {"id", "description", "traits"} <= set(voices[voice_id]) <= {"id", "description", "traits", "speechTraits",
                                                                              "origin"}
            or (voice_id not in designed and (voices[voice_id]["traits"]
                                          or voices[voice_id].get("speechTraits") != traits_of.get(voice_id)))
            for voice_id in added_voices):
        raise ValueError("A narrator revision may add only one plain linked voice per new narration role")
    narration = {role["id"] for role in candidate["cast"]["roles"] if role["kind"] == "narration"}
    if len(candidate["segments"]) != len(document["segments"]):
        raise ValueError("Narrator revisions must keep every segment")
    for before, after in zip(document["segments"], candidate["segments"]):
        if before == after:
            continue
        if before.get("role_id") in upgraded and after == {**before, "voice_id": upgraded[before["role_id"]]}:
            continue
        if ({key: value for key, value in before.items() if key not in {"role_id", "voice_id"}}
                != {key: value for key, value in after.items() if key not in {"role_id", "voice_id"}}
                or before["kind"] != "narration" or before.get("role_id") not in narration
                or after.get("role_id") not in narration or before["attribution"].get("basis") == "user"):
            raise ValueError("Narrator revisions may only move narration between narration roles")
    from .pipeline import fingerprint

    def others(record, cast=None):
        result = {key: deepcopy(value) for key, value in record.items() if key != "narrator_review"}
        samples = result.get("voice_samples")
        if isinstance(samples, dict) and "cast_fingerprint" in samples:
            if cast is not None and samples["cast_fingerprint"] != fingerprint(cast):
                raise ValueError("Narrator revisions must bind voice_samples to their cast")
            samples.pop("cast_fingerprint")
        return result
    if others(candidate["provenance"], candidate["cast"]) != others(document["provenance"]):
        raise ValueError("Narrator revisions may only change provenance.narrator_review and the voice_samples binding")
    return added_voices


def _decide(document, rows, notes, *, main=None):
    """"a", "l" or "k" (keep the narration's voices and stop checking): on the run shell's own screen when one is open, else on the line."""
    from .rerun_questions import decide, narrator_view
    return decide("NarratorScreen", narrator_view(rows, notes, own_voices=bool(upgradable_roles(document)), main=main),
                  "[A] use the new voices / [L] keep the old voices / "
                  "[K] keep the old voices and stop checking this book: ", "alk")


SPANS_FORMAT = "spans-4"
KIND = "tellers"


def current_tellers(document):
    """``{block_id: teller}`` as the narration is read now (the main narration is its character's, if it has one)."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    main = roles.get(MAIN, {}).get("character_id")
    by_block = {}
    for segment in document["segments"]:
        if segment["kind"] == "narration" and segment["block_id"] not in by_block:
            role = roles.get(segment.get("role_id"), {})
            by_block[segment["block_id"]] = main if role.get("id") == MAIN else role.get("character_id")
    owners, teller = {}, main
    for block in document["source"]["blocks"]:
        teller = by_block.get(block["id"], teller)
        owners[block["id"]] = teller
    return owners


def current_views(document):
    """``{block_id: character}``: paragraphs a viewpoint narrator reads now, by the character it follows."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    views = {}
    for segment in document["segments"]:
        if segment["kind"] == "narration" and segment["block_id"] not in views:
            views[segment["block_id"]] = viewpoint_of(roles.get(segment.get("role_id"), {"id": "", "kind": ""}))
    return {block_id: view for block_id, view in views.items() if view is not None}


def _where(block, document, partitions=None):
    """"Chapter 1: Leaving Scent, paragraph 12": the chapter as the audiobook names it, and the paragraph in it."""
    from .chapter_partitions import script_partitions
    for part in partitions if partitions is not None else script_partitions(document):
        if block["id"] in part["block_ids"]:
            return f"{part['title'] or 'the book'}, paragraph {part['block_ids'].index(block['id']) + 1}"
    return "the book"


def reader_voice(document, segment):
    """The voice that reads ``segment``, in a person's words: ``{"voice_id", "character", "name", "description"}``.

    ``character``: whose voice it is (a character's narration voices use that character's own recording,
    ``renderer/voice_bindings.canonical_aliases``), None for a narrator who is none of them.
    """
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    role = roles.get(segment.get("role_id")) or {}
    followed = viewpoint_of(role) if role else None
    character = role.get("character_id") if role.get("character_id") in names else None
    if character is not None:
        name = names[character]
    elif followed is not None:
        name = f"The narrator for {names.get(followed, followed)}'s viewpoint"
    elif role.get("kind") == "narration":
        name = "The book's narrator (none of the characters)"
    else:
        name = "No voice"
    description = voices.get(segment.get("voice_id"), {}).get("description", "")
    return {"voice_id": segment.get("voice_id"), "character": character, "name": name,
            "description": " ".join(str(description).split())}


def span_rows(document, revised, spans, main):
    """One row per stretch with one teller: where it starts, who tells it, its quote, how many passages change voice.

    ``changes``: for the passages whose voice changes, the old and the new voice
    (``[{"old", "new", "count", "example"}]``, voices as ``reader_voice``).
    """
    from .chapter_partitions import script_partitions
    partitions = script_partitions(document)
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    blocks = document["source"]["blocks"]
    starts = [span["start"] for span in spans]
    after = {segment["id"]: segment for segment in revised["segments"]}
    changed = {}
    for segment in document["segments"]:
        new = after[segment["id"]]
        if new.get("voice_id") != segment.get("voice_id"):
            changed.setdefault(segment["block_id"], []).append((segment, new))
    rows, index = [], 0
    for position, span in enumerate(spans):
        end = starts[position + 1] if position + 1 < len(spans) else None
        changes = {}
        while index < len(blocks) and blocks[index]["id"] != end:
            for segment, new in changed.get(blocks[index]["id"], []):
                key = (segment.get("voice_id"), new.get("voice_id"))
                if key not in changes:
                    example = " ".join(segment["text"].split())
                    changes[key] = {"old": reader_voice(document, segment), "new": reader_voice(revised, new),
                                    "count": 0, "example": example[:117] + "…" if len(example) > 120 else example}
                changes[key]["count"] += 1
            index += 1
        block = next(item for item in blocks if item["id"] == span["start"])
        teller = span["narrator"]
        reader = names.get(teller if teller is not None else main, "main narrator")
        if teller is None and span.get("view") in names:
            reader += f", following {names[span['view']]}"
        quote = next((item["quote"] for item in span.get("evidence", [])), "")
        rows.append({"label": _where(block, document, partitions), "reader": reader,
                     "pov": teller is not None and teller != main, "quote": quote,
                     "changed": sum(change["count"] for change in changes.values()), "changes": list(changes.values())})
    return rows


def misvoiced_main(document):
    """``(owner, narrator)`` when the main narration is one character's on a voice made for another, else None."""
    main = next((role for role in document["cast"]["roles"] if role["id"] == MAIN), None)
    owner = main_voice_owner(document)
    narrator = (main or {}).get("character_id")
    if narrator is None or owner is None or owner == narrator:
        return None
    return owner, narrator


def repair_narration_voices(directory, progress=print):
    """``analyze BOOK`` (and every earlier book before a later one continues the series): repair narration voices; True when saved.

    No model, no question; the narration and its narrators stay:
    - a main narration on another character's voice gets a voice of its own
      (a voice ID belongs to one character for good, so the renderer refuses
      the book's voices otherwise);
    - a narration voice made without its character's speech traits gets them
      (a later book's analysis may refine them only where they were first
      defined, so the later book could not be linked otherwise).
    """
    from .analysis_revision import publish, read_for_revision
    directory = Path(directory).resolve()
    document, _, receipt = read_for_revision(directory)
    found = misvoiced_main(document)
    traitless = traitless_narration_voices(document)
    if found is None and not traitless:
        return False
    revised = apply_readers(document, {})
    publish({directory: revised}, "narrators", receipt, progress=progress, label="the narration voices' repair")
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    if found is not None:
        owner, narrator = (names.get(item, item) for item in found)
        progress(f"The main narration is {narrator}'s but was on the voice made for {owner}; it now has a voice of "
                 f"its own for {narrator} (cast it like any other).")
    if traitless:
        progress(f"{len(traitless)} narration voice(s) now have their character's speech traits, so later books "
                 f"in the series can refine them ({document['source']['book'].get('title', directory.name)}).")
    return True


def review_narrators(directory, config, client_factory, progress, *, instructions=None, interactive=None):
    """Read each part of the narration in its teller's voice, by the narration rules; True when the book changed."""
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import publish, read_for_revision
    from .pipeline import CachedRequests
    directory = Path(directory).resolve()
    interactive = (sys.stdin.isatty() and sys.stdout.isatty()) if interactive is None else interactive
    document, _, receipt = read_for_revision(directory)
    saved = document["provenance"].get("narrator_review") or {}
    given = (instructions or "").strip()
    # This run's instructions (at most 2000 characters) and the narration notes in effect (series_notes.MAX_TOPIC).
    if len(given) > 2000 + 1 + 4000:
        raise ValueError("The narration notes and --instructions are too long together; shorten them")
    if kept_one_narrator(directory):
        print("Narrator check: a person chose one narrator for this book, so its narration keeps it.")
        return False
    notes = given or saved.get("notes", "")
    if not document["cast"]["characters"]:
        print("Narrator check: the book has no cast characters to narrate.")
        return False
    requests = client = None

    def model_requests():
        nonlocal requests, client
        if requests is None:
            if not config["provider"]["model"]:
                raise ValueError("The narrator check needs a model; set provider.model in epub-tts-narrator.toml, "
                                 "or select a TOML file with --config")
            settings = config["analysis"]
            client = client_factory(config["provider"])
            print(f"Narrator check with {client.model} at {client.base_url}; "
                  + ("your notes and " if notes else "") + "the book's text it reads "
                  "will be sent to this endpoint.", file=sys.stderr)
            requests = CachedRequests(client, analysis_cache_directory(directory, settings["cache_dir"]),
                                      repair_attempts=settings["repair_attempts"],
                                      max_request_chars=settings["max_request_chars"], progress=progress)
        return requests
    from .narration_spans import (apply_found, by_the_rules, clues, main_teller, narration_style, owners_from_spans,
                                  read_runs, recheck, spans_from_owners, text_hash, unchecked_runs, views_from_spans)
    from .narrator_read import HEADING_TAGS
    blocks = document["source"]["blocks"]
    headings = {block["id"] for block in blocks if block["source"].get("tag") in HEADING_TAGS}
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    current = next((role.get("character_id") for role in document["cast"]["roles"] if role["id"] == MAIN), None)
    usable = (saved.get("version") == SPANS_FORMAT and saved.get("kind") == KIND
              and saved.get("notes", "") == notes and isinstance(saved.get("spans"), list))
    if usable:
        owners = owners_from_spans(blocks, saved["spans"])
        evidence = {span["start"]: span.get("evidence", []) for span in saved["spans"]}
        basis = {span["start"]: span.get("basis", "analysis") for span in saved["spans"]}
        checked = saved.get("checked") or {}
        views = views_from_spans(blocks, saved["spans"])
    else:
        owners, evidence, basis, checked = current_tellers(document), {}, {}, {}
        views = current_views(document)
    skip = headings | _ignored_blocks(directory, document)

    def ruled(tellers, tellers_views, when):
        """The tellers with the narration rules' rule 1 applied (third person is the book's narrator's)."""
        tellers, tellers_views, moved = by_the_rules(blocks, tellers, tellers_views, skip, document["segments"])
        for block_id, character_id in moved:
            index = next(position for position, block in enumerate(blocks) if block["id"] == block_id)
            print(f"Narrator check: {_where(blocks[index], document)}: {when} {names.get(character_id, character_id)} "
                  "as the teller of third-person narration; the book's narrator reads it, following "
                  f"{names.get(character_id, character_id)} (only an \"I\", \"we\" or \"you\" makes a character the teller).")
        return tellers, tellers_views
    owners, views = ruled(owners, views, "the saved readers had")
    before, before_evidence, before_basis, before_views = dict(owners), dict(evidence), dict(basis), dict(views)
    runs = unchecked_runs(blocks, checked)
    settings = config["analysis"]
    if runs:
        size = sum(len(block["text"]) for first_index, last in runs for block in blocks[first_index:last])
        print(f"Narrator check: reading who tells the narration in {sum(last - start for start, last in runs)} "
              f"paragraph(s) ({size:,} characters).", file=sys.stderr)
        found = read_runs(document, model_requests(), runs, notes=notes, workers=min(5, settings["attribution_workers"]))
        owners, evidence, basis = apply_found(blocks, owners, found, evidence, runs, basis, views)
    signs = clues(document, owners)
    if signs:
        print(f"Narrator check: {len(signs)} sign(s) in the text that a part's narrator may be wrong; reading those "
              "parts again.", file=sys.stderr)
        for index, _, reason in signs:
            print(f"  {_where(blocks[index], document)}: {reason}")
        owners, evidence, basis, _ = recheck(document, model_requests(), owners, evidence, basis, signs, notes=notes,
                                             views=views)
    owners, views = ruled(owners, views, "this run's reading named")

    def seen(found):
        return {block_id: view for block_id, view in found.items() if view is not None}
    answered = owners != before or seen(views) != seen(before_views)
    designed, viewpoint_voices = [], {}
    made_roles = {role["id"] for role in document["cast"]["roles"]}

    def settle(tellers, tellers_evidence, tellers_basis, tellers_views):
        """``(main, untold, revised, record, style)``: the book with each paragraph read by ``tellers``."""
        main = main_teller(blocks, tellers, skip)
        style = narration_style(blocks, tellers, tellers_views, skip)
        # Some narration is the book's narrator's: the main narration (headings, credits) is a voice no character has.
        untold = main is None and current is not None
        narrator_voice = None
        if untold:
            made = narrator_voice_id(document, MAIN)
            narrator_voice = next((voice for voice in document["cast"]["voices"] if voice["id"] == made), None)
            if narrator_voice is None and designed:
                narrator_voice = designed[0]
            if narrator_voice is None:
                print("Narrator check: designing a narrator voice for the narration no character tells.", file=sys.stderr)
                design_requests = model_requests()
                narrator_voice = design_narrator_voice(document, design_requests, client, progress)
                designed.append(narrator_voice)
        readers = {block["id"]: (None if tellers.get(block["id"]) == main else tellers.get(block["id"]))
                   for block in blocks}
        # Several main viewpoints: each viewpoint's third-person stretches have a narrator voice of their own.
        followed = set(style["viewpoints"])
        viewpoints = {block_id: tellers_views.get(block_id) for block_id, reader in readers.items()
                      if reader is None and tellers_views.get(block_id) in followed}
        needed = [character_id for character_id in style["viewpoints"]
                  if viewpoint_role_id(character_id) not in made_roles and character_id not in viewpoint_voices]
        if needed:
            print(f"Narrator check: designing a narrator voice for each of {len(needed)} viewpoint(s).", file=sys.stderr)
            design_requests = model_requests()
            viewpoint_voices.update(design_viewpoint_voices(document, design_requests, client, needed, progress))
        revised = apply_readers(document, readers, main=main, narrator_voice=narrator_voice, viewpoints=viewpoints,
                                viewpoint_voices=viewpoint_voices)
        record = {"version": SPANS_FORMAT, "kind": KIND, "notes": notes,
                  "spans": spans_from_owners(blocks, tellers, tellers_evidence, tellers_basis, tellers_views),
                  "checked": {block["id"]: text_hash(block["text"]) for block in blocks}}
        main_voices = ((revised["provenance"].get("narrator_review") or {}).get("main_voices")
                       or saved.get("main_voices"))
        if main_voices:
            record["main_voices"] = main_voices
        return main, untold, revised, record, style

    def differs(one, other):
        return sum(row != later for row, later in zip(one["segments"], other["segments"])) or one["cast"] != other["cast"]

    # The saved readers (the fresh read's own on a new book) apply without asking; only what this run's
    # answers change is asked about, against them.
    base_main, base_untold, base, base_record, base_style = settle(before, before_evidence, before_basis, before_views)
    if answered:
        main, untold, revised, record, style = settle(owners, evidence, basis, views)
    else:
        main, untold, revised, record, style = base_main, base_untold, base, base_record, base_style
    asked = answered and differs(base, revised)
    if asked:
        # Kept without this run's answers: the paragraphs they came from stay unchecked, so a later run asks again.
        base_record = {**base_record, "checked": dict(checked)}

    def save_base():
        """The saved readers applied (when they were not yet) without this run's answers."""
        if not differs(document, base):
            return False
        return save(base, base_record, f"Narrator check: saved the readers found before; {moved_count(document, base)} "
                                       "narration passage(s) now read by their teller.")
    shown_from, shown_main = (base, base_main) if asked else (document, current)

    def save(chosen, chosen_record, message):
        if not differs(document, chosen) and saved == chosen_record:
            return False
        chosen["provenance"]["narrator_review"] = chosen_record
        publish({directory: chosen}, "narrators", receipt, progress=print, label="narrator check")
        print(message)
        return True

    def moved_count(one, other):
        return sum(row != later for row, later in zip(one["segments"], other["segments"]))
    if not asked:
        if not differs(document, revised) and saved == record:
            print("Narrator check: every part's narration already has its narrator.")
            return False
    elif differs(document, base):
        print(f"Narrator check: the readers found before (the fresh read's, on a new book) apply without asking "
              f"({moved_count(document, base)} narration passage(s)); only this run's own answers are shown below.")
    if untold and not (asked and base_untold):
        print(f"Narrator check: part of the book's narration is told by none of its characters, so the main "
              f"narration is no longer {names.get(current, current)}'s; it gets a narrator voice of its own, and "
              f"{names.get(current, current)} reads only the parts {names.get(current, current)} tells.")
    elif main is not None and main != shown_main:
        print(f"Narrator check: the book's main narrator is {names.get(main, main)}, not "
              f"{names.get(shown_main, 'the narration voice')}: most of its narration is {names.get(main, main)}'s.")
    shares = ", ".join(f"{names.get(key, key)} {share:.0%}" for key, share in style["shares"].items()
                       if key is not None and share >= 0.01)
    if style["mode"] == "viewpoints":
        print(f"Narrator check: the third-person narration has several main viewpoints ({shares}), so each "
              "viewpoint is read by a narrator voice of its own, of its character's gender.")
    elif style["reason"] == "one main viewpoint" and shares:
        print(f"Narrator check: one viewpoint carries the third-person narration ({shares}; no other has a third "
              "of its share), so one narrator reads all of it.")
    from .rerun_questions import voice_move_lines
    rows = span_rows(shown_from, revised, record["spans"], main)
    print("Narrator check: who tells each part:")
    for row in rows:
        print(f"  {row['label']}: {row['reader']}" + (f" (“{row['quote']}”)" if row["quote"] else ""))
    if upgradable_roles(shown_from):
        print("Narrator check: each character's narration now gets its own voice, linked to the character's "
              "recording and accent (its narration keeps its own continuity).")
    moved = moved_count(shown_from, revised)
    changes = voice_move_lines(rows, asked=asked)
    if changes:
        print("Narrator check: what " + ("would change" if asked else "changes")
              + (" (the next render makes these passages again):" if (directory / "render-work").is_dir() else ":"))
        for line in changes:
            print(line)
    if not asked:
        return save(revised, record, f"Narrator check: saved; {moved} narration passage(s) now read by their teller.")
    keep_saved = "the readers found before are applied" if differs(document, base) else "nothing changed"
    if not interactive:
        save_base()
        print(f"Narrator check: this run's answers were not saved ({keep_saved}); rerun analyze in a terminal to "
              "apply these narrators.")
        return False
    from .left_answers import leave, left
    key = _proposal_key(record, main)
    if key in left(directory, LEFT_FILENAME):
        print("Narrator check: you left these narrators as they are before; the narration stays as it is "
              f"(delete {LEFT_FILENAME} beside the book to be asked again).")
        return save_base()
    changed_main = (names.get(base_main), names.get(main)) if main != base_main else None
    answer = _decide(base, rows, notes, main=changed_main)
    if answer == "k":
        keep_one_narrator(directory)
        print("Narrator check: the old voices are kept, and later checks leave this book's narration as it is "
              f"(delete {STYLE_FILENAME} beside it to have its tellers read it).")
        return False
    if answer != "a":
        leave(directory, LEFT_FILENAME, key)
        print("Narrator check: the narration was left as it is; not asked again unless the proposal changes "
              f"(delete {LEFT_FILENAME} beside the book to be asked again).")
        return save_base()
    return save(revised, record, f"Narrator check: saved; {moved} narration passage(s) now read by their teller.")


def _ignored_blocks(directory, document):
    """The block IDs of chapters this book ignores (never rendered, so never a reason for a narrator voice)."""
    from .chapter_ignores import ignored_indices
    from .chapter_partitions import script_partitions
    ignored = ignored_indices(directory, document)
    if not ignored:
        return set()
    return {block_id for index, part in enumerate(script_partitions(document)) if index in ignored
            for block_id in part["block_ids"]}


def span_readers(document, directory=None):
    """``{block_id: narration role}``: who reads each paragraph's narration by the book's saved narration spans.

    The narration spans are the one decision of who reads narration, made by the narration rules
    (``voice_rules.NARRATION_RULES``; rule 1 applied by ``narration_spans.by_the_rules``) in the fresh
    read and the narrator check. Empty when there is none to follow: no spans in the current format,
    a book a person keeps to one narrator, or spans whose main narration does not match the cast yet
    (the next narrator check settles them). A paragraph whose reader has no role yet is left out.
    """
    from .narration_spans import (by_the_rules, main_teller, narration_style, owners_from_spans, text_hash,
                                  views_from_spans)
    from .narrator_read import HEADING_TAGS
    saved = (document.get("provenance") or {}).get("narrator_review") or {}
    if (saved.get("version") != SPANS_FORMAT or saved.get("kind") != KIND or not isinstance(saved.get("spans"), list)
            or (directory is not None and kept_one_narrator(directory))):
        return {}
    blocks = document["source"]["blocks"]
    skip = {block["id"] for block in blocks if block["source"].get("tag") in HEADING_TAGS}
    if directory is not None:
        skip |= _ignored_blocks(directory, document)
    owners, views, _ = by_the_rules(blocks, owners_from_spans(blocks, saved["spans"]),
                                    views_from_spans(blocks, saved["spans"]), skip, document["segments"])
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    if MAIN not in roles or main_teller(blocks, owners, skip) != roles[MAIN].get("character_id"):
        return {}
    main = roles[MAIN].get("character_id")
    followed = set(narration_style(blocks, owners, views, skip)["viewpoints"])
    own = {}
    for role in document["cast"]["roles"]:   # the character's first narration role, as apply_readers picks it
        if role["kind"] == "narration" and role["id"] != MAIN and role.get("character_id"):
            own.setdefault(role["character_id"], role)
    readers = {}
    checked = saved.get("checked") or {}
    for block in blocks:
        if block["source"].get("tag") in HEADING_TAGS:
            continue   # a heading keeps its reader, as apply_readers leaves it
        if checked.get(block["id"]) != text_hash(block["text"]):
            continue   # text the spans never read (a new chapter, an edit): the next narrator check reads it
        teller = owners.get(block["id"])
        if teller is None or teller == main:
            view = views.get(block["id"])
            role = roles.get(viewpoint_role_id(view)) if teller is None and view in followed else None
            readers[block["id"]] = role or roles[MAIN]
        elif teller in own:
            readers[block["id"]] = own[teller]
    return readers


def keep_span_readers(original, candidate, directory=None):
    """``(candidate, moved)``: narration this change touched read by the reader its narration spans give.

    Every save of a book passes through this (``analysis_revision._revise_directories``), so whatever
    changed a paragraph (a speaker check, a split re-read, a book update, a merge) cannot change who
    reads its narration: that is the narration rules' decision alone. Only paragraphs whose lines
    this change altered are looked at; a person's own choice of reader (``attribution.basis`` "user")
    and headings keep theirs. ``moved``: segment IDs given back to their narration reader.
    """
    readers = span_readers(candidate, directory)
    if not readers:
        return candidate, []

    def lines(document):
        found = {}
        for segment in document["segments"]:
            found.setdefault(segment["block_id"], []).append(
                (segment["id"], segment["kind"], segment.get("role_id"), segment.get("voice_id")))
        return found
    before, after = lines(original), lines(candidate)
    changed = {block_id for block_id, rows in after.items() if before.get(block_id) != rows}
    if not changed:
        return candidate, []
    kinds = {role["id"]: role["kind"] for role in candidate["cast"]["roles"]}
    revised, moved = None, []
    for index, segment in enumerate(candidate["segments"]):
        role = readers.get(segment["block_id"])
        if (segment["block_id"] not in changed or role is None or segment["kind"] != "narration"
                or kinds.get(segment.get("role_id")) is None
                or (segment.get("attribution") or {}).get("basis") == "user"
                or (segment.get("role_id"), segment.get("voice_id")) == (role["id"], role["voice_id"])):
            continue
        if revised is None:
            revised = deepcopy(candidate)
        revised["segments"][index].update(role_id=role["id"], voice_id=role["voice_id"])
        moved.append(segment["id"])
    return (revised if revised is not None else candidate), moved
