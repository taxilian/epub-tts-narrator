"""Who reads each part of a book's narration: its first-person tellers, or (when notes ask) its point-of-view characters.

Narration is attributed like speech, stretch by stretch with evidence
(``narration_spans``), and saved in ``provenance.narrator_review``
(``{"version": "spans-1", "kind", "notes", "spans", "checked", "main_voices"}``).

* A first-person book (``first_person``: its main narration belongs to a
  character, or the read found an "I") is checked on every ``analyze BOOK``
  and after a fresh read, notes or not: paragraphs whose text the saved
  tellers do not cover are read in order (the fresh read's own tellers cover
  a new book), the text's own signs of a wrong teller are read again, and the
  character who tells the most becomes the main narrator
  (``narrator_main.character_id``) on a voice of its own for that character
  (``main_voice_id``; a voice ID's character never changes in the voice
  store, ``main_voice_owner``). Other tellers' parts get their narration role
  ``narrator_<character id>``, a voice linked to the character's recording.
  When narration no character tells is longer (a third-person story between
  an author's first-person notes), the main narration is nobody's: it leaves
  its character for a designed narrator voice of its own
  (``narrator_voice_id(document, MAIN)``, ``design_narrator_voice``), and the
  voice it had goes to that character's own parts.
* A third-person book keeps one narrator unless a person's notes
  (``--instructions``) ask for point-of-view narration
  (``rerun_review_prompts.NARRATOR_NOTES_CHECK``; "?" asks P/K): then the
  same stretches name each part's point-of-view character.
* The narration style is a series choice (``SERIES_NOTES.md`` §7): a book
  whose previous book in its series reads narration by point of view does
  the same, notes or not (``inherits_point_of_view``), its own read finding
  each part's character. Answering L there keeps one narrator for this book
  and is remembered (``narration-style.json``), so later books continuing it
  keep one narrator too.

Headings and narration a person chose keep their reader. Answers from this
run that change the narration are shown and asked about first (A/L; the run
shell's ``rerun_review_tui.NarratorScreen``); without a terminal nothing is
saved. Saved tellers, and the fresh read's, apply without asking. Publication
goes through the ``narrators`` revision scope (backups, later books follow).
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

MAIN = "narrator_main"


def narrator_role_id(character_id):
    return f"narrator_{character_id}"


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


def kept_one_narrator(directory):
    """True when a person kept one narrator for this book instead of an earlier book's point-of-view narration."""
    path = Path(directory) / STYLE_FILENAME
    if path.is_symlink() or not path.is_file():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != STYLE_FORMAT or record.get("style") != "single":
        raise ValueError(f"{path} is not a narration style choice")
    return True


def keep_one_narrator(directory, instead_of):
    from .analysis_revision import update_book_file
    update_book_file(directory, STYLE_FILENAME, lambda _: {"format": STYLE_FORMAT, "version": 1, "style": "single",
                                                            "basis": "user", "instead_of": instead_of}, default=None)


def book_style(directory):
    """"point_of_view", "first_person" or "single": how the saved book at ``directory`` reads its narration."""
    from .renderer.common import read_json, regular_file
    if kept_one_narrator(directory):
        return "single"
    document = read_json(regular_file(Path(directory) / "analysis.json"))
    kind = ((document.get("provenance") or {}).get("narrator_review") or {}).get("kind")
    return kind if kind in {"point_of_view", "first_person"} else "single"


def inherits_point_of_view(directory, document):
    """The previous book's title when this third-person book takes its point-of-view narration, else None."""
    from .analysis_directory import continuation_directories
    saved = document["provenance"].get("narrator_review") or {}
    if first_person(document) or saved.get("kind") == "point_of_view" or kept_one_narrator(directory):
        return None
    earlier = continuation_directories(directory)
    if not earlier or book_style(earlier[0]) != "point_of_view":
        return None
    from .series_notes import book
    return book(earlier[0])["title"]


def first_person(document):
    """True for a book with a character's "I" in its narration: its main narration is that character's, or the read found an "I" telling part of it (an author's note)."""
    main = next((role for role in document["cast"]["roles"] if role["id"] == MAIN), None)
    ledger = ((document["provenance"].get("narrator_read") or {}).get("ledger") or {}).get("narration") or {}
    told = any(isinstance(claim, list) and len(claim) > 2 and claim[1] == "first" and claim[2] is not None
               for claim in ledger.get("claims") or [])
    return bool(main and main.get("character_id")) or ledger.get("mode") == "first" or told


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


def apply_narrators(document, chosen, main=None):
    """``document`` with each section's narration read by ``chosen[section key]`` (a character ID, or None for the main narrator)."""
    readers = {}
    for section in sections(document):
        if section["key"] in chosen:
            readers.update(dict.fromkeys((block["id"] for block in section["blocks"]), chosen[section["key"]]))
    return apply_readers(document, readers, main=main)


def apply_readers(document, readers, main=None, narrator_voice=None):
    """``document`` with each paragraph's narration read by ``readers[block_id]`` (a character, or None for the main narration).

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
    if target is not None and owner is not None and owner != target:
        # Its voice was made for another character: the narration gets its own voice, linked to the new one.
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
    headings = {block["id"] for block in revised["source"]["blocks"] if block["source"].get("tag") in HEADING_TAGS}
    narrator_of = {}
    for block_id, character_id in readers.items():
        if block_id in headings:
            continue
        if character_id is not None and character_id not in characters:
            raise ValueError(f"The narrator {character_id} is not a character of the cast")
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
    for role in new_roles:
        character = characters.get(role.get("character_id"))
        if role in reused and role.get("kind") == "narration" and len(reused) == 1:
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
    designed = upgraded.get(MAIN) if untold else None
    expected = [voice_id for voice_id in [*upgraded.values(), *(role["voice_id"] for role in new_roles if role not in reused)]
                if voice_id not in {voice["id"] for voice in document["cast"]["voices"]}]
    if sorted(added_voices) != sorted(expected) or any(
            not {"id", "description", "traits"} <= set(voices[voice_id]) <= {"id", "description", "traits", "speechTraits",
                                                                              "origin"}
            or (voice_id != designed and (voices[voice_id]["traits"]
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


def notes_ask_for_narrators(requests, notes):
    """"y", "n" or "?": whether a person's notes ask for narration read by its point-of-view characters."""
    from .rerun_review_prompts import NARRATOR_NOTES_CHECK, NARRATOR_NOTES_VERSION

    def validate(response):
        answer = response.get("r") if isinstance(response, dict) else None
        if isinstance(answer, list) and len(answer) == 1:
            answer = answer[0]
        if answer not in {"y", "n", "?"}:
            raise ValueError('response must be {"r":"y"|"n"|"?"}')
        return answer
    return requests.run(NARRATOR_NOTES_CHECK, {"mode": "narrator_notes", "v": NARRATOR_NOTES_VERSION,
                                               "notes": notes}, validate)


def _ask_wanted(notes):
    """A person says whether unclear notes ask for point-of-view narrators; without an answer they do not."""
    print("Narrator check: your notes do not say clearly whether the narration should be read by the character "
          "whose point of view each section follows:\n  " + notes)
    from .rerun_questions import ask_line
    return ask_line("[P] read each section's narration in its point-of-view character's voice / "
                    "[K] keep the book's narrator: ", "pk", default="k") == "p"


def _decide(document, revised, rows, notes, *, first=False, main=None):
    """"a" or "l": on the run shell's own screen when one is open, else on the line."""
    from .rerun_questions import decide, narrator_view
    return decide("NarratorScreen", narrator_view(document, revised, rows, notes, first=first,
                                                  own_voices=bool(upgradable_roles(document)), main=main),
                  "[A] apply these narrators / [L] leave the narration as it is: ", "al")


SPANS_FORMAT = "spans-1"


def current_tellers(document, first):
    """``{block_id: teller}`` as the narration is read now (the main narration is its character's in the first person)."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    main = roles.get(MAIN, {}).get("character_id") if first else None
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


def _where(block, document, partitions=None):
    """"Chapter 1: Leaving Scent, paragraph 12": the chapter as the audiobook names it, and the paragraph in it."""
    from .chapter_partitions import script_partitions
    for part in partitions if partitions is not None else script_partitions(document):
        if block["id"] in part["block_ids"]:
            return f"{part['title'] or 'the book'}, paragraph {part['block_ids'].index(block['id']) + 1}"
    return "the book"


def reader_label(document, segment):
    """Who reads ``segment`` and in which of their voices: "Wesley (main narration voice)"."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    role = roles.get(segment.get("role_id")) or {}
    who = names.get(role.get("character_id"))
    if role.get("id") == MAIN:
        return f"{who} (main narration voice)" if who else "the main narration voice"
    if role.get("kind") == "narration":
        return f"{who} (own narration voice)" if who else "a narration voice"
    if who:
        return f"{who} ({role.get('kind', 'speaking')} voice)"
    return segment.get("role_id") or "no reader"


def span_rows(document, revised, spans, main):
    """One row per stretch with one teller: where it starts, who reads it, its quote, how many passages change.

    ``changes`` lists, for the passages that change, who reads them now and who
    would afterwards (``[(now, after, count)]``); ``example`` is the first of them.
    """
    from .chapter_partitions import script_partitions
    partitions = script_partitions(document)
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    blocks = document["source"]["blocks"]
    starts = [span["start"] for span in spans]
    after = {segment["id"]: segment for segment in revised["segments"]}
    changed = {}
    for segment in document["segments"]:
        new = after.get(segment["id"])
        if new != segment:
            moves = changed.setdefault(segment["block_id"], [])
            now, later = reader_label(document, segment), reader_label(revised, new) if new is not None else "removed"
            if now == later and new is not None:
                # The same reader on another voice (a narration given a voice of its own).
                now, later = f"{now}, voice {segment.get('voice_id')}", f"{later}, voice {new.get('voice_id')}"
            moves.append((now, later, segment["text"]))
    rows, index = [], 0
    for position, span in enumerate(spans):
        end = starts[position + 1] if position + 1 < len(spans) else None
        moves = []
        while index < len(blocks) and blocks[index]["id"] != end:
            moves += changed.get(blocks[index]["id"], [])
            index += 1
        block = next(item for item in blocks if item["id"] == span["start"])
        teller = span["narrator"]
        reader = names.get(teller if teller is not None else main, "main narrator")
        quote = next((item["quote"] for item in span.get("evidence", [])), "")
        counts = {}
        for now, later, _ in moves:
            counts[(now, later)] = counts.get((now, later), 0) + 1
        example = " ".join(moves[0][2].split()) if moves else ""
        rows.append({"label": _where(block, document, partitions), "reader": reader,
                     "pov": teller is not None and teller != main, "quote": quote, "changed": len(moves),
                     "changes": [(now, later, count) for (now, later), count in counts.items()],
                     "example": example[:117] + "…" if len(example) > 120 else example})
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
    """Read each section's narration in its point-of-view character's voice; True when the book changed."""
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
    # A first-person book's "I" is a character, so its sections are always checked, notes or not.
    first = first_person(document)
    notes = given or saved.get("notes", "")
    inherited = inherits_point_of_view(directory, document)
    if not notes and not first and not inherited:
        return False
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
    if inherited:
        print(f"Narrator check: {inherited}, the book before this one, reads its narration by point-of-view "
              "characters, so this book does too; answer L to keep one narrator here (that is remembered).")
    elif given and given != saved.get("notes") and not first:
        # New notes start the check only when they ask for point-of-view narrators.
        verdict = notes_ask_for_narrators(model_requests(), given)
        wanted_narrators = verdict == "y" or (verdict == "?" and interactive and _ask_wanted(given))
        if not wanted_narrators:
            notes = saved.get("notes", "")
            print("Narrator check: your notes do not ask for narration read by point-of-view characters, so the "
                  "narration stays with " + ("its saved narrators." if notes else "the book's narrator."))
            if not notes:
                return False
    from .narration_spans import (apply_found, clues, main_teller, owners_from_spans, read_runs, recheck,
                                  spans_from_owners, text_hash, unchecked_runs)
    from .narrator_read import HEADING_TAGS
    kind = "first_person" if first else "point_of_view"
    blocks = document["source"]["blocks"]
    headings = {block["id"] for block in blocks if block["source"].get("tag") in HEADING_TAGS}
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    current = next((role.get("character_id") for role in document["cast"]["roles"] if role["id"] == MAIN), None)
    usable = (saved.get("version") == SPANS_FORMAT and saved.get("kind") == kind
              and saved.get("notes", "") == notes and isinstance(saved.get("spans"), list))
    if usable:
        owners = owners_from_spans(blocks, saved["spans"], default=current if first else None)
        evidence = {span["start"]: span.get("evidence", []) for span in saved["spans"]}
        basis = {span["start"]: span.get("basis", "analysis") for span in saved["spans"]}
        checked = saved.get("checked") or {}
    else:
        owners, evidence, basis, checked = current_tellers(document, first), {}, {}, {}
    before = dict(owners)
    runs = unchecked_runs(blocks, checked)
    settings = config["analysis"]
    if runs:
        size = sum(len(block["text"]) for first_index, last in runs for block in blocks[first_index:last])
        print("Narrator check: reading " + ('who the "I" is' if first else "whose point of view the narration follows")
              + f" in {sum(last - start for start, last in runs)} paragraph(s) ({size:,} characters).", file=sys.stderr)
        found = read_runs(document, model_requests(), runs, notes=notes, pov=not first,
                          workers=min(5, settings["attribution_workers"]))
        owners, evidence, basis = apply_found(blocks, owners, found, evidence, runs, basis)
    signs = clues(document, owners, first_person=first)
    if signs:
        print(f"Narrator check: {len(signs)} sign(s) in the text that a part's narrator may be wrong; reading those "
              "parts again.", file=sys.stderr)
        for index, _, reason in signs:
            print(f"  {_where(blocks[index], document)}: {reason}")
        owners, evidence, basis, _ = recheck(document, model_requests(), owners, evidence, basis, signs,
                                             notes=notes, pov=not first)
    answered = owners != before
    main = main_teller(blocks, owners, headings) if first else None
    told = any(owners.get(block["id"]) is not None for block in blocks if block["id"] not in headings)
    # A character tells part of it, but narration no character tells is longer: the main narration is nobody's.
    untold = first and main is None and current is not None and told
    if first and main is None and not untold:
        main = current
    narrator_voice = None
    if untold:
        made = narrator_voice_id(document, MAIN)
        narrator_voice = next((voice for voice in document["cast"]["voices"] if voice["id"] == made), None)
        if narrator_voice is None:
            print("Narrator check: designing a narrator voice for the narration no character tells.", file=sys.stderr)
            design_requests = model_requests()
            narrator_voice = design_narrator_voice(document, design_requests, client, progress)
    readers = {block["id"]: (None if owners.get(block["id"]) == main else owners.get(block["id"])) for block in blocks}
    revised = apply_readers(document, readers, main=main, narrator_voice=narrator_voice)
    record = {"version": SPANS_FORMAT, "kind": kind, "notes": notes,
              "spans": spans_from_owners(blocks, owners, evidence, basis),
              "checked": {block["id"]: text_hash(block["text"]) for block in blocks}}
    main_voices = ((revised["provenance"].get("narrator_review") or {}).get("main_voices")
                   or saved.get("main_voices"))
    if main_voices:
        record["main_voices"] = main_voices
    moved = sum(before_row != after for before_row, after in zip(document["segments"], revised["segments"]))
    changes = bool(moved) or revised["cast"] != document["cast"]
    if not changes and saved == record:
        print("Narrator check: every part's narration already has its narrator.")
        return False
    if untold:
        print(f"Narrator check: most of the book's narration is told by none of its characters, so the main "
              f"narration is no longer {names.get(current, current)}'s; it gets a narrator voice of its own, and "
              f"{names.get(current, current)} reads only the parts {names.get(current, current)} tells.")
    elif first and main != current:
        print(f"Narrator check: the book's main narrator is {names.get(main, main)}, not "
              f"{names.get(current, 'the narration voice')}: most of its narration is {names.get(main, main)}'s.")
    rows = span_rows(document, revised, record["spans"], main)
    print("Narrator check: " + ('who the "I" of each part is:' if first else "whose point of view each part follows:"))
    for row in rows:
        print(f"  {row['label']}: {row['reader']}" + (f" (“{row['quote']}”)" if row["quote"] else ""))
        for now, later, count in row["changes"]:
            print(f"    {count} passage(s): now {now} → {later}")
    if upgradable_roles(document):
        print("Narrator check: each point-of-view narrator now gets its own voice, linked to the character's "
              "recording and accent (its narration keeps its own continuity).")
    if moved:
        print(f"Narrator check: {moved} narration passage(s) would be read in a different voice and rendered again.")
    # Answers the model gave in this run are asked about; saved ones, and the read's own, were accepted.
    if answered and changes and not interactive:
        print("Narrator check: nothing was saved; rerun analyze in a terminal to apply these narrators.")
        return False
    if answered and changes and _decide(document, revised, rows, notes, first=first,
                                        main=(names.get(current), names.get(main)) if first and main != current else None) != "a":
        print("Narrator check: the narration was left as it is.")
        if inherited:
            keep_one_narrator(directory, inherited)
            print(f"Narrator check: this book keeps one narrator instead of following {inherited}; later books "
                  "continuing it do too.")
        return False
    revised["provenance"]["narrator_review"] = record
    publish({directory: revised}, "narrators", receipt, progress=print, label="narrator check")
    print(f"Narrator check: saved; {moved} narration passage(s) now read by their "
          + ("narrator." if first else "point-of-view character."))
    return True
