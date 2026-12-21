"""Collective voices: one cast role heard as several voices (``COLLECTIVE_VOICES.md``).

Identity and sound are kept apart:

* ``cast.characters[i].group`` is analysis's (or a person's) statement that a
  character is a group, with the source's words for its size. It is a
  proposal: analysis then sets up its ensemble (``group_setup``).
* ``cast.voices[i].ensemble`` is the group's casting: the group's own
  voice (its recording is the *lead*, the first lane) plus further member
  voices, a default mode and a mix recipe. Analysis sets up the groups it
  proposes (``basis: "analysis"``, ``group_setup``); a person's change or
  decline (``mode: single``, always ``basis: "user"``) replaces it for good.
* ``cast.voices[i].member_of`` marks a *pool voice*: a voice designed for one
  group, belonging to no character.
* ``segments[i].ensemble`` is a per-line override backed by the line's own tag
  (or a person): a mode, a member subset, a lane count or a pool slot.

This module holds the vocabulary and the format rules; the renderer resolves
lanes from it. Stdlib only.
"""

from __future__ import annotations

from typing import Any

from .contracts import SPOKEN_KINDS

MODES = ("single", "unison", "alternate", "pool", "staggered", "layered", "split")
# Modes heard as several takes at once; the others speak one voice per line.
LANE_MODES = frozenset({"unison", "staggered", "layered"})
# ``split``: a crowd talking. Each line is cut into pieces (sentences, long sentences at their clauses),
# each piece said by the next of the group's voices, every piece starting before the one before ends
# (``renderer.bundle.split_pieces``, ``renderer.assembly.compose_chapter``). A line with one piece is
# heard as the same words staggered instead.
SPLIT_FALLBACK = ("staggered", "babble")
SCALES = ("pair", "few", "several", "many", "crowd")
SCALE_VOICES = {"pair": 2, "few": 3, "several": 4, "many": 6, "crowd": 8}
MAX_VOICES = 8
# The renderer's closed recipe set (``renderer.lane_mix.RECIPES``).
RECIPES = ("tight", "loose", "crowd", "swell", "babble", "echo", "lead")
DEFAULT_RECIPES = {"unison": "loose", "staggered": "babble", "layered": "lead"}
# Each mode as a person reads it, in every screen that offers or describes one (cast C, review-ui v).
MODE_WORDS = {
    "single": "one voice (the group's own)",
    "unison": "all together, the same words at once",
    "alternate": "taking turns, one voice per line",
    "pool": "each unnamed member keeps their own voice through a chapter",
    "staggered": "the same words, voices entering one after another",
    "layered": "one clear voice (the first) with the others under it",
    "split": "a crowd talking: each says part of the line, starting before the last one finishes",
}
# ``simultaneous_speakers`` of named characters: a small fixed choice.
SIMULTANEOUS_MODES = {"unison": "tight", "staggered": "babble", "layered": "lead"}
GROUP_BASES = ("analysis", "user")
# Analysis sets up the groups it proposes (``group_setup``); a person changes or declines them.
ENSEMBLE_BASES = ("analysis", "user")
LINE_BASES = ("explicit", "context", "user")


def proposed_voices(size: int | None, scale: str | None) -> int | None:
    """How many voices to cast for a group, from the source's own number or words."""
    if type(size) is int and size >= 2:
        return min(size, MAX_VOICES)
    return SCALE_VOICES.get(scale) if isinstance(scale, str) else None


def recipe_for(mode: str, recipe: str | None = None) -> str:
    """The mix recipe a lane mode uses: the chosen one, else the mode's default."""
    return recipe or DEFAULT_RECIPES[mode]


def ensemble(voice: dict[str, Any] | None) -> dict[str, Any] | None:
    value = voice.get("ensemble") if isinstance(voice, dict) else None
    return value if isinstance(value, dict) else None


def solo_in_earlier_books(books, fingerprint=None) -> set[str]:
    """Character IDs earlier books of the series cast in one voice: a later book never makes them several.

    ``books``: series registry books (``registry["books"]``); the book whose ``source_fingerprint`` is
    ``fingerprint`` (the current one) is left out. A character whose voice was already several voices
    in an earlier book keeps its ensemble and is not listed.
    """
    solo, collective = set(), set()
    for book in books or ():
        if fingerprint is not None and book.get("source_fingerprint") == fingerprint:
            continue
        voices = {voice["id"]: voice for voice in book["cast"]["voices"]}
        for character in book["cast"]["characters"]:
            chosen = ensemble(voices.get(character.get("voice_id")))
            (collective if chosen and chosen.get("members") else solo).add(character["id"])
    return solo - collective


def lanes_of(voice: dict[str, Any]) -> list[str]:
    """The ensemble's voices in lane order: the lead (the voice itself), then its members.

    An ensemble with ``"lead": false`` is heard only as its members: every
    voice is a character of the cast (the four crones), so the group's own
    voice speaks none of its lines.
    """
    value = ensemble(voice) or {}
    members = list(value.get("members", []))
    return members if value.get("lead") is False and members else [voice["id"], *members]


def unheard_lead(voice) -> bool:
    """A group heard only as its members (``"lead": false``): its own voice speaks none of its lines, so it
    needs no recording or accent of its own until a setup includes it again."""
    chosen = ensemble(voice) or {}
    return chosen.get("lead") is False and bool(chosen.get("members"))


def voice_count(voice: dict[str, Any] | None) -> int:
    """How many voices a group is heard as (1 without an ensemble)."""
    return len(lanes_of(voice)) if voice else 1


def pool_member(cast: dict[str, Any], voice_id: str) -> dict[str, Any] | None:
    """What a pool voice belongs to: ``{group, character, number, voices, others}``, else None.

    ``group`` is the group's own voice (voice 1), ``character`` the group's
    cast entry, ``number`` this voice's place (2 onward, as the cast screen
    names it: "the chorus, voice 2"), ``voices`` the ensemble's size and
    ``others`` the ensemble's other voice IDs, lead first.
    """
    voices = {voice.get("id"): voice for voice in cast.get("voices", []) if isinstance(voice, dict)}
    lead_id = (voices.get(voice_id) or {}).get("member_of")
    character = next((item for item in cast.get("characters", []) if item.get("voice_id") == lead_id), None)
    if not lead_id or character is None or lead_id not in voices:
        return None
    lanes = lanes_of(voices[lead_id])
    return {"group": lead_id, "character": character,
            "number": lanes.index(voice_id) + 1 if voice_id in lanes else None,
            "voices": len(lanes),
            "others": [lane for lane in lanes if lane != voice_id]}


def pool_label(cast: dict[str, Any], voice_id: str) -> str | None:
    """"the chorus, voice 2" for a pool voice, else None."""
    member = pool_member(cast, voice_id)
    if member is None:
        return None
    return f"{member['character']['name']}, voice {member['number'] or '?'}"


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def validate_group(check, character: dict[str, Any], path: str, characters: dict[str, Any]) -> None:
    """``cast.characters[i].group``. ``check`` is the contract validator."""
    group = check.object(character.get("group"), path)
    size = group.get("size")
    if size is not None and (type(size) is not int or size < 2):
        check.error(f"{path}.size", "must be an integer of at least 2, or null")
    scale = group.get("scale")
    if scale is not None:
        check.choice(scale, set(SCALES), f"{path}.scale")
    members = check.strings(group.get("members", []), f"{path}.members")
    for j, member in enumerate(members):
        at = f"{path}.members[{j}]"
        if check.reference(member, characters, at):
            if member == character.get("id"):
                check.error(at, "a group cannot be its own member")
            elif "group" in characters[member]:
                check.error(at, "a member must be an individual character, not another group")
    if len(set(members)) != len(members):
        check.error(f"{path}.members", "must not repeat a character")
    voices = group.get("proposed_voices")
    if voices is not None and (type(voices) is not int or not 2 <= voices <= MAX_VOICES):
        check.error(f"{path}.proposed_voices", f"must be an integer from 2 to {MAX_VOICES}, or null")
    if "proposed_mode" in group:
        check.choice(group["proposed_mode"], set(MODES), f"{path}.proposed_mode")
    check.choice(group.get("basis"), set(GROUP_BASES), f"{path}.basis")
    # A group stated by analysis needs the source's own words; names alone never make one.
    if group.get("basis") != "user" or "evidence" in group:
        check.evidence(group.get("evidence"), f"{path}.evidence", required=group.get("basis") == "analysis")


def validate_voices(check, voices: list[dict[str, Any]], voice_index: dict[str, Any],
                    character_voices: dict[str, str], narration_voices: set[str]) -> None:
    """``cast.voices[i].ensemble`` and ``member_of``."""
    for i, voice in enumerate(voices):
        path = f"cast.voices[{i}]"
        if not isinstance(voice.get("id"), str):
            continue  # the voice's own ID error is already reported
        if "ensemble" in voice:
            at = f"{path}.ensemble"
            value = check.object(voice["ensemble"], at)
            mode_ok = check.choice(value.get("mode"), set(MODES), f"{at}.mode")
            members = check.strings(value.get("members"), f"{at}.members")
            if voice.get("id") not in character_voices:
                check.error(at, "only a character's voice can lead an ensemble")
            if voice.get("id") in narration_voices:
                check.error(at, "the narration voice cannot be an ensemble")
            if "derived_from" in voice:
                check.error(at, "a derived voice cannot lead an ensemble")
            if len(set(members)) != len(members) or voice.get("id") in members:
                check.error(f"{at}.members", "must be distinct voices other than the lead")
            if len(members) + 1 > MAX_VOICES:
                check.error(f"{at}.members", f"an ensemble has at most {MAX_VOICES} voices, its lead included")
            if "lead" in value and (value["lead"] is not False or len(members) < 2
                                    or value.get("mode") == "single"):
                check.error(f"{at}.lead", "may only be false, for an ensemble of two or more members that leaves "
                            "the group's own voice out")
            if mode_ok and value["mode"] != "single" and not members:
                check.error(f"{at}.members", "only a declined ensemble (mode single) has no further members")
            for j, member in enumerate(members):
                if check.reference(member, voice_index, f"{at}.members[{j}]") and "ensemble" in voice_index[member]:
                    check.error(f"{at}.members[{j}]", "an ensemble member cannot itself be an ensemble")
            if "mix" in value:
                check.choice(value["mix"], set(RECIPES), f"{at}.mix")
            check.choice(value.get("basis"), set(ENSEMBLE_BASES), f"{at}.basis")
            if mode_ok and value["mode"] == "single" and value.get("basis") != "user":
                check.error(f"{at}.basis", "must be user: only a person keeps a group as one voice")
        if "member_of" in voice:
            at = f"{path}.member_of"
            owner = voice["member_of"]
            if check.reference(owner, voice_index, at):
                if voice.get("id") not in (ensemble(voice_index[owner]) or {}).get("members", []):
                    check.error(at, "must name an ensemble voice that lists this voice as a member")
            if voice.get("id") in character_voices:
                check.error(at, "a pool voice belongs to no character")
            if "ensemble" in voice:
                check.error(at, "a pool voice cannot lead an ensemble")


def validate_segment(check, segment: dict[str, Any], path: str, voice_index: dict[str, Any],
                     group_voices: set[str]) -> None:
    """``segments[i].ensemble`` and ``simultaneous_mode``."""
    if "simultaneous_mode" in segment:
        check.choice(segment["simultaneous_mode"], set(SIMULTANEOUS_MODES), f"{path}.simultaneous_mode")
        if "simultaneous_speakers" not in segment:
            check.error(f"{path}.simultaneous_mode", "applies only to simultaneous_speakers rows")
    if "ensemble" not in segment:
        return
    at = f"{path}.ensemble"
    value = check.object(segment["ensemble"], at)
    voice_id = segment.get("voice_id")
    lead = voice_index.get(voice_id) if isinstance(voice_id, str) else None
    chosen = ensemble(lead)
    if voice_id not in group_voices and chosen is None:
        check.error(at, "applies only to a group's lines")
    if segment.get("kind") not in SPOKEN_KINDS:
        check.error(f"{at}", "applies only to spoken lines")
    if not any(key in value for key in ("mode", "members", "lanes", "slot")):
        check.error(at, "must set at least one of mode, members, lanes or slot")
    if "mode" in value:
        check.choice(value["mode"], set(MODES), f"{at}.mode")
    if "members" in value:
        members = check.strings(value["members"], f"{at}.members")
        allowed = set(lanes_of(lead)) if chosen is not None else set()
        if chosen is None:
            check.error(f"{at}.members", "needs the group's ensemble: members are voices a person cast")
        elif not members or len(set(members)) != len(members) or not set(members) <= allowed:
            check.error(f"{at}.members", "must be distinct voices of this group's ensemble")
    if "lanes" in value and (type(value["lanes"]) is not int or not 1 <= value["lanes"] <= MAX_VOICES):
        check.error(f"{at}.lanes", f"must be an integer from 1 to {MAX_VOICES}")
    if "slot" in value and not _positive(value["slot"]):
        check.error(f"{at}.slot", "must be a positive integer")
    check.choice(value.get("basis"), set(LINE_BASES), f"{at}.basis")
    if value.get("basis") != "user" or "evidence" in value:
        check.evidence(value.get("evidence"), f"{at}.evidence", required=value.get("basis") != "user")


# Fields a person's ensemble revision may change (``analysis_revision`` scope "ensembles").
_VOICE_KEYS = frozenset({"ensemble"})
_CHARACTER_KEYS = frozenset({"group"})


def _without(record: dict[str, Any], keys) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in keys}


def _cues_dropped(document, candidate):
    """The lines are as before, but for analysis line cues (``ensemble``, not a person's) taken off lines whose
    voice no longer has an ensemble (a withdrawn group, ``group_proposals.withdraw_groups``)."""
    if len(candidate["segments"]) != len(document["segments"]):
        return False
    roles = {role["id"]: role.get("voice_id") for role in candidate["cast"]["roles"]}
    grouped = {voice["id"] for voice in candidate["cast"]["voices"] if "ensemble" in voice}
    for before, after in zip(document["segments"], candidate["segments"]):
        if after == before:
            continue
        cue = before.get("ensemble")
        if (_without(before, {"ensemble"}) != after or not isinstance(cue, dict) or cue.get("basis") == "user"
                or roles.get(before.get("role_id")) in grouped):
            return False
    return True


def validate_ensemble_revision(document: dict[str, Any], candidate: dict[str, Any], registry=None) -> list[str]:
    """Check an ensemble revision (a person's, or analysis setting up its groups); return the pool voices it adds.

    Allowed: set, change or remove a voice's ``ensemble``; add pool voices
    (``member_of``) or remove ones no ensemble lists any more; set, change or
    remove a character's ``group`` with ``basis: "user"``; take in earlier
    books' characters a person named among a group's voices
    (``earlier_cast.validate_taken_in``, with ``registry``). Everything else
    (source, segments, roles, other voice fields, characters' other fields,
    series identity) must be exactly as before.
    """
    from .earlier_cast import validate_taken_in
    candidate, _ = validate_taken_in(document, candidate, registry)
    if (candidate["source"] != document["source"] or not _cues_dropped(document, candidate)
            or candidate["cast"]["roles"] != document["cast"]["roles"]
            or candidate["provenance"].get("series") != document["provenance"].get("series")):
        raise ValueError("Ensemble revisions must preserve the source, lines, roles and series identity")
    before = {voice["id"]: voice for voice in document["cast"]["voices"]}
    after = {voice["id"]: voice for voice in candidate["cast"]["voices"]}
    added = [voice_id for voice_id in after if voice_id not in before]
    for voice_id, voice in before.items():
        if voice_id not in after:
            if "member_of" not in voice:
                raise ValueError(f"An ensemble revision can remove only pool voices, not {voice_id}")
            continue
        if _without(after[voice_id], _VOICE_KEYS | {"member_of"}) != _without(voice, _VOICE_KEYS | {"member_of"}):
            raise ValueError(f"An ensemble revision changed more than voice {voice_id}'s ensemble")
        if after[voice_id].get("member_of") != voice.get("member_of") and "member_of" not in voice:
            raise ValueError(f"An ensemble revision cannot turn voice {voice_id} into a pool voice")
    for voice_id in added:
        if "member_of" not in after[voice_id] or "ensemble" in after[voice_id]:
            raise ValueError(f"An ensemble revision may add only pool voices (member_of), not {voice_id}")
    kept = [voice_id for voice_id in after if voice_id in before]
    if [voice_id for voice_id in before if voice_id in after] != kept:
        raise ValueError("An ensemble revision must keep the cast's voice order")
    old = {character["id"]: character for character in document["cast"]["characters"]}
    new = {character["id"]: character for character in candidate["cast"]["characters"]}
    if list(old) != list(new):
        raise ValueError("Ensemble revisions must preserve the characters")
    for character_id, character in old.items():
        if _without(new[character_id], _CHARACTER_KEYS) != _without(character, _CHARACTER_KEYS):
            raise ValueError(f"An ensemble revision changed more than {character_id}'s group")
        changed = new[character_id].get("group") != character.get("group")
        if changed and "group" in new[character_id] and new[character_id]["group"].get("basis") != "user":
            raise ValueError("A person's group statement must have basis user")
    return added


def validate_group_proposal_revision(document: dict[str, Any], candidate: dict[str, Any]) -> None:
    """Analysis's proposals on a saved book: new ``group``s (basis analysis) and new line cues only."""
    if (candidate["source"] != document["source"] or candidate["cast"]["roles"] != document["cast"]["roles"]
            or candidate["cast"]["voices"] != document["cast"]["voices"]
            or candidate["provenance"].get("series") != document["provenance"].get("series")
            or len(candidate["segments"]) != len(document["segments"])
            or len(candidate["cast"]["characters"]) != len(document["cast"]["characters"])):
        raise ValueError("Group proposals must preserve the source, voices, roles, lines and series identity")
    for before, after in zip(document["cast"]["characters"], candidate["cast"]["characters"]):
        old, new = before.get("group"), after.get("group")
        # Analysis may work out how its own proposal is heard again (``group_proposals._revisit``).
        remoded = (isinstance(old, dict) and isinstance(new, dict) and old.get("basis") == new.get("basis") == "analysis"
                   and _without(new, {"proposed_mode"}) == _without(old, {"proposed_mode"}))
        if _without(after, _CHARACTER_KEYS) != _without(before, _CHARACTER_KEYS) or (
                new != old and not remoded and ("group" in before or new.get("basis") != "analysis")):
            raise ValueError(f"A group proposal may only add an analysis group to {before.get('id')}, "
                             "or change how its own proposal is heard")
    for before, after in zip(document["segments"], candidate["segments"]):
        if _without(after, {"ensemble", "murmur"}) != _without(before, {"ensemble", "murmur"}):
            raise ValueError(f"A group proposal may only add a line cue with source evidence to {before.get('id')}")
        for key in ("ensemble", "murmur"):
            if after.get(key) != before.get(key) and (
                    key in before or after[key].get("basis") not in {"explicit", "context"}):
                raise ValueError(f"A group proposal may only add a {key} with source evidence to {before.get('id')}")


MURMUR_SHAPES = ("steady", "swell", "fade", "swell_fade")
MURMUR_LEVELS = ("low", "medium")


def validate_murmurs(check, document: dict[str, Any]) -> None:
    """``segments[i].murmur``: a group's quiet talk under a span that ends with ``until``."""
    segments = document.get("segments") if isinstance(document.get("segments"), list) else []
    cast = document.get("cast") if isinstance(document.get("cast"), dict) else {}
    characters = {item.get("id"): item for item in cast.get("characters", []) if isinstance(item, dict)}
    blocks = {block.get("id"): block.get("chapter_id") for block in document.get("source", {}).get("blocks", [])
              if isinstance(block, dict)}
    position = {row.get("id"): index for index, row in enumerate(segments)
                if isinstance(row, dict) and isinstance(row.get("id"), str)}
    for index, row in enumerate(segments):
        if not isinstance(row, dict) or "murmur" not in row:
            continue
        path = f"segments[{index}].murmur"
        value = check.object(row["murmur"], path)
        group = value.get("group")
        if not isinstance(group, str) or group not in characters:
            check.error(f"{path}.group", "must name a character of the cast")
        until = value.get("until")
        if not isinstance(until, str) or until not in position:
            check.error(f"{path}.until", "must name a segment of the book")
        elif (position[until] < index or blocks.get(segments[position[until]].get("block_id"))
              != blocks.get(row.get("block_id"))):
            check.error(f"{path}.until", "must be this segment or a later one in the same chapter")
        if "shape" in value:
            check.choice(value["shape"], set(MURMUR_SHAPES), f"{path}.shape")
        if "level" in value:
            check.choice(value["level"], set(MURMUR_LEVELS), f"{path}.level")
        line = value.get("from_line")
        if line is not None and (not isinstance(line, str) or line not in position
                                 or segments[position[line]].get("kind") not in SPOKEN_KINDS):
            check.error(f"{path}.from_line", "must name a spoken segment")
        check.choice(value.get("basis"), set(LINE_BASES), f"{path}.basis")
        if value.get("basis") != "user" or "evidence" in value:
            check.evidence(value.get("evidence"), f"{path}.evidence", required=value.get("basis") != "user")
