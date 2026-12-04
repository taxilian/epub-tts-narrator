"""Analysis sets up the groups it proposes as several voices (``COLLECTIVE_VOICES.md`` §5.5).

A proposed group (``cast.characters[i].group``) whose voice has no ensemble
yet is given one, like any other casting analysis makes, and a setup analysis
made earlier that no longer stands (another count or mode than it would choose
now, or a listed voice that is not one of the group's own pool voices) is redone, keeping the pool voices still needed: the group's own
voice leads, followed by new pool voices (``member_of``) up to the suggested
count, in the proposed mode. The ensemble records ``basis: "analysis"``; the
cast screen (``C``) changes it, or keeps the group as one voice, and a
person's ensemble (or a decline, ``mode: single``) is never touched again.

The suggested count (``suggested_voices``): for a pool group, the most
separate individuals one chapter's lines name (distinct ``slot``s, the
renderer keeps a slot's voice for its chapter), else the size or scale the
tags give, else three; always 2–8, the lead included.

Each new pool voice is described as its group with one varied trait
(``VARIATIONS``), then, with a model, rewritten so it sounds apart from the
group's other voices (``voice_prompt_refresh`` ``group_voice``). Saved
through ``analysis_revision`` scope ``ensembles``. Stdlib only.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

from .ensembles import MAX_VOICES, ensemble, proposed_voices, voice_count

DEFAULT_VOICES = 3

# One varied trait per pool voice, so members are told apart when designed.
VARIATIONS = (
    "a little older, with a lower pitch",
    "a little younger and brighter",
    "rougher, with a breathier edge",
    "smoother, with a slower pace",
    "a little higher, with a quicker pace",
    "deeper and more resonant",
    "lighter, with a slightly nasal tone",
)


def pool_id(lead, number):
    return f"{lead}-pool-{number}"


def _lines(book):
    """``(chapter_id, row)`` for every line of an analysis document or of a loaded render bundle."""
    if "segments" in book:
        chapter_of = {block["id"]: block["chapter_id"] for block in book["source"]["blocks"]}
        return ((chapter_of.get(row["block_id"]), row) for row in book["segments"])
    return ((row.get("chapter_id"), row) for chapter in book.get("chapters", []) for row in chapter["rows"])


def pool_speakers(book, voice_id):
    """The most separate individuals (pool ``slot``s) one chapter's lines of ``voice_id`` name, else None."""
    slots = {}
    for chapter_id, row in _lines(book):
        cue = row.get("ensemble")
        if row.get("voice_id") == voice_id and isinstance(cue, dict) and "slot" in cue:
            slots.setdefault(chapter_id, set()).add(cue["slot"])
    return max((len(found) for found in slots.values()), default=0) or None


def suggested_voices(book, character):
    """How many voices (lead included) a group is given (module docstring); ``book`` as for ``pool_speakers``."""
    group = character.get("group") if isinstance(character.get("group"), dict) else {}
    count = None
    if group.get("proposed_mode") == "pool":
        count = pool_speakers(book, character["voice_id"])
    if count is None:
        count = (group.get("proposed_voices") or proposed_voices(group.get("size"), group.get("scale"))
                 or DEFAULT_VOICES)
    return max(2, min(MAX_VOICES, count))


def with_ensemble(document, voice_id, *, voices, mode, mix=None, named=(), basis="user"):
    """``(candidate, added)``: ``document`` with ``voice_id`` leading ``voices`` voices in ``mode``.

    ``named`` characters' voices come first, then pool voices: those the
    ensemble has now are kept in order, new ones get stable IDs and their
    group's description with one varied trait. Pool voices no longer listed
    are removed. ``added`` are the new pool voices' IDs. When the named
    characters fill every voice (``voices`` of them), they are the whole group
    (``"lead": false``): the group's own voice is not heard.
    """
    candidate = deepcopy(document)
    voices_list = candidate["cast"]["voices"]
    by_id = {voice["id"]: voice for voice in voices_list}
    lead = by_id[voice_id]
    character = next(item for item in candidate["cast"]["characters"] if item.get("voice_id") == voice_id)
    current = [member for member in (ensemble(lead) or {}).get("members", [])
               if by_id.get(member, {}).get("member_of") == voice_id]
    members, pool, number = list(named), [], 2
    # Named characters filling every voice are the whole group: its own voice speaks none of its lines.
    heard_lead = len(members) < voices or len(members) < 2
    while heard_lead and len(members) + len(pool) + 1 < voices:
        if current:
            pool.append((current.pop(0), None))
            continue
        member = pool_id(voice_id, number)
        number += 1
        if member in by_id:
            continue
        variation = VARIATIONS[len(pool) % len(VARIATIONS)]
        pool.append((member, f"{lead['description'].rstrip('. ')}. Another of {character['name']}: {variation}."))
    record = {"members": [*members, *(member for member, _ in pool)], "mode": mode, "basis": basis}
    if not heard_lead:
        record["lead"] = False
    if mix is not None:
        record["mix"] = mix
    lead["ensemble"] = record
    keep = set(record["members"])
    candidate["cast"]["voices"] = [voice for voice in voices_list
                                   if voice.get("member_of") != voice_id or voice["id"] in keep]
    added = []
    for member, description in pool:
        if member not in by_id:
            candidate["cast"]["voices"].append(
                {"id": member, "description": description, "traits": [], "member_of": voice_id})
            added.append(member)
    if added:
        # Where each new pool voice came from: its group's evidence, else the group's first line.
        from .voice_origins import fill
        candidate = fill(candidate, "group_voice", voice_ids=set(added))
    return candidate, tuple(added)


def _settable(document):
    """Group characters whose voice can lead an ensemble, with that voice."""
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    narration = {role["voice_id"] for role in document["cast"]["roles"] if role.get("kind") == "narration"}
    for character in document["cast"]["characters"]:
        voice = voices.get(character.get("voice_id"))
        if not isinstance(character.get("group"), dict) or voice is None:
            continue
        members = {member for other in voices.values() if other is not voice
                   for member in (ensemble(other) or {}).get("members", [])}
        if ("derived_from" not in voice and "member_of" not in voice and voice["id"] not in narration
                and voice["id"] not in members):
            yield character, voice


def _wanted(document, character):
    return suggested_voices(document, character), character["group"].get("proposed_mode") or "unison"


def _broken(document, character, voice):
    """Why analysis's own setup of this group no longer stands, else None (a person's is never judged)."""
    chosen = ensemble(voice)
    if chosen is None or chosen.get("basis") != "analysis":
        return None
    voices, mode = _wanted(document, character)
    by_id = {item["id"]: item for item in document["cast"]["voices"]}
    members = chosen.get("members", [])
    if any(by_id.get(member, {}).get("member_of") != voice["id"] for member in members):
        return "another character's voice among its pool voices"
    if chosen.get("mode") != mode:
        return f"{chosen.get('mode')} instead of {mode}"
    if voice_count(voice) != voices:
        return f"{voice_count(voice)} voices instead of {voices}"
    return None


def earlier_setup(document, registry, character):
    """``(book title, ensemble)``: the nearest earlier book in which a person set up ``character``'s voices.

    A person's choice there (several voices, or a decline) is the character's casting, as a voice chosen
    in an earlier book is; else None. Books before the nearest one that has the character are not read.
    """
    from .known_speakers import earlier_books
    for book in reversed(earlier_books(registry, document)):
        earlier = next((row for row in book["cast"]["characters"] if row["id"] == character["id"]), None)
        if earlier is None:
            continue
        voice = next((row for row in book["cast"]["voices"] if row["id"] == earlier["voice_id"]), None)
        chosen = ensemble(voice)
        if chosen is not None and chosen.get("basis") == "user":
            return book["book"].get("title") or book["source_fingerprint"][:12], deepcopy(chosen)
        return None
    return None


def inherited_setups(document, registry):
    """``[(character, title, ensemble)]``: groups this book has not set up itself (no ensemble, or analysis's
    own) whose voices a person set up in an earlier book."""
    if not registry:
        return []
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    narration = {role["voice_id"] for role in document["cast"]["roles"] if role.get("kind") == "narration"}
    found = []
    for character in document["cast"]["characters"]:
        voice = voices.get(character.get("voice_id"))
        if (voice is None or voice["id"] in narration or "derived_from" in voice or "member_of" in voice
                or (ensemble(voice) or {}).get("basis") == "user"):
            continue
        earlier = earlier_setup(document, registry, character)
        if earlier is not None and earlier[1] != ensemble(voice):
            found.append((character, *earlier))
    return found


def with_earlier_setup(document, registry, character, chosen):
    """``document`` with ``character``'s voice set up as an earlier book's person set it up (``chosen``).

    Its voices come too: an earlier book's character this book lacks is taken in with that book's records
    (``earlier_cast``), a pool voice is carried with its recording's identity; this book's own pool voices
    for the group that the setup does not use are removed.
    """
    from .character_merge import carried_voice
    from .earlier_cast import take_in
    from .known_speakers import earlier_books, earlier_records
    candidate = deepcopy(document)
    voice_id = character["voice_id"]
    voices = {voice["id"]: voice for voice in candidate["cast"]["voices"]}
    owners = {row["voice_id"]: row["id"] for row in candidate["cast"]["characters"]}
    take, carry = [], []
    for member in chosen.get("members", []):
        if member in voices:
            continue
        book = next((book for book in reversed(earlier_books(registry, document))
                     if any(row["id"] == member for row in book["cast"]["voices"])), None)
        if book is None:
            raise ValueError(f"{member}, one of {character['name']}'s voices, is in no earlier book")
        record = next(row for row in book["cast"]["voices"] if row["id"] == member)
        owner = next((row["id"] for row in book["cast"]["characters"] if row["voice_id"] == member), None)
        records = earlier_records(registry, document, owner) if owner is not None and owner not in owners.values() else None
        if records is not None and records["voice"]["id"] == member:
            take.append(records)
        elif owner is None and record.get("member_of") == voice_id:
            carry.append(carried_voice(record, series_id=registry["series_id"],
                                       source_fingerprint=book["source_fingerprint"]))
        else:
            raise ValueError(f"{member}, one of {character['name']}'s voices, cannot be brought into this book")
    candidate = take_in(candidate, take)
    lead = next(voice for voice in candidate["cast"]["voices"] if voice["id"] == voice_id)
    lead["ensemble"] = deepcopy(chosen)
    keep = set(chosen.get("members", []))
    candidate["cast"]["voices"] = [voice for voice in candidate["cast"]["voices"]
                                   if voice.get("member_of") != voice_id or voice["id"] in keep]
    candidate["cast"]["voices"] += carry
    return candidate


def unset_groups(document):
    """Proposed groups with no ensemble yet (not even a person's decline), or whose analysis setup no longer stands."""
    return [character for character, voice in _settable(document)
            if "ensemble" not in voice or _broken(document, character, voice)]


def set_up(document, registry=None):
    """``(candidate, done)``: every unset proposed group set up, every broken analysis setup redone.

    ``done`` = [(name, voices, mode, added, why)]: ``why`` is None for a new
    setup, else what was wrong with the old one. A redone setup keeps the pool
    voices it still needs (their recordings with them) and drops the rest. A group
    a person set up in an earlier book (``registry``) is set up as they did,
    replacing analysis's own (``why``: "set up in BOOK"), never this book's
    own person's choice.
    """
    candidate, done = document, []
    for character, title, chosen in inherited_setups(document, registry):
        try:
            candidate = with_earlier_setup(candidate, registry, character, chosen)
        except ValueError:
            continue    # one of its voices cannot come into this book; analysis's setup (or cast C) stands
        lead = next(voice for voice in candidate["cast"]["voices"] if voice["id"] == character["voice_id"])
        done.append((character["name"], voice_count(lead), chosen["mode"], (), f"set up in {title}"))
    for character in unset_groups(candidate):
        voice = next(item for item in candidate["cast"]["voices"] if item["id"] == character["voice_id"])
        why = _broken(candidate, character, voice) if "ensemble" in voice else None
        voices, mode = _wanted(candidate, character)
        # A crowd shouting as one is heard with the crowd's wider spread, not a chorus's.
        mix = "crowd" if mode == "unison" and character["group"].get("scale") == "crowd" else None
        candidate, added = with_ensemble(candidate, character["voice_id"], voices=voices, mode=mode, mix=mix,
                                         basis="analysis")
        done.append((character["name"], voices, mode, added, why))
    return candidate, done


def describe(candidate, added, requests, *, workers=5, progress=lambda message: None):
    """Rewrite the new pool voices' descriptions with the model so each sounds apart from its group's others."""
    if not added:
        return candidate
    from .pipeline import fingerprint
    from .voice_prompt_refresh import refresh_voice_descriptions
    bundle = {"source": candidate["source"], "cast": candidate["cast"],
              "manifest": {"source_fingerprint": fingerprint(candidate["source"])}}
    prompts = refresh_voice_descriptions(bundle, requests, voice_ids=list(added), workers=workers,
                                         progress=progress)["prompts"]
    described = deepcopy(candidate)
    for voice in described["cast"]["voices"]:
        if voice["id"] in prompts:
            voice["description"] = prompts[voice["id"]]["description"]
    return described


def set_up_groups(directory, config, client_factory, progress=print):
    """``analyze BOOK``: set up the saved book's proposed groups as several voices; True when saved."""
    from .analysis_directory import _completed_directory
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import revise_directories
    from .pipeline import CachedRequests
    directory = Path(directory).resolve()
    manifest_hash = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    document, registry, _ = _completed_directory(directory)
    candidate, done = set_up(document, registry)
    if not done:
        return False
    added = [member for *_, new, _ in done for member in new]
    if added and config["provider"]["model"]:
        settings = config["analysis"]
        client = client_factory(config["provider"])
        print(f"Describing {len(added)} new group voice(s) with {client.model} at {client.base_url}; their "
              "groups' descriptions and lines will be sent to this endpoint.", file=sys.stderr)
        requests = CachedRequests(client, analysis_cache_directory(directory, settings["cache_dir"]),
                                  repair_attempts=settings["repair_attempts"],
                                  max_request_chars=settings["max_request_chars"], progress=progress)
        candidate = describe(candidate, added, requests, workers=min(5, settings["attribution_workers"]),
                             progress=progress)
    revise_directories({directory: candidate}, expected_manifest_hashes={str(directory): manifest_hash},
                       scope="ensembles", progress=progress)
    for name, voices, mode, _, why in done:
        did = (f"Set up {name}" if why is None else f"Set up {name} as you did in {why[len('set up in '):]}"
               if why.startswith("set up in ") else f"Redid {name}'s setup (it had {why})")
        progress(f"{did} as {voices} voices ({mode}); its new voices are cast like any other "
                 "(cast C changes it or keeps it as one voice).")
    return True
