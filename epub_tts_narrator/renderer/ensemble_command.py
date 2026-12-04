"""A person sets up, changes or declines a group's ensemble (``COLLECTIVE_VOICES.md`` §5.5).

The cast screen (``cast_tui``) drives this; nothing here runs on its own and
nothing chooses for the person. (Analysis sets up the groups it proposes first,
``group_setup``; a person's change here replaces that.) A plan is computed from the book as saved, so
publication can refuse a book that changed meanwhile (manifest receipts):

* ``plan_ensemble``: the group's own voice stays the lead; ``voices`` is the
  total count a person chose (2–8; the default is ``group_setup.suggested_voices``,
  for a pool the most separate speakers one chapter names), filled by named
  characters' voices the person picked, then by pool voices
  (``group_setup.with_ensemble``). Named characters filling every voice are
  the whole group (the four crones): the group's own voice is then not heard. Pool voices already in the ensemble are kept
  in order; new ones get stable IDs and a description that is the group's with
  one varied trait each, so each is designed separately (never cloned) and a
  person can edit it in casting.
* ``plan_decline``: records ``mode: single`` so the proposal is never asked
  again; pool voices nobody uses any more are removed.

Both publish through ``analysis_revision`` scope ``ensembles``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path

from ..ensembles import MAX_VOICES, MODES, RECIPES, ensemble, voice_count
from ..group_setup import suggested_voices, with_ensemble

@dataclass
class EnsemblePlan:
    path: Path
    hashes: dict
    candidate: dict
    name: str
    summary: str
    added: tuple = ()  # new pool voices, described properly once saved (``describe_new_voices``)


def _load(bundle, *, with_registry=False):
    from ..analysis_revision import _completed_directory
    path = Path(bundle["directory"]).resolve()
    document, registry, _ = _completed_directory(path)
    # Only this book's own state is bound: later books continuing it are only re-linked to its new
    # history, worked out from their files under their locks, so their own saves (an analysis of
    # book 4 running meanwhile) never make this book's change stale.
    receipt = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()}
    return (path, document, receipt, registry) if with_registry else (path, document, receipt)


def _earlier(bundle):
    """``{voice_id: records}``: characters only earlier books have, which a group may also be heard as."""
    from ..analysis_directory import _completed_directory
    from ..earlier_cast import by_voice
    document, registry, _ = _completed_directory(Path(bundle["directory"]).resolve())
    return by_voice(document, registry)


def _group(document, voice_id):
    character = next((item for item in document["cast"]["characters"] if item.get("voice_id") == voice_id), None)
    if character is None:
        raise ValueError("Only a character's own voice can lead an ensemble")
    narration = {role["voice_id"] for role in document["cast"]["roles"] if role.get("kind") == "narration"}
    if voice_id in narration:
        raise ValueError("The narration voice cannot be an ensemble")
    return character


def from_earlier_book(bundle, character):
    """The earlier book that cast ``character`` in one voice, else None: its voice never becomes several."""
    from ..analysis_directory import _completed_directory
    from ..ensembles import solo_in_earlier_books
    from ..pipeline import fingerprint
    document, registry, _ = _completed_directory(Path(bundle["directory"]).resolve())
    current = fingerprint(document["source"])
    if character["id"] not in solo_in_earlier_books(registry["books"], current):
        return None
    return next((book["book"].get("title") or "an earlier book" for book in registry["books"]
                 if book.get("source_fingerprint") != current
                 and any(item["id"] == character["id"] for item in book["cast"]["characters"])), "an earlier book")


def _refuse_earlier(bundle, character):
    earlier = from_earlier_book(bundle, character)
    if earlier:
        raise ValueError(f"{character['name']} is one voice in {earlier}: a character from an earlier book of the "
                         "series keeps one voice (Keep it as one voice removes groups set up here)")


def view(bundle, voice_id):
    """What the ensemble screen shows: the proposal, the current ensemble and choosable characters."""
    from ..earlier_cast import note
    cast = bundle["cast"]
    voices = {voice["id"]: voice for voice in cast["voices"]}
    character = next((item for item in cast["characters"] if item.get("voice_id") == voice_id), None)
    if character is None:
        raise ValueError("Only a character's own voice can lead an ensemble")
    group = character.get("group") if isinstance(character.get("group"), dict) else None
    chosen = ensemble(voices.get(voice_id))
    named = {item["voice_id"]: item["name"] for item in cast["characters"]
             if item["voice_id"] != voice_id and not voices.get(item["voice_id"], {}).get("ensemble")}
    members = list((chosen or {}).get("members", []))
    default = voice_count(voices.get(voice_id)) if chosen and members else (suggested_voices(bundle, character) if group else 3)
    others = _earlier(bundle)
    return {"name": character["name"], "group": deepcopy(group), "ensemble": deepcopy(chosen),
            "ensemble_voices": voice_count(voices.get(voice_id)) if chosen else None,
            "voices": max(2, min(MAX_VOICES, default)),
            "mode": (chosen or {}).get("mode") or (group or {}).get("proposed_mode") or "unison",
            "mix": (chosen or {}).get("mix"),
            "named_members": [member for member in members if member in named],
            "earlier": from_earlier_book(bundle, character),
            # Every voice of the series: this book's characters, then those only earlier books have,
            # each with where it comes from (``notes``) beside its name.
            "choosable": [(voice, name) for voice, name in named.items()] + [
                (voice, records["character"]["name"]) for voice, records in others.items()],
            "notes": {voice: note(records) for voice, records in others.items()},
            "evidence": [item["quote"] for item in (group or {}).get("evidence", [])][:3],
            "earlier_setup": earlier_setup_words(bundle, character, chosen)}


def _earlier_setup(bundle, character):
    """``(path, document, receipt, registry, title, ensemble)`` when a person set this group up in an earlier book."""
    from ..group_setup import earlier_setup
    path, document, receipt, registry = _load(bundle, with_registry=True)
    found = earlier_setup(document, registry, character) if registry else None
    return None if found is None else (path, document, receipt, registry, *found)


def _setup_text(record, names):
    if record.get("mode") == "single":
        return "one voice (the group's own)"
    members = [names.get(member, member) for member in record.get("members", [])]
    heard = members if record.get("lead") is False else ["its own voice", *members]
    return (f"{len(heard)} voices, {record['mode']}" + (f", mixed {record['mix']}" if record.get("mix") else "")
            + ": " + ", ".join(heard))


def earlier_setup_words(bundle, character, chosen):
    """``{"book", "text"}``: how a person set this group up in the nearest earlier book that has it, when this
    book's setup differs (cast ``C`` offers it); else None."""
    if not bundle.get("directory"):
        return None
    found = _earlier_setup(bundle, character)
    if found is None or found[5] == chosen:
        return None
    registry, title, record = found[3], found[4], found[5]
    names = {row["voice_id"]: row["name"] for book in registry["books"] for row in book["cast"]["characters"]}
    names.update({row["voice_id"]: row["name"] for row in bundle["cast"]["characters"]})
    return {"book": title, "text": _setup_text(record, names)}


def plan_earlier_setup(bundle, voice_id):
    """Set the group up as a person did in the nearest earlier book that has it (``group_setup.with_earlier_setup``):
    its characters this book lacks are taken in, its pool voices carried, this book's unused pool voices removed."""
    from ..group_setup import with_earlier_setup
    path, document, receipt = _load(bundle)
    character = _group(document, voice_id)
    found = _earlier_setup(bundle, character)
    if found is None:
        raise ValueError(f"No earlier book of the series has {character['name']} set up by a person")
    _, _, _, registry, title, record = found
    candidate = with_earlier_setup(document, registry, character, record)
    words = earlier_setup_words(bundle, character, None) or {"text": ""}
    return EnsemblePlan(path, receipt, candidate, character["name"],
                        f"{character['name']}: as in {title}, {words['text']}")


def plan_ensemble(bundle, voice_id, *, voices, mode, mix=None, named=()):
    """Plan an ensemble of ``voices`` voices (lead included) for the group whose voice is ``voice_id``."""
    if mode not in MODES or mode == "single":
        raise ValueError("Choose unison, alternate, pool, staggered or layered (decline keeps the group's own voice)")
    if mix is not None and mix not in RECIPES:
        raise ValueError(f"Unknown mix {mix!r}; use one of {', '.join(RECIPES)}")
    if type(voices) is not int or not 2 <= voices <= MAX_VOICES:
        raise ValueError(f"An ensemble has 2 to {MAX_VOICES} voices, its lead included")
    named = list(dict.fromkeys(named))
    if len(named) > voices:
        raise ValueError(f"{len(named)} characters were chosen for {voices} voices: choose at most {voices}, or "
                         "more voices")
    path, document, receipt, registry = _load(bundle, with_registry=True)
    character = _group(document, voice_id)
    _refuse_earlier(bundle, character)
    from ..earlier_cast import by_voice, take_in
    earlier = by_voice(document, registry)
    # A character only earlier books have joins this book's cast to be one of the group's voices.
    document = take_in(document, [earlier[member] for member in named if member in earlier])
    by_id = {voice["id"]: voice for voice in document["cast"]["voices"]}
    for member in named:
        owner = next((item for item in document["cast"]["characters"] if item["voice_id"] == member), None)
        if owner is None or member == voice_id or "ensemble" in by_id.get(member, {}):
            raise ValueError(f"{member} is not another individual character's voice")
    candidate, added = with_ensemble(document, voice_id, voices=voices, mode=mode, mix=mix, named=named)
    if len(named) == voices:
        made = "the characters you chose; its own voice is not heard"
    else:
        made = f"its own voice, {len(named)} named, {voices - 1 - len(named)} new"
    summary = (f"{character['name']}: {voices} voices ({made}), {mode}"
               + (f", mixed {mix}" if mix else ""))
    return EnsemblePlan(path, receipt, candidate, character["name"], summary, added)


def plan_decline(bundle, voice_id):
    """Keep the group in its own voice and stop proposing it (``mode: single``)."""
    path, document, receipt = _load(bundle)
    character = _group(document, voice_id)
    candidate = deepcopy(document)
    voices = candidate["cast"]["voices"]
    next(voice for voice in voices if voice["id"] == voice_id)["ensemble"] = {
        "members": [], "mode": "single", "basis": "user"}
    candidate["cast"]["voices"] = [voice for voice in voices if voice.get("member_of") != voice_id]
    return EnsemblePlan(path, receipt, candidate, character["name"],
                        f"{character['name']}: one voice (the group's own); not proposed again")


def describe_new_voices(plan, session, *, config_path=None, progress=print):
    """Have the analysis model describe a saved plan's new pool voices so they sound apart.

    ``session`` is a casting session on the saved book. Each new voice gets its
    group's context and the other voices' descriptions (``voice_prompt_refresh``
    ``group_voice``) and a fresh audition script. Without a usable analysis
    model the simple variations stay; ``r`` rewrites a voice later. True when
    they were described.
    """
    from ..provider import ProviderError
    if not plan.added:
        return False
    try:
        session.refresh_prompts(voice_ids=list(plan.added), config_path=config_path)
    except (ProviderError, ValueError, OSError) as error:
        progress(f"Kept simple descriptions for {plan.name}'s new voices ({error}); r rewrites one with the model")
        return False
    progress(f"Described {len(plan.added)} new voice(s) for {plan.name} so they sound apart; e edits one")
    return True


def apply(plan, *, progress=print):
    """Publish a planned ensemble change (backups, descendants rebound)."""
    from ..analysis_revision import revise_directories
    from ..voice_profile_guard import require_valid_profiles
    require_valid_profiles(plan.path)
    return revise_directories({plan.path: plan.candidate}, expected_manifest_hashes=plan.hashes,
                              scope="ensembles", progress=progress)
