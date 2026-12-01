"""Names of a character's changed voices (``derived_from`` its main voice).

A changed voice is usually a stretch of the book (a child who grows up, a
bruised throat). Some are heard beside the character instead, under a name of
their own: Wes's inner dragon "Teeth" speaks in his growling dragon-man voice
between Wes's own lines. Such a voice carries its own ``name`` and
``aliases`` in ``derived_from``, so that:

- people see it by that name in the cast and the speaker lists;
- a later book's narrator read knows it as an entry of its own and gives the
  lines the book gives that name straight to the character in that voice
  (``narrator_ledger.new_ledger``), instead of making a new character a
  person has to merge into it again;
- a merge into a changed voice gives that voice the absorbed entry's names
  (``character_merge.merge_document``).

``repair_merged_names`` names the changed voices a person merged into before
voices had names, from the merges' own records, without a model.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

from .contracts import CHANGED_VOICE_ALIASES, CHANGED_VOICE_NAME


def name_key(name):
    from .character_merge import name_key as key
    return key(name)


def derived(voice):
    value = voice.get("derived_from") if isinstance(voice, dict) else None
    return value if isinstance(value, dict) else None


def names(voice):
    """A changed voice's name and other names, name first; [] for one without a name."""
    value = derived(voice)
    if not value or not value.get("name"):
        return []
    return [value["name"], *value.get("aliases", [])]


def owner(cast, voice_id):
    """The character whose changed voice ``voice_id`` is, else None."""
    voice = next((row for row in cast["voices"] if row["id"] == voice_id), None)
    value = derived(voice)
    if value is None:
        return None
    return next((row for row in cast["characters"] if row["voice_id"] == value.get("voice_id")), None)


def label(character_name, voice, *, state_characters=None):
    """How a person sees a changed voice: "Teeth (Wes Malcolm's changed voice)" when it has a name,
    else "Wes Malcolm (condition: dragon-man Battleform)"."""
    value = derived(voice) or {}
    if value.get("name"):
        return f"{value['name']} ({character_name}'s changed voice)"
    state = " ".join(str(value.get("instruction") or "").split()).rstrip(".")
    if state_characters is not None and len(state) > state_characters:
        state = state[:state_characters - 1].rstrip() + "…"
    kind = value.get("kind") or "changed voice"
    return f"{character_name} ({kind}: {state})" if state else f"{character_name} ({kind})"


def usable(name):
    return isinstance(name, str) and bool(name.strip()) and name == name.strip() and len(name) <= CHANGED_VOICE_NAME


def add_names(value, new_names):
    """Give ``derived_from`` record ``value`` the names in ``new_names``: the first is its name when it
    has none; the rest join its aliases (in order, without repeats, up to the limit)."""
    new_names = [name for name in new_names if usable(name)]
    if not new_names:
        return value
    if not value.get("name"):
        value["name"], new_names = new_names[0], new_names[1:]
    seen = {name_key(value["name"])}
    aliases = []
    for alias in [*value.get("aliases", []), *new_names]:
        if name_key(alias) not in seen and len(aliases) < CHANGED_VOICE_ALIASES:
            seen.add(name_key(alias))
            aliases.append(alias)
    if aliases:
        value["aliases"] = aliases
    else:
        value.pop("aliases", None)
    return value


def name_holder(cast, name, *, voice_id=None):
    """Who in ``cast`` already goes by ``name``, other than the changed voice ``voice_id``:
    ``("character", record)`` or ``("voice", record)``, else None."""
    key = name_key(name)
    for character in cast["characters"]:
        if key in {name_key(item) for item in [character["name"], *character.get("aliases", [])] if item.strip()}:
            return "character", character
    for voice in cast["voices"]:
        if voice["id"] != voice_id and key in {name_key(item) for item in names(voice)}:
            return "voice", voice
    return None


def merged_names(document):
    """``{voice_id: [names]}``: names an unnamed changed voice takes from the merges a person made into it.

    A merge into a changed voice made before voices had names gave the absorbed entry's names to the
    character as aliases; those still among the character's aliases belong to the voice.
    """
    cast = document["cast"]
    voices = {voice["id"]: voice for voice in cast["voices"]}
    characters = {character["id"]: character for character in cast["characters"]}
    renamed = {record.get("voice_id") for record in document["provenance"].get("character_renames", [])
               if isinstance(record, dict)}
    found = {}
    for merge in document["provenance"].get("character_merges", []):
        voice_id = merge.get("into_voice_id") if isinstance(merge, dict) else None
        voice = voices.get(voice_id)
        character = characters.get(merge.get("kept_character_id")) if voice_id else None
        if (voice is None or character is None or names(voice) or voice_id in renamed
                or derived(voice).get("voice_id") != character["voice_id"]):
            continue
        aliases = {name_key(alias): alias for alias in character.get("aliases", [])}
        for name in merge.get("absorbed_names") or []:
            alias = aliases.get(name_key(name)) if isinstance(name, str) else None
            if (alias is not None and usable(alias) and name_key(alias) != name_key(character["name"])
                    and name_key(alias) != name_key(merge.get("name") or "")):
                listed = found.setdefault(voice_id, [])
                if name_key(alias) not in {name_key(item) for item in listed}:
                    listed.append(alias)
    return found


def repair_merged_names(document):
    """``document`` with each changed voice a person merged into named from those merges (see
    ``merged_names``), recorded as analysis renames (``character_rename.rename_changed_voice``); or None."""
    from .character_rename import rename_changed_voice
    found = merged_names(document)
    if not found:
        return None
    revised = document
    for voice_id, listed in found.items():
        revised = rename_changed_voice(revised, voice_id, listed[0], aliases=listed[1:], basis="analysis")
    return revised


def repair_changed_voice_names(directory, progress=print):
    """``analyze BOOK`` (and earlier books before a later one continues the series): name changed voices
    from earlier merges into them; True when saved. No model, no question."""
    from .analysis_directory import _completed_directory
    from .analysis_revision import related_directories, revise_directories
    directory = Path(directory).resolve()
    document = _completed_directory(directory)[0]
    revised = repair_merged_names(document)
    if revised is None:
        return False
    directories = related_directories([directory])
    hashes = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest() for path in directories}
    revise_directories({directory: revised}, directories=directories, expected_manifest_hashes=hashes,
                       scope="character-rename", progress=progress)
    owners = {character["voice_id"]: character["name"] for character in document["cast"]["characters"]}
    for voice in revised["cast"]["voices"]:
        if names(voice) and not names(next(row for row in document["cast"]["voices"] if row["id"] == voice["id"])):
            base = owners.get(derived(voice)["voice_id"], derived(voice)["voice_id"])
            progress(f"{base}'s changed voice is now called {voice['derived_from']['name']}, the name of the entry "
                     f"you merged into it ({', '.join(names(voice)[1:]) or 'no other names'} too); a later book's "
                     "read gives that name's lines to it.")
    return True


def copy_names(voice, source_voice):
    """``voice`` with the name and other names of ``source_voice`` (the same changed voice in another book)."""
    voice = deepcopy(voice)
    value = derived(source_voice)
    if value and value.get("name"):
        voice["derived_from"]["name"] = value["name"]
        if value.get("aliases"):
            voice["derived_from"]["aliases"] = list(value["aliases"])
        else:
            voice["derived_from"].pop("aliases", None)
    return voice
