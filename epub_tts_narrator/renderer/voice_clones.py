"""A person's choice to make one voice by cloning another voice's recording, with their own direction.

The analysis marks a character's changed voice (aged, injured) as
``derived_from`` that character's main voice. A person may do the same for any
voice from the cast screen (``K``): "clone Tam from Mara's voice, a little
older and rougher". The choice lives in the book-local ``voice-clones.json``
(``book_voice_settings``: nearest book first, so later books in the series keep
it), never in the analysis, and is applied to the renderer's view of the cast
wherever ``derived_from`` decides how a voice is made: casting clones it from
its base voice's recording, it takes the base voice's accent unless a person
chose one for it, and the book's accent plan leaves it out.

A value is ``{"voice_id": BASE, "instruction": TEXT}``; ``{}`` stops an
earlier book's clone here.
"""

from copy import deepcopy

from .book_voice_settings import VoiceSetting, nearest_book_settings, read_book_setting, save_book_setting

MAX_INSTRUCTION_CHARACTERS = 240
KIND = "person"


def _validate(value):
    if value == {}:
        return
    if (not isinstance(value, dict) or set(value) != {"voice_id", "instruction"}
            or not isinstance(value["voice_id"], str) or not value["voice_id"]
            or not isinstance(value["instruction"], str) or not value["instruction"].strip()
            or len(value["instruction"]) > MAX_INSTRUCTION_CHARACTERS):
        raise ValueError("A voice clone names the voice it is cloned from and a direction of at most "
                         f"{MAX_INSTRUCTION_CHARACTERS} characters")


def _setting():
    return VoiceSetting(
        "voice-clones.json", "audiobook-book-voice-clones", "clones", _validate,
        "Invalid book voice-clones.json, or it belongs to another book or series",
        "Book voice-clones.json names a voice outside this book's cast",
        "Voice clones are being edited; retry after the current edit")


def _analysis_derived(bundle):
    return {voice["id"]: voice["derived_from"].get("voice_id") for voice in bundle["cast"]["voices"]
            if isinstance(voice.get("derived_from"), dict)}


def chosen_clones(bundle, config):
    """``{voice_id: {"voice_id": base, "instruction": text}}`` a person chose, nearest book first.

    A voice the analysis already derives keeps the analysis's base (its
    direction is edited with ``e``), so a choice for it is not applied.
    """
    if not (isinstance(bundle, dict) and {"directory", "cast", "source"} <= set(bundle)
            and isinstance((config or {}).get("voices"), dict)):
        return {}
    values = nearest_book_settings(_setting(), bundle, config)
    analysis = _analysis_derived(bundle)
    return {voice_id: dict(value) for voice_id, value in values.items() if value and voice_id not in analysis}


def own_clones(bundle, config):
    """This book's own saved values, ``{}`` (stopped here) included."""
    from .book_context import resolve_book_config
    config = resolve_book_config(bundle, config)
    return read_book_setting(_setting(), bundle, config["voices"]["series_id"])


def derived_profile(profile, clone):
    """``profile`` as a voice cloned from ``clone["voice_id"]`` with the person's direction."""
    result = deepcopy(profile)
    result["derived_from"] = {"voice_id": clone["voice_id"], "kind": KIND,
                              "instruction": clone["instruction"], "basis": "user"}
    return result


def cast_voices(bundle, config):
    """The cast's voice profiles with a person's clones applied."""
    clones = chosen_clones(bundle, config)
    return [derived_profile(voice, clones[voice["id"]]) if voice["id"] in clones else voice
            for voice in bundle["cast"]["voices"]]


def with_clones(bundle, config):
    """A shallow copy of ``bundle`` whose cast voices carry a person's clones (for reading only)."""
    try:
        voices = cast_voices(bundle, config)
    except (ValueError, OSError):
        return bundle  # an unreadable sidecar is reported by casting, where it is saved
    if all(a is b for a, b in zip(voices, bundle["cast"]["voices"])):
        return bundle
    return {**bundle, "cast": {**bundle["cast"], "voices": voices}}


def check_clone(bundle, config, voice_id, base_id, *, canonical_id=lambda voice_id: voice_id, chains=False):
    """Why ``voice_id`` cannot be cloned from ``base_id``, as a ValueError; nothing when it can.

    ``chains`` lets the base be a changed voice itself: among the shared voices
    (``shared_casting``) each is a voice of its own, whatever it was made from.
    """
    profiles = {voice["id"]: voice for voice in bundle["cast"]["voices"]}
    names = {character["voice_id"]: character["name"] for character in bundle["cast"]["characters"]}

    def name(item):
        return names.get(item, item)
    if voice_id not in profiles or base_id not in profiles:
        raise ValueError("Both voices must be in this book's cast")
    if voice_id == base_id:
        raise ValueError("Choose a different voice to clone from")
    analysis = _analysis_derived(bundle)
    if voice_id in analysis:
        raise ValueError(f"{name(voice_id)} is already cloned from {name(analysis[voice_id])}'s voice by the "
                         "analysis; e edits its clone direction")
    if canonical_id(voice_id) != voice_id:
        raise ValueError(f"{name(voice_id)} uses {name(canonical_id(voice_id))}'s recording; "
                         "stop sharing it (D) before cloning it")
    if canonical_id(voice_id) == canonical_id(base_id):
        raise ValueError("Choose a different voice to clone from")
    chosen = {item: value["voice_id"] for item, value in chosen_clones(bundle, config).items()}
    derived = {**chosen, **analysis}
    derived.pop(voice_id, None)
    if not chains and (base_id in derived or canonical_id(base_id) in derived):
        raise ValueError(f"{name(base_id)}'s voice is itself cloned from {name(derived.get(base_id, base_id))}'s; "
                         "clone from a voice made on its own")
    followers = [item for item, base in derived.items() if canonical_id(base) == voice_id]
    if followers:
        raise ValueError(f"{', '.join(name(item) for item in followers)} "
                         f"{'is' if len(followers) == 1 else 'are'} cloned from {name(voice_id)}'s voice, "
                         "so it must stay a voice of its own")


def save_clone(bundle, config, voice_id, base_id, instruction, *, canonical_id=lambda voice_id: voice_id,
               chains=False):
    """Save that ``voice_id`` is cloned from ``base_id`` with ``instruction`` in this book."""
    instruction = " ".join(str(instruction or "").split())
    value = {"voice_id": base_id, "instruction": instruction}
    _validate(value)
    check_clone(bundle, config, voice_id, base_id, canonical_id=canonical_id, chains=chains)
    from .book_context import resolve_book_config
    save_book_setting(_setting(), bundle, resolve_book_config(bundle, config), voice_id, value)
    return value


def stop_clone(bundle, config, voice_id):
    """Make ``voice_id`` a voice of its own again here; an earlier book's clone is stopped for this book."""
    from .book_context import resolve_book_config
    config = resolve_book_config(bundle, config)
    if voice_id not in chosen_clones(bundle, config):
        raise ValueError("This voice is not cloned by a person's choice")
    save_book_setting(_setting(), bundle, config, voice_id, None)
    if voice_id in chosen_clones(bundle, config):
        save_book_setting(_setting(), bundle, config, voice_id, {})  # an earlier book's clone
