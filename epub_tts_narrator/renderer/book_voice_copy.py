"""Cast ``F``: give a voice the recording another book of the series chose for one of its voices.

A character one book voiced may turn out to be one a later book cast again
under its real name (a cowled shadow in book 1 is the Zandramas book 3
introduces), or a person may simply want a voice another book already has.
``voice_options`` lists the recordings the series' other books (earlier and
later, beside this one through their continuation links) chose themselves;
``CastingSession.copy_book_voice`` copies the chosen one into this book's own
voice store byte for byte, as a new take of this voice with the other book's
transcript, verification and engine record, and accepts it like ``a`` does.

The voice also takes that voice's accent cue and speech traits (as this book's
own choices) and the description its recording was made with (this voice's
draft, which ``e`` edits). Nothing else changes: not the other book, not the
analysis, not who speaks which line. The old take stays in Takes. This voice's
lines are rendered again because their recording changed, in this book and in
later books that inherit this voice without choosing their own. The two
characters stay separate series entries: re-casting one later does not reach
the other.
"""

from copy import deepcopy
from pathlib import Path


def series_books(directory):
    """``[(path, position)]``: this book's series, oldest book first, ``position`` 0 for this book.

    Earlier books follow the continuation chain; later books are the books
    beside this one (or beside a later book) whose chain leads to it.
    """
    from ..analysis_directory import _continuation_entry, _read_json, continuation_directories
    directory = Path(directory).resolve()
    earlier = continuation_directories(directory)
    found, later = {directory}, []
    changed = True
    while changed:
        changed = False
        for parent in sorted({path.parent for path in found}):
            for manifest in sorted(parent.glob("*/manifest.json")):
                path = manifest.parent.resolve()
                if path in found or manifest.parent.is_symlink():
                    continue
                try:
                    link = _continuation_entry(_read_json(manifest))
                except (ValueError, OSError, TypeError):
                    continue
                if link and (path / link["path"]).resolve() in found:
                    found.add(path)
                    later.append(path)
                    changed = True
    depth = {path: len(continuation_directories(path)) for path in later}
    later.sort(key=lambda path: (depth[path], str(path)))
    return ([(path, -(index + 1)) for index, path in reversed(list(enumerate(earlier)))] + [(directory, 0)]
            + [(path, index + 1) for index, path in enumerate(later)])


def _names(cast, voice_id):
    return [character["name"] for character in cast["characters"] if character.get("voice_id") == voice_id]


def _label(bundle, voice_id):
    names = _names(bundle["cast"], voice_id)
    if names:
        return ", ".join(names)
    if any(role["id"] == "narrator_main" and role.get("voice_id") == voice_id for role in bundle["cast"]["roles"]):
        return "narration"
    kinds = dict.fromkeys(role["kind"] for role in bundle["cast"]["roles"] if role.get("voice_id") == voice_id)
    return ", ".join(kinds) or voice_id


def _title(bundle, path):
    return bundle["source"]["book"].get("title") or Path(path).name


def voice_options(bundle, config, voice_id, *, store, books=None):
    """Recordings other books of the series chose themselves, for ``voice_id`` to take.

    ``[{"directory", "book", "position", "voice_id", "label", "reference_sha256", "same_name"}]``:
    voices sharing a name or alias with this voice's characters first, then in
    series order. A changed voice (cloned from its main voice) is not offered,
    nor a recording this voice already uses.
    """
    from .book_context import config_for_book, voice_store
    from .bundle import load_bundle
    here = Path(bundle["directory"]).resolve()
    ours = {name.casefold() for character in bundle["cast"]["characters"] if character.get("voice_id") == voice_id
            for name in [character["name"], *character.get("aliases", [])]}
    current = store.load(voice_id)
    current_sha = (current or {}).get("reference_sha256")
    options = []
    for path, position in (series_books(here) if books is None else books):
        if path == here:
            continue
        other = load_bundle(path)
        theirs = voice_store(other, config_for_book(config, other))
        for voice in other["cast"]["voices"]:
            if voice.get("derived_from"):
                continue
            binding = theirs.load(voice["id"])
            if binding is None or binding.get("inherited") or binding.get("reference_sha256") == current_sha:
                continue
            names = {name.casefold() for character in other["cast"]["characters"]
                     if character.get("voice_id") == voice["id"]
                     for name in [character["name"], *character.get("aliases", [])]}
            options.append({"directory": str(path), "book": _title(other, path), "position": position,
                            "voice_id": voice["id"], "label": _label(other, voice["id"]),
                            "reference_sha256": binding.get("reference_sha256"), "same_name": bool(ours & names)})
    options.sort(key=lambda option: (not option["same_name"], option["position"], option["label"].casefold()))
    return options


def source_voice(config, directory, voice_id):
    """What ``copy_book_voice`` takes from ``voice_id`` in the book at ``directory``.

    ``{"book", "label", "binding", "accent", "speech_traits", "prompt"}``; the
    binding must be that book's own choice (an inherited one is copied from
    the book that chose it).
    """
    from ..speech_traits import speech_traits
    from .book_context import config_for_book, voice_store
    from .bundle import load_bundle
    from .speech_traits import accent_cues, speech_trait_overrides
    other = load_bundle(directory)
    other_config = config_for_book(config, other)
    store = voice_store(other, other_config)
    profile = next((voice for voice in other["cast"]["voices"] if voice["id"] == voice_id), None)
    if profile is None:
        raise ValueError(f"{voice_id} is not in the cast of {_title(other, directory)}")
    if profile.get("derived_from"):
        raise ValueError("A changed voice is cloned from its main voice; copy the main voice instead")
    binding = store.load(voice_id)
    if binding is None:
        raise ValueError(f"{_title(other, directory)} has no accepted recording for {_label(other, voice_id)}")
    if binding.get("inherited"):
        raise ValueError(f"{_title(other, directory)} inherits {_label(other, voice_id)}'s recording; "
                         "copy it from the book that chose it")
    traits = speech_trait_overrides(other, other_config)
    return {
        "book": _title(other, directory), "label": _label(other, voice_id), "binding": binding,
        "accent": accent_cues(other, other_config, store=store).get(voice_id) or "",
        "speech_traits": traits[voice_id] if voice_id in traits else speech_traits(profile),
        "prompt": (binding.get("creation") or {}).get("requested_description") or profile["description"],
    }


def copied_creation(source, directory, voice_id):
    """The copy's creation record: the original's, plus where it was copied from."""
    binding = source["binding"]
    creation = deepcopy(binding.get("creation") or {})
    creation["copied_from_book"] = {
        "version": 1, "book": source["book"], "directory_name": Path(directory).name,
        "voice_id": voice_id, "character": source["label"], "candidate_id": binding.get("candidate_id"),
        "asset_hash": binding.get("asset_hash"), "reference_sha256": binding.get("reference_sha256"),
    }
    return creation
