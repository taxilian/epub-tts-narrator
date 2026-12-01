"""Cast ``F``: this book's entry is a character another book of the series has, in that book's voice.

A character one book voiced may turn out to be one a later book cast again
under its real name (a cowled shadow in book 1 is the Zandramas book 3
introduces). ``voice_options`` lists the recordings the series' other books
(earlier and later, beside this one through their continuation links) chose
themselves; ``plan_join`` works out what choosing one does and ``apply_join``
does it:

* Both voices are characters' own voices (``JoinPlan.merge``): the two entries
  become one series character. A later book's character is kept with its
  character and voice IDs (``character_merge_command.plan_merge(later=True)``):
  this book's entry is merged into it here and in every later book carrying
  this entry, and its recording moves into this book: copied byte for byte as
  this book's accepted take of that voice ID (``CastingSession.take_book_recording``),
  with its accent cue and speech traits, and the later book gives up its own
  choice of that recording (``VoiceStore.withdraw``) so it inherits it from here.
  Its lines keep their speaker, voice ID and recording bytes, so their takes are
  reused (speech identity follows the recording's bytes; only the chapters, bound
  to the voice's asset record, are put together again); only this book's lines
  (and those of later books carrying this entry) move to the voice. An earlier book's character is kept as ``merge-characters``
  keeps one: its recording already reaches this book.
* Otherwise (narration, a group's voice) the recording is only copied into this
  voice (``CastingSession.copy_book_voice``), with its accent cue, speech traits
  and description; who speaks which line stays as it is.

The old take stays in Takes either way.
"""

from copy import deepcopy
from dataclasses import dataclass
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


def _character(bundle, voice_id):
    return next((row for row in bundle["cast"]["characters"] if row.get("voice_id") == voice_id), None)


def _title(bundle, path):
    return bundle["source"]["book"].get("title") or Path(path).name


def voice_options(bundle, config, voice_id, *, store, books=None):
    """Recordings other books of the series chose themselves, for ``voice_id`` to take.

    ``[{"directory", "book", "position", "voice_id", "label", "character_id", "reference_sha256", "same_name"}]``
    (``character_id``: the character whose own voice it is, else None):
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
            character = _character(other, voice["id"])
            options.append({"directory": str(path), "book": _title(other, path), "position": position,
                            "voice_id": voice["id"], "label": _label(other, voice["id"]),
                            "character_id": character["id"] if character else None,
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


@dataclass
class JoinPlan:
    """What choosing ``option`` for this book's ``voice_id`` does (``plan_join``); ``text`` describes it."""
    directory: Path
    voice_id: str
    option: dict
    source: dict
    merge: object = None  # character_merge_command.MergePlan, when the two entries become one character
    move: bool = False  # the other (later) book's recording becomes this book's take of its voice ID
    text: str = ""

    @property
    def paths(self):
        """Every book this rewrites: for a move, the later book giving up its own choice too."""
        paths = [book.path for book in self.merge.books] if self.merge else [self.directory]
        if self.move and Path(self.option["directory"]).resolve() not in paths:
            paths.append(Path(self.option["directory"]).resolve())
        return paths


def plan_join(bundle, config, voice_id, option, *, store):
    """Work out what choosing ``option`` (from ``voice_options``) for ``voice_id`` does, without writing anything."""
    from .bundle import load_bundle
    from .character_merge_command import plan_merge
    here = Path(bundle["directory"]).resolve()
    directory = Path(option["directory"]).resolve()
    if directory == here:
        raise ValueError("Choose a voice from another book; d shares a voice of this book")
    source = source_voice(config, directory, option["voice_id"])
    ours = _character(bundle, voice_id)
    theirs = _character(load_bundle(directory), option["voice_id"])
    plan = JoinPlan(directory=here, voice_id=voice_id, option=option, source=source)
    if ours is None or theirs is None or ours["id"] == theirs["id"]:
        plan.text = _copy_text(bundle, voice_id, source)
        return plan
    here_ids = {row["id"] for row in bundle["cast"]["characters"]}
    if option["position"] > 0 and theirs["id"] not in here_ids:
        plan.merge = plan_merge(bundle, config, ours["id"], theirs["id"], store=store, later=True)
        plan.move = True
    else:
        # An earlier book's character (always kept) or one this book has too.
        plan.merge = plan_merge(bundle, config, ours["id"], theirs["id"], store=store,
                                keep=theirs["id"] if theirs["id"] in here_ids else None)
    plan.text = _join_text(plan, ours, theirs)
    return plan


def _copy_text(bundle, voice_id, source):
    return (f"{_label(bundle, voice_id)} will use {source['label']}'s recorded voice from {source['book']}: the "
            "recording is copied into this book and accepted, with that voice's accent cue, speech traits and "
            "description. Who speaks each line stays as it is. Its lines are rendered again (here and in later "
            "books that inherit this voice); the other book is unchanged. The current take stays in Takes, so "
            "a accepts it again.")


def _join_text(plan, ours, theirs):
    merge, source = plan.merge, plan.source
    lines = [f"{ours['name']} becomes {theirs['name']} from {source['book']}: one character of the series, "
             f"in that voice ({theirs['voice_id']}).", ""]
    if plan.move:
        lines.append(f"The voice moves to this book: {source['book']}'s recording is copied into this book and "
                     f"accepted, with its accent cue and speech traits, and {source['book']} (and books after it "
                     "that inherit it) then use it from here. Their lines keep their speaker, voice and recording: "
                     "their takes are reused, with no new speech, and the chapters they are in are put together "
                     "again.")
    else:
        lines.append(f"{source['book']} comes before this book, so its recording already reaches this book.")
    lines += ["", merge.text]
    return "\n".join(lines)


def apply_join(session, plan, *, progress=print):
    """Do what ``plan_join`` planned; returns True when the cast changed (the screen reopens)."""
    from .bundle import load_bundle
    from .character_merge_command import apply_merge
    from .speech_traits import save_accent, save_speech_traits, speech_trait_overrides
    if plan.merge is None:
        session.copy_book_voice(plan.voice_id, plan.option["directory"], plan.option["voice_id"])
        return False
    voice_id, directory = plan.option["voice_id"], Path(plan.option["directory"]).resolve()
    if plan.move:
        _require_idle(directory)
        # The recording first: a merge refused after it leaves an unused take, never a voice without one.
        session.take_book_recording(directory, voice_id)
    apply_merge(plan.merge, progress=progress)
    if not plan.move:
        return True
    merged = load_bundle(plan.directory)
    from .book_context import config_for_book
    config = config_for_book(session.config, merged)
    from .speech_traits import earlier_book
    if plan.source["accent"] and earlier_book(merged, config, voice_id) is None:
        save_accent(merged, config, voice_id, plan.source["accent"])
    other = load_bundle(directory)
    traits = speech_trait_overrides(other, config_for_book(session.config, other))
    if voice_id in traits:
        save_speech_traits(merged, config, voice_id, traits[voice_id])
    _withdraw(session.config, directory, voice_id, plan.source["binding"], progress)
    return True


def _require_idle(directory):
    from ..analysis_revision import _render_active
    reason = _render_active(Path(directory))
    if reason:
        raise ValueError(f"{Path(directory).name} is being rendered; finish that render first ({reason})")


def _withdraw(config, directory, voice_id, binding, progress):
    """The later book gives up its own choice of the moved recording, so it inherits it from this book."""
    from .book_context import config_for_book, voice_store
    from .bundle import load_bundle
    other = load_bundle(directory)
    store = voice_store(other, config_for_book(config, other))
    _require_idle(directory)
    lock = store.lock()
    try:
        store.withdraw(voice_id, binding["asset_hash"])
    finally:
        lock.rmdir()
    progress(f"{_title(other, directory)} now uses this book's recording of {voice_id}")
