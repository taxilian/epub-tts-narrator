"""A saved voice sample is sent to Drama 3 with the words it was asked to read.

Drama 3 clones a voice from its sample's audio together with that audio's
text, and copies how the sample says each word into every line of the voice.
The text must be the script the sample read (the book's words, or the casting
script), never the recognizer's transcript: a transcript spells the book's
names its own way ("Theodame" for Thedeim), and that spelling then reaches
every take of the voice.

Samples saved before this rule kept the transcript as their text (a joined
sample: each clip's transcript). Their scripts were never lost: one clip's
script is the voice's ``requested_reference_text``, and every clip's script is
the ``request.text`` of its accepted take in the casting folder that made it
(``render-work/casting-candidates/<first clip's request hash>/`` and its
``clip-N/``; prune keeps the folders of chosen voices). ``restore`` saves the
same recording again as a new candidate with its script as its text and
selects it, once per voice, model-free; the old candidate stays as it was.
Changing a sample's text changes every take identity of the voice, so its
lines are rendered again.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .common import digest, read_json
from .reference_parts import clip_count as clip_files, clips as voice_clips, scripts as voice_scripts, stored_recording


VERSION = 1


def _work_dirs(bundle, config):
    """Every casting folder the series' voices may have been made in, this book's first."""
    from .book_voice_copy import series_books
    folders = [Path(config["render"]["work_dir"]) / "casting-candidates"]
    books = [Path(path) for path in config.get("_voice_parents", [])]
    try:
        books += [Path(path) for path, _ in series_books(bundle["directory"])]
    except (OSError, ValueError, KeyError):
        pass
    for book in books:
        folders.append(Path(book) / "render-work" / "casting-candidates")
    return list(dict.fromkeys(folder.resolve() for folder in folders))


def _clip_record(folders, first_hash, index):
    for folder in folders:
        path = folder / first_hash / ("accepted.json" if index == 1 else f"clip-{index}/accepted.json")
        if path.is_file() and not path.is_symlink():
            try:
                return read_json(path)
            except (OSError, ValueError):
                continue
    return None


def script_of(binding, folders):
    """The words this sample was asked to read: a string, a list (one per clip, ``None`` for a lost one), or ``None``.

    A joined sample's clip scripts come from their takes in the casting
    folders, each the take the sample records (request hash and audio
    checksum); the first clip's script is also the voice's
    ``requested_reference_text``, so it survives a lost folder.
    """
    creation = binding.get("creation") or {}
    clips = creation.get("reference_clips") or []
    requested = creation.get("requested_reference_text")
    requested = requested if isinstance(requested, str) and requested.strip() else None
    if not clips:
        if requested is None and "requested_reference_text" not in creation:
            # Saved with its words and no record of a script (a supplied recording): they are its text.
            return binding["reference_text"]
        return requested
    first_hash = clips[0].get("request_hash")
    scripts = []
    for clip in clips:
        record = _clip_record(folders, first_hash, clip.get("index")) if isinstance(first_hash, str) else None
        text = (record.get("request") or {}).get("text") if isinstance(record, dict) else None
        if (not isinstance(text, str) or not text.strip() or record.get("request_hash") != clip.get("request_hash")
                or record.get("audio_sha256") != clip.get("audio_sha256")):
            text = requested if clip.get("index") == 1 else None
        scripts.append(text)
    return scripts if any(script is not None for script in scripts) else None


def _joined(scripts):
    return scripts if isinstance(scripts, str) else " ".join(script.strip() for script in scripts)


def _owner(store, voice_id):
    """The store whose own choice ``store.load(voice_id)`` resolves to."""
    for candidate in (store, *store.parents):
        binding, marker = candidate._resolve_local(voice_id)
        if marker is not None:
            return None
        if binding is not None:
            return candidate
    return None


def clip_scripts(binding, folders):
    """``(scripts, restored)``: each clip's script (``None`` for a lost one; a one-clip sample: one), or ``(None, False)``.

    ``restored`` is false when the sample already holds its scripts as its text.
    """
    if binding.get("clips"):
        # Kept as its clips, each saved with the script it read (``reference_parts``).
        return voice_scripts(binding), False
    creation = binding.get("creation") or {}
    clips = creation.get("reference_clips") or []
    if (creation.get("sample_script") or {}).get("version") == VERSION:
        return ([clip["reference_text"] for clip in clips] if clips else [binding["reference_text"]]), False
    found = script_of(binding, folders)
    if found is None:
        return None, False
    scripts = [found] if isinstance(found, str) else found
    return scripts, None in scripts or _joined(scripts) != binding["reference_text"]


def saved_scripts(bundle, config, binding):
    """``clip_scripts`` of one sample, looking in the series' other books only when this one's folder lacks a script."""
    own = [(Path(config["render"]["work_dir"]) / "casting-candidates").resolve()]
    scripts, restored = clip_scripts(binding, own)
    if scripts is None or None in scripts:
        scripts, restored = clip_scripts(binding, _work_dirs(bundle, config))
    return scripts, restored


def _state(binding, folders, ruled):
    """What one saved sample needs: ``("ok",)``, ``("unknown",)``, ``("remake", word)`` or ``("fix", scripts, keep)``.

    ``keep``: the clips (0-based) whose script is known and says no word a
    person chose a reading for. A sample with no such clip is made again in cast.
    """
    from .samples import ruled_word_in
    scripts, restore_text = clip_scripts(binding, folders)
    if scripts is None:
        return ("unknown",)
    saying = [None if script is None else ruled_word_in(script, ruled) for script in scripts]
    keep = [index for index, script in enumerate(scripts) if script is not None and saying[index] is None]
    if not keep:
        word = next((word for word in saying if word), None)
        return ("remake", word) if word else ("unknown",)
    if restore_text or len(keep) < len(scripts):
        return ("fix", scripts, keep)
    return ("ok",)


def _restored(owner, voice_id, binding, scripts, *, basis=None, select=True, creation=None, keep=None):
    """The same recording saved again with its scripts as its text, selected (``select``); returns the candidate ID.

    A voice kept as its clips is saved again clip by clip, each with its own
    script; ``keep`` (0-based clip positions) leaves the others out. A voice of
    one recording keeps it, with its script (an older joined one: every clip's
    script, the words it says). ``basis="user"`` records a person's correction;
    ``creation`` replaces the record's own.
    """
    creation = creation if creation is not None else (binding.get("creation") or {})
    recording = stored_recording(binding)
    if len(recording) > 1:
        keep = list(range(len(recording))) if keep is None else list(keep)
        recording = [dict(recording[index], text=scripts[index]) for index in keep]
    else:
        recording = [dict(recording[0], text=_joined(scripts))]
    text = " ".join(clip["text"] for clip in recording)
    identity = {"sample_script": VERSION, "asset_hash": binding["asset_hash"], "text": text}
    if len(recording) > 1 or keep is not None:
        identity["clips"] = [clip["text"] for clip in recording]
    if basis is not None:
        identity["basis"] = basis
    candidate_id = digest(identity)[:32]
    existing = next((item for item in owner.list_candidates(voice_id) if item["candidate_id"] == candidate_id), None)
    if existing is None:
        metadata = _with_scripts(creation, binding, scripts, basis=basis)
        verification = deepcopy(binding.get("verification") or {})
        if keep is not None and metadata.get("reference_clips"):
            metadata["reference_clips"] = [metadata["reference_clips"][index] for index in keep
                                           if index < len(metadata["reference_clips"])]
            if isinstance(verification.get("clips"), list):
                verification["clips"] = [verification["clips"][index] for index in keep
                                         if index < len(verification["clips"])]
        if len(recording) == 1:
            metadata["reference_text"] = text
        else:
            metadata.pop("reference_text", None)
        if verification.get("basis") == "joined_verified_clips":
            verification["heard_text"] = verification.get("reference_text")
            verification["expected_text"] = verification["reference_text"] = text
        owner.publish_candidate(voice_id, deepcopy(binding.get("profile")), recording, None,
                                deepcopy(binding["created_with"]), verification, metadata,
                                candidate_id=candidate_id)
    if select:
        owner.select_candidate(voice_id, candidate_id, expected_asset_hash=binding["asset_hash"])
    return candidate_id


def _with_scripts(creation, binding, scripts, *, basis=None):
    """``creation`` with each known clip's script as its text, the heard words kept beside it.

    The heard words are the recognizer's, kept from the first repair: a later
    correction replaces only the text.
    """
    metadata = deepcopy(creation)
    earlier = creation.get("sample_script") or {}
    metadata["sample_script"] = {
        "version": VERSION, "heard_text": earlier.get("heard_text", " ".join(voice_scripts(binding))),
        "from_candidate_id": binding.get("candidate_id"), "from_asset_hash": binding["asset_hash"]}
    if basis is not None:
        metadata["sample_script"]["basis"] = basis
    if creation.get("reference_clips"):
        metadata["reference_clips"] = [
            dict(clip, reference_text=script, heard_text=clip.get("heard_text", clip.get("reference_text")))
            if script is not None else dict(clip)
            for clip, script in zip(creation["reference_clips"], scripts)]
    return metadata


def _trimmed(owner, voice_id, binding, scripts, keep, *, basis=None):
    """The voice saved again with only the clips in ``keep`` (each its own file, with its script), selected.

    Returns ``(candidate, problem)``. A voice whose clips are not kept as separate files cannot leave one out.
    """
    if clip_files(binding) < 2:
        return None, "its clips are not kept as separate files"
    try:
        candidate_id = _restored(owner, voice_id, binding, scripts, basis=basis, keep=keep)
    except (OSError, ValueError) as exc:
        return None, str(exc)
    return owner.load_candidate(voice_id, candidate_id), None


# A person's review (cast T) -------------------------------------------------------------------------


_AS_SAVED = object()


def _joined_unrecorded(binding, scripts):
    """Whether this is several clips joined in one recording with a script lost: its words are given clip by clip.

    One whose clips cannot be told apart is given as the one recording it is.
    """
    from .clip_split import separable
    return scripts is not _AS_SAVED and (scripts is None or None in scripts) and separable(binding)


def clips_of(binding, scripts=_AS_SAVED):
    """What a saved sample is sent to Drama 3 with, clip by clip: ``[{"index", "text", "heard", "source", "recorded"}]``.

    ``scripts`` (``saved_scripts``): each clip's known script. A clip with none has
    ``recorded`` false and starts from what the recognizer heard, for a person to
    correct and confirm; an older recording that joined several clips is then
    given clip by clip, since saving keeps them apart (``clip_split``).

    One entry per clip file (``reference_parts``): a voice of one recording is
    one clip, even an older one joined from several. ``heard`` is what the
    recognizer heard when the sample was first repaired (``None`` when not
    recorded or the same).
    """
    creation = binding.get("creation") or {}
    recorded = creation.get("reference_clips") or []
    if _joined_unrecorded(binding, scripts):
        known = scripts or [None] * len(recorded)
        return [{"index": number, "text": " ".join((script or clip.get("reference_text") or "").split()), "heard": None,
                 "source": clip.get("sample_source"), "recorded": script is not None}
                for number, (clip, script) in enumerate(zip(recorded, known), 1)]
    if scripts is not _AS_SAVED and (scripts is None or None in scripts):
        return [dict(clip, recorded=False) for clip in clips_of(binding)]
    heard = (creation.get("sample_script") or {}).get("heard_text")
    if not binding.get("clips"):
        text = binding["reference_text"]
        return [{"index": 1, "text": text, "heard": heard if heard and heard != text else None,
                 "source": creation.get("sample_source"), "recorded": True}]
    result = []
    for number, text in enumerate(voice_scripts(binding)):
        clip = recorded[number] if number < len(recorded) else {}
        result.append({"index": number + 1, "text": text,
                       "heard": clip.get("heard_text") if clip.get("heard_text") not in (None, text) else None,
                       "source": clip.get("sample_source"), "recorded": True})
    return result


def clip_audio(binding, position, directory=None, voice_id=None, scripts=_AS_SAVED):
    """One clip's own file (0-based ``position``) of a saved sample, for listening (a joined one's is cut out)."""
    if _joined_unrecorded(binding, scripts):
        from .clip_split import clip_preview
        return clip_preview(binding, position, directory, voice_id)
    return voice_clips(binding)[position]["reference_audio"]


def corrected(owner, voice_id, binding, texts, *, ruled=(), source=None, scripts=_AS_SAVED):
    """Save a person's correction of the words a saved sample says; returns the new candidate ID.

    ``texts``: one per clip, ``""`` leaves that clip out (the rest joined
    again). The recording is unchanged otherwise; the old candidate stays
    among the takes. A text saying a word a person chose a reading for is
    refused: the clip would teach the voice another way to say it.
    ``source``: the unshifted recording a pitch-shifted sample was made from
    (a candidate of ``owner``), corrected too, so shifting it again keeps the words.
    ``scripts`` (``saved_scripts``): where a clip has none, saving also confirms words
    left as the recognizer heard them, and joined clips are kept apart from then on.
    """
    from .samples import ruled_word_in
    clips = clips_of(binding, scripts)
    unrecorded = not all(clip["recorded"] for clip in clips)
    if len(texts) != len(clips):
        raise ValueError("Give one text per clip")
    texts = [" ".join(text.split()) for text in texts]
    if not any(texts):
        raise ValueError("Every clip is left out: keep at least one, or make the voice again (g)")
    for number, text in enumerate(texts, 1):
        word = ruled_word_in(text, ruled)
        if word:
            raise ValueError(f"{'Clip ' + str(number) if len(clips) > 1 else 'The sample'} says {word!r}, a word "
                             "whose reading you chose: the voice would learn its own way of saying it. "
                             + ("Leave that clip out (empty text), or make the voice again (g)" if len(clips) > 1
                                else "Make the voice again (g)"))
    if texts == [clip["text"] for clip in clips] and not unrecorded:
        raise ValueError("Nothing changed")
    if _joined_unrecorded(binding, scripts):
        from .clip_split import split_voice
        candidate, problem = split_voice(owner, voice_id, binding, [text or None for text in texts], basis="user")
        if candidate is None:
            raise ValueError(f"Its clips could not be kept with these words: {problem}")
        return candidate["candidate_id"]
    shift = (binding.get("creation") or {}).get("pitch_shift")
    keep = [index for index, text in enumerate(texts) if text]
    trimmed = len(keep) < len(texts)
    if trimmed and clip_files(binding) < 2:
        raise ValueError("Its clips are not kept as separate files, so none can be left out: make the voice "
                         "again (g)")
    creation = None
    if isinstance(shift, dict) and source is not None and len(clips_of(source)) == len(texts):
        # The unshifted recording keeps the same clips and words, so shifting it again keeps them.
        unshifted = _restored(owner, voice_id, source, texts, basis="user", select=False,
                              keep=keep if trimmed and clip_files(source) > 1 else None)
        creation = deepcopy(binding.get("creation") or {})
        creation["pitch_shift"]["source"] = dict(creation["pitch_shift"]["source"], candidate_id=unshifted)
    elif isinstance(shift, dict) and trimmed:
        raise ValueError("Its recording is pitch-shifted and the recording it was shifted from is not this "
                         "book's, so no clip can be left out here: set its pitch back to 0 (E), leave the clip "
                         "out, then shift it again")
    return _restored(owner, voice_id, binding, [text or None for text in texts] if trimmed else texts,
                     basis="user", creation=creation, keep=keep if trimmed else None)


def problems(bundle, config, store, voice_ids):
    """``{voice_id: reason}`` for every listed voice whose sample may not be sent to Drama 3 (read only)."""
    from .samples import ruled_words
    folders, ruled = _work_dirs(bundle, config), ruled_words(bundle)
    found = {}
    for voice_id in dict.fromkeys(store.canonical_id(voice_id) for voice_id in voice_ids):
        binding = store.load(voice_id)
        if binding is None:
            continue
        state = _state(binding, folders, ruled)
        if state[0] == "unknown":
            found[voice_id] = "its sample has no record of the words it read (T in cast adds them)"
        elif state[0] == "remake":
            found[voice_id] = f"every clip of its sample says {state[1]!r}, a word with a chosen reading"
        elif state[0] == "fix":
            found[voice_id] = ("a clip of its sample says a word with a chosen reading or has lost its script"
                               if len(state[2]) < len(state[1]) else
                               "its sample still holds the recognizer's transcript")
    return found


def review_book(bundle, config, *, store=None, notify=print):
    """Make every chosen voice's sample safe to send to Drama 3, model-free.

    A sample holding the recognizer's transcript is saved again with its
    scripts; a sample's clips that say a word a person chose a reading
    for are left out (the rest kept as they are); a sample all
    of whose clips say one, or whose scripts are lost, is set aside to be made
    again in cast. Each voice is fixed in the book that chose it, under that
    book's voice lock. A voice saved joined is kept as its clips first
    (``clip_split``). Returns ``{"restored", "trimmed", "remake", "unknown",
    "split", "left"}`` (voice IDs).
    """
    from .book_context import voice_store
    from .reference_levels import _voices_in_book
    from .samples import ruled_words
    done = {"restored": [], "trimmed": [], "remake": [], "unknown": []}
    if not isinstance(bundle, dict) or not isinstance(bundle.get("cast"), dict):
        return done
    store = store if store is not None else voice_store(bundle, config)
    # A voice saved as several clips joined in one recording is first kept as its clip files, each with
    # the script it read, so a clip can be left out below without touching the others.
    from .clip_split import review_book as keep_clips_apart
    done.update(keep_clips_apart(bundle, config, store=store, notify=notify))
    folders, ruled = _work_dirs(bundle, config), ruled_words(bundle)
    wanted = {}
    for voice_id in dict.fromkeys(store.canonical_id(voice_id) for voice_id in _voices_in_book(bundle)):
        binding = store.load(voice_id)
        owner = _owner(store, voice_id) if binding is not None else None
        if owner is None or _state(binding, folders, ruled)[0] == "ok":
            continue
        wanted.setdefault(id(owner), (owner, []))[1].append(voice_id)
    from .workflow import voice_owner
    for owner, voice_ids in wanted.values():
        try:
            lock = owner.lock()
        except FileExistsError:
            notify("Voice samples: the voices are in use (casting or a render), so their samples are "
                   "checked next time.")
            continue
        try:
            for voice_id in voice_ids:
                binding = owner.load(voice_id)
                state = _state(binding, folders, ruled)
                name = voice_owner(bundle, voice_id)
                if state[0] == "unknown":
                    done["unknown"].append(voice_id)
                    notify(f"Voice samples: {name}'s sample has no record of the words it read, which its lines "
                           "need before they are rendered: in cast, add them with T (it starts from what the "
                           "recognizer heard) or make the voice again.")
                    continue
                if state[0] == "remake":
                    owner.invalidate(voice_id)
                    done["remake"].append(voice_id)
                    notify(f"Voice samples: {name}'s sample says {state[1]!r} in every clip, a word whose "
                           "reading you chose, so the voice would learn another way to say it; make it "
                           "again in cast.")
                    continue
                if len(state[2]) == len(state[1]):
                    try:
                        _restored(owner, voice_id, binding, state[1])
                    except ValueError as exc:
                        done["unknown"].append(voice_id)
                        notify(f"Voice samples: {name}'s sample could not be saved with its script: {exc}")
                        continue
                    done["restored"].append(voice_id)
                    continue
                candidate, problem = _trimmed(owner, voice_id, binding, state[1], state[2])
                if candidate is None:
                    owner.invalidate(voice_id)
                    done["remake"].append(voice_id)
                    notify(f"Voice samples: {name}'s sample has clips that say a word whose reading you chose "
                           f"or whose script is lost, and they could not be left out ({problem}); make it "
                           "again in cast.")
                    continue
                done["trimmed"].append(voice_id)
                notify(f"Voice samples: {name}'s sample keeps its {len(state[2])} clip(s) with a known script "
                       f"and no word whose reading you chose ({len(state[1]) - len(state[2])} left out).")
        finally:
            lock.rmdir()
    if done["restored"]:
        notify(f"Voice samples: {len(done['restored'])} sample(s) now carry the words they read in place of "
               "the recognizer's transcript; their lines are rendered again.")
    return done
