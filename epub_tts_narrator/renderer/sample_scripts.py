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
import wave

from .common import digest, read_json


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
    creation = binding.get("creation") or {}
    clips = creation.get("reference_clips") or []
    if (creation.get("sample_script") or {}).get("version") == VERSION:
        return ([clip["reference_text"] for clip in clips] if clips else [binding["reference_text"]]), False
    found = script_of(binding, folders)
    if found is None:
        return None, False
    scripts = [found] if isinstance(found, str) else found
    return scripts, None in scripts or _joined(scripts) != binding["reference_text"]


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


def _restored(owner, voice_id, binding, scripts, *, basis=None, select=True, creation=None):
    """The same recording saved again with its scripts as its text, selected (``select``); returns the candidate ID.

    ``basis="user"`` records a person's correction; ``creation`` replaces the record's own.
    """
    creation = creation if creation is not None else (binding.get("creation") or {})
    text = _joined(scripts)
    identity = {"sample_script": VERSION, "asset_hash": binding["asset_hash"], "text": text}
    if basis is not None:
        identity["basis"] = basis
    candidate_id = digest(identity)[:32]
    existing = next((item for item in owner.list_candidates(voice_id) if item["candidate_id"] == candidate_id), None)
    if existing is None:
        metadata = _with_scripts(creation, binding, scripts, basis=basis)
        metadata["reference_text"] = text
        verification = deepcopy(binding.get("verification") or {})
        if verification.get("basis") == "joined_verified_clips":
            verification["heard_text"] = verification.get("reference_text")
            verification["expected_text"] = verification["reference_text"] = text
        owner.publish_candidate(voice_id, deepcopy(binding.get("profile")), binding["reference_audio"], text,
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
        "version": VERSION, "heard_text": earlier.get("heard_text", binding["reference_text"]),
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
    """The recording joined again from the clips in ``keep`` with their scripts (``reference_levels``), selected."""
    from .reference_levels import _repaired, check_binding, matched_gains
    scripted = dict(binding, creation=_with_scripts(binding.get("creation") or {}, binding, scripts, basis=basis))
    try:
        found = check_binding(scripted)
        if not found["split"]:
            return None, "its clips could not be told apart in the recording"
        measured = [found["clips"][index] for index in keep]
        gains = (matched_gains([item["speech_dbfs"] for item in measured]) if all(measured)
                 else [0.0] * len(keep))
        return _repaired(owner, voice_id, scripted, found, {"keep": keep, "gains": gains})
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        return None, str(exc)


# A person's review (cast T) -------------------------------------------------------------------------


def clips_of(binding):
    """What a saved sample is sent to Drama 3 with, clip by clip: ``[{"index", "text", "heard", "source"}]``.

    ``heard`` is what the recognizer heard when the sample was first repaired
    (``None`` when not recorded or the same); a one-clip sample is one clip.
    """
    creation = binding.get("creation") or {}
    clips = creation.get("reference_clips") or []
    heard = (creation.get("sample_script") or {}).get("heard_text")
    if not clips:
        return [{"index": 1, "text": binding["reference_text"],
                 "heard": heard if heard and heard != binding["reference_text"] else None,
                 "source": creation.get("sample_source")}]
    return [{"index": clip.get("index", number + 1), "text": clip.get("reference_text") or "",
             "heard": (clip.get("heard_text") if clip.get("heard_text") not in (None, clip.get("reference_text"))
                       else None),
             "source": clip.get("sample_source")}
            for number, clip in enumerate(clips)]


def clip_audio(binding, position, directory, voice_id):
    """A listening copy of one clip (0-based ``position``) of a saved sample, kept as FLAC under ``directory``."""
    from .audio_naming import descriptive_audio_filename
    from .reference_levels import check_binding, read_samples, write_wav
    from .stored_audio import audio_present, materialize, store_quietly
    clips = (binding.get("creation") or {}).get("reference_clips") or []
    if len(clips) <= 1:
        return binding["reference_audio"]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / descriptive_audio_filename("sample-clip", voice_id, f"{binding['asset_hash'][:12]}-{position + 1}",
                                                    suffix=".wav")
    if audio_present(target):
        return target
    import tempfile
    with tempfile.TemporaryDirectory(prefix=".sample-clip-", dir=directory) as temporary:
        with materialize(binding["reference_audio"], directory=Path(temporary)) as recording:
            found = check_binding(dict(binding, reference_audio=recording))
            if not found["split"]:
                raise ValueError("Its clips cannot be told apart in the recording; play the whole sample")
            samples, rate = read_samples(recording)
            start, end = found["ranges"][position]
            partial = Path(temporary) / target.name
            write_wav(partial, samples[start:end], rate)
            partial.replace(target)
    store_quietly(target)
    return target


def corrected(owner, voice_id, binding, texts, *, ruled=(), source=None):
    """Save a person's correction of the words a saved sample says; returns the new candidate ID.

    ``texts``: one per clip, ``""`` leaves that clip out (the rest joined
    again). The recording is unchanged otherwise; the old candidate stays
    among the takes. A text saying a word a person chose a reading for is
    refused: the clip would teach the voice another way to say it.
    ``source``: the unshifted recording a pitch-shifted sample was made from
    (a candidate of ``owner``), corrected too, so shifting it again keeps the words.
    """
    from .samples import ruled_word_in
    clips = clips_of(binding)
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
    if texts == [clip["text"] for clip in clips]:
        raise ValueError("Nothing changed")
    shift = (binding.get("creation") or {}).get("pitch_shift")
    keep = [index for index, text in enumerate(texts) if text]
    if len(keep) < len(texts):
        if isinstance(shift, dict):
            raise ValueError("Its recording is pitch-shifted, so no clip can be left out here: set its pitch back "
                             "to 0 (E), leave the clip out, then shift it again")
        candidate, problem = _trimmed(owner, voice_id, binding, [text or None for text in texts], keep,
                                      basis="user")
        if candidate is None:
            raise ValueError(f"The clips could not be joined without it: {problem}")
        return candidate["candidate_id"]
    creation = None
    if isinstance(shift, dict) and source is not None and len(clips_of(source)) == len(texts):
        unshifted = _restored(owner, voice_id, source, texts, basis="user", select=False)
        creation = deepcopy(binding.get("creation") or {})
        creation["pitch_shift"]["source"] = dict(creation["pitch_shift"]["source"], candidate_id=unshifted)
    return _restored(owner, voice_id, binding, texts, basis="user", creation=creation)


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
            found[voice_id] = "its sample has no record of the words it read"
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
    scripts; a joined sample's clips that say a word a person chose a reading
    for are left out (the rest joined again at matched levels); a sample all
    of whose clips say one, or whose scripts are lost, is set aside to be made
    again in cast. Each voice is fixed in the book that chose it, under that
    book's voice lock. Returns ``{"restored", "trimmed", "remake", "unknown"}`` (voice IDs).
    """
    from .book_context import voice_store
    from .reference_levels import _voices_in_book
    from .samples import ruled_words
    done = {"restored": [], "trimmed": [], "remake": [], "unknown": []}
    if not isinstance(bundle, dict) or not isinstance(bundle.get("cast"), dict):
        return done
    store = store if store is not None else voice_store(bundle, config)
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
                    notify(f"Voice samples: {name}'s sample has no record of the words it read; make it "
                           "again in cast before its lines are rendered.")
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
                notify(f"Voice samples: {name}'s sample was joined again from its {len(state[2])} clip(s) "
                       f"with a known script and no word whose reading you chose ({len(state[1]) - len(state[2])} "
                       "left out).")
        finally:
            lock.rmdir()
    if done["restored"]:
        notify(f"Voice samples: {len(done['restored'])} sample(s) now carry the words they read in place of "
               "the recognizer's transcript; their lines are rendered again.")
    return done
