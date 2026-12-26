"""Keep the clips of a voice saved before clips were kept apart as separate files.

Until 2026-12-21 a voice recorded as several clips was saved as one recording:
its clips joined by exact digital silence (``creation.reference_clip_pause_seconds``,
0.5 s), its record listing each clip's script (``creation.reference_clips``).
A voice's clips are now always separate files (``reference_parts``), so
``review_book`` (run model-free by ``cast`` and before every render) saves each
chosen joined voice again as its clips, under the voice lock of the book that
chose it:

- a joined recording is cut at its joining pauses (runs of zero samples at
  least the pause long, never at its ends): exactly the clips it joined, each
  with the script it read (``sample_scripts.clip_scripts``: never the
  recognizer's transcript; a clip whose script is lost is left out). The new
  record says what it was cut from (``creation.split_from`` with ``exact``), so
  the takes rendered from those same clips since rendering began sending them
  apart keep their identity (``reference_parts.identity``);
- a pitch-shifted recording (cast ``P``) has no exact silence left, so its own
  unshifted recording is cut first (saved as a take beside it, its pitch shift's
  source from then on) and the shifted recording is cut where that one was:
  shifting keeps every sample in place (``pitch_shift``), so these are its
  clips, shifted. Its takes render again, since its lines were sent one joined
  recording;
- a voice whose recording does not show its clips (a lost script, pauses that
  do not count its clips, a shifted voice whose unshifted recording is another
  book's or gone) is left as the one recording it is: it is shown and sent as
  one clip, and said so here.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import uuid
import wave

from .reference_parts import clip_count as reference_clip_count, identity

VERSION = 1
PAUSE_SECONDS = 0.5  # what every join used (``reference_clips.PAUSE_SECONDS``)


def joined_count(binding):
    """How many clips a saved voice joined in its one recording (0 when it is not such a voice)."""
    if binding.get("clips") or binding.get("kind", "reference") != "reference":
        return 0
    count = len((binding.get("creation") or {}).get("reference_clips") or [])
    return count if count >= 2 else 0


def cut_points(samples, count, pause_samples):
    """``[(start, end)]`` of ``count`` clips joined by runs of at least ``pause_samples`` zero samples."""
    import numpy as np
    zero = np.concatenate(([False], np.asarray(samples) == 0, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(zero))
    gaps = [(int(start), int(end)) for start, end in zip(edges[0::2], edges[1::2])
            if end - start >= pause_samples and start > 0 and end < len(samples)]
    if len(gaps) != count - 1:
        raise ValueError(f"its recording should join {count} clips with silence, but {len(gaps)} joining "
                         "pause(s) were found")
    bounds = [0, *[edge for gap in gaps for edge in gap], len(samples)]
    return [(bounds[2 * index], bounds[2 * index + 1]) for index in range(count)]


def _read(path):
    import numpy as np
    from .stored_audio import open_wave
    with open_wave(path) as source:  # kept as FLAC, or an older store's WAV
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError("only 16-bit mono recordings can be cut into their clips")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2"), source.getframerate()


def _bounds(binding, count):
    samples, rate = _read(binding["reference_audio"])
    pause = float((binding.get("creation") or {}).get("reference_clip_pause_seconds", PAUSE_SECONDS))
    return samples, rate, cut_points(samples, count, round(rate * pause))


def _write(folder, voice_id, label, samples, rate, bounds, texts):
    from .audio_naming import descriptive_audio_filename
    recording = []
    for number, ((start, end), text) in enumerate(zip(bounds, texts), 1):
        path = Path(folder) / descriptive_audio_filename(f"{label}-clip-{number}-of-{len(texts)}", voice_id,
                                                         suffix=".wav")
        with wave.open(str(path), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(rate)
            target.writeframes(samples[start:end].tobytes())
        recording.append({"audio": path, "text": text})
    return recording


def _creation(binding, scripts, keep, *, exact, bounds, basis=None):
    """The record of the clips in ``keep`` (0-based) cut at ``bounds``, each with its script."""
    from .sample_scripts import _with_scripts
    creation = _with_scripts(binding.get("creation") or {}, binding, scripts, basis=basis)
    creation["reference_clips"] = [creation["reference_clips"][index] for index in keep]
    if len(keep) == 1:
        creation["reference_text"] = scripts[keep[0]]  # its one recording (where it came from stays listed)
    else:
        creation.pop("reference_text", None)  # each clip carries its own script
    creation["split_from"] = {
        "version": VERSION, "candidate_id": binding.get("candidate_id"), "asset_hash": binding["asset_hash"],
        "reference_sha256": binding["reference_sha256"], "reference_text": binding["reference_text"],
        "exact": exact and len(keep) == len(scripts), "bounds": [list(pair) for pair in bounds],
        "kept_clips": [index + 1 for index in keep],
        "split_at": datetime.now(timezone.utc).isoformat()}
    return creation


def _publish(store, voice_id, binding, recording, creation, keep):
    verification = deepcopy(binding["verification"])
    if isinstance(verification.get("clips"), list) and len(verification["clips"]) == joined_count(binding):
        verification["clips"] = [verification["clips"][index] for index in keep]
    return store.publish_candidate(voice_id, deepcopy(binding.get("profile")), recording, None,
                                   deepcopy(binding["created_with"]), verification, creation,
                                   candidate_id=uuid.uuid4().hex)


def _audit(store, voice_id, candidate, previous):
    from .common import write_json
    write_json(store.directory / "casting-acceptance" / (uuid.uuid4().hex + ".json"), {
        "format": "audiobook-casting-acceptance", "version": 1, "series_id": store.series_id,
        "voice_id": voice_id, "candidate_id": candidate["candidate_id"], "asset_hash": candidate["asset_hash"],
        "previous_asset_hash": previous["asset_hash"], "basis": "clip_split",
        "created_at": datetime.now(timezone.utc).isoformat(), "report": candidate["verification"]})


def separable(binding):
    """Whether this joined recording shows its clips (its silence is exact, so not once pitch-shifted)."""
    count = joined_count(binding)
    if not count or isinstance((binding.get("creation") or {}).get("pitch_shift"), dict):
        return False
    try:
        _bounds(binding, count)
    except (OSError, EOFError, ValueError, wave.Error):
        return False
    return True


def clip_preview(binding, position, directory, voice_id):
    """One clip (0-based) of a joined recording as its own file, for listening before it is kept apart."""
    from .audio_naming import descriptive_audio_filename
    from .stored_audio import audio_present, store
    count = joined_count(binding)
    target = Path(directory) / descriptive_audio_filename(
        f"sample-clip-{position + 1}-of-{count}-preview", voice_id, binding["asset_hash"][:12], suffix=".wav")
    if not audio_present(target):
        samples, rate, bounds = _bounds(binding, count)
        Path(directory).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".clip-preview-", dir=directory) as temporary:
            (part,) = _write(temporary, voice_id, "preview", samples, rate, [bounds[position]], [""])
            Path(part["audio"]).replace(target)
        store(target)  # kept as its exact FLAC
    return str(target)


def split_voice(store, voice_id, binding, scripts, *, basis=None):
    """Save ``binding`` (the chosen joined voice of ``store``) again as its clips and choose it.

    ``scripts``: the script each clip read, ``None`` for a lost one (that clip
    is left out); ``basis="user"``: a person gave them. Returns
    ``(candidate, None)``, or ``(None, reason)`` when its clips cannot be told
    apart. The caller holds ``store``'s lock.
    """
    count = joined_count(binding)
    if not count:
        return None, "it is not a joined recording"
    if scripts is None or len(scripts) != count or not any(scripts):
        return None, "the words its clips read are not recorded"
    keep = [index for index, script in enumerate(scripts) if script]
    shift = (binding.get("creation") or {}).get("pitch_shift")
    try:
        with tempfile.TemporaryDirectory(prefix=".clip-split-", dir=store.directory) as temporary:
            if not isinstance(shift, dict):
                samples, rate, bounds = _bounds(binding, count)
                recording = _write(temporary, voice_id, "reference", samples, rate, [bounds[i] for i in keep],
                                   [scripts[i] for i in keep])
                candidate = _publish(store, voice_id, binding, recording,
                                     _creation(binding, scripts, keep, exact=True, bounds=bounds, basis=basis), keep)
            else:
                candidate = _split_shifted(store, voice_id, binding, scripts, keep, shift, temporary, basis=basis)
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        return None, str(exc)
    _audit(store, voice_id, candidate, binding)
    store.select_candidate(voice_id, candidate["candidate_id"], expected_asset_hash=binding["asset_hash"])
    return candidate, None


def _split_shifted(store, voice_id, binding, scripts, keep, shift, temporary, *, basis=None):
    """A pitch-shifted joined voice: its unshifted recording cut at its pauses, then the shifted one where it was."""
    from .reference_parts import recording_sha256
    source_ref = shift.get("source") or {}
    if source_ref.get("inherited") or not source_ref.get("candidate_id"):
        raise ValueError("it is pitch-shifted from an earlier book's recording, which that book's cast or render "
                         "keeps as its clips")
    source = store.load_candidate(voice_id, source_ref["candidate_id"])
    if source is None:
        raise ValueError("the recording it was pitch-shifted from is gone")
    if source.get("clips"):
        raise ValueError("the recording it was pitch-shifted from is already kept as its clips; shift it again "
                         "in cast (P)")
    if joined_count(source) != len(scripts):
        raise ValueError("the recording it was pitch-shifted from does not hold the same clips")
    unshifted, rate, bounds = _bounds(source, len(scripts))
    kept_bounds, kept_scripts = [bounds[index] for index in keep], [scripts[index] for index in keep]
    shifted, shifted_rate = _read(binding["reference_audio"])
    if len(shifted) != len(unshifted) or shifted_rate != rate:
        raise ValueError("its shifted recording is not as long as the recording it was shifted from")
    folder = Path(temporary)
    (folder / "unshifted").mkdir()
    (folder / "shifted").mkdir()
    # The same clips, unshifted, with the same scripts.
    split_source = _publish(store, voice_id, source,
                            _write(folder / "unshifted", voice_id, "reference", unshifted, rate, kept_bounds,
                                   kept_scripts),
                            _creation(source, scripts, keep, exact=True, bounds=bounds, basis=basis), keep)
    creation = _creation(binding, scripts, keep, exact=False, bounds=bounds, basis=basis)
    creation["pitch_shift"] = dict(deepcopy(shift), source={
        "candidate_id": split_source["candidate_id"], "inherited": False,
        "asset_hash": split_source["asset_hash"], "reference_sha256": recording_sha256(split_source)})
    return _publish(store, voice_id, binding,
                    _write(folder / "shifted", voice_id, "reference-pitch-shifted", shifted, rate, kept_bounds,
                           kept_scripts),
                    creation, keep)


def _sent_before(binding):
    """The recording part of the identity takes of ``binding`` were made under: cut at its pauses and sent as
    its clips with their recorded texts (2026-12-20 to 21), else sent joined."""
    from .speech_identity import _text
    sent = {"reference_sha256": binding["reference_sha256"],
            "reference_text": _text(binding.get("reference_text"), "reference_text")}
    texts = [" ".join(str((clip or {}).get("reference_text") or "").split())
             for clip in (binding.get("creation") or {}).get("reference_clips") or []]
    # A pitch-shifted recording could not be cut (its silence is not exact), so it was only ever sent joined.
    if len(texts) >= 2 and all(texts) and not isinstance((binding.get("creation") or {}).get("pitch_shift"), dict):
        sent["sent_as_clips"] = {"version": VERSION, "scripts": texts}
    return sent


def review_book(bundle, config, *, store=None, notify=print):
    """Keep every chosen joined voice the book speaks with as separate clip files.

    Each voice is changed in the book that chose it, under that book's voice
    lock; nothing is written when no chosen voice is joined. Returns
    ``{"split": [...], "left": [...]}`` (voice IDs).
    """
    done = {"split": [], "left": []}
    if not isinstance(bundle, dict) or not isinstance(bundle.get("cast"), dict):
        return done
    from .book_context import voice_store
    from .reference_levels import _owner as owner_name, _voices_in_book
    from .sample_scripts import _owner, _work_dirs, clip_scripts
    store = store if store is not None else voice_store(bundle, config)
    try:
        folders = _work_dirs(bundle, config)
    except (KeyError, TypeError):
        folders = []  # no casting folders: only scripts the records hold
    wanted = {}
    for voice_id in dict.fromkeys(store.canonical_id(voice_id) for voice_id in _voices_in_book(bundle)):
        try:
            binding = store.load(voice_id)
        except (OSError, ValueError):
            continue  # an unreadable voice is reported where it is used
        if binding is None or not joined_count(binding):
            continue
        owner = _owner(store, voice_id)
        if owner is not None:
            wanted.setdefault(id(owner), (owner, []))[1].append(voice_id)
    for owner, voice_ids in wanted.values():
        try:
            lock = owner.lock()
        except FileExistsError:
            notify("Voice clips: the voices are in use (casting or a render), so voices saved as one joined "
                   "recording are kept as their clips next time; until then each is sent as one recording.")
            continue
        try:
            for voice_id in voice_ids:
                binding = owner.load(voice_id)
                count = joined_count(binding) if binding is not None else 0
                if not count:
                    continue
                scripts, _restored = clip_scripts(binding, folders)
                candidate, problem = split_voice(owner, voice_id, binding, scripts)
                name = owner_name(bundle, voice_id)
                if candidate is None:
                    done["left"].append(voice_id)
                    notify(f"Voice clips: {name}'s {count} clips were saved joined as one recording and could "
                           f"not be told apart ({problem}); it is used as one recording, one clip. In cast, add "
                           "its words with T, or make it again.")
                    continue
                done["split"].append(voice_id)
                kept = reference_clip_count(candidate)
                # Its takes render again unless they were made from these same clips with these same words.
                before = _sent_before(binding)
                why = ("" if identity(candidate) == before else
                       "; its lines render again with them, since they were sent the joined recording"
                       if "sent_as_clips" not in before or kept == 1 else
                       "; its lines render again with them, since its clips were sent with other words "
                       "than the scripts they read")
                notify(f"Voice clips: {name}'s recording, saved as {count} clips joined, is now kept as "
                       + (f"{kept} separate clip files" if kept > 1 else "one clip")
                       + (f" ({count - kept} left out: there is no record of the words read there. To use all {count}, "
                          "accept its older take in cast, then add the words with T)" if kept < count else "")
                       + why + ".")
        finally:
            lock.rmdir()
    return done
