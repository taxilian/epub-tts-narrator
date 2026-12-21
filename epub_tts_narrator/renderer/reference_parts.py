"""A voice recorded from several clips is sent to Drama 3 as those clips, each its own reference.

Designed voices keep up to three clips joined into one recording with
exact digital silence between them (``reference_clips.join_wavs``). Drama 3
was trained both on joined clips and on separate ``[Reference N]`` blocks for
one speaker (its report, Appendix A); a listening test (2026-12-20, Teemo,
``scripts/accent_experiment.py`` and ``scripts/stream_experiment.py``) kept
the voice's accent no worse with separate blocks, often better, so every
request sends such a voice's clips separately, in order, all with the
voice's speaker tag.

Only the joined recording is kept by the voice store. The clips are cut back
out of it at its joining pauses (runs of zero samples at least the recorded
pause long), which gives exactly the level-matched clips the recording
joined, and each is sent with the script it read (its record's
``creation.reference_clips[].reference_text``). The cut clips are kept as
FLAC under the voice store's ``reference-clips`` folder, bound to the
recording's checksum, and cut again when the recording changes.

``sent_clips`` decides, from the record alone, whether a voice is sent as
clips; ``speech_identity.voice_conditioning_identity`` adds their words to a
take's identity, so a take made from the joined recording is never reused as
one made from the clips. A pitch-shifted copy (``pitch_shift``) is sent as
one recording: its silences are no longer exact. A remote chapter service
registers a voice as one recording (``chapter_jobs``), so it keeps sending
the joined recording.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import threading
import wave

from .audio_naming import descriptive_audio_filename
from .common import digest, read_json, write_json

VERSION = 1
FOLDER = "reference-clips"
_LOCK = threading.Lock()
_CUT = {}


def sent_clips(voice):
    """The scripts of the clips ``voice`` is sent as, in order, or None when it is sent as one recording."""
    if not isinstance(voice, Mapping) or voice.get("kind", "reference") != "reference" or voice.get("pitch_shift"):
        return None
    clips = (voice.get("creation") or {}).get("reference_clips") or []
    if len(clips) < 2:
        return None
    texts = [" ".join(str((clip or {}).get("reference_text") or "").split()) for clip in clips]
    if not all(texts):
        raise ValueError(f"Voice {voice.get('voice_id', '')} has a reference clip without its script; "
                         "review its clips in cast (T)")
    return texts


def cut_points(samples, count, pause_samples):
    """``[(start, end)]`` of ``count`` clips joined by runs of at least ``pause_samples`` zero samples."""
    import numpy as np
    zero = np.concatenate(([False], np.asarray(samples) == 0, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(zero))
    gaps = [(int(start), int(end)) for start, end in zip(edges[0::2], edges[1::2])
            if end - start >= pause_samples and start > 0 and end < len(samples)]
    if len(gaps) != count - 1:
        raise ValueError(f"the recording should join {count} clips with silence, but {len(gaps)} joining pauses "
                         "were found")
    bounds = [0, *[edge for gap in gaps for edge in gap], len(samples)]
    return [(bounds[2 * index], bounds[2 * index + 1]) for index in range(count)]


def _folder(voice):
    base = voice.get("voice_directory") or Path(voice["reference_audio"]).parent
    return Path(base) / FOLDER / digest({"reference_sha256": voice["reference_sha256"], "version": VERSION})[:24]


def _cut(voice, texts):
    import numpy as np
    from .stored_audio import audio_hash, audio_present, open_wave, store_quietly
    folder = _folder(voice)
    marker = folder / "clips.json"
    name = voice.get("voice_id") or "voice"
    files = [folder / descriptive_audio_filename(f"reference-clip-{number}-of-{len(texts)}", name, suffix=".wav")
             for number in range(1, len(texts) + 1)]
    if marker.is_file() and all(audio_present(path) for path in files):
        saved = read_json(marker)
        hashes = saved.get("clips_sha256") or []
        if (saved.get("reference_sha256") == voice["reference_sha256"] and len(hashes) == len(files)
                and all(audio_hash(path) == checksum for path, checksum in zip(files, hashes))):
            return list(zip(files, hashes))
    pause = float((voice.get("creation") or {}).get("reference_clip_pause_seconds", 0.5))
    with open_wave(voice["reference_audio"]) as source:  # a recording may be kept as FLAC
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError("only 16-bit mono recordings can be cut into their clips")
        rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    bounds = cut_points(samples, len(texts), round(rate * pause))
    folder.mkdir(parents=True, exist_ok=True)
    hashes = []
    for path, (start, end) in zip(files, bounds):
        partial = path.with_name(f".{path.stem}-in-progress.wav")
        with wave.open(str(partial), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(rate)
            target.writeframes(samples[start:end].tobytes())
        partial.replace(path)
        store_quietly(path)  # kept as its exact FLAC; engines read it through ``stored_audio``
        hashes.append(audio_hash(path))
    write_json(marker, {"reference_sha256": voice["reference_sha256"], "version": VERSION,
                        "clips_sha256": hashes, "bounds": [list(pair) for pair in bounds]})
    return list(zip(files, hashes))


def separate_references(voice):
    """The references ``voice`` is sent as: its clips in order (each a copy of the voice pointing at one
    clip, with that clip's script), or the voice itself when it is sent as one recording."""
    texts = sent_clips(voice)
    if texts is None:
        return [voice]
    key = (voice["reference_sha256"], str(voice["reference_audio"]))
    from .stored_audio import audio_present
    with _LOCK:
        if key not in _CUT or not all(audio_present(path) for path, _checksum in _CUT[key]):
            try:
                _CUT[key] = _cut(voice, texts)
            except (OSError, EOFError, ValueError, wave.Error) as exc:
                raise ValueError(f"Voice {voice.get('voice_id', '')}'s recording could not be cut into its "
                                 f"{len(texts)} clips ({exc}); make it again in cast") from None
        clips = _CUT[key]
    return [dict(voice, reference_audio=str(path.resolve()), reference_file=path.name, reference_text=text,
                 reference_sha256=checksum, reference_clip={"number": number, "of": len(texts)})
            for number, ((path, checksum), text) in enumerate(zip(clips, texts), 1)]


def expand(references):
    """Every reference of a request with each voice recorded from several clips replaced by its clips,
    in order, keeping its speaker."""
    result = []
    for reference in references:
        result += separate_references(reference)
    return result
