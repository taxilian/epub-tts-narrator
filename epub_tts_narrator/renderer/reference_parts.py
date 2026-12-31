"""A voice's reference clips: each kept as its own file and sent to Drama 3 as its own reference.

A designed voice may be recorded as up to three clips (``reference_clips``).
The voice store keeps every clip as a separate file with the script it read
(``voice.json`` ``clips``: ``[{"file", "sha256", "text"}]``); a voice of one
clip keeps its one recording (``reference_file``, ``reference_sha256``,
``reference_text``). Nothing is ever stored joined: what the cast tool says a
voice has is the files it has.

Drama 3 was trained both on joined clips and on separate ``[Reference N]``
blocks for one speaker (its report, Appendix A); a listening test (2026-12-20,
Teemo, ``scripts/accent_experiment.py`` and ``scripts/stream_experiment.py``)
kept the voice's accent no worse with separate blocks, often better, so every
request sends a voice's clips separately, in order, all with the voice's
speaker tag. A voice of one clip is sent as that one clip.

A loaded voice of several clips has ``clips``: ``[{"reference_audio",
"reference_file", "reference_sha256", "reference_text"}]`` and none of those
fields itself, so code that would read one file of it fails instead of
sending one clip of three. ``clips`` gives any voice's clips; ``recording_sha256``
identifies its whole recording (one file's checksum, or its clips' together).

Voices saved before clips were kept apart hold one joined file;
``clip_split`` keeps their clips as separate files (cast and render run it
first). Its records say what they were cut from (``creation.split_from``), and
a take made from those exact clips since rendering began sending them apart
keeps its identity (``identity``); a clone made from the joined recording was
made from this one (``same_recording``).
"""

from __future__ import annotations

from collections.abc import Mapping

from .common import digest

VERSION = 1
CLIP_FIELDS = ("reference_audio", "reference_file", "reference_sha256", "reference_text")


def clips(voice):
    """A loaded voice's clips in order, each ``{"reference_audio", "reference_file", "reference_sha256",
    "reference_text"}``: its stored clips, or its one recording."""
    if not isinstance(voice, Mapping):
        raise ValueError("A voice's clips need a saved voice")
    if voice.get("clips"):
        return [dict(clip) for clip in voice["clips"]]
    return [{key: voice.get(key) for key in CLIP_FIELDS}]


def clip_count(voice):
    """How many clip files a loaded voice has (1 for a voice of one recording)."""
    return len(clips(voice))


def scripts(voice):
    """The script of each of a voice's clips, in order."""
    return [" ".join(str(clip.get("reference_text") or "").split()) for clip in clips(voice)]


def recording_sha256(voice):
    """One checksum for a voice's whole recording: its one file's, or its clips' together, in order."""
    if voice.get("clips"):
        return digest({"clips": [clip["reference_sha256"] for clip in voice["clips"]]})
    return voice.get("reference_sha256", voice.get("reference_audio_sha256"))


def same_recording(voice, checksum):
    """True when ``checksum`` (a ``recording_sha256`` recorded earlier) names ``voice``'s recording: its own,
    the joined recording its clips were cut from exactly (``clip_split``), which held these same clips, or what it
    was before only its level changed (``reference_levels.level_recording``)."""
    if checksum is None:
        return False
    if checksum == recording_sha256(voice):
        return True
    creation = voice.get("creation") or {}
    level = creation.get("sample_level")
    if isinstance(level, Mapping) and checksum in (level.get("from") or ()):
        return True
    split = creation.get("split_from")
    return isinstance(split, Mapping) and bool(split.get("exact")) and split.get("reference_sha256") == checksum


def known_audio(voice):
    """The checksum of each clip file ``voice`` has or had before only its level changed: what finds the saved
    takes its clips came from."""
    level = (voice.get("creation") or {}).get("sample_level") or {}
    return {clip["reference_sha256"] for clip in clips(voice)} | set(level.get("clips") or ())


def alike(one, other):
    """True when two loaded voices have one recording, whichever of them had its level changed."""
    return same_recording(one, recording_sha256(other)) or same_recording(other, recording_sha256(one))


def stored_recording(voice):
    """A loaded voice's clips as the voice store saves them again: ``[{"audio", "text"}]`` (one for one recording)."""
    return [{"audio": clip["reference_audio"], "text": clip["reference_text"]} for clip in clips(voice)]


def separate_references(voice):
    """The references ``voice`` is sent as: one per clip, each a copy of the voice pointing at that clip
    with its script, or the voice itself when it has one recording."""
    if not isinstance(voice, Mapping) or not voice.get("clips"):
        return [voice]
    stored = clips(voice)
    base = {key: value for key, value in voice.items() if key != "clips"}
    return [dict(base, **clip, reference_clip={"number": number, "of": len(stored)})
            for number, clip in enumerate(stored, 1)]


def expand(references):
    """Every reference of a request with each voice of several clips replaced by its clips, in order,
    keeping its speaker."""
    result = []
    for reference in references:
        result += separate_references(reference)
    return result


def identity(voice):
    """The part of a take's identity naming the recording it was made from (no file access)."""
    import re
    from .speech_identity import _text

    def checksum(value):
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("Speech identity requires the reference audio checksum")
        return value
    if not voice.get("clips"):
        return {"reference_sha256": checksum(voice.get("reference_sha256", voice.get("reference_audio_sha256"))),
                "reference_text": _text(voice.get("reference_text"), "reference_text")}
    split = (voice.get("creation") or {}).get("split_from")
    if isinstance(split, Mapping) and split.get("exact"):
        # These clips are byte for byte what rendering cut from the joined recording ``split_from``
        # names and sent apart (2026-12-20 to 21); takes made from them then were made from these files.
        return {"reference_sha256": checksum(split.get("reference_sha256")),
                "reference_text": _text(split.get("reference_text"), "reference_text"),
                "sent_as_clips": {"version": VERSION, "scripts": scripts(voice)}}
    return {"clips": [{"reference_sha256": checksum(clip["reference_sha256"]),
                       "reference_text": _text(clip["reference_text"], "reference_text")}
                      for clip in clips(voice)]}
