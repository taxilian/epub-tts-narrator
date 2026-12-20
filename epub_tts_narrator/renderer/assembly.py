"""Lossless chapter assembly, exact frame timing, and audiobook containers.

The renderer must verify speech before passing clips here. Encoding never uses
the lossy chapter files as the input to the final audiobook.
"""

from __future__ import annotations

from copy import deepcopy
from array import array
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Sequence
import wave
import zipfile

from epub_tts_narrator.book_details import real_authors
from epub_tts_narrator.epub import (
    MAX_ARCHIVE_BYTES, _Archive, _parse_xml, _resolve_href, _tag,
)
from .book_output import (
    LEGACY_AUDIOBOOK_FILENAME, default_audiobook_filename, validate_audiobook_filename,
)
from .pacing import audio_edges, punctuation_pause
from .interrupts import run_tool
from .stored_audio import StoredAudioError, audio_hash, audio_present, is_stored, materialize, open_wave, tool_path


def _hash(path: Path) -> str:
    """SHA-256 of a file; a logical WAV kept as its stored FLAC hashes as the WAV (``stored_audio``)."""
    return audio_hash(path)


class ChapterAudioFailed(ValueError):
    """Processing one chapter's own audio failed: an FFmpeg run on it, or its loudness.

    That chapter fails and the render's other chapters go on. A missing tool
    (every chapter would fail) and integrity errors stay plain ``ValueError``.
    """


def _run(arguments: list[str], *, timeout: int = 3600) -> str:
    return run_tool(arguments, timeout=timeout, error=ChapterAudioFailed).stdout.decode("utf-8", errors="strict")


def _rate(sample_rate: int) -> int:
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError("sample_rate must be an integer from 8000 to 192000")
    return sample_rate


def _pause_frames(milliseconds: float, sample_rate: int) -> int:
    if (isinstance(milliseconds, bool) or not isinstance(milliseconds, (int, float))
            or not math.isfinite(milliseconds) or not 0 <= milliseconds <= 5000):
        raise ValueError("Pauses must be finite milliseconds between 0 and 5000")
    return round(milliseconds * sample_rate / 1000)


def _wave_info(path: Path, sample_rate: int | None = None) -> dict:
    try:
        with open_wave(path) as audio:
            rate = audio.getframerate()
            if (audio.getcomptype() != "NONE" or audio.getsampwidth() != 2
                    or audio.getnchannels() != 1):
                raise ValueError(f"Expected uncompressed mono PCM16 WAV: {path}")
            if sample_rate is not None and rate != sample_rate:
                raise ValueError(f"WAV sample rate {rate} differs from {sample_rate}: {path}")
            _rate(rate)
            return {"sample_rate": rate, "channels": 1, "frames": audio.getnframes()}
    except (OSError, wave.Error, EOFError, StoredAudioError) as exc:
        raise ValueError(f"Invalid PCM WAV {path}: {exc}") from exc


def normalize_clip(input_path: str | Path, output_path: str | Path, *,
                   sample_rate: int = 44100, ffmpeg: str = "ffmpeg") -> dict:
    """Decode one engine result into the renderer's common PCM format.

    Silence/content checks must run on this normalized result, before assembly.
    Existing files are never overwritten. Under a pipeline scheduling scope
    the FFmpeg leaf runs on the bounded preparation lane; otherwise it runs
    directly on the caller, as before.
    """
    from .render_resource_context import run_preparation
    return run_preparation(_normalize_clip, input_path, output_path,
                           sample_rate=sample_rate, ffmpeg=ffmpeg)


def _normalize_clip(input_path: str | Path, output_path: str | Path, *,
                    sample_rate: int = 44100, ffmpeg: str = "ffmpeg") -> dict:
    _rate(sample_rate)
    source, target = Path(input_path).resolve(), Path(output_path)
    if audio_present(target):
        raise ValueError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".normalize-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
              "-protocol_whitelist", "file,pipe", "-i", str(tool_path(source)),
              "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar",
              str(sample_rate), "-c:a", "pcm_s16le", "-f", "wav", str(staged)],
             timeout=600)
        info = _wave_info(staged, sample_rate)
        if info["frames"] == 0:
            raise ValueError("TTS result contains no audio frames")
        # Link publication is exclusive, including when another process wins.
        try:
            target.hardlink_to(staged)
        except OSError as exc:
            raise ValueError(f"Unable to publish normalized audio {target}: {exc}") from exc
    return dict(info, wav_path=str(target))


def mix_speakers(lanes: Sequence[dict], output_wav: str | Path, *, sample_rate=44100) -> dict:
    """Align verified mono lanes at frame zero and average with constant headroom.

    Every lane keeps its original timing. Shorter lanes are padded with zeros;
    no time stretching, automatic gain changes, or mixture ASR is performed.
    """
    _rate(sample_rate)
    if not isinstance(lanes, (list, tuple)) or len(lanes) < 2:
        raise ValueError("A simultaneous mix requires at least two speaker lanes")
    target = Path(output_wav)
    if target.exists() or target.is_symlink():
        raise ValueError(f"Output already exists: {target}")
    info = [_wave_info(Path(lane["wav_path"]), sample_rate) for lane in lanes]
    if any(item["frames"] <= 0 for item in info):
        raise ValueError("A simultaneous speaker lane cannot be empty")
    hashes = [_hash(Path(lane["wav_path"])) for lane in lanes]
    if any(lane.get("audio_sha256") != checksum for lane, checksum in zip(lanes, hashes)):
        raise ValueError("Verified simultaneous speaker audio changed before mixing")
    frames = max(item["frames"] for item in info)
    target.parent.mkdir(parents=True, exist_ok=True)
    peak = 0
    with tempfile.TemporaryDirectory(prefix=".mix-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        with ExitStack() as handles:
            inputs = [handles.enter_context(open_wave(lane["wav_path"])) for lane in lanes]
            destination = handles.enter_context(wave.open(str(staged), "wb"))
            destination.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            cursor = 0
            while cursor < frames:
                count = min(32768, frames - cursor)
                totals = [0] * count
                for source, item in zip(inputs, info):
                    expected = max(0, min(count, item["frames"] - cursor))
                    data = source.readframes(expected)
                    if len(data) != expected * 2:
                        raise ValueError("Truncated simultaneous speaker PCM")
                    samples = array("h")
                    samples.frombytes(data)
                    if sys.byteorder != "little":
                        samples.byteswap()
                    for index, value in enumerate(samples):
                        totals[index] += value
                mixed = array("h", (round(value / len(lanes)) for value in totals))
                peak = max(peak, max((abs(value) for value in mixed), default=0))
                if sys.byteorder != "little":
                    mixed.byteswap()
                destination.writeframesraw(mixed.tobytes())
                cursor += count
        for lane, expected in zip(lanes, hashes):
            if _hash(Path(lane["wav_path"])) != expected:
                raise ValueError("Speaker lane changed during mixing")
        if peak == 0:
            raise ValueError("Simultaneous mixture is silent; speaker lanes cancelled each other")
        if _wave_info(staged, sample_rate)["frames"] != frames:
            raise ValueError("Simultaneous mixture has an invalid PCM timeline")
        target.hardlink_to(staged)
    return {"wav_path": str(target), "sample_rate": sample_rate, "channels": 1,
            "frames": frames, "method": "aligned_fixed_average", "weight": 1 / len(lanes),
            "peak_amplitude": peak, "audio_sha256": _hash(target)}


def _censorship_inputs(clip, policy, sample_rate, info):
    """Validate original lane bindings before any censored PCM is published."""
    from .censorship import validate_mask_plan
    from .censorship_runtime import censorship_targets
    targets = censorship_targets(clip, policy)
    if "speaker_lanes" in clip:
        lanes = clip.get("censorship_lanes")
        if (not isinstance(lanes, list) or len(lanes) != len(clip["speaker_lanes"])
                or any(not isinstance(lane, dict) for lane in lanes)):
            raise ValueError("Censorship requires every original simultaneous speaker lane")
        for lane, expected in zip(lanes, clip["speaker_lanes"]):
            if any(lane.get(key) != value for key, value in expected.items()):
                raise ValueError("Censorship speaker lane differs from its verified original")
    else:
        lanes = [dict(voice_id=clip["segment"].get("voice_id"), wav_path=clip["wav_path"],
                      censorship=clip.get("censorship"))]
    prepared = []
    for lane in lanes:
        path = Path(lane["wav_path"])
        lane_info = _wave_info(path, sample_rate)
        checksum = _hash(path)
        if (not lane_info["frames"] or lane_info["frames"] > info["frames"]
                or "speaker_lanes" in clip and
                (checksum != lane.get("audio_sha256")
                 or lane_info["frames"] != lane.get("end_frame", 0) - lane.get("start_frame", 0))):
            raise ValueError("Original censorship speaker audio changed or has an invalid timeline")
        audit = validate_mask_plan(lane.get("censorship"), clip["spoken_text"], policy,
                                   sample_rate=sample_rate, frames=lane_info["frames"],
                                   audio_sha256=checksum, targets=targets)
        prepared.append(dict(voice_id=lane["voice_id"], wav_path=path,
                             frames=lane_info["frames"], audit=audit,
                             offset=lane.get("start_frame", 0) if "speaker_lanes" in clip else 0,
                             mix=clip.get("mix") if "speaker_lanes" in clip else None))
    return prepared


def _masked_pcm(lanes, start, end):
    """Yield masked PCM, mixing simultaneous lanes only after each mask."""
    from .censorship import apply_masks
    if len(lanes) > 1 and (lanes[0].get("mix") or {}).get("version") == 2:
        yield from _masked_lane_recipe(lanes, start, end)
        return
    with ExitStack() as handles:
        inputs = [handles.enter_context(open_wave(lane["wav_path"])) for lane in lanes]
        for source, lane in zip(inputs, lanes):
            source.setpos(min(start, lane["frames"]))
        cursor = start
        while cursor < end:
            count = min(65536, end - cursor)
            totals = [0] * count if len(lanes) > 1 else None
            for source, lane in zip(inputs, lanes):
                expected = max(0, min(count, lane["frames"] - cursor))
                data = source.readframes(expected)
                if len(data) != expected * 2:
                    raise ValueError("Truncated original censorship PCM")
                data = apply_masks(data, cursor, lane["audit"]["masks"])
                if totals is None:
                    yield data
                else:
                    samples = array("h")
                    samples.frombytes(data)
                    if sys.byteorder != "little":
                        samples.byteswap()
                    for index, value in enumerate(samples):
                        totals[index] += value
            if totals is not None:
                mixed = array("h", (round(value / len(lanes)) for value in totals))
                if sys.byteorder != "little":
                    mixed.byteswap()
                yield mixed.tobytes()
            cursor += count
    for lane in lanes:
        if _hash(lane["wav_path"]) != lane["audit"]["audio_sha256"]:
            raise ValueError("Original censorship audio changed during chapter composition")


def _masked_lane_recipe(lanes, start, end):
    """A lane-recipe mix of masked lanes, with the accepted mix's exact arithmetic."""
    from .censorship import apply_masks
    from .lane_mix import from_bytes, mix_arrays, to_bytes
    mix = lanes[0]["mix"]
    sources = []
    for lane in lanes:
        with open_wave(lane["wav_path"]) as source:
            data = source.readframes(lane["frames"])
        if len(data) != lane["frames"] * 2:
            raise ValueError("Truncated original censorship PCM")
        sources.append(from_bytes(apply_masks(data, 0, lane["audit"]["masks"])))
    plan = {"offsets": [lane["offset"] for lane in lanes], **mix["plan"]}
    mixed, _, _ = mix_arrays(sources, plan, mix["sample_rate"], scale=mix["scale"])
    for cursor in range(start, end, 65536):
        yield to_bytes(mixed[cursor:min(end, cursor + 65536)])
    for lane in lanes:
        if _hash(lane["wav_path"]) != lane["audit"]["audio_sha256"]:
            raise ValueError("Original censorship audio changed during chapter composition")


def mix_lanes(sources, plan, output_wav, *, sample_rate=44100):
    """Write verified lanes mixed by a ``lane_mix`` plan (offsets, gains, loudness match)."""
    from .lane_mix import mix_arrays, to_bytes
    _rate(sample_rate)
    target = Path(output_wav)
    if target.exists() or target.is_symlink():
        raise ValueError(f"Output already exists: {target}")
    if any(not len(source) for source in sources):
        raise ValueError("A simultaneous speaker lane cannot be empty")
    mixed, scale, peak = mix_arrays(sources, plan, sample_rate)
    if peak == 0:
        raise ValueError("Simultaneous mixture is silent; speaker lanes cancelled each other")
    frames = max(offset + len(source) for offset, source in zip(plan["offsets"], sources))
    if len(mixed) != frames:
        raise ValueError("Simultaneous mixture has an invalid PCM timeline")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mix-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        with wave.open(str(staged), "wb") as destination:
            destination.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            destination.writeframes(to_bytes(mixed))
        target.hardlink_to(staged)
    return {"wav_path": str(target), "sample_rate": sample_rate, "channels": 1, "frames": frames,
            "scale": scale, "peak_amplitude": peak, "audio_sha256": _hash(target)}


def _censorship_timing(lanes, policy, first_frame, edges):
    from .censorship import policy_identity
    return {"version": 1, "policy": policy_identity(policy), "lanes": [{
        "voice_id": lane["voice_id"], "audit": deepcopy(lane["audit"]),
        # A lane placed later in its mix (``offset``) is masked later in the chapter too.
        "chapter_masks": [{
            "source_start": mask["source_start"], "source_end": mask["source_end"],
            "chapter_start_frame": first_frame + max(lane["offset"] + mask["mute_start_frame"], edges["start"]) - edges["start"],
            "chapter_end_frame": first_frame + min(lane["offset"] + mask["mute_end_frame"], edges["end"]) - edges["start"],
        } for mask in lane["audit"]["masks"]
            if lane["offset"] + mask["mute_end_frame"] > edges["start"]
            and lane["offset"] + mask["mute_start_frame"] < edges["end"]],
    } for lane in lanes]}


def _interior_pause(record, text):
    """A requested pause inside the take keeps the model's own timing."""
    if record is None:
        return False
    from ..performance_plan import validate_performance
    return any(control["kind"] == "pause" and 0 < control["offset"] < len(text)
               for control in validate_performance(record, text)["controls"])


def _copy_frames(audio, start, end, destination, path):
    """Copy ``[start, end)`` PCM16 mono frames; return the frame count."""
    audio.setpos(start)
    remaining = end - start
    while remaining > 0:
        requested = min(65536, remaining)
        chunk = audio.readframes(requested)
        if len(chunk) != requested * 2:
            raise ValueError(f"Truncated PCM frame: {path}")
        destination.writeframesraw(chunk)
        remaining -= requested
    return end - start


class _Frames:
    """Collects PCM16 frames in memory (a crowd's line, mixed before it is written)."""

    def __init__(self):
        self.data = bytearray()

    def writeframesraw(self, data):
        self.data += data


def _overlay(mix, data, offset):
    """Add PCM16 ``data`` into ``mix`` (an ``array('h')``) from ``offset``, clipped to 16 bits."""
    from array import array
    samples = array("h")
    samples.frombytes(bytes(data))
    if len(mix) < offset + len(samples):
        mix.extend([0] * (offset + len(samples) - len(mix)))
    for index, value in enumerate(samples, offset):
        total = mix[index] + value
        mix[index] = 32767 if total > 32767 else -32768 if total < -32768 else total


def _piece(clip):
    """A split line's piece (``ensemble.piece``: index, count, overlap), or a line said over the one before it
    (``overlap_join``, ``line_overlap``: also ``run`` and optional ``max_frames``), else None."""
    value = (clip.get("ensemble") or {}).get("piece") if isinstance(clip.get("ensemble"), dict) else None
    if not isinstance(value, dict):
        value = clip.get("overlap_join")
    return value if isinstance(value, dict) else None


def _mix_key(piece, row):
    """What a mixed run is keyed by: a crowd line's own segment, or the run of lines said over each other."""
    return piece.get("run", row["id"])


def compose_chapter(clips: Sequence[dict], output_wav: str | Path, *,
                    sample_rate: int = 44100, paragraph_pause_ms: float = 400,
                    blank_pause_ms: float = 600, bracket_pause_ms: float = 120,
                    normalize_pauses: bool = True, sentence_pause_ms: float = 260,
                    clause_pause_ms: float = 120, censorship_policy=None,
                    ffmpeg: str | None = None, normalize_take_pauses: bool = False,
                    take_timings=None, level_takes: bool = False,
                    take_level_tolerance_db: float = 3.0, voice_sounds=None) -> dict:
    """Join verified PCM clips, retaining exact source and sample-frame ranges.

    ``wav_path=None`` is reserved for deliberate no-speech controls (for
    example punctuation only). It is never a synthesis-error fallback.
    Adjacent paragraph/blank-line pauses use the larger cue, not their sum.
    A segment's ``voice_effect`` is applied to a copy of its clip
    (``voice_effects.apply_effect``, which needs ``ffmpeg``) whose frames sit
    where the take's did, with what the effect rings on after them; trims and
    censorship masks are still computed from the untouched take.
    ``voice_sounds`` (clip index -> ``voice_sound.clip_spans`` spans) gives
    a voice's own sound to its frames of a take the same way, before the
    line's equipment effect (``voice_sound.apply_spans``); what the sound
    rings on with after the take's last written frame (a reverb's tail) is
    mixed into the frames that follow once the chapter is written
    (``_mix_tails``), so timings and the chapter's length are unchanged.

    With ``normalize_take_pauses`` the sentence/clause targets also apply to
    boundaries inside a take, located from ``take_timings`` (chunk ID ->
    verification ``expected_text`` and ``words``); see ``take_pauses``.

    With ``level_takes`` each take is moved toward the chapter's speech
    level beyond ``take_level_tolerance_db`` (``take_levels``) on a gained
    copy; the result reports what was measured and applied as ``take_levels``.

    The pieces of a crowd's split line (``ensemble.piece``) overlap: each
    starts its ``overlap`` fraction of the previous piece before that one
    ends, with no pause between them, and they are summed (clipped to 16
    bits) before the line is written. Its timing says so in
    ``overlaps_previous`` (frames). Lines different characters say at once
    (``overlap_join``, ``line_overlap``) are mixed the same way, a run of
    lines in place of one line's pieces, an interruption reaching back at
    most ``max_frames``.
    """
    _rate(sample_rate)
    paragraph_frames = _pause_frames(paragraph_pause_ms, sample_rate)
    blank_frames = _pause_frames(blank_pause_ms, sample_rate)
    bracket_frames = _pause_frames(bracket_pause_ms, sample_rate)
    sentence_frames = _pause_frames(sentence_pause_ms, sample_rate)
    clause_frames = _pause_frames(clause_pause_ms, sample_rate)
    if type(normalize_pauses) is not bool:
        raise ValueError("normalize_pauses must be boolean")
    if type(normalize_take_pauses) is not bool:
        raise ValueError("normalize_take_pauses must be boolean")
    take_timings = take_timings or {}
    from .censorship import policy_identity
    censorship_enabled = (censorship_policy is not None
                          and policy_identity(censorship_policy) is not None)
    target = Path(output_wav)
    if target.exists() or target.is_symlink():
        raise ValueError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    timings, cursor, pending_pause, previous_tail = [], 0, 0, 0
    tails = []  # (chapter frame, effected take, its first frame not written): reverb running on
    pending_punctuation = 0
    group = None  # a split line being mixed: {"segment", "origin", "mix", "next", "count", "end", "tail"}
    level_report = None
    take_gains = {}
    if level_takes:
        from .take_levels import gains
        take_gains, level_report = gains(clips, tolerance_db=take_level_tolerance_db)
    with tempfile.TemporaryDirectory(prefix=".compose-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        with wave.open(str(staged), "wb") as destination:
            destination.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))

            def silence(frames: int) -> None:
                nonlocal cursor
                remaining = frames
                while remaining:
                    count = min(remaining, 65536)
                    destination.writeframesraw(b"\x00\x00" * count)
                    remaining -= count
                cursor += frames

            from array import array

            def flush():
                # The mixed line goes out whole; its pieces' timings already point into it.
                nonlocal group, previous_tail
                if group is not None:
                    destination.writeframesraw(group["mix"].tobytes())
                    previous_tail = group["tail"]
                    group = None

            for clip_index, clip in enumerate(clips):
                row = clip["segment"]
                piece = _piece(clip) if clip.get("wav_path") is not None else None
                overlapping = (piece is not None and group is not None and group["segment"] == _mix_key(piece, row)
                               and piece["index"] == group["next"])
                if group is not None and not overlapping:
                    flush()
                spoken = row.get("spoken_text", row["text"])
                start, end = clip["spoken_start"], clip["spoken_end"]
                if (type(start) is not int or type(end) is not int
                        or not 0 <= start <= end <= len(spoken)
                        or clip["spoken_text"] != spoken[start:end]):
                    raise ValueError(f"Invalid spoken-text range for {clip['chunk_id']}")
                ranges = clip.get("source_ranges", [])
                if not isinstance(ranges, list) or any(
                    not isinstance(item, dict)
                    or type(item.get("start")) is not int
                    or type(item.get("end")) is not int
                    or not row["start"] <= item["start"] <= item["end"] <= row["end"]
                    for item in ranges
                ):
                    raise ValueError(f"Invalid source ranges for {clip['chunk_id']}")
                pause_before = (blank_frames if start == 0
                                and row.get("break_before") == "blank_paragraph" else 0)
                performance = row.get("performance", {})
                if (start == 0 and performance.get("kind") == "bracketed"
                        and performance.get("enter") is True):
                    pause_before = max(pause_before, bracket_frames)
                pending_pause = max(pending_pause, pause_before)
                edges = None
                masked_lanes = None
                if clip.get("wav_path") is not None:
                    source = Path(clip["wav_path"])
                    info = _wave_info(source, sample_rate)
                    if not info["frames"]:
                        raise ValueError(f"Verified clip has no audio frames: {source}")
                    # Unison lanes retain their original common origin and timing.
                    from .performance_audio import pause_edges
                    from .performance_runtime import verification_options
                    record = verification_options({"chunk": clip}).get("performance")
                    outer_pauses = pause_edges(record, clip["spoken_text"])
                    edges = (audio_edges(source, trim="speaker_lanes" not in clip, **outer_pauses)
                             if normalize_pauses else
                             dict(start=0, end=info["frames"], leading=0, trailing=0))
                    # The trim is derived from the untouched take. Computing it
                    # after masking would erase a censored first or final word.
                    if censorship_enabled:
                        masked_lanes = _censorship_inputs(clip, censorship_policy, sample_rate, info)
                    pause_edits = []
                    if (normalize_pauses and normalize_take_pauses and masked_lanes is None
                            and "speaker_lanes" not in clip
                            and not _interior_pause(record, clip["spoken_text"])):
                        from .take_pauses import DELIBERATE_PAUSE_MS, boundary_edits, deliberate_spans
                        # Without word timings, long quiet is still capped.
                        timing_source = take_timings.get(
                            clip["chunk_id"], {"expected_text": clip["spoken_text"], "words": []})
                        meant = deliberate_spans(clip, record)
                        if timing_source["expected_text"] != clip["spoken_text"]:
                            # Spans are offsets in the spoken text; only a whole-take span carries over.
                            meant = ([(0, len(timing_source["expected_text"]))]
                                     if (0, len(clip["spoken_text"])) in meant else [])
                        pause_edits, _ = boundary_edits(
                            source, timing_source["expected_text"], timing_source["words"],
                            sentence_frames=sentence_frames, clause_frames=clause_frames,
                            deliberate=meant,
                            deliberate_frames=_pause_frames(DELIBERATE_PAUSE_MS, sample_rate))
                        pause_edits = [edit for edit in pause_edits
                                       if edges["start"] <= edit["source_frame"] < edges["end"]
                                       and edit["source_frame"] + edit.get("remove_frames", 0) <= edges["end"]]
                    if not overlapping:
                        silence(max(0, max(pending_pause, pending_punctuation)
                                    - previous_tail - edges["leading"]))
                    pending_pause = 0
                    pending_punctuation = 0
                first_frame = cursor
                if overlapping:
                    # It starts its overlap of the previous piece before that piece ends.
                    reach = round(piece["overlap"] * (group["end"] - group["start"]))
                    if "max_frames" in piece:
                        reach = min(reach, piece["max_frames"])
                    first_frame = group["end"] - reach
                if piece is not None and (overlapping or piece["index"] == 0):
                    real, destination = destination, _Frames()
                if clip.get("wav_path") is not None:
                    count = 0
                    write_masks, read_path = masked_lanes, source
                    if clip_index in take_gains and masked_lanes is None:
                        # Same length, so trims and pause edits from the untouched take still apply.
                        from .take_levels import gained_copy
                        read_path = gained_copy(source, Path(temporary) / f"leveled-{len(timings)}.wav",
                                                take_gains[clip_index])
                    preset = (row.get("voice_effect") or {}).get("preset")
                    spans = (voice_sounds or {}).get(clip_index)
                    if preset or spans:
                        if not ffmpeg:
                            raise ValueError("FFmpeg is required to apply voice effects")
                        from .voice_effects import apply_effect
                        effect_input = read_path
                        if masked_lanes is not None:
                            # Mask the dry take first, then hear the masked words through the effect.
                            effect_input = Path(temporary) / f"masked-{len(timings)}.wav"
                            with wave.open(str(effect_input), "wb") as masked:
                                masked.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                                for data in _masked_pcm(masked_lanes, 0, info["frames"]):
                                    masked.writeframesraw(data)
                        effected = Path(temporary) / f"effect-{len(timings)}.wav"
                        if spans:
                            from .voice_sound import apply_spans
                            read_path = apply_spans(effect_input, effected, spans, preset, ffmpeg=ffmpeg,
                                                    sample_rate=sample_rate, directory=temporary)
                        else:
                            read_path = apply_effect(effect_input, effected, preset, ffmpeg=ffmpeg,
                                                     sample_rate=sample_rate)
                        write_masks = None
                    if write_masks is not None:
                        for data in _masked_pcm(write_masks, edges["start"], edges["end"]):
                            destination.writeframesraw(data)
                            count += len(data) // 2
                    else:
                        with open_wave(read_path) as audio:
                            position = edges["start"]
                            # Interior pause edits cut or extend quiet stretches only.
                            for edit in pause_edits + [{"source_frame": edges["end"]}]:
                                count += _copy_frames(audio, position, edit["source_frame"],
                                                      destination, read_path)
                                position = edit["source_frame"] + edit.get("remove_frames", 0)
                                if edit.get("insert_frames"):
                                    destination.writeframesraw(b"\x00\x00" * edit["insert_frames"])
                                    count += edit["insert_frames"]
                    if piece is not None and (overlapping or piece["index"] == 0):
                        frames, destination = destination, real
                        if group is None:
                            group = {"segment": _mix_key(piece, row), "origin": first_frame, "mix": array("h"),
                                     "count": piece["count"], "tail": 0}
                        _overlay(group["mix"], frames.data, first_frame - group["origin"])
                        group.update(next=piece["index"] + 1, start=first_frame, end=first_frame + count)
                        if first_frame + count >= group["origin"] + len(group["mix"]):
                            group["tail"] = edges["trailing"]
                        cursor = group["origin"] + len(group["mix"])
                    else:
                        cursor += count
                        previous_tail = edges["trailing"]
                        if spans or preset:
                            # An effect rings on past the take's end (voice_sound.apply_sound).
                            tails.append((cursor, read_path, edges["end"]))
                timing = {
                    "chunk_id": clip["chunk_id"], "segment_id": row["id"],
                    "block_id": row["block_id"], "voice_id": row.get("voice_id"),
                    "role_id": row.get("role_id"), "source_text": row["text"],
                    "source_start": row["start"], "source_end": row["end"],
                    "source_ranges": deepcopy(ranges),
                    "spoken_text": clip["spoken_text"],
                    "spoken_start": start, "spoken_end": end,
                    "chapter_start_frame": first_frame,
                    "chapter_end_frame": first_frame + count if group is not None and piece is not None else cursor,
                    "no_speech": clip.get("wav_path") is None,
                }
                if overlapping:
                    timing["overlaps_previous"] = timings[-1]["chapter_end_frame"] - first_frame
                if edges is not None:
                    timing.update(source_audio_start_frame=edges["start"],
                                  source_audio_end_frame=edges["end"])
                    if pause_edits:
                        timing["pause_edits"] = deepcopy(pause_edits)
                if masked_lanes is not None:
                    timing["censorship"] = _censorship_timing(
                        masked_lanes, censorship_policy, first_frame, edges)
                if "paragraph_turns" in clip:
                    # A single continuous performance has paragraph timing. Do not
                    # invent word/speaker timestamps from unreliable ASR alignment.
                    timing["precision"] = "paragraph"
                    timing["source_segments"] = [{
                        "chunk_id": turn["chunk_id"], "segment_id": turn["segment"]["id"],
                        "block_id": turn["segment"]["block_id"],
                        "voice_id": turn["segment"]["voice_id"],
                        "role_id": turn["segment"]["role_id"],
                        "source_ranges": deepcopy(turn["source_ranges"]),
                        "spoken_text": turn["spoken_text"],
                        "spoken_start": turn["spoken_start"], "spoken_end": turn["spoken_end"],
                    } for turn in clip["paragraph_turns"]]
                if performance:
                    timing["performance"] = deepcopy(performance)
                if row.get("simultaneous_speakers"):
                    timing["simultaneous_speakers"] = deepcopy(row["simultaneous_speakers"])
                if clip.get("ensemble"):
                    timing["ensemble"] = deepcopy(clip["ensemble"])
                if "speaker_lanes" in clip:
                    lanes = clip["speaker_lanes"]
                    from .bundle import chunk_speakers
                    if (not isinstance(lanes, list) or len(lanes) < 2
                            or any(not isinstance(lane, dict) for lane in lanes)
                            or [{"role_id": lane.get("role_id"), "voice_id": lane.get("voice_id")}
                                for lane in lanes] != (chunk_speakers(clip) if clip.get("ensemble")
                                                       else row.get("simultaneous_speakers"))
                            or any(type(lane.get("start_frame")) is not int or lane["start_frame"] < 0
                                   or type(lane.get("end_frame")) is not int
                                   or not lane["start_frame"] < lane["end_frame"] <= cursor - first_frame
                                   for lane in lanes)
                            or max(lane["end_frame"] for lane in lanes) != cursor - first_frame):
                        raise ValueError("Invalid simultaneous speaker timing")
                    timing["speaker_lanes"] = [dict(deepcopy(lane),
                        chapter_start_frame=first_frame + lane["start_frame"],
                        chapter_end_frame=first_frame + lane["end_frame"]) for lane in lanes]
                    timing["mix"] = deepcopy(clip["mix"])
                timings.append(timing)
                if group is not None and piece is not None and piece["index"] + 1 < piece["count"]:
                    pass  # no pause inside a crowd's line: the next piece overlaps this one
                elif normalize_pauses:
                    pending_punctuation = max(pending_punctuation, punctuation_pause(
                        clip["spoken_text"], sentence_frames, clause_frames))
                if end == len(spoken) and row.get("break_after") == "paragraph":
                    pending_pause = max(pending_pause, paragraph_frames)
                if (end == len(spoken) and performance.get("kind") == "bracketed"
                        and performance.get("exit") is True):
                    pending_pause = max(pending_pause, bracket_frames)
            flush()
            # Empty scripts deliberately remain frame-empty and are skipped
            # during packaging. A real chapter keeps its final paragraph pause.
            if cursor:
                silence(max(0, pending_pause - previous_tail))
        if tails:
            _mix_tails(staged, tails, cursor, sample_rate)
        try:
            target.hardlink_to(staged)
        except OSError as exc:
            raise ValueError(f"Unable to publish chapter PCM {target}: {exc}") from exc
    result = {"wav_path": str(target), "sample_rate": sample_rate, "channels": 1,
              "frames": cursor, "segments": timings}
    if level_report is not None:
        result["take_levels"] = level_report
    return result


TAIL_FADE_MS = 60


def _data_offset(handle):
    """Where a RIFF/WAVE file's sample data starts."""
    handle.seek(12)
    while True:
        header = handle.read(8)
        if len(header) < 8:
            raise ValueError("Chapter PCM has no data chunk")
        size = int.from_bytes(header[4:], "little")
        if header[:4] == b"data":
            return handle.tell()
        handle.seek(size + (size & 1), 1)


def _mix_tails(path, tails, frames, sample_rate):
    """Add each effected take's ringing past its written end into ``path`` from where the take ended.

    Every tail fades out over its last ``TAIL_FADE_MS`` (a line's hiss stops
    smoothly, a reverb has long decayed), and one reaching past the chapter's
    last frame is cut and faded there; sums are clipped to 16 bits.
    """
    from array import array
    with open(path, "r+b") as handle:
        offset = _data_offset(handle)
        for position, source, start in tails:
            with open_wave(source) as audio:
                audio.setpos(min(start, audio.getnframes()))
                tail = array("h", audio.readframes(audio.getnframes()))
            room = frames - position
            if room <= 0 or not tail:
                continue
            if len(tail) > room:
                del tail[room:]
            fade = min(len(tail), round(sample_rate * TAIL_FADE_MS / 1000))
            for index in range(fade):
                frame = len(tail) - fade + index
                tail[frame] = int(round(tail[frame] * (fade - index - 0.5) / fade))
            handle.seek(offset + 2 * position)
            existing = array("h", handle.read(2 * len(tail)))
            mixed = array("h", (max(-32768, min(32767, value + extra)) for value, extra in zip(existing, tail)))
            handle.seek(offset + 2 * position)
            handle.write(mixed.tobytes())


def extract_cover(epub: str | Path, output_dir: str | Path,
                  expected_book_id: str) -> Path | None:
    """Copy the EPUB's declared JPEG/PNG cover without changing its artwork."""
    path, destination = Path(epub), Path(output_dir)
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("EPUB archive exceeds safety size limit")
    if _hash(path) != expected_book_id:
        raise ValueError("Cover EPUB does not match the analyzed book ID")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid cover EPUB: {exc}") from exc
    with archive:
        resources = _Archive(archive)
        encrypted = set()
        if "META-INF/encryption.xml" in resources.entries:
            root = _parse_xml(resources.read("META-INF/encryption.xml"), "encryption.xml")
            encrypted = {_resolve_href("", node.get("URI", "")) for node in root.iter()
                         if _tag(node) == "cipherreference"}

        def xml(name: str):
            if name in encrypted:
                raise ValueError(f"Encrypted cover resource is unsupported: {name}")
            return _parse_xml(resources.read(name), name)

        container = xml("META-INF/container.xml")
        rootfiles = [node for node in container.iter()
                     if _tag(node) == "rootfile"
                     and node.get("media-type") == "application/oebps-package+xml"]
        if not rootfiles:
            raise ValueError("EPUB container has no OPF package")
        package_path = _resolve_href("", rootfiles[0].get("full-path", ""))
        package = xml(package_path)
        manifest = [node for node in package if _tag(node) == "manifest"]
        metadata = [node for node in package if _tag(node) == "metadata"]
        if len(manifest) != 1 or len(metadata) != 1:
            raise ValueError("EPUB must have exactly one manifest and metadata section")
        items = [node for node in manifest[0] if _tag(node) == "item"]
        modern = [node for node in items
                  if "cover-image" in node.get("properties", "").split()]
        identifiers = {node.get("content") for node in metadata[0]
                       if _tag(node) == "meta" and node.get("name") == "cover"}
        candidates = modern or [node for node in items if node.get("id") in identifiers]
        if not candidates:
            return None
        if len(candidates) != 1:
            raise ValueError("EPUB declares multiple cover images")
        item = candidates[0]
        kind = item.get("media-type")
        if kind not in {"image/jpeg", "image/png"}:
            # SVG and other formats need deliberate rendering support.
            return None
        href = _resolve_href(package_path, item.get("href", ""))
        if href in encrypted:
            raise ValueError("Encrypted EPUB cover is unsupported")
        data = resources.read(href)
        if kind == "image/jpeg" and not data.startswith(b"\xff\xd8\xff"):
            raise ValueError("EPUB JPEG cover has an invalid signature")
        if kind == "image/png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("EPUB PNG cover has an invalid signature")
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / ("cover.jpg" if kind == "image/jpeg" else "cover.png")
        with target.open("xb") as stream:
            stream.write(data)
        return target


def _metadata(value: str) -> str:
    if "\x00" in value:
        raise ValueError("NUL is not allowed in audio metadata")
    return re.sub(r"([\\=;#\r\n])", r"\\\1", value)


def _concat_path(path: Path) -> str:
    value = str(path.resolve())
    if any(ord(character) < 32 for character in value):
        raise ValueError("Control characters are not allowed in audio paths")
    return "'" + value.replace("'", "'\\''") + "'"


def probe_audio(path: str | Path, *, ffprobe: str = "ffprobe") -> dict:
    """Return ffprobe's inspected streams, chapters and container metadata."""
    raw = _run([ffprobe, "-v", "error", "-show_streams", "-show_chapters",
                "-show_format", "-of", "json", str(Path(path).resolve())], timeout=120)
    try:
        return json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"Nonfinite ffprobe value: {value}")))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Invalid ffprobe output") from exc


def _check_encoded(path: Path, frames: int, sample_rate: int, *, ffprobe: str,
                   chapters: Sequence[dict] | None = None, cover: bool = False) -> dict:
    inspection = probe_audio(path, ffprobe=ffprobe)
    audio = [stream for stream in inspection.get("streams", [])
             if stream.get("codec_type") == "audio"]
    if len(audio) != 1 or int(audio[0].get("sample_rate", 0)) != sample_rate:
        raise ValueError(f"Encoded audio has an unexpected audio stream: {path}")
    duration = float(audio[0].get("duration", inspection.get("format", {}).get("duration", "nan")))
    if not math.isfinite(duration) or abs(duration - frames / sample_rate) > max(.12, 4096 / sample_rate):
        raise ValueError(f"Encoded duration differs from PCM timeline: {path}")
    if cover and not any(stream.get("disposition", {}).get("attached_pic") == 1
                         for stream in inspection.get("streams", [])):
        raise ValueError(f"Encoded audiobook is missing its cover: {path}")
    if chapters is not None:
        actual = inspection.get("chapters", [])
        if len(actual) != len(chapters):
            raise ValueError("Encoded audiobook chapter count is incorrect")
        for expected, found in zip(chapters, actual):
            if found.get("tags", {}).get("title") != expected["title"]:
                raise ValueError("Encoded audiobook chapter title is incorrect")
            for edge in ("start", "end"):
                seconds = float(found.get(f"{edge}_time", "nan"))
                if (not math.isfinite(seconds)
                        or abs(seconds - expected[f"{edge}_frame"] / sample_rate) > .002):
                    raise ValueError("Encoded audiobook chapter timing is incorrect")
    return inspection


def aac_codec_arguments(bitrate: str) -> list[str]:
    """AAC faststart codec flags shared by chapter encoding and deployment smoke."""
    return ["-c:a", "aac", "-b:a", bitrate, "-movflags", "+faststart"]


def encode_chapter(chapter: dict, output_path: str | Path, *, book: dict,
                   ordinal: int, total_chapters: int, chapter_format: str = "m4a",
                   aac_bitrate: str = "128k", mp3_bitrate: str = "128k",
                   ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> dict:
    """Encode and inspect one lossless chapter, without changing its timeline."""
    if chapter_format not in {"m4a", "mp3"}:
        raise ValueError("chapter_format must be m4a or mp3")
    for bitrate in (aac_bitrate, mp3_bitrate):
        if not isinstance(bitrate, str) or not re.fullmatch(r"[1-9][0-9]{0,2}k", bitrate):
            raise ValueError("Audio bitrate must be a positive value such as 128k")
    if (type(ordinal) is not int or type(total_chapters) is not int
            or not 1 <= ordinal <= total_chapters):
        raise ValueError("Chapter track numbers must be positive and within the book")
    target = Path(output_path)
    if target.exists() or target.is_symlink():
        raise ValueError(f"Audio chapter output already exists: {target}")
    rate = _rate(chapter["sample_rate"])
    info = _wave_info(Path(chapter["wav_path"]), rate)
    if info["frames"] != chapter["frames"] or not info["frames"]:
        raise ValueError("Chapter PCM is empty or differs from its synchronization data")
    target.parent.mkdir(parents=True, exist_ok=True)
    codec = (aac_codec_arguments(aac_bitrate) if chapter_format == "m4a"
             else ["-c:a", "libmp3lame", "-b:a", mp3_bitrate])
    with tempfile.TemporaryDirectory(prefix=".chapter-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
              "-i", str(tool_path(Path(chapter["wav_path"]).resolve())), "-map", "0:a:0"]
             + codec + ["-metadata", f"title={chapter['title']}",
                        "-metadata", f"album={book.get('title', 'Audiobook')}",
                        "-metadata", f"artist={'; '.join(real_authors(book.get('authors', [])))}",
                        "-metadata", f"track={ordinal}/{total_chapters}", str(staged)])
        inspection = _check_encoded(staged, info["frames"], rate, ffprobe=ffprobe)
        target.hardlink_to(staged)
    return {"path": str(target), "sha256": _hash(target), **info,
            "duration_seconds": float(next(stream for stream in inspection["streams"]
                                             if stream["codec_type"] == "audio")["duration"])}


def package_audio(chapters: Sequence[dict], output_dir: str | Path, *,
                  book: dict, cover_path: str | Path | None = None,
                  chapter_format: str = "m4a", aac_bitrate: str = "128k",
                  mp3_bitrate: str = "128k", ffmpeg: str = "ffmpeg",
                  ffprobe: str = "ffprobe", source_fingerprint: str | None = None,
                  audiobook_name: str | None = None, notify=lambda message: None) -> dict:
    """Encode chapter files and a single AAC M4B from the same lossless WAVs.

    The caller owns the staging directory and publishes it only after success.
    Empty chapters are explicit skipped records. A book with no audio fails.
    """
    if chapter_format not in {"m4a", "mp3"}:
        raise ValueError("chapter_format must be m4a or mp3")
    for bitrate in (aac_bitrate, mp3_bitrate):
        if not isinstance(bitrate, str) or not re.fullmatch(r"[1-9][0-9]{0,2}k", bitrate):
            raise ValueError("Audio bitrate must be a positive value such as 128k")
    filename = validate_audiobook_filename(audiobook_name) if audiobook_name is not None else None
    from .chapter_cache import chapter_audio_stem
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("chapters", "sync.json", "audio-manifest.json"):
        if (target / name).exists() or (target / name).is_symlink():
            raise ValueError(f"Audio package output already exists: {target / name}")
    if not chapters:
        raise ValueError("Audiobook has no chapters")
    sample_rate = _rate(chapters[0]["sample_rate"])
    records, audio_chapters, timings, cursor = [], [], [], 0
    chapter_numbers = set()
    for ordinal, chapter in enumerate(chapters, 1):
        info = _wave_info(Path(chapter["wav_path"]), sample_rate)
        if info["frames"] != chapter["frames"] or chapter["sample_rate"] != sample_rate:
            raise ValueError("Chapter PCM no longer matches its synchronization data")
        number = chapter.get("number", ordinal)
        if type(number) is not int or number < 1 or number in chapter_numbers:
            raise ValueError("Chapter source numbers must be distinct positive integers")
        chapter_numbers.add(number)
        record = {
            "id": chapter["id"], "title": chapter["title"],
            "script_path": chapter.get("script_path"),
            "ordinal": ordinal, "number": number, "start_frame": cursor,
            "end_frame": cursor + info["frames"], "frames": info["frames"],
            "skipped": info["frames"] == 0,
            "path": f"chapters/{chapter_audio_stem(dict(chapter, number=number))}.{chapter_format}"
                    if info["frames"] else None,
        }
        if "normalization" in chapter:
            record["normalization"] = deepcopy(chapter["normalization"])
        if "pcm_sha256" in chapter:
            if _hash(Path(chapter["wav_path"])) != chapter["pcm_sha256"]:
                raise ValueError("Chapter PCM failed integrity checks before packaging")
            record["pcm_sha256"] = chapter["pcm_sha256"]
        records.append(record)
        for segment in chapter["segments"]:
            start, end = segment["chapter_start_frame"], segment["chapter_end_frame"]
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start <= end <= info["frames"]):
                raise ValueError("Chapter synchronization frame range is invalid")
            timing = dict(deepcopy(segment), chapter_ordinal=ordinal,
                          chapter_id=chapter["id"],
                          book_start_frame=cursor + start, book_end_frame=cursor + end)
            for lane in timing.get("speaker_lanes", []):
                lane["book_start_frame"] = cursor + lane["chapter_start_frame"]
                lane["book_end_frame"] = cursor + lane["chapter_end_frame"]
            for lane in timing.get("censorship", {}).get("lanes", []):
                for mask in lane["chapter_masks"]:
                    mask["book_start_frame"] = cursor + mask["chapter_start_frame"]
                    mask["book_end_frame"] = cursor + mask["chapter_end_frame"]
            timings.append(timing)
        if info["frames"]:
            audio_chapters.append((chapter, record))
        cursor += info["frames"]
    if cursor == 0:
        raise ValueError("Audiobook has no speech audio to package")
    filename = filename or default_audiobook_filename(book)
    book_path = target / filename
    for name in {filename, LEGACY_AUDIOBOOK_FILENAME}:
        if (target / name).exists() or (target / name).is_symlink():
            raise ValueError(f"Audio package output already exists: {target / name}")
    chapter_dir = target / "chapters"
    chapter_dir.mkdir()
    cover = Path(cover_path).resolve() if cover_path is not None else None
    from .book_metadata import metadata_arguments, check_book_tags
    base = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n"]
    for chapter, record in audio_chapters:
        output = target / record["path"]
        chapter_label = f"{record['number']} / {chapter.get('total_chapters', len(records))}"
        if chapter.get("encoded_path") is not None:
            cached = Path(chapter["encoded_path"])
            if (cached.is_symlink() or not cached.is_file()
                    or cached.suffix != f".{chapter_format}"
                    or _hash(cached) != chapter.get("encoded_sha256")):
                raise ValueError("Cached encoded chapter failed integrity checks")
            _check_encoded(cached, record["frames"], sample_rate, ffprobe=ffprobe)
            notify(f"Reusing chapter audio {chapter_label}: {record['title']}")
            with output.open("xb") as destination, cached.open("rb") as source:
                shutil.copyfileobj(source, destination)
            if _hash(output) != chapter["encoded_sha256"]:
                raise ValueError("Cached encoded chapter changed during packaging")
        else:
            notify(f"Encoding chapter {chapter_label}: {record['title']}")
            encode_chapter(chapter, output, book=book,
                           ordinal=chapter.get("track_number", record["ordinal"]),
                           total_chapters=chapter.get("total_chapters", len(records)),
                           chapter_format=chapter_format,
                           aac_bitrate=aac_bitrate, mp3_bitrate=mp3_bitrate,
                           ffmpeg=ffmpeg, ffprobe=ffprobe)
        record["sha256"] = _hash(output)
    notify(f"Combining {len(audio_chapters)} chapters into {filename}")
    with tempfile.TemporaryDirectory(prefix=".encode-", dir=target) as temporary, ExitStack() as restored:
        scratch = Path(temporary)
        concat = scratch / "chapters.ffconcat"
        sources = [Path(chapter["wav_path"]) for chapter, _ in audio_chapters]
        stored = [is_stored(path) for path in sources]
        if any(stored) and not all(stored):
            # FFmpeg's concat demuxer needs one codec throughout: a book whose
            # chapters are partly WAV and partly FLAC joins exact WAV copies.
            sources = [restored.enter_context(materialize(path, directory=scratch)) if kept else path
                       for path, kept in zip(sources, stored)]
        else:
            sources = [tool_path(path) for path in sources]
        concat.write_text("ffconcat version 1.0\n" + "".join(
            f"file {_concat_path(source)}\n"
            f"duration {chapter['frames'] / sample_rate:.12f}\n"
            for source, (chapter, _) in zip(sources, audio_chapters)), encoding="utf-8")
        metadata = scratch / "book.ffmetadata"
        metadata.write_text(
            ";FFMETADATA1\n" + "".join(
                f"[CHAPTER]\nTIMEBASE=1/{sample_rate}\n"
                f"START={record['start_frame']}\nEND={record['end_frame']}\n"
                f"title={_metadata(record['title'])}\n" for _, record in audio_chapters),
            encoding="utf-8")
        command = base + ["-f", "concat", "-safe", "0", "-protocol_whitelist", "file,pipe",
                          "-i", str(concat), "-f", "ffmetadata", "-i", str(metadata)]
        if cover is not None:
            command += ["-i", str(cover)]
        command += ["-map", "0:a:0", "-map_metadata", "1", "-map_chapters", "1",
                    "-c:a", "aac", "-b:a", aac_bitrate]
        if cover is not None:
            command += ["-map", "2:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        command += metadata_arguments(book)
        command += ["-movflags", "+faststart", "-f", "ipod", str(book_path)]
        _run(command)
    inspection = _check_encoded(book_path, cursor, sample_rate,
                                 chapters=[record for _, record in audio_chapters],
                                 cover=cover is not None, ffprobe=ffprobe)
    check_book_tags(inspection, book)
    sync = {
        "format": "audiobook-renderer-sync", "version": 1, "book_id": book.get("id"),
        "source_fingerprint": source_fingerprint, "sample_rate": sample_rate,
        "timebase": f"1/{sample_rate}", "range_end": "exclusive",
        "timing_basis": "PCM sample frames; segment ranges exclude inserted pauses",
        "precision": "chunk", "audio_file": filename,
        "audio_sha256": _hash(book_path),
        "playback_note": "Use codec delay/padding-aware playback. Chapter tags may round to milliseconds.",
        "chapters": records, "segments": timings,
    }
    (target / "sync.json").write_text(json.dumps(sync, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    manifest = {
        "format": "audiobook-renderer-audio", "version": 1, "book": deepcopy(book),
        "source_fingerprint": source_fingerprint, "sample_rate": sample_rate,
        "channels": 1, "frames": cursor, "duration_seconds": cursor / sample_rate,
        "chapter_format": chapter_format, "chapters": records,
        "audiobook": {"path": filename, "sha256": sync["audio_sha256"], "codec": "aac",
                      "cover_embedded": cover is not None},
        "sync": {"path": "sync.json", "sha256": _hash(target / "sync.json")},
        "encoded_audio_duration_seconds": float(next(
            stream for stream in inspection["streams"] if stream["codec_type"] == "audio")["duration"]),
    }
    (target / "audio-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
