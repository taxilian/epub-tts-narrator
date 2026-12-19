"""Durable, independently playable chapter checkpoints from verified clips."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .assembly import (ChapterAudioFailed, _check_encoded, _wave_info, compose_chapter, encode_chapter,
                       mix_lanes, mix_speakers)
from .audio_naming import descriptive_audio_filename, validate_audio_filename
from .chapter_records import unsigned, write_signed
from .common import digest, file_hash, read_json, regular_file
from .config import RENDER_CONTRACT
from .loudness import check_targets, linear_filter, measuring_filter, run_pass
from .stored_audio import StoredAudioError, audio_hash, link_audio, regular_audio, store_quietly


def chapter_audio_stem(chapter):
    """A chapter's audio basename: ``chapter-NNNN``, or its own ``audio_stem`` (the spoken ending)."""
    stem = chapter.get("audio_stem")
    if stem is not None:
        if not isinstance(stem, str) or re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)+", stem) is None:
            raise ValueError("Chapter audio_stem must be a lowercase hyphenated name")
        return stem
    return f"chapter-{chapter['number']:04d}"


def chapter_settings(render, *, censorship_policy=None):
    """Return only the settings that affect chapter composition or encoding."""
    settings = {"version": 2}
    for key, spec in RENDER_CONTRACT.items():
        if not spec.get("chapter"):
            continue
        value = render.get(key, spec["default"])
        settings[key] = str(value) if spec["kind"] == "text" else value
    if settings["chapter_format"] not in RENDER_CONTRACT["chapter_format"]["choices"]:
        raise ValueError("chapter_format must be m4a or mp3")
    for key, spec in RENDER_CONTRACT.items():
        if spec.get("checked") and spec["kind"] == "bool" and type(settings[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key, spec in RENDER_CONTRACT.items():
        if spec.get("checked") and spec["kind"] == "int":
            low, high = spec["range"]
            if type(settings[key]) is not int or not low <= settings[key] <= high:
                raise ValueError(f"Invalid chapter {key}")
    for key, spec in RENDER_CONTRACT.items():
        if spec.get("checked") and spec["kind"] == "float":
            low, high = spec["range"]
            value = settings[key]
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid chapter {key}")
    if settings.get("level_takes"):
        # Bound only once the leveling rules change, so chapters assembled
        # under the first version keep their checkpoints.
        from .take_levels import VERSION as TAKE_LEVEL_VERSION
        if TAKE_LEVEL_VERSION != 1:
            settings["take_level_version"] = TAKE_LEVEL_VERSION
    if settings.get("normalize_pauses") and settings.get("normalize_take_pauses"):
        # Bound from version 2 on, so the first version's chapters kept their checkpoints.
        from .take_pauses import TAKE_PAUSE_VERSION
        if TAKE_PAUSE_VERSION != 1:
            settings["take_pause_version"] = TAKE_PAUSE_VERSION
    if censorship_policy is not None:
        from .censorship import policy_identity
        policy = policy_identity(censorship_policy)
        if policy is not None:
            settings["censorship"] = policy
    return settings


def _loudness_pass(source, audio_filter, destination, settings):
    return run_pass(settings["ffmpeg"], source, audio_filter, destination, sample_rate=settings["sample_rate"],
                    timeout=3600, what="chapter", error=ChapterAudioFailed)


def _normalize(source, settings):
    """Replace only staged assembled PCM; keep every sample frame and source clip."""
    info = _wave_info(source, settings["sample_rate"])
    before = file_hash(source)
    common = {"input_sha256": before, "target_lufs": settings["target_lufs"],
              "true_peak_db": settings["true_peak_db"]}
    if not settings["normalize_loudness"]:
        return dict(common, status="disabled")
    if info["frames"] == 0:
        return dict(common, status="skipped", reason="empty_chapter")
    # EBU R128 integrated loudness needs a 400 ms analysis window. Such a
    # chapter is still usable if its clips passed speech verification; record
    # explicitly that its gain is unchanged instead of inventing a LUFS value.
    if info["frames"] < math.ceil(info["sample_rate"] * .4):
        return dict(common, status="skipped", reason="too_short_for_integrated_loudness")
    base = (f"loudnorm=I={settings['target_lufs']}:TP={settings['true_peak_db']}:"
            "LRA=50:print_format=json")
    # The scanner (``loudness.METER``) measures the whole input for the linear
    # gain and then the result for the check; ``loudnorm``'s own first-pass
    # loudness is biased toward a short chapter's last seconds.
    measured = _loudness_pass(source, measuring_filter(base), None, settings)
    destination = source.with_name(
        descriptive_audio_filename("loudness-normalized", source.stem, suffix=".wav"))
    result = _loudness_pass(source, linear_filter(base, measured, settings["sample_rate"]),
                            destination, settings)
    if _wave_info(destination, settings["sample_rate"]) != info:
        raise ChapterAudioFailed("Chapter loudness normalization changed the PCM timeline")
    check_targets("Chapter", measured, result, settings, error=ChapterAudioFailed)
    os.replace(destination, source)
    return dict(common, status="normalized", method="ebu_r128_two_pass",
                input_lufs=measured["r128"]["i"], output_lufs=result["r128"]["i"],
                input_true_peak_db=float(measured["input_tp"]),
                output_true_peak_db=float(result["output_tp"]),
                normalization_type=result.get("normalization_type"))


def _timings(chapter):
    previous, previous_start, reach = 0, 0, 0
    if not isinstance(chapter.get("segments"), list):
        raise ValueError("Cached chapter synchronization data is invalid")
    for segment in chapter["segments"]:
        if not isinstance(segment, dict):
            raise ValueError("Cached chapter synchronization data is invalid")
        start, end = segment.get("chapter_start_frame"), segment.get("chapter_end_frame")
        # A crowd's split line: a piece starts before the previous one ends, never before it starts.
        overlap = segment.get("overlaps_previous", 0)
        if (type(start) is not int or type(end) is not int or type(overlap) is not int or overlap < 0
                or not start <= end <= chapter["frames"]
                or (start != previous - overlap or start < previous_start if "overlaps_previous" in segment else start < reach)):
            raise ValueError("Cached chapter synchronization frame range is invalid")
        if "source_audio_start_frame" in segment or "source_audio_end_frame" in segment:
            audio_start, audio_end = (segment.get("source_audio_start_frame"),
                                      segment.get("source_audio_end_frame"))
            edits = segment.get("pause_edits")
            change = 0
            if edits is not None:
                from .take_pauses import edited_length, validate_edits
                validate_edits(edits, audio_start, audio_end)
                change = edited_length(edits)
            if (type(audio_start) is not int or type(audio_end) is not int
                    or not 0 <= audio_start <= audio_end or audio_end - audio_start + change != end - start):
                raise ValueError("Cached source audio synchronization frame range is invalid")
        if "source_segments" in segment:
            sources = segment["source_segments"]
            if not isinstance(sources, list) or len(sources) < 2:
                raise ValueError("Cached paragraph source segments are invalid")
            for source in sources:
                if (not isinstance(source, dict)
                        or any(not isinstance(source.get(key), str) or not source[key]
                               for key in ("chunk_id", "segment_id", "block_id", "voice_id", "role_id",
                                           "spoken_text"))
                        or type(source.get("spoken_start")) is not int
                        or type(source.get("spoken_end")) is not int
                        or not 0 <= source["spoken_start"] <= source["spoken_end"]
                        or source["spoken_end"] - source["spoken_start"] != len(source["spoken_text"])
                        or not isinstance(source.get("source_ranges"), list)
                        or not source["source_ranges"]
                        or any(not isinstance(span, dict) or type(span.get("start")) is not int
                               or type(span.get("end")) is not int or not 0 <= span["start"] < span["end"]
                               for span in source["source_ranges"])):
                    raise ValueError("Cached paragraph source segments are invalid")
        if "speaker_lanes" in segment:
            lanes = segment["speaker_lanes"]
            if (not isinstance(lanes, list) or len(lanes) < 2
                    or any(not isinstance(lane, dict)
                           or type(lane.get("start_frame")) is not int or lane["start_frame"] < 0
                           or type(lane.get("end_frame")) is not int
                           or not lane["start_frame"] < lane["end_frame"] <= end - start
                           or lane.get("chapter_start_frame") != start + lane["start_frame"]
                           or lane.get("chapter_end_frame") != start + lane["end_frame"] for lane in lanes)
                    or max(lane["chapter_end_frame"] for lane in lanes) != end):
                raise ValueError("Cached simultaneous speaker timing is invalid")
        if "censorship" in segment:
            _censorship_timing(segment, chapter.get("sample_rate"))
        # The next piece overlaps this one; anything else starts after every piece of the line.
        previous, previous_start, reach = end, start, max(reach, end)


def _censorship_timing(segment, sample_rate):
    """Check every exported mask against its original PCM and chapter offset."""
    from .censorship import policy_identity, validate_mask_plan
    value = segment["censorship"]
    if (not isinstance(value, dict) or set(value) != {"version", "policy", "lanes"}
            or type(value["version"]) is not int or value["version"] != 1
            or policy_identity(value["policy"]) != value["policy"]
            or value["policy"] is None or not isinstance(value["lanes"], list)):
        raise ValueError("Cached censorship timing is invalid")
    expected_voices = ([lane["voice_id"] for lane in segment["speaker_lanes"]]
                       if "speaker_lanes" in segment else [segment["voice_id"]])
    if ([lane.get("voice_id") if isinstance(lane, dict) else None for lane in value["lanes"]]
            != expected_voices):
        raise ValueError("Cached censorship timing differs from its performers")
    source_start, source_end = segment["source_audio_start_frame"], segment["source_audio_end_frame"]
    chapter_start = segment["chapter_start_frame"]
    for lane in value["lanes"]:
        offset = 0
        if set(lane) != {"voice_id", "audit", "chapter_masks"} or not isinstance(lane["audit"], dict):
            raise ValueError("Cached censorship lane audit is invalid")
        audit = lane["audit"]
        validate_mask_plan(audit, segment["spoken_text"], value["policy"], sample_rate=sample_rate,
                           frames=audit.get("frames"), audio_sha256=audit.get("audio_sha256"),
                           targets=audit.get("targets"))
        if "speaker_lanes" in segment:
            source_lane = next(item for item in segment["speaker_lanes"] if item["voice_id"] == lane["voice_id"])
            offset = source_lane["start_frame"]
            if (audit["frames"] != source_lane["end_frame"] - offset
                    or audit["audio_sha256"] != source_lane["audio_sha256"]):
                raise ValueError("Cached censorship timing differs from its original speaker audio")
        elif audit["frames"] < source_end:
            raise ValueError("Cached censorship timing leaves its original audio")
        expected = [{"source_start": mask["source_start"], "source_end": mask["source_end"],
                     "chapter_start_frame": chapter_start + max(offset + mask["mute_start_frame"], source_start) - source_start,
                     "chapter_end_frame": chapter_start + min(offset + mask["mute_end_frame"], source_end) - source_start}
                    for mask in audit["masks"]
                    if offset + mask["mute_end_frame"] > source_start and offset + mask["mute_start_frame"] < source_end]
        if lane["chapter_masks"] != expected:
            raise ValueError("Cached censorship frame mapping differs from its original audio")


LANE_FIELDS = ("role_id", "voice_id", "audio_sha256", "request_hash", "validation_key",
               "start_frame", "end_frame")


def _audio_hash_or_none(path):
    """A damaged stored FLAC fails the same integrity check as a changed WAV."""
    try:
        return audio_hash(path)
    except StoredAudioError:
        return None


LEGACY_MIX_METHOD = "aligned_fixed_average"
LANE_MIX_METHOD = "lane_recipe"


def mixture_identity(lanes, sample_rate, mix=None):
    """Bind the mixing recipe to each independently verified performer.

    ``mix`` is the recorded mix (or ``None`` for a version-1 average). A
    version-2 lane recipe also binds its plan: each lane's offset sits in its
    ``start_frame``, its gain and filter in ``plan``.
    """
    speaker_lanes = [{key: lane[key] for key in LANE_FIELDS} for lane in lanes]
    if mix is None or mix.get("version") == 1:
        return {"version": 1, "method": LEGACY_MIX_METHOD, "sample_rate": sample_rate,
                "speaker_lanes": speaker_lanes}
    return {"version": 2, "method": LANE_MIX_METHOD, "recipe": mix.get("recipe"),
            "recipe_version": mix.get("recipe_version"), "sample_rate": sample_rate,
            "plan": {key: mix.get("plan", {}).get(key) for key in ("gains", "filters")},
            "speaker_lanes": speaker_lanes}


def current_mixture(mix):
    """Whether a recorded mix is the current recipe's, so no re-mix is due.

    A version-1 average (or an older recipe version) is still a valid record
    of what was published; a render re-mixes it from the same verified takes.
    """
    from .lane_mix import RECIPE_VERSION
    return (isinstance(mix, dict) and mix.get("version") == 2 and mix.get("method") == LANE_MIX_METHOD
            and mix.get("recipe_version") == RECIPE_VERSION)


def mixture_validation_key(lanes):
    return digest({"method": "independently_verified_simultaneous_lanes", "version": 1,
                   "lanes": [{key: lane[key] for key in ("role_id", "voice_id", "audio_sha256", "validation_key")}
                             for lane in lanes]})


def mixture_audio_filename(lanes, key):
    """Describe a mixture by its stable cache key and verified performers."""
    return descriptive_audio_filename("simultaneous-mix", f"key-{key[:16]}",
                                      *(lane["voice_id"] for lane in lanes), suffix=".wav")


def _lane_samples(path):
    from .lane_mix import from_bytes
    from .stored_audio import open_wave
    with open_wave(path) as stream:
        return from_bytes(stream.readframes(stream.getnframes()))


def prepare_mixture(lanes, directory, *, sample_rate=44100, notify=print, preserve_lanes=False,
                    recipe=None, reproduce=None):
    """Cache a mix only after every lane has passed independent verification.

    ``recipe`` names a ``lane_mix`` recipe (default: ``tight``). ``reproduce``
    is an accepted mix record to rebuild exactly as published, including a
    version-1 fixed average from before lane recipes.
    """
    from .lane_mix import DEFAULT_RECIPE, MAX_LANES, plan_lanes
    if not isinstance(lanes, list) or len(lanes) < 2:
        raise ValueError("Simultaneous speech requires at least two verified lanes")
    if len(lanes) > MAX_LANES:
        raise ValueError(f"A simultaneous mix takes at most {MAX_LANES} verified lanes")
    legacy = isinstance(reproduce, dict) and reproduce.get("version") == 1
    if isinstance(reproduce, dict) and not legacy:
        recipe = reproduce.get("recipe")
    recipe = recipe or DEFAULT_RECIPE
    prepared, sources = [], []
    for lane in lanes:
        if (not isinstance(lane, dict) or not isinstance(lane.get("report"), dict)
                or lane["report"].get("passed") is not True):
            raise ValueError("Every simultaneous speaker must pass verification before mixing")
        path = regular_audio(lane["wav_path"])
        info = _wave_info(path, sample_rate)
        if not info["frames"] or audio_hash(path) != lane["audio_sha256"]:
            raise ValueError("Verified simultaneous speaker audio changed or is empty")
        prepared.append(dict(lane, start_frame=0, end_frame=info["frames"]))
        if not legacy:
            sources.append(_lane_samples(path))
    # Named characters have distinct roles; a collective voice's lanes share its role.
    if len({lane["voice_id"] for lane in prepared}) != len(prepared):
        raise ValueError("Simultaneous speaker voices must be distinct")
    plan = None
    if not legacy:
        plan = plan_lanes(prepared, sources, recipe, sample_rate)
        for lane, offset in zip(prepared, plan["offsets"]):
            lane["start_frame"], lane["end_frame"] = offset, offset + lane["end_frame"]
        described = {"version": 2, "recipe": recipe, "recipe_version": plan["recipe_version"],
                     "plan": {"gains": plan["gains"], "filters": plan["filters"]}}
        if isinstance(reproduce, dict) and (reproduce.get("recipe_version") != plan["recipe_version"]
                                            or reproduce.get("plan") != described["plan"]):
            raise ValueError("A recorded simultaneous mix used another recipe version; render again to re-mix it")
    identity = mixture_identity(prepared, sample_rate, None if legacy else described)
    key, frames = digest(identity), max(lane["end_frame"] for lane in prepared)
    directory = Path(directory)
    for parent in (directory, directory.parent):
        if parent.is_symlink():
            raise ValueError("Simultaneous mixture cache directories must not be symlinks")
    folder = directory / key

    def load():
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Simultaneous mixture cache must be a regular directory")
        record = read_json(regular_file(folder / "mix.json"))
        if not isinstance(record, dict):
            raise ValueError("Simultaneous mixture metadata must be an object")
        record = unsigned(record)
        if record is None:
            raise ValueError("Simultaneous mixture cache failed integrity checks")
        filename = validate_audio_filename(record.get("audio_file", "mix.wav"), suffix=".wav")
        wav = regular_audio(folder / filename)
        if (record.get("identity") != identity
                or record.get("format") != "audiobook-renderer-mix" or record.get("version") != 1
                or record.get("audio_sha256") != _audio_hash_or_none(wav)
                or _wave_info(wav, sample_rate)["frames"] != frames
                or record.get("frames") != frames):
            raise ValueError("Simultaneous mixture cache failed integrity checks")
        if legacy:
            mix = {"version": 1, "method": LEGACY_MIX_METHOD, "sample_rate": sample_rate,
                   "frames": frames, "cache_key": key, "audio_sha256": record["audio_sha256"],
                   "weight": 1 / len(prepared), "peak_amplitude": record["peak_amplitude"]}
        else:
            if type(record.get("scale")) is not float or not record["scale"] > 0:
                raise ValueError("Simultaneous mixture cache failed integrity checks")
            mix = {"version": 2, "method": LANE_MIX_METHOD, "recipe": recipe,
                   "recipe_version": plan["recipe_version"], "plan": deepcopy(described["plan"]),
                   "scale": record["scale"], "sample_rate": sample_rate, "frames": frames,
                   "cache_key": key, "audio_sha256": record["audio_sha256"],
                   "peak_amplitude": record["peak_amplitude"]}
        result = {"wav_path": str(wav.resolve()), "mix": mix,
                "speaker_lanes": [{key: value for key, value in lane.items() if key != "wav_path"}
                                  for lane in prepared]}
        if preserve_lanes:
            # These paths are private execution inputs, never voice assets or
            # transport artifacts. Retain original lanes for post-verification
            # masking before averaging, without changing the original mix key.
            result["censorship_lanes"] = deepcopy(prepared)
        return result

    if folder.exists() or folder.is_symlink():
        return load()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mix-", dir=directory) as temporary:
        stage = Path(temporary) / "ready"
        stage.mkdir()
        notify(f"Mixing {len(prepared)} independently verified simultaneous speakers"
               + ("" if legacy else f" ({recipe})"))
        filename = mixture_audio_filename(prepared, key)
        if legacy:
            mixed = mix_speakers(prepared, stage / filename, sample_rate=sample_rate)
        else:
            mixed = mix_lanes(sources, plan, stage / filename, sample_rate=sample_rate)
        record = {"format": "audiobook-renderer-mix", "version": 1, "identity": identity,
                  "frames": frames, "audio_sha256": mixed["audio_sha256"],
                  "peak_amplitude": mixed["peak_amplitude"], "audio_file": filename}
        if not legacy:
            record["scale"] = mixed["scale"]
            for lane in prepared:
                # The same check the fixed average makes after mixing.
                if audio_hash(regular_audio(lane["wav_path"])) != lane["audio_sha256"]:
                    raise ValueError("Verified simultaneous speaker audio changed before mixing")
        write_signed(stage / "mix.json", record)
        store_quietly(stage / filename, expected_sha256=mixed["audio_sha256"])
        try:
            os.rename(stage, folder)
        except OSError:
            if not folder.exists():
                raise
    return load()


def load_chapter(directory, *, ffprobe="ffprobe"):
    """Validate a complete checkpoint before exposing its audio or timings."""
    folder = Path(directory)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Chapter cache must be a regular directory")
    try:
        record = read_json(regular_file(folder / "chapter.json"))
        if not isinstance(record, dict):
            raise ValueError("Chapter cache metadata must be an object")
        record = unsigned(record)
        if (record is None or record.get("format") != "audiobook-renderer-chapter"
                or record.get("version") != 1 or digest(record["identity"]) != folder.name):
            raise ValueError("Chapter cache metadata failed integrity checks")
        chapter = deepcopy(record["chapter"])
        kind = record["identity"]["settings"]["chapter_format"]
        if kind not in {"m4a", "mp3"}:
            raise ValueError("Chapter cache encoding format is invalid")
        if "wav_file" not in record and "encoded_file" not in record and chapter["frames"]:
            wav, encoded = _legacy_audio_paths(folder, chapter, kind)
            return dict(chapter, wav_path=str(wav.resolve()),
                        encoded_path=str(encoded.resolve()), encoded_sha256=record["encoded_sha256"],
                        pcm_sha256=record["pcm_sha256"], normalization=record["normalization"],
                        cache_directory=str(folder.resolve()), cache_key=folder.name,
                        track_number=record["identity"]["ordinal"],
                        total_chapters=record["identity"]["total_chapters"],
                        context=deepcopy(record["identity"]["context"]),
                        settings=deepcopy(record["identity"]["settings"]))
        filename = record.get("wav_file")
        if filename is not None and (not isinstance(filename, str) or filename != Path(filename).name):
            raise ValueError("Chapter PCM filename must be a plain file")
        wav = regular_audio(folder / (filename or "chapter.wav"))
        if (_audio_hash_or_none(wav) != record["pcm_sha256"]
                or _wave_info(wav, chapter["sample_rate"]) != {
                    "sample_rate": chapter["sample_rate"], "channels": chapter["channels"],
                    "frames": chapter["frames"]}):
            raise ValueError("Chapter PCM failed integrity checks")
        _timings(chapter)
        encoded = None
        if chapter["frames"]:
            kind = record["identity"]["settings"]["chapter_format"]
            filename = record.get("encoded_file")
            if filename is not None and (not isinstance(filename, str) or filename != Path(filename).name):
                raise ValueError("Encoded chapter filename must be a plain file")
            encoded = regular_file(folder / (filename or f"chapter.{kind}"))
            if file_hash(encoded) != record["encoded_sha256"]:
                raise ValueError("Encoded chapter failed integrity checks")
            _check_encoded(encoded, chapter["frames"], chapter["sample_rate"], ffprobe=ffprobe)
        elif record["encoded_sha256"] is not None:
            raise ValueError("Empty chapter unexpectedly has encoded audio")
        return dict(chapter, wav_path=str(wav.resolve()),
                    encoded_path=str(encoded.resolve()) if encoded else None,
                    encoded_sha256=record["encoded_sha256"],
                    pcm_sha256=record["pcm_sha256"], normalization=record["normalization"],
                    cache_directory=str(folder.resolve()), cache_key=folder.name,
                    track_number=record["identity"]["ordinal"],
                    total_chapters=record["identity"]["total_chapters"],
                    context=deepcopy(record["identity"]["context"]),
                    settings=deepcopy(record["identity"]["settings"]))
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Incomplete or invalid chapter cache: {folder}") from exc


def _legacy_audio_paths(folder, chapter, kind):
    """Return legacy generic paths only when they are valid, ordinary files."""
    wav = regular_audio(folder / "chapter.wav")
    encoded = regular_file(folder / f"chapter.{kind}")
    return wav, encoded


def take_pause_timings(acceptance, clips=()):
    """Chunk ID -> expected text and word timings: verification's, else a saved alignment."""
    timings = {clip["chunk_id"]: clip["pause_alignment"] for clip in clips
               if isinstance(clip.get("pause_alignment"), dict)}
    for item in acceptance or ():
        report = item.get("report") if isinstance(item, dict) else None
        if (isinstance(report, dict) and isinstance(report.get("expected_text"), str)
                and isinstance(report.get("words"), list) and report["words"]):
            timings[item["chunk_id"]] = {"expected_text": report["expected_text"],
                                         "words": report["words"]}
    return timings


def prepare_chapter(chapter, clips, directory, *, book, render_settings, context, notify=print,
                    censorship_policy=None, acceptance=None):
    """Compose, level, and encode once; leave a complete chapter after later failures.

    ``acceptance`` supplies each take's word timings for in-take pause
    normalization; those timings join the chapter identity when used.
    """
    settings = chapter_settings(render_settings, censorship_policy=censorship_policy)
    take_timings = (take_pause_timings(acceptance, clips)
                    if settings["normalize_pauses"] and settings["normalize_take_pauses"] else {})
    directory = Path(directory)
    for candidate in (directory, directory.parent):
        if candidate.is_symlink():
            raise ValueError("Chapter cache directories must not be symlinks")
    from .voice_sound import clip_spans, spans_identity, validate_chapter_sounds, validate_line_spaces
    sounds = validate_chapter_sounds(chapter.get("voice_effects"))
    line_spaces = validate_line_spaces(chapter.get("line_spaces"))
    # A voice's own sound and a line's space (``voice_sound``): where in each take they apply; word
    # timings place a turn change.
    sound_timings = take_pause_timings(acceptance, clips) if sounds or line_spaces else {}
    sound_spans, unapplied = {}, {}
    # Lines different characters say at once are mixed over the line before them (line_overlap).
    from .line_overlap import joins, validate as validate_line_overlaps
    clips, overlap_problems = joins(clips, validate_line_overlaps(chapter.get("line_overlaps")),
                                    settings["sample_rate"])
    clip_identity = []
    for clip_index, clip in enumerate(clips):
        item = {key: deepcopy(value) for key, value in clip.items()
                if key not in {"wav_path", "censorship", "censorship_lanes", "pause_alignment"}}
        if "censorship" in settings:
            if "censorship" in clip:
                item["censorship"] = deepcopy(clip["censorship"])
            if "censorship_lanes" in clip:
                item["censorship_lanes"] = [
                    {key: deepcopy(value) for key, value in lane.items() if key != "wav_path"}
                    for lane in clip["censorship_lanes"]]
        item["audio_sha256"] = (audio_hash(clip["wav_path"])
                                if clip.get("wav_path") is not None else None)
        if clip.get("chunk_id") in take_timings:
            item["take_pause_timing_sha256"] = digest(take_timings[clip["chunk_id"]])
        preset = (clip.get("segment", {}).get("voice_effect") or {}).get("preset")
        if preset and clip.get("wav_path") is not None:
            # Only effected clips carry the recipe, so other chapters keep their identity.
            from .voice_effects import recipe
            item["voice_effect_recipe"] = recipe(preset)
        spans, problem = clip_spans(clip, sounds, sound_timings, line_spaces)
        if spans:
            # Only clips with a voice sound carry it, so other clips (and chapters) keep their identity.
            sound_spans[clip_index] = spans
            item["voice_sound"] = spans_identity(spans)
        elif problem:
            unapplied.setdefault(problem, 0)
            unapplied[problem] += 1
            item["voice_sound_unapplied"] = problem
        clip_identity.append(item)
    ordinal = chapter.get("_ordinal", chapter.get("number", 1))
    total = chapter.get("_total_chapters", context.get("total_chapters", ordinal))
    metadata = {key: deepcopy(chapter[key]) for key in ("id", "title", "number", "script_path", "audio_stem")
                if key in chapter}
    chapter_label = f"{metadata.get('number', ordinal)} / {total}"
    identity = {"context": deepcopy(context), "chapter": metadata, "book": deepcopy(book),
                "settings": settings, "clips": clip_identity, "ordinal": ordinal, "total_chapters": total}
    if chapter.get("murmurs"):
        # Crowd murmur beds (``murmur``): path-free keys and audio hashes.
        identity["murmurs"] = deepcopy(chapter["murmurs"])
    key = digest(identity)
    folder = directory / key
    if folder.exists() or folder.is_symlink():
        result = load_chapter(folder, ffprobe=settings["ffprobe"])
        if clips:
            notify(f"Reusing completed chapter {chapter_label}: {metadata['title']}")
        return result
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".chapter-", dir=directory) as temporary:
        stage = Path(temporary) / "ready"
        stage.mkdir()
        if clips:
            notify(f"Assembling chapter {chapter_label}: {metadata['title']}")
        for problem, count in overlap_problems.items():
            notify(f"{count} line(s) of chapter {chapter_label} the text says are said over the line before "
                   f"them follow it instead: {problem}")
        for problem, count in unapplied.items():
            notify(f"{count} passage(s) of chapter {chapter_label} keep their recorded sound without their "
                   f"voices' effects: {problem}")
        composed = compose_chapter(
            clips, stage / f"{chapter_audio_stem(metadata)}.wav", sample_rate=settings["sample_rate"],
            paragraph_pause_ms=settings["paragraph_pause_ms"],
            blank_pause_ms=settings["blank_pause_ms"], bracket_pause_ms=settings["bracket_pause_ms"],
            normalize_pauses=settings["normalize_pauses"],
            sentence_pause_ms=settings["sentence_pause_ms"], clause_pause_ms=settings["clause_pause_ms"],
            censorship_policy=censorship_policy, ffmpeg=settings["ffmpeg"],
            normalize_take_pauses=settings["normalize_take_pauses"], take_timings=take_timings,
            level_takes=settings["level_takes"], take_level_tolerance_db=settings["take_level_tolerance_db"],
            voice_sounds=sound_spans)
        composed.update(metadata)
        if chapter.get("murmurs") and composed["frames"]:
            from .murmur import apply_beds
            notify(f"Mixing the crowd murmur under chapter {chapter_label}")
            apply_beds(composed["wav_path"], composed["segments"], chapter["murmurs"], directory.parent,
                       settings["sample_rate"])
        normalization = _normalize(Path(composed["wav_path"]), settings)
        encoded = None
        if composed["frames"]:
            notify(f"Encoding chapter {chapter_label}: {metadata['title']}")
            encoded = encode_chapter(
                composed, stage / f"{chapter_audio_stem(metadata)}.{settings['chapter_format']}", book=book,
                ordinal=ordinal, total_chapters=total, chapter_format=settings["chapter_format"],
                aac_bitrate=settings["aac_bitrate"], mp3_bitrate=settings["mp3_bitrate"],
                ffmpeg=settings["ffmpeg"], ffprobe=settings["ffprobe"])
        for clip, expected in zip(clips, clip_identity):
            if (clip.get("wav_path") is not None
                    and audio_hash(clip["wav_path"]) != expected["audio_sha256"]):
                raise ValueError("Verified clip changed during chapter preparation")
        record = {"format": "audiobook-renderer-chapter", "version": 1, "identity": identity,
                  "chapter": {key: value for key, value in composed.items() if key != "wav_path"},
                  "wav_file": Path(composed["wav_path"]).name,
                  "encoded_file": Path(encoded["path"]).name if encoded else None,
                  "normalization": normalization, "pcm_sha256": file_hash(composed["wav_path"]),
                  "encoded_sha256": encoded["sha256"] if encoded else None}
        write_signed(stage / "chapter.json", record)
        store_quietly(composed["wav_path"], expected_sha256=record["pcm_sha256"])
        try:
            os.rename(stage, folder)
        except OSError:
            if not folder.exists():
                raise
            # A concurrent producer must have published exactly the same identity.
            return load_chapter(folder, ffprobe=settings["ffprobe"])
    result = load_chapter(folder, ffprobe=settings["ffprobe"])
    if result["encoded_path"]:
        notify(f"Chapter {chapter_label} ready: {result['encoded_path']}")
    elif clips:
        # Zero frames with clips is unexpected and stays reported; a chapter
        # with no clips has no speech work and stays hidden like the M4B.
        notify(f"Chapter {chapter_label} is empty; recorded as skipped")
    return result


def reencode_chapter(chapter, directory, *, book, render_settings, context, notify=print,
                     censorship_policy=None, total_chapters=None, title=None):
    """Publish a new encoding checkpoint from existing, validated chapter PCM.

    ``total_chapters`` and ``title`` retag display metadata while reusing the
    verified PCM and its synchronization.
    """
    settings = chapter_settings(render_settings, censorship_policy=censorship_policy)
    source = load_chapter(chapter["cache_directory"], ffprobe=settings["ffprobe"])
    encoding_keys = {"chapter_format", "aac_bitrate", "mp3_bitrate", "ffmpeg", "ffprobe"}
    if ({key: value for key, value in source["settings"].items() if key not in encoding_keys}
            != {key: value for key, value in settings.items() if key not in encoding_keys}):
        raise ValueError("Re-encoding cannot change chapter PCM settings or censorship")
    original = read_json(regular_file(Path(source["cache_directory"]) / "chapter.json"))
    identity = deepcopy(original["identity"])
    if identity["book"] != book:
        raise ValueError("Re-encoding requires the original chapter book metadata")
    identity.update(settings=settings, context=deepcopy(context))
    if total_chapters is not None:
        if type(total_chapters) is not int or total_chapters < identity["ordinal"]:
            raise ValueError("A chapter's total must include its own track number")
        identity["total_chapters"] = total_chapters
    if title is not None:
        identity["chapter"]["title"] = title
    directory = Path(directory)
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError("Chapter cache directories must not be symlinks")
    folder = directory / digest(identity)
    if folder.exists() or folder.is_symlink():
        return load_chapter(folder, ffprobe=settings["ffprobe"])
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".chapter-", dir=directory) as temporary:
        stage = Path(temporary) / "ready"
        stage.mkdir()
        wav = stage / f"{chapter_audio_stem(identity['chapter'])}.wav"
        link_audio(source["wav_path"], wav)
        encoded = None
        if source["frames"]:
            notify(f"Re-encoding chapter {source['number']} / {identity['total_chapters']}: {identity['chapter']['title']}")
            encoded = encode_chapter(
                dict(source, wav_path=str(wav), title=identity["chapter"]["title"]),
                stage / f"{chapter_audio_stem(identity['chapter'])}.{settings['chapter_format']}",
                book=book, ordinal=identity["ordinal"], total_chapters=identity["total_chapters"],
                chapter_format=settings["chapter_format"], aac_bitrate=settings["aac_bitrate"],
                mp3_bitrate=settings["mp3_bitrate"], ffmpeg=settings["ffmpeg"], ffprobe=settings["ffprobe"])
        if audio_hash(wav) != original["pcm_sha256"]:
            raise ValueError("Chapter PCM changed during re-encoding")
        record = {key: deepcopy(value) for key, value in original.items() if key != "record_sha256"}
        record.update(identity=identity, wav_file=wav.name,
                      encoded_file=Path(encoded["path"]).name if encoded else None,
                      encoded_sha256=encoded["sha256"] if encoded else None)
        record["chapter"]["title"] = identity["chapter"]["title"]
        write_signed(stage / "chapter.json", record)
        store_quietly(wav, expected_sha256=record["pcm_sha256"])
        try:
            os.rename(stage, folder)
        except OSError:
            if not folder.exists():
                raise
    return load_chapter(folder, ffprobe=settings["ffprobe"])
