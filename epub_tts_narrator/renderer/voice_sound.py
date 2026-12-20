"""How a voice sounds once it is recorded: an effect, its strength and a space, chosen by a person per voice.

A voice's sound is a book-local choice (``voice-effects.json``, nearest book
first, inherited by later books of the series), set in the cast screen's
effects dialog (``E``). It is applied to every line of that voice, dialogue and
narration alike, while the chapter is composed, exactly as a line's equipment
effect (``voice_effects``) is: the accepted take stays dry, so verification,
censorship, silence trimming and chapter continuity history all hear the
original audio. The processed copy is the take's length plus its reverb's
``tail_seconds``: the composer writes the take where it always goes and mixes
what follows its last written frame into the pause after it (and over the next
line's start when the pause is shorter), so a hall rings on as it would in the
room, while every timing and the chapter's length stay as they were. A line
that also has an equipment effect hears the voice's sound first, then the
equipment ("a ghost over the radio").

Nothing is synthesized again when a sound changes: the render plan carries the
sounds of the voices each chapter uses (``attach``), so only those chapters
change identity and are put together again from their saved takes.

A continuous paragraph take spoken by several voices is cut between the turns
whose sounds differ, at the quiet stretch the verifier's word timings place
between them (``take_pauses.turn_cuts``); a boundary that cannot be placed
leaves the take as it was recorded, and the chapter's log says so.

The chains are standard FFmpeg filters only (``afir`` convolves with a
decaying noise impulse ``aevalsrc`` makes, so a space needs no impulse file),
deterministic, and part of each processed clip's chapter identity
(``recipe``), so changing one recomposes only the chapters it reaches.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .common import digest
from .sound_stages import band, drive, level_db, noise, quieter, reverb as _reverb

EFFECTS_FILENAME = "voice-effects.json"
RECIPE_VERSION = 3  # 2: reverb tails run on past the line; 3: steep bands, saturation, line noise, a wall's level
SNAPSHOT_KEY = "_voice_sound_snapshot"  # frozen per render invocation in its configuration


# name -> (label, what it sounds like, stages). A stage is a linear FFmpeg chain, or a
# graph template with {i}/{o} (its input/output labels), {p} (its own label prefix) and {rate}
# (``sound_stages``, which also says what makes an effect heard).
EFFECTS = {
    "digital": ("Digital", "bit and sample-rate reduction, narrow band, light compression: a machine's voice", [
        band(250, 5000, low_order=2, high_order=3) + ",acrusher=bits=6:samples=4:mode=lin:aa=0.3:mix=0.85,"
        "acompressor=threshold=0.1:ratio=4:attack=5:release=80:makeup=2"]),
    "synthetic": ("Synthetic", "a chorus of slightly different copies, a slow phaser and a bright EQ: smooth, not quite human", [
        "chorus=0.6:0.9:18|27|36:0.5|0.45|0.4:0.4|0.55|0.7:2|2.6|3.2,"
        "aphaser=in_gain=0.7:out_gain=0.9:delay=2:decay=0.4:speed=0.3:type=t,equalizer=f=2600:t=q:w=1.2:g=6,"
        "equalizer=f=280:t=q:w=1:g=-5,highpass=f=110"]),
    "robot": ("Robot", "a robotized voice (the vocoder equipment effect)", [
        "afftfilt=real='hypot(re,im)':imag='0':win_size=512:overlap=0.75,highpass=f=120,volume=0.9"]),
    "doubled": ("Doubled", "a slightly delayed, detuned copy of the voice under it: two of one person", [
        "[{i}]asplit=2[{p}a][{p}b];[{p}b]asetrate={rate}*1.012,aresample={rate},atempo=0.98814,"
        "adelay=delays=24:all=1,vibrato=f=0.7:d=0.03[{p}c];"
        "[{p}a][{p}c]amix=inputs=2:weights='0.75 0.6':normalize=0:duration=first[{o}]"]),
    "ghostly": ("Ghostly", "thin, airy highs, a slow flanger and a long, faint reverb", [
        "highpass=f=320,lowpass=f=6500,flanger=delay=3:depth=4:regen=-20:width=60:speed=0.12,volume=1.1",
        _reverb(2.2, 2.8, 4500, 0.28, delay_ms=30)]),
    "monstrous": ("Monstrous", "a much lower copy of the voice mixed in, the same length", [
        "[{i}]asplit=2[{p}a][{p}b];[{p}b]asetrate={rate}*0.7,aresample={rate},atempo=1.428571,"
        "lowpass=f=2500,volume=1.3[{p}c];[{p}a]lowpass=f=6000[{p}d];"
        "[{p}d][{p}c]amix=inputs=2:weights='0.55 0.8':normalize=0:duration=first[{o}]"]),
    "in_head": ("In the head", "close and intimate with a soft, wide reverb: telepathy, mind-speech", [
        "highpass=f=100,equalizer=f=180:t=q:w=1:g=2.5,equalizer=f=3500:t=q:w=1.5:g=-2,"
        "acompressor=threshold=0.2:ratio=2.5:attack=8:release=120",
        _reverb(2.2, 3.0, 3000, 0.3)]),
    "through_wall": ("Through a wall", "only the lows, quieter, in the next room: heard from the next room", [
        quieter(band(60, 480, low_order=1, high_order=4) + ",equalizer=f=140:t=q:w=1:g=5,"
                "acompressor=threshold=0.2:ratio=2:attack=10:release=150", -9.0),
        _reverb(0.5, 9, 800, 0.45, delay_ms=10)]),
    "old_recording": ("Old recording", "a narrow band, a slow wow, hiss and crackle: a gramophone or an old tape", [
        band(320, 3300, low_order=3, high_order=3) + ",acompressor=threshold=0.12:ratio=4:attack=5:release=70,"
        "vibrato=f=0.55:d=0.015,acrusher=bits=10:mix=0.25",
        noise(0.0035, 1500, 7000, crackle=0.0004)]),
    "megaphone": ("Megaphone", "a loud, narrow, ringing and distorted horn", [
        band(550, 3800, low_order=3, high_order=4) + ",aecho=0.9:0.8:1.2:0.4,equalizer=f=1900:t=q:w=1:g=7,"
        "acompressor=threshold=0.08:ratio=8:attack=2:release=40:makeup=2," + drive(4) + "," + band(550, 3800)]),
}


def _equipment(preset):
    from .voice_effects import CHAINS
    return list(CHAINS[preset])


# The equipment effects a line can have are voice effects too.
EQUIPMENT = {"radio": ("Radio", "a band-limited, compressed two-way radio"),
             "phone": ("Phone", "a telephone line"),
             "helmet": ("Helmet", "inside a helmet: muffled, with a short reflection"),
             "pa": ("Public address", "a public address system in a large space"),
             "underwater": ("Underwater", "dull and wobbling, with a close echo")}
for _name, (_label, _words) in EQUIPMENT.items():
    EFFECTS[_name] = (_label, _words, _equipment(_name))

SPACES = {
    "small_room": ("Small room", "a small room's close reflections", [_reverb(0.35, 18, 6000, 0.18)]),
    "hall": ("Hall", "a large hall's reverb", [_reverb(1.6, 4.5, 5000, 0.22, delay_ms=20)]),
    "vast": ("Vast space", "a vast space: a cathedral, a cavern", [_reverb(3.5, 1.8, 4500, 0.25, delay_ms=50)]),
}

# How much of the effect is heard over the dry voice.
STRENGTHS = {"light": 0.35, "medium": 0.65, "strong": 1.0}
DEFAULT_STRENGTH = "strong"


def validate_setting(value):
    """A voice's sound: ``{"effect"?, "strength"?, "space"?}``; ``{}`` is none (and clears an earlier book's)."""
    if not isinstance(value, dict) or set(value) - {"effect", "strength", "space"}:
        raise ValueError("A voice's sound has only an effect, its strength and a space")
    if "effect" in value and value["effect"] not in EFFECTS:
        raise ValueError(f"Unknown voice effect {value['effect']!r}; choose one of {', '.join(EFFECTS)}")
    if "strength" in value:
        if "effect" not in value:
            raise ValueError("A strength belongs to an effect")
        if value["strength"] not in STRENGTHS:
            raise ValueError(f"An effect's strength is one of {', '.join(STRENGTHS)}")
    if "space" in value and value["space"] not in SPACES:
        raise ValueError(f"Unknown space {value['space']!r}; choose one of {', '.join(SPACES)}")
    return value


def normalized(value):
    """``value`` without its default strength, so one sound has one spelling (and one identity)."""
    validate_setting(value)
    result = {key: value[key] for key in ("effect", "strength", "space") if key in value}
    if result.get("strength") == DEFAULT_STRENGTH:
        del result["strength"]
    return result


def words(value):
    """``"Robot (light), in a hall"`` for showing a person; ``"none"`` for no sound."""
    if not value:
        return "none"
    parts = []
    if value.get("effect"):
        strength = value.get("strength", DEFAULT_STRENGTH)
        parts.append(EFFECTS[value["effect"]][0] + ("" if strength == DEFAULT_STRENGTH else f" ({strength})"))
    if value.get("space"):
        parts.append(("in a " if parts else "In a ") + SPACES[value["space"]][0].lower())
    return ", ".join(parts)


# Saved choices ------------------------------------------------------------------


def _setting():
    from .book_voice_settings import VoiceSetting
    return VoiceSetting(
        filename=EFFECTS_FILENAME, record_format="audiobook-book-voice-effects", field="effects",
        validate=validate_setting,
        invalid_message="Invalid book voice effects or effects belong to another book/series",
        unknown_voice_message="Book voice effects must use voice IDs from this book",
        busy_message="Book voice effects are being edited; retry after the current edit")


def voice_sounds(bundle, config, *, include_cleared=False):
    """Each voice's chosen sound, nearest book first; ``{}`` (none, clearing an earlier book's) only on request."""
    from .book_context import resolve_book_config
    from .book_voice_settings import any_book_settings, nearest_book_settings
    if config is None:
        return {}
    config = resolve_book_config(bundle, config)
    if not any_book_settings(_setting(), bundle, config):
        return {}
    values = nearest_book_settings(_setting(), bundle, config)
    return values if include_cleared else {voice_id: value for voice_id, value in values.items() if value}


def own_voice_sounds(bundle, config):
    """This book's own saved sounds (``{}`` values included)."""
    from .book_voice_settings import read_book_setting
    return read_book_setting(_setting(), bundle, config["voices"]["series_id"])


def save_voice_sound(bundle, config, voice_id, value):
    """Save a voice's sound for this book and the books continuing it.

    ``{}`` means none, also over an earlier book's choice; ``None`` removes this
    book's own choice, so an earlier book's applies again. Nothing is rendered
    again: the chapters with this voice are put together again from their takes.
    """
    from .book_voice_settings import save_book_setting
    save_book_setting(_setting(), bundle, config, voice_id, None if value is None else normalized(value))


# The render plan --------------------------------------------------------------


def snapshot(bundle, config):
    """The sounds in effect for one render invocation (frozen like every other book-local choice)."""
    return voice_sounds(bundle, config)


def chapter_voices(chapter):
    """Every voice that speaks in ``chapter``: lines, paragraph turns, ensemble performers, joint speakers."""
    from .bundle import chunk_speakers
    return {speaker["voice_id"] for chunk in chapter.get("chunks", []) if not chunk.get("silent_control")
            for speaker in chunk_speakers(chunk)}


def attach(plan, sounds):
    """``plan`` with each chapter's ``voice_effects``: the sounds of the voices it uses, only where one has one.

    Chapters none of whose voices has a sound are unchanged, so their identity
    and checkpoints stay as they were.
    """
    if not sounds:
        return plan
    chapters = []
    for chapter in plan["chapters"]:
        used = {voice_id: deepcopy(sounds[voice_id]) for voice_id in sorted(chapter_voices(chapter))
                if sounds.get(voice_id)}
        chapters.append(dict(chapter, voice_effects=used) if used else chapter)
    return dict(plan, chapters=chapters)


def validate_line_spaces(value):
    """A chapter's ``line_spaces`` (segment id -> a space the text gives that line, ``bundle.make_plan``)."""
    if value is None:
        return {}
    if (not isinstance(value, dict) or any(not isinstance(key, str) or not key for key in value)
            or any(space not in SPACES for space in value.values())):
        raise ValueError("Invalid chapter line spaces")
    return value


def line_setting(sound, space):
    """A voice's ``sound`` heard in a line's ``space``: the line's space takes the place of the voice's own."""
    if not space:
        return sound or {}
    return normalized(dict(sound or {}, space=space))


def validate_chapter_sounds(value):
    """A chapter's ``voice_effects`` as the composer receives it (also from a remote client)."""
    if value is None:
        return {}
    if not isinstance(value, dict) or any(not isinstance(key, str) or not key for key in value):
        raise ValueError("Invalid chapter voice effects")
    for setting in value.values():
        validate_setting(setting)
    return value


# Processing ---------------------------------------------------------------------


def stages(setting=None, preset=None):
    """The ordered stages for a voice's sound, then a line's equipment ``preset``."""
    result = []
    if setting and setting.get("effect"):
        effect = EFFECTS[setting["effect"]][2]
        strength = STRENGTHS[setting.get("strength", DEFAULT_STRENGTH)]
        if strength < 1:
            result.append(("mix", strength, effect))
        else:
            result.extend(("stage", stage) for stage in effect)
    if setting and setting.get("space"):
        result.extend(("stage", stage) for stage in SPACES[setting["space"]][2])
    if preset:
        result.extend(("stage", stage) for stage in _equipment(preset))
    return result


def sound_level_db(setting=None, preset=None):
    """How far from the dry voice's level the sound is heard (a voice through a wall is quieter), in dB."""
    total = 0.0
    for item in stages(setting, preset):
        total += level_db([item[1]]) if item[0] == "stage" else item[1] * level_db(item[2])
    return round(total, 6)


def tail_seconds(setting=None, preset=None):
    """How long the sound rings on after the voice stops (its reverbs, one after another)."""
    return round(sum(getattr(item[1], "tail", 0.0) if item[0] == "stage"
                     else sum(getattr(stage, "tail", 0.0) for stage in item[2])
                     for item in stages(setting, preset)), 6)


def tail_frames(setting, preset, sample_rate):
    return round(tail_seconds(setting, preset) * sample_rate)


def _stage(stage, i, o, p):
    if "{i}" not in stage:
        return f"[{i}]{stage}[{o}]"
    return stage.replace("{i}", i).replace("{o}", o).replace("{p}", p)


def _render(items, source, target, prefix):
    parts, label = [], source
    for index, item in enumerate(items):
        out = target if index == len(items) - 1 else f"{prefix}s{index}"
        p = f"{prefix}{index}_"
        if item[0] == "stage":
            parts.append(_stage(item[1], label, out, p))
        else:
            _, strength, effect = item
            parts.append(f"[{label}]asplit=2[{p}dry][{p}in]")
            parts.append(_render([("stage", stage) for stage in effect], f"{p}in", f"{p}wet", f"{p}e"))
            parts.append(f"[{p}dry][{p}wet]amix=inputs=2:weights='{1 - strength:g} {strength:g}'"
                         f":normalize=0:duration=first[{out}]")
        label = out
    return ";".join(parts)


def graph(setting=None, preset=None, *, rate="{rate}", frames="{frames}"):
    """The FFmpeg filter graph from input ``0:a`` to ``out``: ``frames`` long, the input and its tail.

    The input is padded with silence first, so a reverb has something to ring into.
    """
    items = stages(setting, preset)
    if not items:
        raise ValueError("No voice effect to apply")
    tail = tail_seconds(setting, preset)
    body = _render(items, "padded", "fx", "v")
    head = f"[0:a]apad=pad_dur={tail:g}[padded];" if tail else "[0:a]anull[padded];"
    text = (f"{head}{body};[fx]apad,atrim=end_sample={frames},"
            "aformat=sample_fmts=s16:channel_layouts=mono[out]")
    return text.replace("{rate}", str(rate)).replace("{frames}", str(frames))


def recipe(setting=None, preset=None):
    """The identity of one processing: the sound, the equipment and the exact graph."""
    return {"version": RECIPE_VERSION, "sound": normalized(setting or {}), "preset": preset,
            "graph_sha256": digest(graph(setting, preset)), "level_db": sound_level_db(setting, preset)}


def apply_sound(source, target, setting=None, preset=None, *, ffmpeg, sample_rate, run=None):
    """Write ``source`` with a voice's sound (then a line's equipment ``preset``) at ``target``.

    The result is the source's frames followed by the sound's tail
    (``tail_frames``); the first part is where the take was, frame for frame.
    """
    from .assembly import _run, _wave_info
    from .stored_audio import tool_path
    source, target = Path(source), Path(target)
    frames = _wave_info(source, sample_rate)["frames"]
    total = frames + tail_frames(setting, preset, sample_rate)
    if target.exists() or target.is_symlink():
        raise ValueError(f"Output already exists: {target}")
    (run or _run)([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                   "-protocol_whitelist", "file,pipe", "-i", str(tool_path(source)),
                   "-filter_complex", graph(setting, preset, rate=sample_rate, frames=total), "-map", "[out]",
                   "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(target)])
    result = _wave_info(target, sample_rate)["frames"]
    if result != total:
        raise ValueError(f"The voice effect ({words(setting)}) changed the clip length ({total} -> {result} frames)")
    _match_level(source, target, frames, sound_level_db(setting, preset))
    return target


def _match_level(dry, wet, frames=None, offset_db=0.0):
    """Give ``wet`` the loudness (RMS) of ``dry``, never past full scale: an effect changes how a voice sounds,
    not how loud it is beside the other voices of the chapter, unless the effect is heard further off
    (``offset_db``, a voice through a wall). Only its first ``frames`` (the take's own, not the tail) are
    measured."""
    import math
    import wave
    from array import array
    reference, processed = _samples(dry), _samples(wet)
    if not processed:
        return
    level = math.sqrt(sum(value * value for value in reference) / max(1, len(reference)))
    measured = processed[:frames] if frames else processed
    current = math.sqrt(sum(value * value for value in measured) / max(1, len(measured)))
    peak = max(abs(value) for value in processed)
    if not level or not current or not peak:
        return
    gain = min(level / current * 10 ** (offset_db / 20), 32767 / peak)
    if abs(gain - 1) < 0.01:
        return
    with wave.open(str(wet), "rb") as audio:
        rate = audio.getframerate()
    scaled = array("h", (max(-32768, min(32767, round(value * gain))) for value in processed))
    with wave.open(str(wet), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(scaled.tobytes())


# Which parts of a take hear which sound -------------------------------------------

CROSSFADE_MS = 10


def clip_spans(clip, sounds, take_timings=None, line_spaces=None):
    """``(spans, problem)``: the frames of ``clip``'s take each sound covers, or why none can be applied.

    ``spans`` is ``[(start, end, setting)]`` covering the take (``end=None`` is
    its last frame), or ``[]`` when no voice of the clip has a sound. A take
    several voices speak together (a joint line, a crowd lane mix) is processed
    whole when they all share one sound, else left as recorded; a paragraph
    take is cut between turns whose sounds differ (``take_pauses.turn_cuts``).
    ``line_spaces`` (segment id -> space) puts a line in the space the text
    gives it, in place of its voice's own space (``line_setting``).
    """
    from .bundle import chunk_speakers
    sounds, line_spaces = sounds or {}, line_spaces or {}
    if not (sounds or line_spaces) or clip.get("wav_path") is None:
        return [], None
    turns = clip.get("paragraph_turns")
    if not turns:
        space = line_spaces.get(clip["segment"].get("id"))
        found = {digest(setting): setting for setting in
                 (line_setting(sounds.get(speaker["voice_id"]), space) for speaker in chunk_speakers(clip))}
        if len(found) > 1:
            return [], "its voices are heard together and have different effects"
        setting = next(iter(found.values()), {})
        return ([(0, None, setting)] if setting else []), None
    settings = [line_setting(sounds.get(turn["segment"].get("voice_id")), line_spaces.get(turn["segment"].get("id")))
                for turn in turns]
    if not any(settings):
        return [], None
    if all(setting == settings[0] for setting in settings):
        return [(0, None, settings[0])], None
    offsets, position, changes = [], 0, []
    for index, turn in enumerate(turns[:-1]):
        position += len(turn["spoken_text"])
        if settings[index] != settings[index + 1]:
            offsets.append(position)
            changes.append(index + 1)
    timing = (take_timings or {}).get(clip["chunk_id"])
    if not timing or timing.get("expected_text") != clip["spoken_text"]:
        return [], "the take has no word timings to find where its voices change"
    from .take_pauses import turn_cuts
    cuts = turn_cuts(clip["wav_path"], clip["spoken_text"], timing.get("words"), offsets)
    if any(cut is None for cut in cuts):
        return [], "no pause was found where its voices change"
    spans, start = [], 0
    for cut, change in zip(cuts, changes):
        spans.append((start, cut, settings[change - 1]))
        start = cut
    spans.append((start, None, settings[-1]))
    return spans, None


def apply_spans(source, target, spans, preset=None, *, ffmpeg, sample_rate, directory, run=None):
    """Write ``source`` with each span's sound (and ``preset`` over all of it) at ``target``.

    Each span is processed on its own (the take with everything outside the span
    silent, faded over ``CROSSFADE_MS`` at a cut, which lies in a pause) and the
    results are summed, so one voice's reverb rings on under the turn after it.
    The result is the take's frames followed by the longest tail.
    """
    import wave
    from array import array
    from .assembly import _wave_info
    source, target, directory = Path(source), Path(target), Path(directory)
    frames = _wave_info(source, sample_rate)["frames"]
    if len(spans) == 1:
        return apply_sound(source, target, spans[0][2] or None, preset, ffmpeg=ffmpeg, sample_rate=sample_rate,
                           run=run)
    dry = _samples(source)
    fade = max(1, round(sample_rate * CROSSFADE_MS / 1000))
    parts = []
    for index, (start, end, setting) in enumerate(spans):
        end = frames if end is None else end
        part = array("h", bytes(2 * frames))
        for frame in range(max(0, start - fade // 2), min(frames, end + fade - fade // 2)):
            weight = 1.0
            if index and frame < start + fade - fade // 2:
                weight = (frame - (start - fade // 2) + 0.5) / fade
            if index + 1 < len(spans) and frame >= end - fade // 2:
                weight = min(weight, 1 - (frame - (end - fade // 2) + 0.5) / fade)
            part[frame] = int(round(dry[frame] * weight))
        isolated = directory / f"{target.stem}-turn-{index}-dry.wav"
        with wave.open(str(isolated), "wb") as output:
            output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            output.writeframes(part.tobytes())
        if setting or preset:
            processed = directory / f"{target.stem}-turn-{index}-with-sound.wav"
            apply_sound(isolated, processed, setting or None, preset, ffmpeg=ffmpeg, sample_rate=sample_rate,
                        run=run)
            parts.append(_samples(processed))
        else:
            parts.append(part)
    length = max(len(part) for part in parts)
    total = [0] * length
    for part in parts:
        for frame, value in enumerate(part):
            total[frame] += value
    result = array("h", (max(-32768, min(32767, value)) for value in total))
    with wave.open(str(target), "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(result.tobytes())
    return target


def _samples(path):
    from array import array
    from .stored_audio import open_wave
    with open_wave(path) as audio:
        data = array("h", audio.readframes(audio.getnframes()))
    return data


def spans_identity(spans):
    """Path-free identity of where each sound applies in one take."""
    return [{"start": start, "end": end, "recipe": recipe(setting) if setting else None}
            for start, end, setting in spans]


# Listening in the cast screen ------------------------------------------------------


def listening_take(work_dir, voice_id, asset_hash):
    """One of ``voice_id``'s accepted takes in the book's render work, a single voice speaking: a path, or None.

    Only a take spoken from the voice's current recording (``asset_hash``, its
    voice store binding's) counts: a take made before the voice was given a new
    recording, or had its recording shifted, sounds like the voice it was.
    A take of 4 to 12 seconds is preferred (long enough to hear a space, short
    enough to compare); otherwise the longest one there is.
    """
    from .common import read_json
    from .stored_audio import locate
    clips = Path(work_dir or "", "clips")
    if not work_dir or not clips.is_dir():
        return None
    best = None
    for accepted in sorted(clips.glob("*/accepted.json")):
        try:
            record = read_json(accepted)
        except (OSError, ValueError):
            continue
        chunk = (record.get("request") or {}).get("chunk") or {} if isinstance(record, dict) else {}
        turns = chunk.get("paragraph_turns") or [chunk]
        voices = {(turn.get("segment") or {}).get("voice_id") for turn in turns}
        if voices != {voice_id} or chunk.get("ensemble") or (chunk.get("segment") or {}).get("voice_effect"):
            continue
        request = record.get("request") or {}
        assets = ({request.get("voice_asset_hash")} if request.get("kind") == "speech"
                  else set((request.get("voice_assets") or {}).values()))
        if assets != {asset_hash}:
            continue
        path = locate(accepted.parent / str(record.get("audio_file", "")))
        if not record.get("audio_file") or not path.is_file():
            continue
        seconds = (record.get("report") or {}).get("metrics", {}).get("duration_seconds")
        seconds = seconds if isinstance(seconds, (int, float)) else len(chunk.get("spoken_text") or "") / 15
        score = (0 if 4 <= seconds <= 12 else 1, -seconds if seconds > 12 else seconds - 12)
        candidate = (score, str(accepted.parent / record["audio_file"]))
        if best is None or candidate < best:
            best = candidate
    return best[1] if best else None


def preview(source, directory, voice_id, setting=None, *, pitch=0, ffmpeg, sample_rate):
    """A listening copy of ``source`` with ``setting`` (and a rough ``pitch`` shift of the take itself).

    Kept as an exact FLAC named for what it is
    (``<voice>-voice-effect-preview-<key>``) and reused while its source and
    sound are the same; never a take, never used for rendering.
    """
    from .audio_naming import descriptive_audio_filename
    from .stored_audio import audio_hash, audio_present, materialize, store_quietly
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = digest({"source": audio_hash(source), "sound": recipe(setting) if setting else None, "pitch": pitch,
                  "rate": sample_rate})[:16]
    target = directory / descriptive_audio_filename("voice-effect-preview", voice_id, key, suffix=".wav")
    if audio_present(target):
        return target
    import tempfile
    with tempfile.TemporaryDirectory(prefix=".effect-preview-", dir=directory) as temporary:
        with materialize(source, directory=Path(temporary)) as recording:
            stage = Path(temporary) / descriptive_audio_filename("voice-effect-preview-input", voice_id,
                                                                   suffix=".wav")
            from .assembly import normalize_clip
            normalize_clip(recording, stage, sample_rate=sample_rate, ffmpeg=ffmpeg)
            if pitch:
                from .pitch_shift import _transform
                shifted = stage.with_name(stage.stem + "-shifted.wav")
                _transform(stage, shifted, pitch)
                stage = shifted
            partial = Path(temporary) / descriptive_audio_filename("voice-effect-preview-output", voice_id,
                                                                     suffix=".wav")
            if setting:
                apply_sound(stage, partial, setting, ffmpeg=ffmpeg, sample_rate=sample_rate)
            else:
                import shutil
                shutil.copyfile(stage, partial)
            partial.replace(target)
    store_quietly(target)
    return target
