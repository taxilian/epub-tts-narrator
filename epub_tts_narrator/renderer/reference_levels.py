"""A voice sample's background noise, and the level of each of its clips.

Drama 3 copies its reference recording: hiss or room noise between a
sample's words is heard under every line rendered in that voice, and a
reference whose clips sit at different levels teaches it a voice whose level
jumps. Hosted designers make both: an ElevenLabs voice's first clip comes from
its design request (asked for at about -24 LUFS), its other clips from ordinary
speech in that voice (louder), and the noise between words differs from
request to request.

``measure`` reads a clip in 20 ms frames, leaving out digital silence (the
pauses a join inserts): its speech level is the 90th percentile frame, its
noise floor the 5th (the short gaps between and inside words, which even
dense speech has; longer frames mistake dense speech for noise), and its
noise margin the difference. A clip whose margin is under ``MIN_NOISE_MARGIN_DB`` fails a
voice sample's check as ``background_noise`` (``quality``; the margin is part
of a sample's validation key, never of a chapter take's). Joined clips are
brought to the quietest clip's speech level before they are joined
(``matched_gains``: attenuation only, so nothing clips and no noise is
raised).

``review_book`` applies both to a book's chosen voices (the cast tool and
every render run it first): a joined voice whose clips differ in level is
joined again at matched levels from its own recording (when they differ by
more than ``REPAIR_LEVEL_GAP_DB``), a noisy clip is left
out when the voice has clean ones, and a voice with no clean clip is set
aside for recasting (``VoiceStore.invalidate``). Recordings are measured
without the voices' lock and nothing is written unless a voice changes; the
results are then remembered per recording in the voice store
(``reference-checks.json``), so a book whose voices all pass is measured on
each start (with numpy when the renderer has it, else stdlib) and left untouched.
"""

from __future__ import annotations

from array import array
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import tempfile
import uuid
import wave

VERSION = 1
FRAME_SECONDS = 0.02
NOISE_PERCENTILE = 0.05
MIN_NOISE_MARGIN_DB = 35.0
# Audio with no quiet moments at all (a steady tone) shows no noise floor to measure.
MIN_GAP_DB = 6.0
LEVEL_TOLERANCE_DB = 1.0
# A chosen voice is joined again only when its clips' speech levels differ by more than this:
# its lines all render again, which a small difference does not justify (new joins always match).
REPAIR_LEVEL_GAP_DB = 4.0
REASON = "background_noise"
CHECKS_FILE = "reference-checks.json"


def read_samples(path):
    """``(samples, rate)``: a mono 16-bit WAV's samples as a signed ``array``."""
    from .stored_audio import open_wave
    with open_wave(Path(path)) as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError("expected 16-bit mono PCM")
        rate = audio.getframerate()
        raw = audio.readframes(audio.getnframes())
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples, rate


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _frame_levels(samples, window):
    """Each whole frame's level in dBFS, frames of digital silence left out."""
    numpy = _numpy()
    if numpy is not None:
        data = numpy.frombuffer(array("h", samples).tobytes(), dtype="<i2").astype(numpy.float64)
        count = len(data) // window
        power = (data[:count * window].reshape(count, window) ** 2).sum(axis=1)
        power = power[power > 0]
        return list(10 * numpy.log10(power / window / (32768 * 32768)))
    levels = []
    for start in range(0, len(samples) - window + 1, window):
        power = sum(value * value for value in samples[start:start + window])
        if power:
            levels.append(10 * math.log10(power / window / (32768 * 32768)))
    return levels


def measure(samples, rate):
    """``{"speech_dbfs", "floor_dbfs", "noise_margin_db"}`` of one clip, or None when it is too short to tell."""
    levels = _frame_levels(samples, max(1, round(rate * FRAME_SECONDS)))
    if len(levels) < 50:
        return None
    speech, middle, floor = (float(_percentile(levels, 0.9)), float(_percentile(levels, 0.5)),
                             float(_percentile(levels, NOISE_PERCENTILE)))
    if middle - floor < MIN_GAP_DB:
        return None
    return {"speech_dbfs": round(speech, 2), "floor_dbfs": round(floor, 2),
            "noise_margin_db": round(speech - floor, 2)}


def measure_file(path):
    return measure(*read_samples(path))


def noisy(measured):
    """True when a clip's speech stands less than ``MIN_NOISE_MARGIN_DB`` above the noise between its words."""
    return measured is not None and measured["noise_margin_db"] < MIN_NOISE_MARGIN_DB


def describe(measured):
    return (f"its background noise is only {measured['noise_margin_db']:.0f} dB below its speech "
            f"(at least {MIN_NOISE_MARGIN_DB:.0f} is needed)")


def split_joined(samples, rate, count, pause_seconds):
    """A joined recording's clips as ``[(start, end)]``, or None when its pauses do not show exactly ``count`` clips.

    A join inserts ``pause_seconds`` of digital silence between clips; where a
    clip ends or starts in silence of its own, the whole silent run is set
    apart, which changes no clip's speech.
    """
    pause = round(rate * pause_seconds)
    numpy = _numpy()
    if numpy is not None:
        silent = numpy.frombuffer(array("h", samples).tobytes(), dtype="<i2") == 0
        edges = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], silent.view(numpy.int8), [0]))))
        runs = [(int(begin), int(end)) for begin, end in zip(edges[::2], edges[1::2]) if end - begin >= pause]
        if len(runs) != count - 1:
            return None
        edges = [0, *(edge for run in runs for edge in run), len(samples)]
        return [(edges[index], edges[index + 1]) for index in range(0, len(edges), 2)]
    runs, start = [], None
    for index, value in enumerate(samples):
        if value == 0:
            if start is None:
                start = index
        elif start is not None:
            if index - start >= pause:
                runs.append((start, index))
            start = None
    if len(runs) != count - 1:
        return None
    edges = [0, *(edge for run in runs for edge in run), len(samples)]
    return [(edges[index], edges[index + 1]) for index in range(0, len(edges), 2)]


def matched_gains(levels):
    """Gain in dB per clip bringing each to the quietest clip's speech level (0 within ``LEVEL_TOLERANCE_DB``)."""
    target = min(levels)
    return [0.0 if level - target <= LEVEL_TOLERANCE_DB else round(target - level, 2) for level in levels]


def scaled(samples, gain_db):
    if not gain_db:
        return samples
    factor = 10 ** (gain_db / 20)
    return array("h", (max(-32768, min(32767, round(value * factor))) for value in samples))


def joined_samples(parts, rate, pause_seconds):
    silence = array("h", bytes(2 * round(rate * pause_seconds)))
    result = array("h")
    for number, part in enumerate(parts):
        if number:
            result.extend(silence)
        result.extend(part)
    return result


def write_wav(path, samples, rate):
    data = array("h", samples)
    if sys.byteorder != "little":
        data.byteswap()
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(data.tobytes())


def clip_gains(paths):
    """Gains (dB) bringing WAV clips to the quietest one's speech level; zeros when one cannot be measured."""
    levels = [measure_file(path) for path in paths]
    if not all(levels):
        return [0.0] * len(levels)
    return matched_gains([level["speech_dbfs"] for level in levels])


def _voices_in_book(bundle):
    """Voice IDs that speak in the book (as casting offers them), every voice when the bundle has no rows."""
    from .casting import speaking_voices
    speaking = speaking_voices(bundle)
    return [voice["id"] for voice in bundle["cast"]["voices"] if speaking is None or voice["id"] in speaking]


def check_binding(binding):
    """``{"clips": [measure...], "split": bool}`` for a saved voice's recording."""
    samples, rate = read_samples(binding["reference_audio"])
    creation = binding.get("creation") or {}
    recorded = creation.get("reference_clips") or []
    ranges = None
    if len(recorded) > 1:
        ranges = split_joined(samples, rate, len(recorded), creation.get("reference_clip_pause_seconds", 0.5))
    parts = [samples[start:end] for start, end in ranges] if ranges else [samples]
    return {"clips": [measure(part, rate) for part in parts], "split": ranges is not None,
            "rate": rate, "ranges": ranges}


def kept_noise(binding):
    """True when a person listened to this sample's noise failure and accepted it anyway (casting ``accept_rejected``)."""
    verification = binding.get("verification") or {}
    if verification.get("text_confirmation_method") != "manual_casting_acceptance":
        return False
    return any(REASON in ((verification.get(key) or {}).get("reasons") or [])
               for key in ("current_failed_report", "original_failed_report"))


def plan_repair(binding, found):
    """What a saved recording needs: ``None`` (nothing), ``{"invalidate": reason}``, or ``{"keep", "gains"}``."""
    clips = found["clips"]
    clean = [index for index, measured in enumerate(clips) if not noisy(measured) or kept_noise(binding)]
    if not clean:
        worst = min((item for item in clips if item), key=lambda item: item["noise_margin_db"], default=None)
        return {"invalidate": describe(worst) if worst else "its recording could not be measured"}
    if not found["split"]:
        return None
    measured = [clips[index] for index in clean]
    gains = (matched_gains([item["speech_dbfs"] for item in measured]) if all(measured)
             else [0.0] * len(clean))
    levels = [item["speech_dbfs"] for item in measured if item]
    if len(clean) == len(clips) and (not levels or max(levels) - min(levels) <= REPAIR_LEVEL_GAP_DB):
        return None
    return {"keep": clean, "gains": gains}


def _repaired(store, voice_id, binding, found, plan):
    """Publish and select the voice's recording rejoined from its clean clips at matched levels."""
    from .common import write_json
    from .reference_clips import JOINED_BASIS
    samples, _ = read_samples(binding["reference_audio"])
    rate, ranges = found["rate"], found["ranges"]
    creation = deepcopy(binding.get("creation") or {})
    recorded = creation.get("reference_clips") or []
    pause = creation.get("reference_clip_pause_seconds", 0.5)
    kept = [recorded[index] for index in plan["keep"]]
    parts = [scaled(samples[ranges[index][0]:ranges[index][1]], gain)
             for index, gain in zip(plan["keep"], plan["gains"])]
    text = " ".join(clip["reference_text"].strip() for clip in kept)
    verification = deepcopy(binding["verification"])
    with tempfile.TemporaryDirectory(prefix=".relevel-", dir=store.directory) as temporary:
        from .audio_naming import descriptive_audio_filename
        wav = Path(temporary) / descriptive_audio_filename("level-matched-reference", voice_id, suffix=".wav")
        write_wav(wav, joined_samples(parts, rate, pause), rate)
        from .quality import acoustic_check
        metrics, reasons = acoustic_check(wav, None)
        if reasons:
            return None, "the rejoined recording failed an audio check (" + ", ".join(reasons) + ")"
        if verification.get("basis") == JOINED_BASIS:
            verification["clips"] = [verification["clips"][index] for index in plan["keep"]
                                     if index < len(verification.get("clips", []))]
        verification.update(passed=True, reasons=[], metrics=metrics, expected_text=text, reference_text=text,
                            basis=JOINED_BASIS)
        from .common import digest
        creation.update(reference_clips=kept, reference_text=text,
                        reference_clips_sha256=digest([clip["audio_sha256"] for clip in kept]),
                        reference_levels={"version": VERSION, "from_candidate": binding.get("candidate_id"),
                                          "from_asset_hash": binding.get("asset_hash"),
                                          "kept_clips": [clip["index"] for clip in kept],
                                          "gains_db": plan["gains"],
                                          "noise_margins_db": [(found["clips"][index] or {}).get("noise_margin_db")
                                                               for index in plan["keep"]]})
        candidate_id = uuid.uuid4().hex
        candidate = store.publish_candidate(voice_id, binding.get("profile"), wav, text, binding["created_with"],
                                            verification, creation, candidate_id=candidate_id)
    write_json(store.directory / "casting-acceptance" / (uuid.uuid4().hex + ".json"), {
        "format": "audiobook-casting-acceptance", "version": 1, "series_id": store.series_id,
        "voice_id": voice_id, "candidate_id": candidate_id, "asset_hash": candidate["asset_hash"],
        "previous_asset_hash": binding.get("asset_hash"), "basis": "reference_levels",
        "created_at": datetime.now(timezone.utc).isoformat(), "report": verification})
    store.select_candidate(voice_id, candidate_id, expected_asset_hash=binding.get("asset_hash"))
    return candidate, None


def _owner(bundle, voice_id):
    from .workflow import voice_owner
    return voice_owner(bundle, voice_id)


def review_book(bundle, config, *, store=None, notify=print):
    """Re-level, trim or set aside the book's chosen voices whose recordings fail these checks.

    Returns ``{"relevelled": [...], "trimmed": [...], "invalidated": [...]}``
    (voice IDs). Voices an earlier book chose are only reported: they are
    checked when that book is cast or rendered. Recordings are measured
    without the voices' lock, and nothing is written unless a voice changes:
    a book whose voices all pass is left byte for byte as it was.
    """
    done = {"relevelled": [], "trimmed": [], "invalidated": []}
    if not isinstance(bundle, dict) or not isinstance(bundle.get("cast"), dict):
        return done
    from .book_context import voice_store
    from .common import read_json, write_json
    store = store if store is not None else voice_store(bundle, config)
    checks_path = store.directory / CHECKS_FILE
    try:
        checks = read_json(checks_path) if checks_path.is_file() else {}
    except (OSError, ValueError):
        checks = {}
    if checks.get("version") != VERSION:
        checks = {"version": VERSION, "recordings": {}}
    measured, wanted = {}, []
    for voice_id in dict.fromkeys(store.canonical_id(voice_id) for voice_id in _voices_in_book(bundle)):
        binding = store.load(voice_id)
        if binding is None or binding["asset_hash"] in checks["recordings"]:
            continue
        try:
            found = check_binding(binding)
        except (OSError, ValueError, EOFError, wave.Error) as error:
            notify(f"Voice check: {_owner(bundle, voice_id)}'s recording could not be read ({error}).")
            continue
        plan = plan_repair(binding, found)
        measured[binding["asset_hash"]] = {"clips": found["clips"], "outcome": "ok"}
        if plan is not None and binding.get("inherited"):
            notify(f"Voice check: {_owner(bundle, voice_id)} comes from an earlier book and "
                   + (plan["invalidate"] if "invalidate" in plan else "its clips differ in level or noise")
                   + "; cast or render that book to fix it.")
        elif plan is not None:
            wanted.append((voice_id, binding["asset_hash"], plan))
    if not wanted:
        return done
    try:
        lock = store.lock()
    except FileExistsError:
        notify("Voice check: the voices are in use (casting or a render), so their recordings are checked next time.")
        return done
    try:
        for voice_id, asset_hash, plan in wanted:
            binding = store.load(voice_id)
            if binding is None or binding["asset_hash"] != asset_hash:
                continue  # Changed meanwhile: checked again next time.
            result = measured[asset_hash]
            if "invalidate" in plan:
                store.invalidate(voice_id)
                done["invalidated"].append(voice_id)
                result["outcome"] = "invalidated"
                notify(f"Voice check: {_owner(bundle, voice_id)} needs recasting: {plan['invalidate']}.")
                continue
            found = check_binding(binding)
            candidate, problem = _repaired(store, voice_id, binding, found, plan)
            if candidate is None:
                notify(f"Voice check: {_owner(bundle, voice_id)} was left as it is: {problem}.")
                result["outcome"] = "left"
                continue
            dropped = len(found["clips"]) - len(plan["keep"])
            (done["trimmed"] if dropped else done["relevelled"]).append(voice_id)
            result["outcome"] = "trimmed" if dropped else "relevelled"
            notify(f"Voice check: {_owner(bundle, voice_id)}'s recording was "
                   + (f"joined again without {dropped} noisy clip(s)" if dropped else "joined again")
                   + " at matched levels; its lines render again with it.")
            checks["recordings"][candidate["asset_hash"]] = {"outcome": "ok", "version": VERSION}
        # Only with a change: every recording measured now is remembered with it.
        checks["recordings"].update(measured)
        write_json(checks_path, checks)
    finally:
        lock.rmdir()
    return done
