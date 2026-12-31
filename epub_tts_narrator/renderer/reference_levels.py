"""A voice sample's background noise, and the level of each of its clips.

Drama 3 copies its reference recording: hiss or room noise between a
sample's words is heard under every line rendered in that voice, and a
reference whose clips sit at different levels teaches it a voice whose level
jumps. Hosted designers make both: an ElevenLabs voice's first clip comes from
its design request (asked for at about -24 LUFS), its other clips from ordinary
speech in that voice (louder), and the noise between words differs from
request to request.

``measure`` reads a clip in 20 ms frames, leaving out digital silence: its
speech level is the 90th percentile frame, its noise floor the 5th (the short
gaps between and inside words, which even dense speech has; longer frames
mistake dense speech for noise), and its noise margin the difference. A clip
whose margin is under ``MIN_NOISE_MARGIN_DB`` fails a voice sample's check as
``background_noise`` (``quality``; the margin is part of a sample's validation
key, never of a chapter take's). A voice's clips are brought to the quietest
clip's speech level (``matched_gains``: attenuation only, so nothing clips
and no noise is raised), each still its own file (``reference_parts``).

Those clips agree with each other; ``level_recording`` also makes voices agree.
Drama 3 speaks about as loud as its reference, so voices kept at different
levels gave a book whose readers differ by many dB. Every new sample is kept at
``TARGET_LUFS`` (perceived loudness, ITU-R BS.1770: signal level alone judges a
deep and a bright voice differently): one plain gain per clip, no compression,
and never past ``SAMPLE_PEAK_DBFS`` (then all the voice's clips stay equally
lower). Voices saved before are levelled when a person asks (``level_voice``;
cast ``=``), because every line in them renders again.

``review_book`` looks at a book's chosen voices (the cast tool and every
render run it first): a voice whose clips differ in level by more than
``REPAIR_LEVEL_GAP_DB`` is saved again with its clips at matched levels, and a
noisy one is only warned about, each time, until a person accepts its take
again (``kept_noise``) or chooses another: the limit is a guide, and a voice
in use is never set aside or cut for it. Recordings are measured without the
voices' lock and nothing is written unless a voice changes or is noisy; the
results are then remembered per recording in the voice store
(``reference-checks.json``, which cast's list reads its warnings from), so a
book whose voices all pass is measured on each start (with numpy when the
renderer has it, else stdlib) and left untouched.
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
# A chosen voice is saved again at matched levels only when its clips' speech levels differ by more than this:
# its lines all render again, which a small difference does not justify (new joins always match).
REPAIR_LEVEL_GAP_DB = 4.0
# Where every voice's sample is kept. Low enough that nearly every recording reaches it by a plain gain.
TARGET_LUFS = -23.0
SAMPLE_PEAK_DBFS = -1.0
SAMPLE_TOLERANCE_DB = 0.5
# A saved voice is offered for levelling only past this: all its lines render again.
OFFER_LEVEL_DB = 1.0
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


def matched_gains(levels):
    """Gain in dB per clip bringing each to the quietest clip's speech level (0 within ``LEVEL_TOLERANCE_DB``)."""
    target = min(levels)
    return [0.0 if level - target <= LEVEL_TOLERANCE_DB else round(target - level, 2) for level in levels]


def _k_weighting(rate, frequencies):
    """BS.1770's two filters' power response at ``frequencies`` (numpy)."""
    import numpy
    z = numpy.exp(-2j * numpy.pi * frequencies / rate)

    def response(b, a):
        return (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
    k, q = math.tan(math.pi * 1681.974450955533 / rate), 0.7071752369554196
    high = 10 ** (3.999843853973347 / 20)
    band = high ** 0.4996667741545416
    shelf = response((high + band * k / q + k * k, 2 * (k * k - high), high - band * k / q + k * k),
                     (1 + k / q + k * k, 2 * (k * k - 1), 1 - k / q + k * k))
    k, q = math.tan(math.pi * 38.13547087602444 / rate), 0.5003270373238773
    a0 = 1 + k / q + k * k
    return shelf * response((1, -2, 1), (1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0))


def loudness(samples, rate):
    """``{"lufs", "peak_dbfs"}`` of a clip (gated integrated loudness), or None when it is too short, silent, or
    there is no numpy."""
    numpy = _numpy()
    block = round(rate * 0.4)
    if numpy is None or len(samples) < block:
        return None
    data = numpy.frombuffer(array("h", samples).tobytes(), dtype="<i2").astype(numpy.float64) / 32768
    peak = float(numpy.abs(data).max())
    if not peak:
        return None
    size = 1 << (len(data) + rate).bit_length()  # a second of room, so the filters' tail does not wrap round
    weighted = numpy.fft.irfft(numpy.fft.rfft(data, size) * _k_weighting(rate, numpy.fft.rfftfreq(size, 1 / rate)),
                               size)[:len(data)]
    total = numpy.concatenate(([0.0], numpy.cumsum(weighted ** 2)))
    starts = numpy.arange(0, len(data) - block + 1, block // 4)
    power = (total[starts + block] - total[starts]) / block
    power = power[power > 10 ** ((-70 + 0.691) / 10)]
    if not len(power):
        return None
    power = power[power > power.mean() / 10]
    return {"lufs": round(-0.691 + 10 * math.log10(power.mean()), 2), "peak_dbfs": round(20 * math.log10(peak), 2)}


def sample_gains(measured):
    """The gain per clip (``loudness`` each) bringing a voice's sample to ``TARGET_LUFS``, all clips alike; zeros
    when one could not be measured."""
    if not measured or not all(measured):
        return [0.0] * len(measured)
    # A clip with a sharp peak cannot be raised all the way: the others stay beside it.
    target = min([TARGET_LUFS, *(max(item["lufs"], item["lufs"] + SAMPLE_PEAK_DBFS - item["peak_dbfs"])
                                 for item in measured)])
    gains = [round(target - item["lufs"], 2) for item in measured]
    return [0.0 if abs(gain) <= SAMPLE_TOLERANCE_DB else gain for gain in gains]


def clip_loudness(path):
    """``loudness`` of a clip file, or None when it cannot be read as one."""
    try:
        return loudness(*read_samples(path))
    except (OSError, ValueError, EOFError, RuntimeError, wave.Error):
        return None


def level_recording(recording, folder, *context):
    """A voice's clips ``[{"audio", "text", ...}]`` at ``TARGET_LUFS``: ``(clips, record)``.

    A clip that needs a gain becomes a new WAV in ``folder`` (its ``sha256`` updated
    when it has one). ``record`` goes in ``creation["sample_level"]``: its ``from`` names the
    recording they were, so what was made from it still counts as made from this
    voice (``reference_parts.same_recording``). None when nothing needed a gain.
    """
    from .audio_naming import descriptive_audio_filename
    from .common import digest, file_hash
    from .stored_audio import audio_hash
    measured = [clip_loudness(clip["audio"]) for clip in recording]
    gains = sample_gains(measured)
    if not any(gains):
        return list(recording), None
    hashes = [audio_hash(clip["audio"]) for clip in recording]
    result = []
    for number, (clip, gain) in enumerate(zip(recording, gains), 1):
        if gain:
            samples, rate = read_samples(clip["audio"])
            wav = Path(folder) / descriptive_audio_filename(f"levelled-voice-sample-clip-{number}", *context,
                                                            suffix=".wav")
            write_wav(wav, scaled(samples, gain), rate)
            clip = {**clip, "audio": wav, **({"sha256": file_hash(wav)} if "sha256" in clip else {})}
        result.append(clip)
    return result, {"version": 1, "target_lufs": TARGET_LUFS, "measured": measured, "gains_db": gains,
                    "clips": hashes, "from": [hashes[0] if len(hashes) == 1 else digest({"clips": hashes})]}


def levelled_creation(creation, record):
    """``creation`` of a recording ``level_recording`` changed: every recording it was before stays known."""
    creation = deepcopy(creation or {})
    earlier = creation.get("sample_level") or {}
    before = list(earlier.get("from") or [])
    split = creation.get("split_from")
    if isinstance(split, dict) and split.get("exact"):
        # These clips are no longer the bytes cut from the joined recording, so takes made from it are not theirs.
        creation.pop("split_from")
        before.append(split.get("reference_sha256"))
    creation["sample_level"] = {**record, "from": list(dict.fromkeys([*filter(None, before), *record["from"]])),
                                "clips": list(dict.fromkeys([*(earlier.get("clips") or []), *(record.get("clips") or [])]))}
    return creation


def scaled(samples, gain_db):
    if not gain_db:
        return samples
    factor = 10 ** (gain_db / 20)
    return array("h", (max(-32768, min(32767, round(value * factor))) for value in samples))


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
    """``{"clips": [measure...], "split": bool}`` for a saved voice: each of its clip files measured, or its one
    recording (``split`` true when it has several clip files)."""
    from .reference_parts import clips as voice_clips
    parts = voice_clips(binding)
    measured, rate = [], None
    for part in parts:
        samples, rate = read_samples(part["reference_audio"])
        measured.append(measure(samples, rate))
    return {"clips": measured, "split": len(parts) > 1, "rate": rate}


def kept_noise(binding):
    """True when a person listened to this sample's noise failure and accepted it anyway (casting ``accept``,
    ``accept_rejected``),
    or recorded it themselves and was told of the noise before saving (``recorded_voices``)."""
    from .recorded_voices import is_recorded
    verification = binding.get("verification") or {}
    if is_recorded(binding):
        return True
    if verification.get("text_confirmation_method") != "manual_casting_acceptance":
        return False
    return any(REASON in str(reason) for key in ("current_failed_report", "original_failed_report")
               for reason in (verification.get(key) or {}).get("reasons") or [])


def noise_report(binding):
    """A failed report for a saved voice with a noisy clip that no person has accepted yet, else None.

    Its reasons are ``background_noise``, or ``clip N: background_noise`` for a voice of several clips.
    """
    if kept_noise(binding):
        return None
    try:
        found = check_binding(binding)
    except (OSError, ValueError, EOFError, wave.Error):
        return None  # The ordinary checks say what is wrong with it.
    reasons = [f"clip {number}: {REASON}" if found["split"] else REASON
               for number, measured in enumerate(found["clips"], 1) if noisy(measured)]
    return {"passed": False, "purpose": "reference", "reasons": reasons, "noise": found["clips"]} if reasons else None


def describe_worst(binding):
    """``describe`` of a saved voice's noisiest clip."""
    return describe(min((item for item in check_binding(binding)["clips"] if item),
                        key=lambda item: item["noise_margin_db"]))


def level_gains(found):
    """The gain per clip bringing a saved voice's clips to one level, or None when they are close enough."""
    clips = found["clips"]
    if not found["split"] or not all(clips):
        return None
    levels = [item["speech_dbfs"] for item in clips]
    return matched_gains(levels) if max(levels) - min(levels) > REPAIR_LEVEL_GAP_DB else None


def noise_warning(binding, clips):
    """What a person is told about a voice in use with a noisy clip (``clips``: each one's ``measure``), or None."""
    loud = [item for item in clips or [] if noisy(item)]
    if not loud or kept_noise(binding):
        return None
    where = "" if len(clips) == 1 else f"{len(loud)} of its {len(clips)} clips: "
    return (f"it may have background noise ({where}{describe(min(loud, key=lambda item: item['noise_margin_db']))}). "
            "It is used as it is: listen to it in cast, and "
            + ("cast that earlier book to accept its take again or replace it" if binding.get("inherited") else
               "accept its take again if it sounds right, which ends this warning"))


def saved_checks(store):
    """The voice store's remembered measurements by recording (``asset_hash``)."""
    from .common import read_json
    path = store.directory / CHECKS_FILE
    try:
        checks = read_json(path) if path.is_file() else {}
    except (OSError, ValueError):
        checks = {}
    return checks["recordings"] if checks.get("version") == VERSION else {}


def sample_level(binding):
    """``{"lufs", "gain_db"}``: how loud the clip of a saved voice furthest from every voice's level is, and the change
    it needs (0 when it is close enough); None when a clip cannot be measured."""
    from .reference_parts import clips as voice_clips
    measured = [clip_loudness(part["reference_audio"]) for part in voice_clips(binding)]
    if not all(measured):
        return None
    clip, gain = max(zip(measured, sample_gains(measured)), key=lambda item: abs(item[1]))
    return {"lufs": clip["lufs"], "gain_db": gain if abs(gain) > OFFER_LEVEL_DB else 0.0}


def level_voice(store, voice_id):
    """Save a voice again with its sample at ``TARGET_LUFS`` and use it; None when it needs no change.

    No model runs: only the level changes. The recording it had stays among the voice's takes. The
    caller holds the store's lock."""
    binding = store.load(voice_id)
    if binding is None or binding.get("inherited") or not (sample_level(binding) or {}).get("gain_db"):
        return None
    from .reference_parts import stored_recording
    return _use_levelled(store, voice_id, binding, stored_recording(binding), deepcopy(binding["verification"]),
                         deepcopy(binding.get("creation") or {}), "sample_level")


def _use_levelled(store, voice_id, binding, recording, verification, creation, basis):
    from .common import write_json
    candidate_id = uuid.uuid4().hex
    candidate = store.publish_candidate(voice_id, binding.get("profile"), recording, None, binding["created_with"],
                                        verification, creation, candidate_id=candidate_id, level=True)
    write_json(store.directory / "casting-acceptance" / (uuid.uuid4().hex + ".json"), {
        "format": "audiobook-casting-acceptance", "version": 1, "series_id": store.series_id,
        "voice_id": voice_id, "candidate_id": candidate_id, "asset_hash": candidate["asset_hash"],
        "previous_asset_hash": binding.get("asset_hash"), "basis": basis,
        "created_at": datetime.now(timezone.utc).isoformat(), "report": verification})
    store.select_candidate(voice_id, candidate_id, expected_asset_hash=binding.get("asset_hash"))
    return candidate


def _relevelled(store, voice_id, binding, found, gains):
    """Publish and select the voice with its clips at matched levels, each still its own file."""
    from .reference_clips import CLIPS_BASIS
    from .reference_parts import clips as voice_clips, recording_sha256
    parts = voice_clips(binding)
    creation = deepcopy(binding.get("creation") or {})
    verification = deepcopy(binding["verification"])
    with tempfile.TemporaryDirectory(prefix=".relevel-", dir=store.directory) as temporary:
        from .audio_naming import descriptive_audio_filename
        from .quality import acoustic_check
        recording, checked = [], []
        for number, (part, gain) in enumerate(zip(parts, gains), 1):
            samples, rate = read_samples(part["reference_audio"])
            wav = Path(temporary) / descriptive_audio_filename(
                f"level-matched-reference-clip-{number}", voice_id, suffix=".wav")
            write_wav(wav, scaled(samples, gain), rate)
            metrics, reasons = acoustic_check(wav, None)
            if reasons:
                return None, f"clip {number} failed an audio check at the matched level (" + ", ".join(reasons) + ")"
            recording.append({"audio": wav, "text": part["reference_text"]})
            checked.append({"index": number, "metrics": metrics, "gain_db": gain})
        verification.update(passed=True, reasons=[], basis=CLIPS_BASIS, checked_clips=checked)
        creation["reference_levels"] = {"version": VERSION, "from_candidate": binding.get("candidate_id"),
                                        "from_asset_hash": binding.get("asset_hash"),
                                        "gains_db": gains,
                                        "noise_margins_db": [(item or {}).get("noise_margin_db")
                                                             for item in found["clips"]]}
        # Its lines render again anyway, so it is also brought to every voice's level.
        creation = levelled_creation(creation, {"version": 1, "target_lufs": TARGET_LUFS, "gains_db": gains,
                                                "from": [recording_sha256(binding)]})
        candidate = _use_levelled(store, voice_id, binding, recording, verification, creation, "reference_levels")
    return candidate, None


def _owner(bundle, voice_id):
    from .workflow import voice_owner
    return voice_owner(bundle, voice_id)


def review_book(bundle, config, *, store=None, notify=print):
    """Bring the clips of the book's chosen voices to one level, and warn of voices that may be noisy.

    Returns ``{"relevelled": [...], "noisy": [...]}`` (voice IDs). A noisy
    voice is never changed. An earlier book's voice is not levelled here: that
    happens when that book is cast or rendered. Recordings are measured
    without the voices' lock, and nothing is written unless a voice changes or
    is noisy: a book whose voices all pass is left byte for byte as it was.
    """
    done = {"relevelled": [], "noisy": []}
    if not isinstance(bundle, dict) or not isinstance(bundle.get("cast"), dict):
        return done
    from .book_context import voice_store
    from .common import write_json
    store = store if store is not None else voice_store(bundle, config)
    known = saved_checks(store)
    measured, wanted = {}, []

    def warn(voice_id, binding, clips):
        warning = noise_warning(binding, clips)
        if warning:
            done["noisy"].append(voice_id)
            notify(f"Voice check: {_owner(bundle, voice_id)}: {warning}.")
        return bool(warning)
    news = False
    for voice_id in dict.fromkeys(store.canonical_id(voice_id) for voice_id in _voices_in_book(bundle)):
        binding = store.load(voice_id)
        if binding is None:
            continue
        if binding["asset_hash"] in known:
            warn(voice_id, binding, known[binding["asset_hash"]].get("clips"))
            continue
        try:
            found = check_binding(binding)
        except (OSError, ValueError, EOFError, wave.Error) as error:
            notify(f"Voice check: {_owner(bundle, voice_id)}'s recording could not be read ({error}).")
            continue
        measured[binding["asset_hash"]] = {"clips": found["clips"], "outcome": "ok"}
        news = warn(voice_id, binding, found["clips"]) or news
        gains = level_gains(found)
        if gains is not None and binding.get("inherited"):
            notify(f"Voice check: {_owner(bundle, voice_id)} comes from an earlier book and its clips differ in level; "
                   "cast or render that book to fix it.")
        elif gains is not None:
            wanted.append((voice_id, binding["asset_hash"], gains))
    if not wanted and not news:
        return done
    try:
        lock = store.lock()
    except FileExistsError:
        if wanted:
            notify("Voice check: the voices are in use (casting or a render), so their recordings are checked next time.")
        return done
    try:
        recordings = saved_checks(store)
        for voice_id, asset_hash, gains in wanted:
            binding = store.load(voice_id)
            if binding is None or binding["asset_hash"] != asset_hash:
                continue  # Changed meanwhile: checked again next time.
            result = measured[asset_hash]
            found = check_binding(binding)
            candidate, problem = _relevelled(store, voice_id, binding, found, gains)
            if candidate is None:
                notify(f"Voice check: {_owner(bundle, voice_id)} was left as it is: {problem}.")
                result["outcome"] = "left"
                continue
            done["relevelled"].append(voice_id)
            result["outcome"] = "relevelled"
            notify(f"Voice check: {_owner(bundle, voice_id)}'s clips were brought to matched levels; "
                   "its lines render again with them.")
            # A gain moves speech and noise alike, so what was measured of its noise still holds.
            recordings[candidate["asset_hash"]] = {"outcome": "ok", "clips": found["clips"]}
        # Every recording measured now is remembered with it.
        recordings.update(measured)
        write_json(store.directory / CHECKS_FILE, {"version": VERSION, "recordings": recordings})
    finally:
        lock.rmdir()
    return done
