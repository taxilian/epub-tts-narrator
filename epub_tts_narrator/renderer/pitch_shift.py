"""A changed voice's pitch: the base voice's reference recording transformed before Drama 3 clones from it.

Drama 3 takes a voice's pitch and timbre from its reference recording; a
direction tag ("[very low pitch]", "[deeper]") barely moves it. A changed voice
that should sound lower or higher (a woman disguised as a boy, a voice deepened
by age) is therefore cloned from a transformed copy of the base reference,
``derived_from.pitch`` semitones away. One number decides it, and the rest
follows from it, as chosen by listening (examples 3 to 6 of the disguise test):

* the voice's middle pitch moves ``pitch`` semitones;
* its formants (the resonances that say how big the speaker is) move a third as
  far, so a lowered voice sounds like another person rather than slowed tape
  (moving them as far as the pitch, as a plain speed change does, did);
* a lowered voice's intonation is flattened to 60% of its range, a raised one keeps it.

The transform is Praat's "Change gender" (PSOLA, through ``parselmouth``,
renderer requirements), keeping the length and sample rate, so the words and
timing are those the reference transcript describes. ``METHOD`` versions it:
a clone made another way is marked for cloning again.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import wave

from .audio_naming import descriptive_audio_filename
from .common import digest

PITCH_LIMIT = 12  # semitones either way; past an octave the recording no longer sounds like a voice


def valid_pitch(value):
    """Whether ``value`` is a usable shift: a nonzero whole number of semitones within ``PITCH_LIMIT``."""
    return type(value) is int and value != 0 and abs(value) <= PITCH_LIMIT


def pitch_words(semitones):
    """``"3 semitones lower"`` for showing a person."""
    if not semitones:
        return "unchanged"
    count = abs(semitones)
    return f"{count} semitone{'s' if count != 1 else ''} {'lower' if semitones < 0 else 'higher'}"


def recording_pitch(binding):
    """How far a voice's own recording was shifted from the one it was made with (``CastingSession.shift_pitch``), 0 if not."""
    shift = ((binding or {}).get("creation") or {}).get("pitch_shift")
    return shift.get("semitones", 0) if isinstance(shift, dict) and type(shift.get("semitones")) is int else 0


METHOD = "praat-change-gender-1"   # formants a third of the pitch shift, lowered intonation at 60%
FORMANT_SHARE = 1 / 3
LOWERED_INTONATION = 0.6


def shifted_reference(base, semitones, directory, ffmpeg=None):
    """``base`` (a loaded voice) with its recording transformed ``semitones`` away, for cloning.

    A voice of one recording gets one shifted copy; a voice of several clips
    gets each clip shifted as its own file (``reference_parts``), all moved from
    one middle pitch measured over every clip, so they stay one voice. Each copy
    is written once into ``directory`` with a name saying what it is
    (``<voice>-reference-lowered-4-semitones.wav``) and reused while its source
    and ``METHOD`` are the same. The returned voice keeps the base's scripts and
    points at the copies, bound by their own checksums.
    ``ffmpeg`` is unused (kept for callers of the first version).
    """
    if not valid_pitch(semitones):
        raise ValueError(f"A changed voice's pitch must be a nonzero whole number of semitones up to {PITCH_LIMIT} either way")
    from .reference_parts import clips as voice_clips, recording_sha256
    from .stored_audio import audio_hash, audio_present, materialize, store_quietly
    parts = voice_clips(base)
    direction = "lowered" if semitones < 0 else "raised"
    folder = Path(directory) / digest({"reference_sha256": recording_sha256(base), "pitch": semitones,
                                       "method": METHOD})
    folder.mkdir(parents=True, exist_ok=True)
    purpose = f"reference-{direction}-{abs(semitones)}-semitones"
    targets = [folder / descriptive_audio_filename(
        purpose if len(parts) == 1 else f"{purpose}-clip-{number}-of-{len(parts)}", base["voice_id"], suffix=".wav")
        for number in range(1, len(parts) + 1)]
    if not all(audio_present(target) for target in targets):
        try:
            with ExitStack() as stack:
                sources = [stack.enter_context(materialize(part["reference_audio"])) for part in parts]
                median = middle_pitch(sources)  # one pitch for the whole voice
                for source, target in zip(sources, targets):
                    if audio_present(target):
                        continue
                    partial = target.with_name(f".{target.stem}-in-progress.wav")
                    try:
                        _transform(source, partial, semitones, median)
                        partial.replace(target)
                    finally:
                        partial.unlink(missing_ok=True)
                    store_quietly(target)  # kept as its exact FLAC; engines read it through ``stored_audio``
        except Exception as error:
            raise ValueError(f"Could not shift {base['voice_id']}'s reference recording {pitch_words(semitones)}: "
                             f"{type(error).__name__}: {error}") from None
    shifted_parts = [dict(part, reference_audio=str(target.resolve()), reference_sha256=audio_hash(target),
                          reference_file=target.name) for part, target in zip(parts, targets)]
    if len(parts) == 1:
        shifted = dict(base, **shifted_parts[0])
    else:
        shifted = dict(base, clips=shifted_parts)
    shifted["pitch_shift"] = {"semitones": semitones, "method": METHOD, "source_sha256": recording_sha256(base)}
    shifted["asset_hash"] = digest({"base_asset_hash": base.get("asset_hash"), "pitch": semitones,
                                    "method": METHOD, "reference_sha256": recording_sha256(shifted)})
    return shifted


def middle_pitch(paths):
    """The median voiced pitch (Hz) over every recording in ``paths``, as one voice."""
    import numpy as np
    import parselmouth
    voiced = []
    for path in paths:
        sound = parselmouth.Sound(str(path))
        if sound.n_channels > 1:
            sound = sound.convert_to_mono()
        frequencies = sound.to_pitch(pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]
        voiced.append(frequencies[frequencies > 0])
    voiced = np.concatenate(voiced) if voiced else np.array([])
    if voiced.size < 10:
        raise ValueError("the recording has too little voiced speech to measure its pitch")
    return float(np.median(voiced))


def _transform(source, target, semitones, median=None):
    """Shift ``source`` into ``target``; ``median``: the voice's middle pitch, else measured from ``source``."""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
    sound = parselmouth.Sound(str(source))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    if median is None:
        median = middle_pitch([source])
    import warnings
    with warnings.catch_warnings():
        # Praat warns and returns the recording unchanged when it finds no voiced speech: never clone from that.
        warnings.simplefilter("error", parselmouth.PraatWarning)
        changed = call(sound, "Change gender", 60, 600, 2 ** (semitones * FORMANT_SHARE / 12),
                       median * 2 ** (semitones / 12), LOWERED_INTONATION if semitones < 0 else 1.0, 1.0)
    if round(changed.sampling_frequency) != rate:
        changed = changed.resample(rate)
    samples = np.clip(changed.values[0], -1.0, 1.0)
    with wave.open(str(target), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes((samples * 32767).astype("<i2").tobytes())
