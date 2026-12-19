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
    """``base`` (a loaded voice) with its reference recording transformed ``semitones`` away, for cloning.

    The copy is written once into ``directory`` with a name saying what it is
    (``<voice>-reference-lowered-4-semitones.wav``) and reused while its source
    recording and ``METHOD`` are the same. The returned voice keeps the base's
    transcript and points at the copy, bound by the copy's own checksum.
    ``ffmpeg`` is unused (kept for callers of the first version).
    """
    if not valid_pitch(semitones):
        raise ValueError(f"A changed voice's pitch must be a nonzero whole number of semitones up to {PITCH_LIMIT} either way")
    source = Path(base["reference_audio"])
    direction = "lowered" if semitones < 0 else "raised"
    directory = Path(directory) / digest({"reference_sha256": base["reference_sha256"], "pitch": semitones,
                                          "method": METHOD})
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / descriptive_audio_filename(
        f"reference-{direction}-{abs(semitones)}-semitones", base["voice_id"], suffix=".wav")
    from .stored_audio import audio_hash, audio_present, materialize, store_quietly
    if not audio_present(target):
        partial = target.with_name(f".{target.stem}-in-progress.wav")
        try:
            with materialize(source) as recording:  # the base recording may be kept as FLAC
                _transform(recording, partial, semitones)
            partial.replace(target)
        except Exception as error:
            partial.unlink(missing_ok=True)
            raise ValueError(f"Could not shift {base['voice_id']}'s reference recording {pitch_words(semitones)}: "
                             f"{type(error).__name__}: {error}") from None
        store_quietly(target)  # kept as its exact FLAC; engines read it through ``stored_audio``
    checksum = audio_hash(target)
    shifted = dict(base, reference_audio=str(target.resolve()), reference_sha256=checksum,
                   reference_file=target.name, pitch_shift={"semitones": semitones, "method": METHOD,
                                                            "source_sha256": base["reference_sha256"]})
    shifted["asset_hash"] = digest({"base_asset_hash": base.get("asset_hash"), "pitch": semitones,
                                    "method": METHOD, "reference_sha256": checksum})
    return shifted


def _transform(source, target, semitones):
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
    sound = parselmouth.Sound(str(source))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    frequencies = sound.to_pitch(pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]
    voiced = frequencies[frequencies > 0]
    if voiced.size < 10:
        raise ValueError("the recording has too little voiced speech to measure its pitch")
    median = float(np.median(voiced))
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
