"""A changed voice's pitch: the base voice's reference recording shifted before Drama 3 clones from it.

Drama 3 takes a voice's pitch and timbre from its reference recording; a
direction tag ("[very low pitch]", "[deeper]") barely moves it. A changed voice
that should sound lower or higher (a woman disguised as a boy, a voice deepened
by age) is therefore cloned from a copy of the base reference shifted by
``derived_from.pitch`` semitones. The shift changes pitch and formants together
(``asetrate`` then ``aresample``) and keeps the length (``atempo``), so the
words and their timing are those of the recording the transcript describes.
Measured on a Drama 3 clone: a 210 Hz voice cloned from references lowered 2,
3, 4 and 5 semitones spoke at 153, 134, 112 and 106 Hz.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import wave

from .audio_naming import descriptive_audio_filename
from .common import digest, file_hash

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


def shifted_reference(base, semitones, directory, ffmpeg):
    """``base`` (a loaded voice) with its reference recording shifted ``semitones``, for cloning.

    The shifted copy is written once into ``directory`` with a name saying what
    it is (``<voice>-reference-lowered-3-semitones.wav``) and reused while its
    source recording is the same. The returned voice keeps the base's
    transcript and points at the copy, bound by the copy's own checksum.
    """
    if not valid_pitch(semitones):
        raise ValueError(f"A changed voice's pitch must be a nonzero whole number of semitones up to {PITCH_LIMIT} either way")
    source = Path(base["reference_audio"])
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
    ratio = 2 ** (semitones / 12)
    direction = "lowered" if semitones < 0 else "raised"
    directory = Path(directory) / digest({"reference_sha256": base["reference_sha256"], "pitch": semitones})
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / descriptive_audio_filename(
        f"reference-{direction}-{abs(semitones)}-semitones", base["voice_id"], suffix=".wav")
    if not target.is_file():
        partial = target.with_name(f".{target.stem}-in-progress.wav")
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-loglevel", "error", "-y",
             "-i", str(source), "-map", "0:a:0", "-vn",
             "-af", f"asetrate={rate * ratio:.4f},aresample={rate},atempo={1 / ratio:.6f}",
             "-c:a", "pcm_s16le", "-ar", str(rate), "-f", "wav", str(partial)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=120, check=False, shell=False)
        if result.returncode or not partial.is_file():
            partial.unlink(missing_ok=True)
            report = result.stderr.decode("utf-8", errors="replace").strip()[-300:]
            raise ValueError(f"Could not shift {base['voice_id']}'s reference recording {pitch_words(semitones)}: {report}")
        partial.replace(target)
    checksum = file_hash(target)
    shifted = dict(base, reference_audio=str(target.resolve()), reference_sha256=checksum,
                   reference_file=target.name, pitch_shift={"semitones": semitones,
                                                            "source_sha256": base["reference_sha256"]})
    shifted["asset_hash"] = digest({"base_asset_hash": base.get("asset_hash"), "pitch": semitones,
                                    "reference_sha256": checksum})
    return shifted
