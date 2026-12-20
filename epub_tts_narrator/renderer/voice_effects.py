"""Equipment effects heard over a character's unchanged voice.

A segment's ``voice_effect.preset`` (helmet, radio, vocoder, pa, phone,
underwater) is applied to that line's accepted, verified audio while the
chapter is composed (``voice_sound.apply_sound``, after the voice's own sound).
The take itself stays dry: verification, censorship, silence trimming and
chapter continuity history all use the original audio. The effected copy is
the take's length plus what the effect rings on (``Stage.tail``: a PA's hall,
a helmet's ring), which the composer mixes into the pause after the line, so
chapter timings and masks stay valid.

The presets are a closed set of FFmpeg stage lists (``sound_stages``).
``RECIPE_VERSION`` and the stages are part of each effected clip's chapter
identity, so changing one re-composes only the chapters that use it.
"""

from __future__ import annotations

from pathlib import Path

from ..contracts import VOICE_EFFECT_PRESETS
from .common import digest
from .sound_stages import band, drive, noise, reverb

RECIPE_VERSION = 2  # 2: steep bands, saturation, line noise and rooms, ringing on past the line

# Mono stage lists (``sound_stages``), applied in order.
CHAINS = {
    # Inside a visor: a short metallic comb (reflections 2-5 ms apart), a boxy resonance, a tiny enclosure.
    "helmet": [band(180, 5000) + ",aecho=0.9:0.9:2.3|4.9:0.5|0.3,equalizer=f=950:t=q:w=1.3:g=5,"
               "equalizer=f=3200:t=q:w=1:g=-5,acompressor=threshold=0.15:ratio=3:attack=5:release=80",
               reverb(0.12, 45, 3500, 0.3)],
    # Two-way radio: a narrow, steep band squashed flat and driven into grit, over static.
    "radio": [band(450, 2700, low_order=3, high_order=4) + ",equalizer=f=1500:t=q:w=1:g=5,"
              "acompressor=threshold=0.05:ratio=12:attack=2:release=50:makeup=3," + drive(5) + ","
              "acrusher=bits=7:mode=lin:aa=0.5:mix=0.3," + band(450, 2700),
              noise(0.006, 500, 4000)],
    # Robotized voice: phase discarded per frame, then lightly band-shaped.
    "vocoder": ["afftfilt=real='hypot(re,im)':imag='0':win_size=512:overlap=0.75,highpass=f=120,volume=0.9"],
    # Public address: a horn's narrow band and bump, driven, then the large space it fills.
    "pa": [band(350, 4200, low_order=3, high_order=3) + ",equalizer=f=2200:t=q:w=1:g=6,"
           "acompressor=threshold=0.08:ratio=6:attack=3:release=60:makeup=2," + drive(2.5) + "," + band(350, 4200),
           reverb(2.4, 2.6, 3000, 0.4, delay_ms=60)],
    # Telephone line: the 300-3400 Hz band cut steeply, a carbon mic's bump and squash, mu-law grit, line hiss.
    "phone": [band(300, 3400, low_order=3, high_order=4) + ",equalizer=f=1700:t=q:w=1.2:g=5,"
              "acompressor=threshold=0.06:ratio=8:attack=3:release=60:makeup=2," + drive(3) + ","
              "acrusher=bits=8:mode=log:aa=1:mix=0.5," + band(300, 3400),
              noise(0.002, 300, 3400)],
    # Submerged: only the lows, wobbling, in a dark close echo.
    "underwater": [band(80, 420, low_order=1, high_order=4) + ",equalizer=f=250:t=q:w=1:g=3,"
                   "vibrato=f=1.8:d=0.25,aphaser=in_gain=0.6:out_gain=0.9:delay=4:decay=0.5:speed=0.6:type=s",
                   reverb(0.6, 7, 700, 0.45, delay_ms=15)],
}

if set(CHAINS) != set(VOICE_EFFECT_PRESETS):
    raise ImportError("voice effect chains must match the contract's presets")


def recipe(preset: str) -> dict:
    """The identity of one preset's processing (version and exact stages)."""
    if preset not in CHAINS:
        raise ValueError(f"Unknown voice effect preset: {preset!r}")
    return {"version": RECIPE_VERSION, "preset": preset,
            "chain_sha256": digest([[str(stage), getattr(stage, "level_db", 0.0)] for stage in CHAINS[preset]])}


def apply_effect(source: str | Path, target: str | Path, preset: str, *, ffmpeg: str,
                 sample_rate: int, run=None) -> Path:
    """Write ``preset`` applied to ``source`` at ``target``: the take's frames, then what the effect rings on."""
    from .voice_sound import apply_sound
    if preset not in CHAINS:
        raise ValueError(f"Unknown voice effect preset: {preset!r}")
    return apply_sound(source, target, None, preset, ffmpeg=ffmpeg, sample_rate=sample_rate, run=run)
