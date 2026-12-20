"""Building blocks of the voice sounds and equipment effects (``voice_sound``, ``voice_effects``).

A stage is a linear FFmpeg chain, or a graph template with ``{i}``/``{o}`` (its
input and output labels), ``{p}`` (its own label prefix) and ``{rate}``.
Standard FFmpeg filters only, deterministic: ``aevalsrc``'s ``random()`` starts
from a fixed seed, so the same take always gets the same noise.

What makes an effect heard rather than merely a little duller, from how sound
designers build them:

- Band limits must be steep. FFmpeg's ``highpass``/``lowpass`` fall 12 dB an
  octave, and speech carries most of its energy inside a telephone's band
  anyway, so one filter at each edge leaves the voice almost as it was;
  ``band`` stacks them (24-48 dB an octave), as a phone line or a radio cuts.
- Equipment colours what it passes: a resonance near the top of the band
  (a carbon mic, a horn), compression that flattens the voice, and saturation
  inside the band (filtered first, so the distortion stays in it).
- A line has a sound under it: a phone line's hiss, a radio's static
  (``noise``), heard between the words too.
- A voice through a wall keeps only its lows (a wall stops ~6 dB more for every
  doubling of frequency) and is quieter than the voices in the room
  (``Stage.level_db``).
"""

from __future__ import annotations


class Stage(str):
    """A stage that rings on ``tail`` seconds after its input ends (a reverb), heard ``level_db`` from the dry voice."""

    tail = 0.0
    level_db = 0.0


def reverb(seconds, decay, cutoff, wet, delay_ms=0):
    """A space: the dry voice plus its convolution with an exponentially decaying noise burst."""
    delay = f"adelay=delays={delay_ms}:all=1," if delay_ms else ""
    stage = Stage("[{i}]asplit=2[{p}d][{p}w];"
                  f"aevalsrc='(random(0)*2-1)*exp(-{decay}*t)':d={seconds}:s={{rate}},lowpass=f={cutoff}[{{p}}ir];"
                  f"[{{p}}w]{delay}anull[{{p}}x];[{{p}}x][{{p}}ir]afir=irnorm=2[{{p}}r];"
                  f"[{{p}}d][{{p}}r]amix=inputs=2:weights='1 {wet}':normalize=0:duration=first[{{o}}]")
    stage.tail = seconds + delay_ms / 1000
    return stage


def band(low=None, high=None, *, low_order=2, high_order=2):
    """A steep band: ``low_order``/``high_order`` stacked 12 dB-an-octave filters at each edge."""
    parts = [f"highpass=f={low}"] * (low_order if low else 0) + [f"lowpass=f={high}"] * (high_order if high else 0)
    return ",".join(parts)


def drive(gain, *, kind="tanh"):
    """Saturation: the voice pushed ``gain`` times into a soft clipper, then brought back down."""
    return f"volume={gain},asoftclip=type={kind},volume={1 / gain:.4g}"


def noise(level, low, high, *, crackle=0.0):
    """The voice with a steady band of hiss ``level`` (linear, before level matching) under it, and an
    optional vinyl ``crackle`` (clicks per second's chance per sample, as for a gramophone)."""
    clicks = f"if(lt(random(0),{crackle}),(random(1)*2-1)*0.25,0)+" if crackle else ""
    return Stage(f"aevalsrc='{clicks}(random(2)*2-1)*{level}':s={{rate}},{band(low, high)}[{{p}}n];"
                 "[{i}][{p}n]amix=inputs=2:weights='1 1':normalize=0:duration=first[{o}]")


def quieter(chain, level_db):
    """``chain`` heard ``level_db`` (negative) from where the dry voice is: a voice further off."""
    stage = Stage(chain)
    stage.level_db = level_db
    return stage


def level_db(stages):
    """How far from the dry voice's level these stages are heard, in dB."""
    return sum(getattr(stage, "level_db", 0.0) for stage in stages)
