"""The process one local voice designer's model runs in (``local_designers`` starts it, one at a time).

It reads JSON lines on stdin and answers each with one line: first which runner
to load, then one request per recording. It ends when stdin closes, or at once
when the program that started it is gone, so a model never stays in memory
unused. Everything libraries print goes to stderr, never into the answers.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time


def _end_with(parent):
    """Leave as soon as the starting program is gone, even in the middle of a recording."""
    def watch():
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _save(output, audio, rate):
    import numpy as np
    import soundfile as sf
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if type(rate) is not int or rate <= 0 or len(audio) < math.ceil(rate * 0.1) or not np.isfinite(audio).all():
        raise ValueError("the model returned empty or malformed audio")
    output = Path(output)
    staged = output.with_name(f".{output.stem}-in-progress.wav")
    try:
        sf.write(staged, audio, rate, subtype="FLOAT")
        os.link(staged, output)  # never over a recording that is already there
    finally:
        staged.unlink(missing_ok=True)
    return len(audio)


# A voice this quiet (its loud frames) is raised to an ordinary level; a hosted designer is asked for about the same.
QUIET_DBFS, ORDINARY_DBFS, PEAK_DBFS = -30.0, -24.0, -1.0


def _usable(audio, rate):
    """The recording at a usable level, or an error when noise lies under all of it.

    Drama 3 copies a reference's noise into every line. The voice sample check
    measures noise in the gaps between words and passes a recording that has no
    gaps to measure, which is what the loudest hum looks like. Every clean
    recording of these models has them, so one without is refused here.
    """
    import numpy as np
    from .reference_levels import FRAME_SECONDS, MIN_GAP_DB, NOISE_PERCENTILE
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    window = max(1, round(rate * FRAME_SECONDS))
    frames = audio[:len(audio) // window * window].reshape(-1, window).astype(np.float64)
    if len(frames) < 50 or not np.isfinite(audio).all():
        return audio  # empty, very short and broken recordings are the ordinary checks' to refuse
    levels = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    floor, middle, speech = np.quantile(levels, (NOISE_PERCENTILE, 0.5, 0.9))
    if middle - floor < MIN_GAP_DB:
        raise ValueError("the recording has noise or a hum under the whole voice")
    if speech < QUIET_DBFS:
        gain = min(ORDINARY_DBFS - speech, PEAK_DBFS - 20 * np.log10(np.abs(audio).max()))
        audio = audio * np.float32(10 ** (max(0.0, gain) / 20))
    return audio


def _peak_memory_gb(runner):
    peak = getattr(runner, "peak_memory_gb", None)
    measured = peak() if callable(peak) else 0
    return round(max(measured, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9), 1)


def serve(requests, answer):
    first = json.loads(next(requests))
    module, name = first["runner"].split(":")
    runner = getattr(importlib.import_module(module), name)(first["settings"])
    runner.load()
    answer({"ok": True})
    for line in requests:
        request, started = json.loads(line), time.monotonic()
        try:
            if request["op"] == "design":
                audio, rate = runner.design(request["description"], request["text"], request["seed"])
            elif request["op"] == "change":
                audio, rate = runner.change(request["recordings"], request["request"])
            else:
                audio, rate = runner.continue_voice(request["description"], request["first_text"],
                                                    request["first_audio"], request["text"], request["seed"])
            count = _save(request["output"], _usable(audio, rate), rate)
        except Exception as exc:  # noqa: BLE001 - one recording failed; the model stays for another take
            # A library may quote what it was to say, and this goes into the log.
            words = str(exc).replace(request["text"], "…")
            answer({"ok": False, "error": f"{type(exc).__name__}: {words}"[:1000]})
            continue
        answer({"ok": True, "sample_rate": rate, "sample_count": count,
                "seconds": round(time.monotonic() - started, 1), "peak_memory_gb": _peak_memory_gb(runner)})


def main():
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    _end_with(os.getppid())

    def answer(message):
        replies.write(json.dumps(message, ensure_ascii=False) + "\n")
        replies.flush()

    try:
        serve(iter(sys.stdin.readline, ""), answer)
    except Exception as exc:  # noqa: BLE001 - said to the person instead of a traceback
        answer({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]})
        return 1
    return 0


if __name__ == "__main__":
    # Metal and PyTorch threads never delay giving the memory back.
    code = main()
    sys.stderr.flush()
    os._exit(code)
