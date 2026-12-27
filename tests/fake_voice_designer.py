"""A stand-in for a local voice designer's model, run by the real worker process (``test_renderer_local_designers``).

It loads nothing. What it is asked goes to ``calls.jsonl`` in its checkpoint folder.
Words in the text make it fail, end or hang.
"""

import json
import os
from pathlib import Path
import time

RATE = 24000


class Fake:
    def __init__(self, settings):
        self.folder = Path(settings["checkpoint"])

    def load(self):
        print("a library's chatter on stdout must not reach the answers")
        if (self.folder / "load-fails").exists():
            raise ValueError("these weights are not a voice designer's")

    def _speak(self, op, text, seed, **more):
        import numpy as np
        with (self.folder / "calls.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"op": op, "pid": os.getpid(), "text": text, "seed": seed, **more}) + "\n")
        if "FAILS" in text:
            raise ValueError("the recording reached the model's length limit")
        if "ENDS" in text:
            os._exit(3)
        if "HANGS" in text:
            time.sleep(120)
        if "SILENT" in text:
            return np.zeros(0, dtype=np.float32), RATE
        time_axis = np.arange(RATE) / RATE
        voice = 0.12 * np.sin(2 * np.pi * (200 + seed % 3000) * time_axis)
        if "HUMS" in text:
            return voice, RATE  # as loud all through: no gap between words shows how loud the noise is
        voice = np.where(time_axis % 0.25 < 0.2, voice, 0)
        return voice * (0.01 if "WHISPERS" in text else 1), RATE

    def design(self, description, text, seed):
        return self._speak("design", text, seed, description=description)

    def continue_voice(self, description, first_text, first_audio, text, seed):
        return self._speak("continue", text, seed, description=description, first_text=first_text,
                           first_audio_present=Path(first_audio).is_file())

    def change(self, recordings, request):
        return self._speak("change", request["text"], request["seed"], controls=request.get("controls"),
                           clips=[Path(recording).read_bytes()[:4].decode() for recording in recordings])


class Quoting(Fake):
    def change(self, recordings, request):
        raise ValueError("cannot say " + request["text"])
