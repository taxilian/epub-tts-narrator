"""ZONOS3-Mini or ZONOS3-Small saying one changed voice's clips, in a process of its own (``zonos_voice.Maker``).

Run as a script by the Python of that model's own environment, never by the
renderer's, so it imports nothing from this package. The first line on stdin
says which model and voice, each later line one clip to say; each gets one JSON
line on stdout: ``{"ok": true, ...}`` once its WAV is written, else ``{"ok":
false, "error": WORDS}``, never holding the clip's words. The model is loaded
once and goes when stdin closes.
"""

import json
import os
import sys
import wave
from pathlib import Path


def write_wav(path, samples, rate):
    import numpy as np
    whole = (np.clip(np.asarray(samples, dtype=np.float64), -1, 1) * 32767).round().astype("<i2")
    staged = f"{path}.partial"
    with wave.open(staged, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(whole.tobytes())
    os.replace(staged, path)
    return len(whole) / rate


def mean_embedding(vectors):
    """One voice from several clips: the mean of their embeddings at their mean length (the model reads its length)."""
    import numpy as np
    vectors = [np.asarray(vector, dtype=np.float64) for vector in vectors]
    centre = np.mean([vector / np.linalg.norm(vector) for vector in vectors], axis=0)
    return (centre / np.linalg.norm(centre) * np.mean([np.linalg.norm(vector) for vector in vectors])).astype(np.float32)


class Mini:
    """Zyphra's own MLX engine: the voice is an embedding of every clip, moved by the request's controls."""

    def __init__(self, job):
        import mlx.core as mx
        import torch
        from zonos3.tts.plan import Speaker
        from zonos3_mlx.audio_io import decode_pcm
        from zonos3_mlx.engine import Engine
        from zonos3_mlx.scheduler import Scheduler
        mx.set_cache_limit(1 << 30)
        engine = Engine.load(Path(job["model"]))
        self.scheduler = Scheduler(engine, batch=1)
        self.scheduler.start(warmup=False)
        voice = mean_embedding([
            self.scheduler.submit(engine.speaker_encoder.embed, decode_pcm(Path(clip).read_bytes())).result()
            for clip in job["clips"]])
        self.speaker = Speaker("embedding", torch.from_numpy(voice))

    def say(self, request):
        from zonos3.generation import SAMPLE_RATE
        result = self.scheduler.synthesize(request, self.speaker)
        if result.eos_frame is None:
            raise RuntimeError("the clip did not come to an end")
        return result.pcm, SAMPLE_RATE

    def close(self):
        self.scheduler.stop()


class Small:
    """The MLX-Audio port: the voice is one recording of it, changed as the request's instruction says."""

    def __init__(self, job):
        from mlx_audio.tts import load
        self.model = load(job["model"])
        self.clip = job["clips"][0]

    def say(self, request):
        import mlx.core as mx
        import numpy as np
        result = None
        for result in self.model.generate(request["text"], ref_audio=self.clip, instruct=request["instruct"],
                                          temperature=request["temperature"], seed=request["seed"]):
            pass
        samples, rate = np.array(result.audio.astype(mx.float32)), result.sample_rate
        mx.clear_cache()
        return samples, rate

    def close(self):
        pass


def main():
    answers, sys.stdout = sys.stdout, sys.stderr  # a library may print; only answers go to stdout

    def answer(value):
        answers.write(json.dumps(value) + "\n")
        answers.flush()

    def attempt(action, text=""):
        try:
            answer({"ok": True, **action()})
            return True
        except Exception as error:
            words = str(error).replace(text or "\0", "…")
            answer({"ok": False, "error": f"{type(error).__name__}: {words}"[:300]})
            return False

    job, model = json.loads(sys.stdin.readline()), None

    def load():
        nonlocal model
        model = {"zonos3_mini": Mini, "zonos3_small": Small}[job["engine"]](job)
        return {}
    if not attempt(load):
        return 1
    try:
        for line in sys.stdin:
            asked = json.loads(line)

            def say():
                samples, rate = model.say(asked["request"])
                return {"duration_seconds": round(write_wav(asked["output"], samples, rate), 3), "sample_rate": rate}
            attempt(say, asked["request"]["text"])
    finally:
        model.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
