"""Cohere Transcribe 2 on Apple silicon: the recognizer that checks every take (``[verification] type = "mlx_cohere"``).

Chosen over Whisper large-v3-turbo on 499 saved takes: it leaves out no spoken
label and hardly ever bracketed words, is never alone in hearing a number wrong, and its
word timings stay out of the silences (8 of 232 seconds of silence fell inside
a word, against 103 for Whisper's).

It runs through mlx-audio. ``align`` uses that library's own aligner on words
known to be said, which its public interface does not offer, so
``renderer.requirements.txt`` names one exact version.
"""

from __future__ import annotations

import gc
from importlib import metadata
from pathlib import Path

from .common import file_hash

LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
# Everything mlx-audio reads from the model's folder; fp8_scales.safetensors is for other runtimes.
FILES = ("config.json", "tokenizer.json", "processor_config.json", "alignment_tokenizer/tokenizer.json")
_OPTIONS = {"transcript_mode": "verbatim", "max_tokens": 1024, "word_timestamps": True}
_REFERENCE_OPTIONS = {**_OPTIONS, "word_timestamps": False}


def weight_files(path):
    return sorted(Path(path).glob("model*.safetensors"))


class MlxCohereVerifier:
    """Local, audio-only recognition with word timings; never downloads a model.

    The files are fingerprinted once, when this is made; imports and the
    model's memory wait for the first recognition.
    """

    def __init__(self, model_path, language="en"):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_dir():
            raise ValueError(f"local Cohere Transcribe model directory does not exist: {self.model_path}")
        if language not in LANGUAGES:
            raise ValueError("Cohere Transcribe needs verification.language to be one of " + ", ".join(LANGUAGES))
        self.language = language
        files = [self.model_path / name for name in FILES]
        weights = weight_files(self.model_path)
        missing = [name for name, path in zip(FILES, files) if not path.is_file()]
        if missing or not weights:
            raise ValueError("local Cohere Transcribe model is incomplete: it needs "
                             + ", ".join(missing or ["model safetensors weights"]))
        files += weights
        self._model = None
        self._model_file_state = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in files}
        packages = {}
        for name in ("mlx-audio", "mlx", "mlx-metal", "numpy", "tokenizers"):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                packages[name] = None
        self.identity = {
            "backend": "mlx-cohere",
            "adapter_version": 1,
            "packages": packages,
            "model_path": str(self.model_path),
            "model_sha256": {str(path.relative_to(self.model_path)): file_hash(path) for path in files},
            "language": language,
            "options": dict(_OPTIONS),
            "reference_options": dict(_REFERENCE_OPTIONS),
        }

    def _load(self):
        for filename, state in self._model_file_state.items():
            current = Path(filename).stat()
            if (current.st_size, current.st_mtime_ns) != state:
                raise RuntimeError("ASR model changed during this run; recreate the verifier")
        if self._model is None:
            try:
                from mlx_audio.stt.utils import load_model
                from mlx_audio.stt.models import cohere_asr_v2  # noqa: F401  (older versions do not have it)
            except ImportError as exc:
                raise RuntimeError("Cohere Transcribe needs a newer mlx-audio; install renderer.requirements.txt "
                                   "into the renderer environment") from exc
            self._model = load_model(self.model_path, strict=True)
        return self._model

    def transcribe(self, path) -> dict:
        return self._transcribe(path, _OPTIONS)

    def transcribe_reference(self, path) -> dict:
        """What a recording says, without word timings."""
        return self._transcribe(path, _REFERENCE_OPTIONS)

    def _transcribe(self, path, options):
        from .stored_audio import materialize
        model = self._load()
        with materialize(path) as wav:
            result = model.generate(str(wav), language=self.language, **options)
        if not isinstance(getattr(result, "text", None), str) or not isinstance(result.segments, list):
            raise ValueError("Cohere Transcribe returned no transcript")
        if not result.segments:
            return {"text": result.text, "language": self.language, "segments": []}
        # Audio over 35 seconds is heard in pieces, and a word timed at a piece's edge may be
        # listed with its neighbour. The whole take is one segment here, so nothing is lost there.
        segment = {"text": result.text, "start": float(result.segments[0]["start"]),
                   "end": float(result.segments[-1]["end"])}
        if options["word_timestamps"]:
            # A leading space, as Whisper writes its words.
            segment["words"] = [{"word": " " + word["word"], "start": float(word["start"]), "end": float(word["end"])}
                                for piece in result.segments for word in piece.get("words") or []]
        return {"text": result.text, "language": self.language, "segments": [segment]}

    def align(self, path, text):
        """When each word of ``text`` is said in audio already known to say it, of any length.

        Returns ``[{"word", "start", "end"}]`` whose words together are all of
        ``text``; raises ``ValueError`` when a word cannot be placed.
        """
        import mlx.core as mx
        import numpy as np
        from mlx_audio.stt.models.cohere_asr_v2 import alignment
        from mlx_audio.stt.utils import load_audio
        from .stored_audio import materialize
        model = self._load()
        config, rate = model.config, model.sample_rate
        with materialize(path) as wav:
            waveform = load_audio(str(wav), sr=rate)
        aligner = alignment.ReferenceAligner(
            model._tokenizer, window=config.word_boundary_window_frames, penalty=config.word_boundary_penalty,
            min_duration=config.word_boundary_min_duration_frames,
            subsampling_factor=config.encoder_config["subsampling_factor"],
            alignment_tokenizer=model._alignment_tokenizer,
            hop_duration=model._frontend.config.hop_length / model._frontend.config.sample_rate)
        pieces, position = [], 0
        while position < len(waveform):
            end = self._piece_end(waveform, position, rate)
            features, lengths = model._frontend([waveform[position:end]])
            dtype = model.model["encoder"].subsampler.layers[0].weight.dtype
            features = features.astype(dtype)
            _, _, states = model.encode(features, lengths, timestamps=True)
            length = int(lengths[0].item())
            ctc, boundary = model._alignment_logits(states, features, length)
            samples = np.asarray(waveform[position:end])
            pieces.append({
                "ctc": ctc, "boundary": boundary, "length": length, "offset": position / rate, "text": text,
                "silence_spans": alignment._detect_quiet_spans(samples, rate),
                "edge_silence_spans": alignment._detect_quiet_spans(
                    samples, rate, min_duration=alignment.QUIET_EDGE_MIN_DURATION),
                "frame_rms": alignment._frame_rms(samples, rate)})
            position = end
        mx.clear_cache()
        written = text.split()
        counts = [sum(bool(labels) for _, labels in aligner._alignment_targets(word, self.language)[0])
                  for word in written]
        timed, unaligned, _ = aligner.align_across(" ".join(written), self.language, pieces)
        if unaligned or not timed:
            raise ValueError("Not every word of the text could be found in the audio")
        return _whole_words(written, counts, timed)

    @staticmethod
    def _piece_end(waveform, position, rate):
        """Where the piece from ``position`` ends: within 35 seconds, at the quietest 0.1 second of its last five."""
        import mlx.core as mx
        end = position + 35 * rate
        if end >= len(waveform):
            return len(waveform)
        window = rate // 10
        return min(range(end - 5 * rate, end - window, window),
                   key=lambda start: float(mx.mean(waveform[start:start + window] ** 2).item()))

    def release_model(self):
        """Give the model's memory back; the next recognition loads it again."""
        loaded, self._model = self._model is not None, None
        if loaded:
            gc.collect()
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                # Cleanup should not hide a synthesis or verification error.
                pass

    close = release_model


def _whole_words(written, counts, timed):
    """Each written word with its time, from the aligner's own.

    The aligner rewrites some characters ("…" as three dots) and may split a
    word, so words are matched by how many it makes of each (``counts``),
    never by spelling. One it gives no sound to, such as a dash on its own,
    stays with the word before it.
    """
    if sum(counts) != len(timed):
        raise ValueError("Not every word of the text could be found in the audio")
    words, lead, position = [], "", 0
    for word, count in zip(written, counts):
        if count:
            pieces = timed[position:position + count]
            position += count
            words.append({"word": lead + " " + word, "start": round(float(pieces[0][1]), 3),
                          "end": round(float(pieces[-1][2]), 3)})
            lead = ""
        elif words:
            words[-1]["word"] += " " + word
        else:
            lead += " " + word
    return words
