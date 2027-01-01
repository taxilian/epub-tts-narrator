"""The Cohere Transcribe recognizer, with the model itself faked."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy  # noqa: F401  kept loaded: the fakes below restore sys.modules, and it loads only once

from epub_tts_narrator.renderer.censorship_alignment import (
    CensorshipAlignmentFailed, _known_text_align, align_saved_audio,
)
from epub_tts_narrator.renderer.cohere_asr import FILES, MlxCohereVerifier, _whole_words
from epub_tts_narrator.renderer.local_runtime import requires_mlx
from epub_tts_narrator.renderer.quality import validate_audio
from epub_tts_narrator.renderer.recognition_workers import build_recognizers
from epub_tts_narrator.renderer.verification import create_verifier


def heard(*pieces):
    """What mlx-audio returns: one segment per 35 seconds, each ``(start, end, text, words)``."""
    return SimpleNamespace(text=" ".join(text for _, _, text, _ in pieces), segments=[
        {"start": start, "end": end, "text": text,
         "words": [{"word": word, "text": word, "start": a, "end": b} for word, a, b in words]}
        for start, end, text, words in pieces])


class CohereTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "cohere-transcribe-2.0"
        for name in (*FILES, "model.safetensors", "fp8_scales.safetensors"):
            (self.model / name).parent.mkdir(parents=True, exist_ok=True)
            (self.model / name).write_text("{}")
        self.audio = self.root / "cohere-fixture-take.wav"
        with wave.open(str(self.audio), "wb") as audio:
            audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(b"".join((9000 if (n // 50) % 2 else -9000).to_bytes(2, "little", signed=True)
                                       for n in range(44100)))
        self.generate = Mock(return_value=heard((0.0, 1.0, "Answer: Hertz.",
                                                 [("Answer:", 0.05, 0.4), ("Hertz.", 0.5, 0.95)])))
        self.loader = Mock(return_value=SimpleNamespace(generate=self.generate))
        modules = patch.dict(sys.modules, {
            "mlx_audio": SimpleNamespace(), "mlx_audio.stt": SimpleNamespace(),
            "mlx_audio.stt.utils": SimpleNamespace(load_model=self.loader),
            "mlx_audio.stt.models": SimpleNamespace(cohere_asr_v2=SimpleNamespace()),
            "mlx": SimpleNamespace(core=SimpleNamespace(clear_cache=Mock())),
            "mlx.core": SimpleNamespace(clear_cache=Mock())})
        modules.start()
        self.addCleanup(modules.stop)

    def check(self, text):
        return validate_audio(self.audio, text, MlxCohereVerifier(self.model), {})

    def test_a_take_is_checked_with_its_word_timings(self):
        report = self.check("Answer: Hertz.")
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["word_timing_status"], "available")
        self.assertEqual([(word["word"], word["start"]) for word in report["words"]], [(" Answer:", 0.05), (" Hertz.", 0.5)])
        # The passage never reaches the recognizer.
        self.assertNotIn("Answer", str(self.generate.call_args))

    def test_a_word_listed_with_the_neighbouring_piece_keeps_every_timing(self):
        self.generate.return_value = heard((0.0, 0.5, "Answer: Hertz", [("Answer:", 0.05, 0.4)]),
                                           (0.5, 1.0, "again.", [("Hertz", 0.49, 0.7), ("again.", 0.7, 0.95)]))
        report = self.check("Answer: Hertz again.")
        self.assertEqual((report["passed"], report["word_timing_status"], len(report["words"])), (True, "available", 3))

    def test_hearing_no_word_means_the_words_are_missing_not_that_recognition_failed(self):
        for segments in ((), ((0.0, 1.0, "", []),)):
            self.generate.return_value = heard(*segments)
            report = self.check("Answer: Hertz.")
            self.assertEqual((report["passed"], report["reasons"], report["transcript"]), (False, ["text_mismatch"], ""))

    def test_making_it_names_its_files_and_loads_nothing(self):
        verifier = MlxCohereVerifier(self.model)
        self.loader.assert_not_called()
        self.assertEqual(set(verifier.identity["model_sha256"]), {*FILES, "model.safetensors"})
        self.assertTrue(requires_mlx(verifier))
        (self.model / "tokenizer.json").write_text('{"another": 1}')
        with self.assertRaisesRegex(RuntimeError, "changed during this run"):
            verifier.transcribe(self.audio)

    def test_released_memory_is_loaded_again_when_needed(self):
        verifier = MlxCohereVerifier(self.model)
        verifier.transcribe(self.audio)
        verifier.transcribe(self.audio)
        self.assertEqual(self.loader.call_count, 1)
        verifier.release_model()
        verifier.transcribe_reference(self.audio)
        self.assertEqual(self.loader.call_count, 2)
        self.assertFalse(self.generate.call_args.kwargs["word_timestamps"])

    def test_an_incomplete_model_or_unknown_language_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "language"):
            MlxCohereVerifier(self.model, language="tlh")
        (self.model / "processor_config.json").unlink()
        with self.assertRaisesRegex(ValueError, "processor_config.json"):
            MlxCohereVerifier(self.model)

    def test_a_render_and_a_speech_server_use_the_same_recognizer(self):
        settings = {"type": "mlx_cohere", "model": str(self.model), "language": "en"}
        mine, (theirs, second) = create_verifier(settings), build_recognizers(settings)
        self.assertEqual(type(mine), MlxCohereVerifier)
        self.assertEqual(mine.identity, theirs.identity)
        self.assertIsNone(second)

    def test_known_words_of_any_length_are_placed_as_one_recording(self):
        verifier = MlxCohereVerifier(self.model)
        placed = [{"word": " Oh", "start": 0.1, "end": 0.3}, {"word": " shit.", "start": 0.3, "end": 0.7}]
        with patch.object(verifier, "align", return_value=placed) as align:
            result = align_saved_audio(self.audio, "Oh shit.", verifier, self.root / "alignment",
                                       report={"transcript": "Oh shit."})
            again = align_saved_audio(self.audio, "Oh shit.", None, self.root / "alignment")
        self.assertEqual(result["alignment_method"], "cohere_forced_alignment")
        self.assertEqual(result, again)
        align.assert_called_once()
        with patch.object(verifier, "align", side_effect=ValueError("no place")), \
                self.assertRaises(CensorshipAlignmentFailed):
            _known_text_align(self.audio, "Oh shit.", verifier, [])

    def test_placed_words_are_the_written_ones_whatever_the_aligner_makes_of_them(self):
        # It writes "…" as three dots, splits a word in two and gives a lone dash no sound.
        timed = [("Wait...", 0.1, 0.4), ("well", 0.5, 0.7), ("known", 0.7, 0.9), ("man", 1.0, 1.2)]
        words = _whole_words(["“", "Wait…", "—", "well_known", "man"], [0, 1, 0, 2, 1], timed)
        self.assertEqual([(word["word"], word["start"], word["end"]) for word in words],
                         [(" “ Wait… —", 0.1, 0.4), (" well_known", 0.5, 0.9), (" man", 1.0, 1.2)])
        with self.assertRaises(ValueError):
            _whole_words(["one", "two"], [1, 1], timed[:1])


class InstalledAlignerTests(unittest.TestCase):
    def test_the_installed_library_still_has_what_alignment_uses(self):
        """``align`` uses mlx-audio's own aligner, so an upgrade that moves it must fail here, not in a render."""
        import inspect
        from mlx_audio.stt.models.cohere_asr_v2 import alignment, cohere_asr_v2
        for name in ("_detect_quiet_spans", "_frame_rms", "QUIET_EDGE_MIN_DURATION"):
            self.assertTrue(hasattr(alignment, name), name)
        parameters = inspect.signature(alignment.ReferenceAligner).parameters
        self.assertLessEqual({"window", "penalty", "min_duration", "subsampling_factor", "alignment_tokenizer",
                              "hop_duration"}, set(parameters))
        self.assertEqual(list(inspect.signature(alignment.ReferenceAligner.align_across).parameters),
                         ["self", "text", "language", "chunks"])
        for name in ("encode", "_alignment_logits", "generate"):
            self.assertTrue(hasattr(cohere_asr_v2.Model, name), name)


if __name__ == "__main__":
    unittest.main()
