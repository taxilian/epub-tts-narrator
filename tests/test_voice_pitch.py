"""A changed voice's pitch: the base recording shifted before cloning, and the analysis step that sets it."""

import math
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from epub_tts_narrator.voice_pitch import decide, undecided, validate_voice_pitch, with_pitches

def document():
    evidence = [{"block_id": "b1", "quote": "she dressed as a boy"}]
    return {"source": {"blocks": []}, "segments": [], "issues": [], "provenance": {},
            "cast": {"characters": [{"id": "c_isa", "name": "Isa", "sex": "female", "voice_id": "v_isa"}],
                     "roles": [{"id": "isa", "kind": "dialogue", "character_id": "c_isa", "voice_id": "v_isa",
                                "description": "Isa."},
                               {"id": "isa_boy", "kind": "dialogue", "character_id": "c_isa", "voice_id": "v_isa_boy",
                                "description": "Isa passing as a boy."}],
                     "voices": [{"id": "v_isa", "description": "Bright young woman.", "traits": []},
                                {"id": "v_isa_boy", "description": "Isa, disguised.", "traits": [],
                                 "derived_from": {"voice_id": "v_isa", "kind": "condition",
                                                  "instruction": "pitched lower, boyish", "evidence": evidence}},
                                {"id": "v_isa_old", "description": "Isa, old.", "traits": [],
                                 "derived_from": {"voice_id": "v_isa", "kind": "age", "instruction": "older",
                                                  "evidence": evidence, "pitch": 0}}]}}


class VoicePitchDecisionTests(unittest.TestCase):
    def test_only_changed_voices_without_a_decision_of_their_own_are_asked(self):
        book = document()
        self.assertEqual([voice["id"] for voice in undecided(book)], ["v_isa_boy"])
        book["cast"]["voices"][1]["series_origin"] = {"book": "earlier"}
        self.assertEqual(undecided(book), [], "an earlier book's changed voice keeps that book's decision")

    def test_the_model_answers_every_voice_in_whole_semitones(self):
        book = document()
        sent = []

        def run(prompt, payload, validate):
            sent.append(payload)
            with self.assertRaisesRegex(ValueError, "every voice needs a row"):
                validate({"r": []})
            with self.assertRaisesRegex(ValueError, "whole number"):
                validate({"r": [["v_isa_boy", 2.5, "x"]]})
            with self.assertRaisesRegex(ValueError, "whole number"):
                validate({"r": [["v_isa_boy", -20, "x"]]})
            return validate({"r": [["v_isa_boy", "-4", "passing as a boy"]]})
        decisions = decide(book, undecided(book), run)
        self.assertEqual(decisions, {"v_isa_boy": (-4, "passing as a boy")})
        line = sent[0]["voices"][0]
        self.assertEqual(line.split("|")[:6], ["v_isa_boy", "Isa", "female", "Bright young woman.", "condition",
                                               "pitched lower, boyish"])
        candidate = with_pitches(book, decisions)
        self.assertEqual(candidate["cast"]["voices"][1]["derived_from"]["pitch"], -4)
        validate_voice_pitch(book, candidate)

    def test_a_pitch_revision_may_only_add_an_undecided_pitch(self):
        book = document()
        changed = with_pitches(book, {"v_isa_old": (-2, "")})
        with self.assertRaisesRegex(ValueError, "without one"):
            validate_voice_pitch(book, changed)
        renamed = with_pitches(book, {"v_isa_boy": (-3, "")})
        renamed["cast"]["voices"][1]["derived_from"]["instruction"] = "something else"
        with self.assertRaisesRegex(ValueError, "only add the pitch"):
            validate_voice_pitch(book, renamed)
        moved = with_pitches(book, {"v_isa_boy": (-3, "")})
        moved["cast"]["roles"][1]["description"] = "other"
        with self.assertRaisesRegex(ValueError, "only changed voices' pitch"):
            validate_voice_pitch(book, moved)


class ShiftedReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def voice(self, seconds=1.5, rate=24000):
        """A harmonic-rich voiced sound around 200 Hz whose pitch glides two semitones up and down."""
        path = self.root / "mara-reference-fixture.wav"
        phase, frames = 0.0, []
        for i in range(int(seconds * rate)):
            frequency = 200 * 2 ** (2 * math.sin(2 * math.pi * 1.5 * i / rate) / 12)
            phase += 2 * math.pi * frequency / rate
            frames.append(sum(math.sin(k * phase) / k for k in range(1, 16)))
        peak = max(abs(value) for value in frames)
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(rate)
            audio.writeframes(b"".join(struct.pack("<h", int(20000 * value / peak)) for value in frames))
        return path

    @staticmethod
    def measure(path):
        import numpy as np
        import parselmouth
        from epub_tts_narrator.renderer.stored_audio import materialize, open_wave
        with materialize(path) as recording:  # a shifted reference is kept as its exact FLAC
            sound = parselmouth.Sound(str(recording))
        frequencies = sound.to_pitch(pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]
        voiced = frequencies[frequencies > 0]
        spread = 12 * math.log2(np.percentile(voiced, 90) / np.percentile(voiced, 10))
        with open_wave(path) as audio:
            return float(np.median(voiced)), spread, audio.getnframes() / audio.getframerate(), audio.getframerate()

    def test_lowering_moves_the_pitch_flattens_the_intonation_and_keeps_length_and_rate(self):
        from epub_tts_narrator.renderer.common import file_hash
        from epub_tts_narrator.renderer.pitch_shift import METHOD, shifted_reference
        source = self.voice()
        base = {"voice_id": "voice_mara", "reference_audio": str(source), "reference_sha256": file_hash(source),
                "reference_text": "Words.", "asset_hash": "a" * 64}
        from epub_tts_narrator.renderer.stored_audio import store
        store(source)  # voice recordings are kept as their exact FLAC
        median, spread, seconds, rate = self.measure(source)
        shifted = shifted_reference(base, -12, self.root / "shifted")
        path = Path(shifted["reference_audio"])
        self.assertEqual(path.name, "voice_mara-reference-lowered-12-semitones.wav")
        new_median, new_spread, new_seconds, new_rate = self.measure(path)
        self.assertAlmostEqual(new_median / median, 0.5, delta=0.04)
        self.assertLess(new_spread, spread * 0.75, "a lowered voice's intonation is flattened")
        self.assertAlmostEqual(new_seconds, seconds, delta=0.05)
        self.assertEqual(new_rate, rate)
        from epub_tts_narrator.renderer.stored_audio import audio_hash, is_stored
        self.assertTrue(is_stored(path), "kept as its exact FLAC")
        self.assertEqual(shifted["reference_sha256"], audio_hash(path))
        self.assertEqual(shifted["pitch_shift"], {"semitones": -12, "method": METHOD,
                                                  "source_sha256": base["reference_sha256"]})
        self.assertEqual(shifted["reference_text"], "Words.")
        self.assertNotEqual(shifted["asset_hash"], base["asset_hash"])
        # Made once: a second clone reuses the same copy.
        from epub_tts_narrator.renderer.stored_audio import locate
        modified = locate(path).stat().st_mtime_ns
        self.assertEqual(shifted_reference(base, -12, self.root / "shifted"), shifted)
        self.assertEqual(locate(path).stat().st_mtime_ns, modified)
        # Raising keeps the intonation's range.
        raised = Path(shifted_reference(base, 5, self.root / "shifted")["reference_audio"])
        self.assertEqual(raised.name, "voice_mara-reference-raised-5-semitones.wav")
        up_median, up_spread, _, _ = self.measure(raised)
        self.assertAlmostEqual(up_median / median, 2 ** (5 / 12), delta=0.05)
        self.assertAlmostEqual(up_spread, spread, delta=0.6)
        with self.assertRaisesRegex(ValueError, "nonzero whole number"):
            shifted_reference(base, 0, self.root / "shifted")

    def test_a_recording_without_voiced_speech_is_refused_never_passed_through_unchanged(self):
        from epub_tts_narrator.renderer.common import file_hash
        from epub_tts_narrator.renderer.pitch_shift import shifted_reference
        path = self.root / "mara-reference-noise-fixture.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24000)
            audio.writeframes(bytes(48000))
        base = {"voice_id": "voice_mara", "reference_audio": str(path), "reference_sha256": file_hash(path),
                "reference_text": "Words.", "asset_hash": "a" * 64}
        with self.assertRaisesRegex(ValueError, "Could not shift voice_mara's reference recording"):
            shifted_reference(base, -5, self.root / "shifted")
        self.assertEqual(list((self.root / "shifted").rglob("*.wav")), [], "nothing half-made is left to reuse")


if __name__ == "__main__":
    unittest.main()
