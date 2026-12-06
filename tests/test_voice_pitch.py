"""A changed voice's pitch: the base recording shifted before cloning, and the analysis step that sets it."""

import math
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import wave

from epub_tts_narrator.voice_pitch import decide, undecided, validate_voice_pitch, with_pitches

FFMPEG = shutil.which("ffmpeg")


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


@unittest.skipUnless(FFMPEG, "FFmpeg is required to shift a recording")
class ShiftedReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def tone(self, frequency, seconds=1.0, rate=24000):
        path = self.root / "mara-reference-fixture.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(rate)
            audio.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * frequency * i / rate)))
                                       for i in range(int(seconds * rate))))
        return path

    @staticmethod
    def measure(path):
        with wave.open(str(path), "rb") as audio:
            rate, frames = audio.getframerate(), audio.readframes(audio.getnframes())
        samples = struct.unpack(f"<{len(frames) // 2}h", frames)
        crossings = sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)
        return crossings / (len(samples) / rate), len(samples) / rate, rate

    def test_an_octave_down_halves_the_pitch_and_keeps_the_length_and_rate(self):
        from epub_tts_narrator.renderer.common import file_hash
        from epub_tts_narrator.renderer.pitch_shift import shifted_reference
        source = self.tone(400)
        base = {"voice_id": "voice_mara", "reference_audio": str(source), "reference_sha256": file_hash(source),
                "reference_text": "Words.", "asset_hash": "a" * 64}
        shifted = shifted_reference(base, -12, self.root / "shifted", FFMPEG)
        path = Path(shifted["reference_audio"])
        self.assertEqual(path.name, "voice_mara-reference-lowered-12-semitones.wav")
        frequency, seconds, rate = self.measure(path)
        self.assertAlmostEqual(frequency, 200, delta=10)
        self.assertAlmostEqual(seconds, 1.0, delta=0.05)
        self.assertEqual(rate, 24000)
        self.assertEqual(shifted["reference_sha256"], file_hash(path))
        self.assertEqual(shifted["reference_text"], "Words.")
        self.assertNotEqual(shifted["asset_hash"], base["asset_hash"])
        # Made once: a second clone reuses the same copy.
        modified = path.stat().st_mtime_ns
        self.assertEqual(shifted_reference(base, -12, self.root / "shifted", FFMPEG), shifted)
        self.assertEqual(path.stat().st_mtime_ns, modified)
        with self.assertRaisesRegex(ValueError, "nonzero whole number"):
            shifted_reference(base, 0, self.root / "shifted", FFMPEG)


if __name__ == "__main__":
    unittest.main()
