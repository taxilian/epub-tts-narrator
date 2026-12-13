"""The cast screen previews a group's voices together, and its murmur, without changing anything."""

from contextlib import nullcontext
import math
from pathlib import Path
import shutil
import struct
import tempfile
from types import SimpleNamespace
import unittest
import wave

from epub_tts_narrator.renderer.casting import CastingSession

RATE = 8000


class ToneEngine:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, voice, path, *, seed, direction=""):
        self.calls.append((text, voice["voice_id"], direction))
        frequency = 200 + 40 * int(voice["voice_id"][-1])
        samples = [round(5000 * math.sin(2 * math.pi * frequency * index / RATE)) for index in range(RATE // 2)]
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            stream.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        return {}


def session(root, mode="unison", accepted=("v0", "v1", "v2"), text="“We are here,”"):
    profiles = {"v0": {"id": "v0", "ensemble": {"members": ["v1", "v2"], "mode": mode, "basis": "user"}},
                "v1": {"id": "v1", "member_of": "v0"}, "v2": {"id": "v2", "member_of": "v0"}}
    engine = ToneEngine()
    fake = SimpleNamespace(
        _profile=lambda voice_id: profiles[voice_id],
        store=SimpleNamespace(directory=root, load=lambda voice_id: {"voice_id": voice_id} if voice_id in accepted else None),
        bundle={"chapters": [{"rows": [{"id": "s1", "kind": "dialogue", "voice_id": "v0", "text": text,
                                        "start": 0, "end": len(text), "block_id": "b1"}]}]},
        config={"render": {"sample_rate": RATE, "seed": 7}},
        _get_engine=lambda: engine, _locked=nullcontext,
        _draft=lambda voice_id, selected: {"reference_text": "An audition."})
    return fake, engine


class FloatEngine(ToneEngine):
    """Writes what Drama 3 does: 32-bit float WAV (format 3) at its own sample rate."""

    def synthesize(self, text, voice, path, *, seed, direction=""):
        self.calls.append((text, voice["voice_id"], direction))
        import soundfile
        samples = [0.3 * math.sin(2 * math.pi * 220 * index / 16000) for index in range(8000)]
        soundfile.write(str(path), samples, 16000, subtype="FLOAT")
        return {}


def frames(path):
    from epub_tts_narrator.renderer.stored_audio import open_wave
    with open_wave(path) as stream:  # previews are kept as their exact FLAC
        return stream.getnframes()


class EnsembleAuditionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_a_lane_mode_previews_the_groups_line_said_together(self):
        fake, engine = session(self.root)
        path = CastingSession.hear_ensemble(fake, "v0")
        self.assertIn("ensemble-audition", path.name)
        self.assertEqual({voice for _, voice, _ in engine.calls}, {"v0", "v1", "v2"})
        self.assertEqual({text for text, _, _ in engine.calls}, {"We are here,"})
        self.assertLess(frames(path), 3 * RATE // 2, "said together, not one after another")

    def test_a_one_voice_mode_plays_the_voices_one_after_another(self):
        fake, _ = session(self.root, mode="pool")
        self.assertGreater(frames(CastingSession.hear_ensemble(fake, "v0")), 3 * RATE // 2)

    def test_a_split_crowd_shares_out_its_line_and_each_piece_overlaps_the_last(self):
        fake, engine = session(self.root, mode="split", text="“Look there. Who is it? Run!”")
        path = CastingSession.hear_ensemble(fake, "v0")
        self.assertEqual([(text, voice) for text, voice, _ in engine.calls],
                         [("Look there.", "v0"), ("Who is it?", "v1"), ("Run!", "v2")])
        self.assertLess(frames(path), 3 * RATE // 2, "the pieces overlap")
        self.assertGreater(frames(path), RATE // 2)

    def test_the_murmur_preview_is_ten_seconds_of_quiet_talk(self):
        fake, engine = session(self.root)
        path = CastingSession.hear_ensemble(fake, "v0", murmur=True)
        self.assertIn("murmur-audition", path.name)
        self.assertEqual(frames(path), 10 * RATE)
        self.assertTrue(all(direction == "talking quietly to a neighbour" for _, _, direction in engine.calls))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg converts the engine's float takes")
    def test_float_takes_are_converted_before_mixing_also_when_an_earlier_preview_left_one(self):
        fake, _ = session(self.root)
        engine = FloatEngine()
        fake._get_engine = lambda: engine
        fake.config["render"]["ffmpeg"] = shutil.which("ffmpeg")
        directory = self.root / "ensemble-auditions"
        directory.mkdir()
        from epub_tts_narrator.renderer.audio_naming import descriptive_audio_filename
        from epub_tts_narrator.renderer.common import digest
        left = directory / descriptive_audio_filename("ensemble-audition-take", "v1", "n0",
                                                      digest(["v1", "We are here,"])[:12], suffix=".wav")
        engine.synthesize("We are here,", {"voice_id": "v1"}, left, seed=1)  # the failed run's float file
        path = CastingSession.hear_ensemble(fake, "v0")
        from epub_tts_narrator.renderer.stored_audio import is_stored, open_wave
        self.assertTrue(is_stored(path) and is_stored(left), "kept as exact FLAC")
        with open_wave(path) as stream:
            self.assertEqual((stream.getsampwidth(), stream.getframerate()), (2, RATE))
        self.assertEqual(len(engine.calls), 3, "the left-over take is converted, not made again")
        self.assertEqual(sorted(item.name for item in directory.iterdir() if "engine-output" in item.name), [])

    def test_every_voice_needs_an_accepted_take_first(self):
        fake, _ = session(self.root, accepted=("v0", "v1"))
        with self.assertRaisesRegex(ValueError, "Accept a take"):
            CastingSession.hear_ensemble(fake, "v0")


if __name__ == "__main__":
    unittest.main()
