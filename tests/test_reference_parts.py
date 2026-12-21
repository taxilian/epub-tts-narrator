"""A voice recorded from several clips is sent as those clips: cut, kept, bound into take identity, expanded per request."""

from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from epub_tts_narrator.renderer import reference_parts
from epub_tts_narrator.renderer.speech_identity import voice_conditioning_identity
from epub_tts_narrator.renderer.stored_audio import audio_hash, locate, open_wave

RATE = 8000


def tone(seconds, value):
    samples = np.full(int(seconds * RATE), value, dtype="<i2")
    samples[::7] += 1  # never a run of zeros inside speech
    return samples


def joined_voice(folder, *, clips=3, pause=0.5):
    """A voice like ``reference_clips.join_wavs`` makes: clips joined by exact silence, its record listing them."""
    parts = [tone(0.4 + 0.1 * index, 1000 * (index + 1)) for index in range(clips)]
    silence = np.zeros(int(pause * RATE), dtype="<i2")
    audio = np.concatenate([piece for part in parts for piece in (part, silence)][:-1])
    path = Path(folder) / "store" / "voice-milla-reference.wav"
    path.parent.mkdir(parents=True)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1), target.setsampwidth(2), target.setframerate(RATE)
        target.writeframes(audio.tobytes())
    scripts = [f"Clip {index + 1} words." for index in range(clips)]
    voice = {"kind": "reference", "voice_id": "voice-milla", "asset_hash": "a" * 64,
             "voice_directory": str(Path(folder) / "store"), "reference_audio": str(path),
             "reference_sha256": audio_hash(path), "reference_text": " ".join(scripts),
             "creation": {"reference_clips": [{"index": index + 1, "reference_text": script}
                                              for index, script in enumerate(scripts)],
                          "reference_clip_pause_seconds": pause, "joined_reference_clips": clips}}
    return voice, parts


def samples_of(path):
    with open_wave(path) as source:
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")


class SeparateReferences(unittest.TestCase):
    def setUp(self):
        reference_parts._CUT.clear()

    def test_each_clip_is_cut_exactly_kept_as_flac_with_its_script_and_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            voice, parts = joined_voice(folder)
            sent = reference_parts.separate_references(voice)
            self.assertEqual([item["reference_text"] for item in sent], ["Clip 1 words.", "Clip 2 words.", "Clip 3 words."])
            for item, part in zip(sent, parts):
                self.assertTrue(np.array_equal(samples_of(item["reference_audio"]), part))
                self.assertEqual(locate(item["reference_audio"]).suffix, ".flac")  # never kept as WAV
                self.assertIn("voice-milla", Path(item["reference_audio"]).name)
                self.assertEqual(item["reference_sha256"], audio_hash(item["reference_audio"]))
                self.assertEqual(item["asset_hash"], voice["asset_hash"])  # still the same voice
            self.assertEqual([item["reference_clip"] for item in sent],
                             [{"number": number, "of": 3} for number in (1, 2, 3)])
            reference_parts._CUT.clear()
            again = reference_parts.separate_references(voice)  # cut once, read back
            self.assertEqual([item["reference_sha256"] for item in again], [item["reference_sha256"] for item in sent])

    def test_a_dropped_clip_leaves_the_clips_the_record_lists(self):
        with tempfile.TemporaryDirectory() as folder:
            voice, parts = joined_voice(folder, clips=2)
            voice["creation"]["joined_reference_clips"] = 3  # an older record: one clip left out before joining
            sent = reference_parts.separate_references(voice)
            self.assertEqual(len(sent), 2)
            self.assertTrue(np.array_equal(samples_of(sent[1]["reference_audio"]), parts[1]))

    def test_one_clip_and_pitch_shifted_copies_are_sent_as_one_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            voice, _parts = joined_voice(folder)
            single = dict(voice, creation={"reference_clips": voice["creation"]["reference_clips"][:1]})
            shifted = dict(voice, pitch_shift={"semitones": -3})
            for one in (single, shifted):
                self.assertIsNone(reference_parts.sent_clips(one))
                self.assertEqual(reference_parts.separate_references(one), [one])
                self.assertNotIn("sent_as_clips", voice_conditioning_identity(one))

    def test_a_recording_that_does_not_cut_into_its_clips_stops_with_the_voice_named(self):
        with tempfile.TemporaryDirectory() as folder:
            voice, _parts = joined_voice(folder, clips=2)
            voice["creation"]["reference_clips"].append({"index": 3, "reference_text": "Missing."})
            with self.assertRaisesRegex(ValueError, "voice-milla.*3 clips.*make it again in cast"):
                reference_parts.separate_references(voice)

    def test_the_clips_scripts_join_the_takes_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            voice, _parts = joined_voice(folder)
            identity = voice_conditioning_identity(voice)
            self.assertEqual(identity["sent_as_clips"],
                             {"version": 1, "scripts": ["Clip 1 words.", "Clip 2 words.", "Clip 3 words."]})
            self.assertNotEqual(identity, voice_conditioning_identity(dict(voice, creation={})))

    def test_every_engine_request_sends_the_clips_in_order_with_the_voices_speaker(self):
        from epub_tts_narrator.renderer.engines import HistorySynthesis

        class Engine(HistorySynthesis):
            def _generate_wire(self, text, references, history, output_path, *, seed, layout="directing"):
                self.sent = references
                return {"duration_seconds": 1.0}, [[1]], 4096

        with tempfile.TemporaryDirectory() as folder:
            voice, _parts = joined_voice(folder)
            engine = Engine()
            engine.synthesize("Where do we go?", voice, Path(folder) / "line-take.wav", seed=7)
        self.assertEqual([(item["speaker"], item["reference_text"]) for item in engine.sent],
                         [(0, "Clip 1 words."), (0, "Clip 2 words."), (0, "Clip 3 words.")])


if __name__ == "__main__":
    unittest.main()
