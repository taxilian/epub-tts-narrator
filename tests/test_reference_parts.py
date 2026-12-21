"""A voice's clips are separate files: saved and loaded apart, named in take identity, sent apart per request,
and voices saved joined before are kept as their clips (``clip_split``)."""

from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from epub_tts_narrator.renderer import clip_split, reference_parts
from epub_tts_narrator.renderer.speech_identity import voice_conditioning_identity
from epub_tts_narrator.renderer.stored_audio import audio_hash, locate, open_wave
from epub_tts_narrator.renderer.voices import VoiceStore

RATE = 8000
REPORT = {"passed": True, "purpose": "reference", "reasons": []}


def tone(seconds, value):
    samples = np.full(int(seconds * RATE), value, dtype="<i2")
    samples[::7] += 1  # never a run of zeros inside speech
    return samples


def write(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1), target.setsampwidth(2), target.setframerate(RATE)
        target.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return path


def samples_of(path):
    with open_wave(path) as source:
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")


def parts(count=3):
    return [tone(0.4 + 0.1 * index, 1000 * (index + 1)) for index in range(count)]


SCRIPTS = ["Clip 1 words.", "Clip 2 words.", "Clip 3 words."]


def joined(clips, pause=0.5):
    silence = np.zeros(int(pause * RATE), dtype="<i2")
    return np.concatenate([piece for part in clips for piece in (part, silence)][:-1])


def joined_creation(count=3, **extra):
    """The record a voice saved before clips were kept apart has: its clips' scripts, the join's pause."""
    from epub_tts_narrator.renderer.sample_scripts import VERSION
    return {"description_applied": True, "reference_clip_pause_seconds": 0.5, "joined_reference_clips": count,
            "sample_script": {"version": VERSION},  # its clips' texts are the scripts they read
            "reference_clips": [{"index": number, "reference_text": SCRIPTS[number - 1],
                                 "audio_sha256": f"{number:064x}", "request_hash": f"r{number}"}
                                for number in range(1, count + 1)], **extra}


class Store(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = VoiceStore(self.root / "voices", "fixture-series")

    def clip_files(self, clips):
        return [{"audio": write(self.root / f"take-clip-{number}.wav", samples), "text": SCRIPTS[number - 1]}
                for number, samples in enumerate(clips, 1)]


class SavedApart(Store):
    def test_a_voice_of_three_clips_is_saved_as_three_files_each_with_its_script(self):
        clips = parts()
        voice = self.store.publish("milla", {"id": "milla"}, self.clip_files(clips), None, {"engine": "fixture"},
                                   REPORT, {"description_applied": True})
        self.assertEqual(reference_parts.clip_count(voice), 3)
        self.assertNotIn("reference_audio", voice, "nothing names one file of a voice of several clips")
        loaded = reference_parts.clips(self.store.load("milla"))
        self.assertEqual([clip["reference_text"] for clip in loaded], SCRIPTS)
        self.assertEqual(len({clip["reference_audio"] for clip in loaded}), 3)
        for clip, samples in zip(loaded, clips):
            self.assertTrue(np.array_equal(samples_of(clip["reference_audio"]), samples))
            self.assertEqual(locate(clip["reference_audio"]).suffix, ".flac")  # never kept as WAV
            self.assertIn("milla", Path(clip["reference_audio"]).name)
            self.assertEqual(clip["reference_sha256"], audio_hash(clip["reference_audio"]))

    def test_a_voice_of_one_clip_is_saved_and_sent_as_that_one_recording(self):
        voice = self.store.publish("milla", {"id": "milla"}, self.clip_files(parts(1)), None, {"engine": "fixture"},
                                   REPORT, {"description_applied": True})
        self.assertEqual(reference_parts.clip_count(voice), 1)
        self.assertEqual(voice["reference_text"], SCRIPTS[0])
        self.assertEqual(reference_parts.separate_references(voice), [voice])
        self.assertEqual(set(voice_conditioning_identity(voice)), {"kind", "reference_sha256", "reference_text"})

    def test_each_clips_file_and_script_name_the_takes_identity(self):
        voice = self.store.publish("milla", {"id": "milla"}, self.clip_files(parts()), None, {"engine": "fixture"},
                                   REPORT, {"description_applied": True})
        identity = voice_conditioning_identity(voice)
        self.assertEqual([clip["reference_text"] for clip in identity["clips"]], SCRIPTS)
        self.assertEqual([clip["reference_sha256"] for clip in identity["clips"]],
                         [clip["reference_sha256"] for clip in reference_parts.clips(voice)])

    def test_every_engine_request_sends_the_clips_in_order_with_the_voices_speaker(self):
        from epub_tts_narrator.renderer.engines import HistorySynthesis

        class Engine(HistorySynthesis):
            def _generate_wire(self, text, references, history, output_path, *, seed, layout="directing"):
                self.sent = references
                return {"duration_seconds": 1.0}, [[1]], 4096

        voice = self.store.publish("milla", {"id": "milla"}, self.clip_files(parts()), None, {"engine": "fixture"},
                                   REPORT, {"description_applied": True})
        engine = Engine()
        engine.synthesize("Where do we go?", voice, self.root / "line-take.wav", seed=7)
        self.assertEqual([(item["speaker"], item["reference_text"]) for item in engine.sent],
                         [(0, script) for script in SCRIPTS])
        self.assertEqual(len({item["reference_audio"] for item in engine.sent}), 3)


class JoinedVoicesKeptAsClips(Store):
    bundle = {"cast": {"voices": [{"id": "milla"}], "characters": [], "roles": []}}

    def joined_voice(self, clips, creation=None, *, candidate=False):
        wav = write(self.root / "milla-joined-reference.wav", joined(clips))
        creation = creation or joined_creation(len(clips))
        if candidate:
            return self.store.publish_candidate("milla", {"id": "milla"}, wav, " ".join(SCRIPTS[:len(clips)]),
                                                {"engine": "fixture"}, REPORT, creation,
                                                candidate_id="a" * 32)
        return self.store.publish("milla", {"id": "milla"}, wav, " ".join(SCRIPTS[:len(clips)]),
                                  {"engine": "fixture"}, REPORT, creation)

    def review(self):
        self.messages = []
        return clip_split.review_book(self.bundle, {}, store=self.store, notify=self.messages.append)

    def test_a_joined_voice_is_saved_again_as_its_exact_clips_and_its_takes_keep_their_identity(self):
        clips = parts()
        before = self.joined_voice(clips)
        self.assertEqual(reference_parts.clip_count(before), 1, "a joined recording is one file, so one clip")
        self.assertEqual(self.review(), {"split": ["milla"], "left": []})
        after = self.store.load("milla")
        self.assertEqual(reference_parts.clip_count(after), 3)
        for clip, samples, script in zip(reference_parts.clips(after), clips, SCRIPTS):
            self.assertTrue(np.array_equal(samples_of(clip["reference_audio"]), samples))
            self.assertEqual(clip["reference_text"], script)
            self.assertEqual(locate(clip["reference_audio"]).suffix, ".flac")  # kept as FLAC, never WAV
        self.assertEqual(sorted(path.name for path in self.store.directory.rglob("*.wav")
                                if "reference-clip" in path.name), [], "no clip is kept as WAV")
        identity = voice_conditioning_identity(after)
        # What rendering sent when it cut these same clips from the joined recording (2026-12-20).
        self.assertEqual(identity, {"kind": "reference", "reference_sha256": before["reference_sha256"],
                                    "reference_text": before["reference_text"],
                                    "sent_as_clips": {"version": 1, "scripts": SCRIPTS}})
        self.assertTrue(reference_parts.same_recording(after, before["reference_sha256"]))
        self.assertEqual(self.messages, ["Voice clips: milla's recording, saved as 3 clips joined, is now kept as "
                                         "3 separate clip files."])
        self.assertEqual(self.review(), {"split": [], "left": []}, "done once")

    def test_a_pitch_shifted_joined_voice_is_cut_where_its_unshifted_recording_joined_its_clips(self):
        clips = parts()
        source = self.joined_voice(clips, candidate=True)
        self.store.select_candidate("milla", source["candidate_id"])
        # Shifting moves no sample, and leaves no exact silence at the joins.
        shifted_samples = joined(clips) // 2 + 3
        wav = write(self.root / "milla-joined-shifted-reference.wav", shifted_samples)
        shift = {"semitones": -2, "method": "fixture", "source": {
            "candidate_id": source["candidate_id"], "inherited": False, "asset_hash": source["asset_hash"],
            "reference_sha256": source["reference_sha256"]}}
        shifted = self.store.publish_candidate("milla", {"id": "milla"}, wav, " ".join(SCRIPTS),
                                               {"engine": "fixture"}, REPORT, joined_creation(pitch_shift=shift),
                                               candidate_id="b" * 32)
        self.store.select_candidate("milla", shifted["candidate_id"])
        self.assertEqual(self.review(), {"split": ["milla"], "left": []})
        after = self.store.load("milla")
        self.assertEqual(reference_parts.clip_count(after), 3)
        bounds = clip_split.cut_points(joined(clips), 3, RATE // 2)
        for clip, (start, end) in zip(reference_parts.clips(after), bounds):
            self.assertTrue(np.array_equal(samples_of(clip["reference_audio"]), shifted_samples[start:end]))
            self.assertEqual(locate(clip["reference_audio"]).suffix, ".flac")
        self.assertIn("clips", voice_conditioning_identity(after), "its lines were sent one joined recording")
        unshifted = self.store.load_candidate("milla", after["creation"]["pitch_shift"]["source"]["candidate_id"])
        self.assertEqual(reference_parts.clip_count(unshifted), 3, "shifting it again shifts its clips")
        self.assertTrue(all(locate(clip["reference_audio"]).suffix == ".flac" for clip in reference_parts.clips(unshifted)))
        self.assertTrue(self.messages[0].endswith("since they were sent the joined recording."))

    def test_a_joined_voice_whose_pauses_do_not_count_its_clips_is_left_as_one_recording_and_said_so(self):
        before = self.joined_voice(parts(2), joined_creation(3))
        self.assertEqual(self.review(), {"split": [], "left": ["milla"]})
        self.assertEqual(self.store.load("milla")["asset_hash"], before["asset_hash"])
        self.assertEqual(reference_parts.clip_count(self.store.load("milla")), 1)
        self.assertIn("it is used as one recording, one clip", self.messages[0])
        self.assertIn("1 joining pause(s) were found", self.messages[0])

    def test_a_voice_of_one_clip_or_already_kept_as_clips_is_not_touched(self):
        self.store.publish("milla", {"id": "milla"}, self.clip_files(parts()), None, {"engine": "fixture"},
                           REPORT, {"description_applied": True})
        files = sorted(self.store.directory.rglob("*"))
        self.assertEqual(self.review(), {"split": [], "left": []})
        self.assertEqual(sorted(self.store.directory.rglob("*")), files)


if __name__ == "__main__":
    unittest.main()
