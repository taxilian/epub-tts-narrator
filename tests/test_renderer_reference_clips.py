"""Several clips of one designed voice become its joined, verified reference."""

from epub_tts_narrator.renderer import stored_audio as kept_audio
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from epub_tts_narrator.renderer import reference_clips, workflow
from epub_tts_narrator.renderer.common import file_hash
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.voices import VoiceStore
from epub_tts_narrator.renderer.workflow import RenderBlocked, SpeechVerificationFailed
from shared_fixtures import pcm_hash
from test_renderer_automatic_gemini_cleanup import FixtureGemini
from test_renderer_samples import bundle as sample_bundle, row
from test_renderer_voice_design_integration import (
    FFMPEG, FFPROBE, ReferencePlaybackEngine, TranscriptVerifier,
)


GEMINI = {"engine": "gemini_voice_design", "model": "fixture"}


def write_tone(path, seconds, rate=24000, value=1000):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(value.to_bytes(2, "little", signed=True) * int(rate * seconds))
    return Path(path)


def speech_bundle(lines=9):
    text = "I have seen the road ahead and it is long, but we will walk it together before the snow arrives here."
    return sample_bundle([row(text.replace("road", f"road {number}"), ident=f"s{number}", sequence=number)
                          for number in range(lines)])


class PlanTests(unittest.TestCase):
    def test_extra_scripts_avoid_the_first_clip_and_each_other(self):
        data = speech_bundle()
        scripts = reference_clips.plan_scripts({"casting": {"reference_clips": 3}}, GEMINI, data, "v1",
                                               lambda value: value, {"segment_ids": ["s0", "s1"]})
        self.assertEqual(len(scripts), 2)
        segments = [segment for script in scripts for segment in script["source"]["segment_ids"]]
        self.assertEqual(len(segments), len(set(segments)))
        self.assertFalse({"s0", "s1"} & set(segments))

    def test_a_persons_scripts_come_first_and_book_speech_fills_the_rest(self):
        data = speech_bundle()
        scripts = reference_clips.plan_scripts({"casting": {"reference_clips": 3}}, GEMINI, data, "v1",
                                               lambda value: value, {"segment_ids": ["s0"]},
                                               ["A clip the person wrote for this voice."])
        self.assertEqual(scripts[0], {"text": "A clip the person wrote for this voice.", "source": {"kind": "user"}})
        self.assertEqual([script["source"]["kind"] for script in scripts[1:]], ["book_excerpts"])
        # More of them than clips: only as many as the voice has clips.
        many = reference_clips.plan_scripts({"casting": {"reference_clips": 2}}, GEMINI, data, "v1",
                                            lambda value: value, None, ["One.", "Two.", "Three."])
        self.assertEqual([script["text"] for script in many], ["One."])
        # A designer that cannot keep one voice still makes one clip.
        self.assertEqual(reference_clips.plan_scripts({"casting": {"reference_clips": 3}}, {"engine": "fixture"},
                                                      data, "v1", lambda value: value, None, ["One."]), [])

    def test_invented_scripts_fill_only_the_clips_book_speech_cannot(self):
        invented = [{"text": text, "basis": "casting", "reason": "Same manner, new subject."} for text in (
            "The lanterns along the harbor wall are lit early tonight, and the fog is rolling in slowly. "
            "Stay near the boats and listen for the bell, because the tide will turn soon.",
            "Have you noticed how quiet the market becomes after the rain? I like walking there before "
            "dawn, when the stalls are empty and every footstep echoes against the stone arches.")]
        config = {"casting": {"reference_clips": 3}}
        scarce = dict(speech_bundle(lines=1), audition_extra_scripts={"v1": invented})
        scripts = reference_clips.plan_scripts(config, GEMINI, scarce, "v1", lambda value: value, {"segment_ids": ["s0"]})
        self.assertEqual([script["text"] for script in scripts], [script["text"] for script in invented])
        self.assertTrue(all(script["source"]["kind"] == "casting_script" for script in scripts))
        plenty = dict(speech_bundle(), audition_extra_scripts={"v1": invented})
        scripts = reference_clips.plan_scripts(config, GEMINI, plenty, "v1", lambda value: value, {"segment_ids": ["s0"]})
        self.assertEqual([script["source"]["kind"] for script in scripts], ["book_excerpts", "book_excerpts"])

    def test_only_a_designer_that_keeps_one_voice_asks_for_extra_scripts(self):
        from epub_tts_narrator.renderer.config import extra_reference_clips
        self.assertEqual(extra_reference_clips({"gemini": {"api_key": "fixture-key"}}), 2)
        self.assertEqual(extra_reference_clips({"gemini": {"api_key": "fixture-key"},
                                                "casting": {"reference_clips": 1}}), 0)
        self.assertEqual(extra_reference_clips({}), 0)
        self.assertEqual(extra_reference_clips({"voice_design": {"type": "elevenlabs"},
                                                "elevenlabs": {"api_key": "fixture-key"}}), 2)
        self.assertEqual(extra_reference_clips({"voice_design": {"type": "engine"},
                                                "gemini": {"api_key": "fixture-key"}}), 0)

    def test_no_extra_scripts_for_one_clip_another_designer_or_too_little_speech(self):
        data = speech_bundle()
        cases = (({"casting": {"reference_clips": 1}}, GEMINI, data),
                 ({"casting": {"reference_clips": 3}}, {"engine": "qwen3_mlx_voice_design"}, data),
                 ({"casting": {"reference_clips": 3}}, GEMINI, speech_bundle(lines=1)),
                 ({"casting": {"reference_clips": 3}}, GEMINI, {"manifest": {}}))
        for config, designer, bundle in cases:
            with self.subTest(designer=designer["engine"], clips=config["casting"]["reference_clips"]):
                self.assertEqual(reference_clips.plan_scripts(config, designer, bundle, "v1", lambda value: value,
                                                              {"segment_ids": ["s0"]}), [])


class JoinTests(unittest.TestCase):
    def test_clips_join_in_order_with_half_second_pauses(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [write_tone(Path(temp) / f"clip-{index}.wav", index, value=100 * index) for index in (1, 2)]
            joined = reference_clips.join_wavs(paths, Path(temp) / "out" / "joined.wav")
            with kept_audio.open_wave(joined) as audio:
                frames = audio.readframes(audio.getnframes())
                rate = audio.getframerate()
        samples = [int.from_bytes(frames[index:index + 2], "little", signed=True) for index in range(0, len(frames), 2)]
        self.assertEqual(len(samples), rate * 3 + rate // 2)
        self.assertEqual((samples[0], samples[rate + rate // 4], samples[-1]), (100, 0, 200))

    def test_clips_of_different_rates_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [write_tone(Path(temp) / "a.wav", 1), write_tone(Path(temp) / "b.wav", 1, rate=44100)]
            with self.assertRaisesRegex(ValueError, "one sample format and rate"):
                reference_clips.join_wavs(paths, Path(temp) / "joined.wav")


class AddClipsTests(unittest.TestCase):
    """The clip loop with generation and verification stood in by ``verified_take``."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        # Accepted clips are normalized PCM16 mono at the render rate.
        self.first = write_tone(self.directory / "first.wav", 1, rate=44100)
        self.first_accepted = {"report": {"passed": True, "reference_text": "first words"},
                               "engine_metadata": {"description_applied": True}, "request_hash": "h1"}
        self.request = {"voice_id": "v1", "text": "first words", "sample_source": {"kind": "user"}}
        self.scripts = [{"text": "second words", "source": {"segment_ids": ["s2"]}},
                        {"text": "third words", "source": {"segment_ids": ["s3"]}}]
        self.failing = set()
        self.calls = []

    def fake_take(self, text, generate, directory, request, verifier, config, *, notify, purpose):
        self.calls.append((text, config["render"]["max_attempts"]))
        if text in self.failing:
            raise SpeechVerificationFailed("failed", request=request, report={})
        Path(directory).mkdir(parents=True, exist_ok=True)
        wav = Path(directory) / "accepted-take.wav"
        write_tone(wav, 1, rate=44100)
        return wav, {"report": {"passed": True, "reference_text": text}, "request_hash": "h-" + text,
                     "engine_metadata": {"description_applied": True}}

    def add(self):
        with patch.object(reference_clips, "verified_take", self.fake_take):
            return reference_clips.add_clips(
                self.first, self.first_accepted, self.scripts, designer=None, prompt="p", directory=self.directory,
                request=self.request, verifier=None, config={"render": {"max_attempts": 4}}, label="Mara",
                notify=lambda message: None)

    def test_every_clip_is_joined_from_verified_clips_without_transcribing_the_long_recording(self):
        wav, accepted, clips = self.add()
        report = accepted["report"]
        self.assertEqual(report["reference_text"], "first words second words third words")
        self.assertEqual((report["passed"], report["basis"], report["reasons"]), (True, "joined_verified_clips", []))
        self.assertEqual([clip["audio_sha256"] for clip in report["clips"]], [clip["audio_sha256"] for clip in clips])
        self.assertEqual([clip["index"] for clip in clips], [1, 2, 3])
        # Only the two extra clips were generated and verified; the joined recording was not transcribed.
        self.assertEqual([text for text, _attempts in self.calls], ["second words", "third words"])
        self.assertEqual(accepted["audio_sha256"], kept_audio.audio_hash(wav))
        with kept_audio.open_wave(wav) as audio:
            self.assertEqual(audio.getnframes(), 3 * 44100 + 2 * 22050)

    def test_a_saved_voices_clips_kept_as_flac_give_the_same_joined_reference(self):
        # Given a voice whose clips were joined, then its casting workspace kept as exact FLAC once saved.
        from epub_tts_narrator.renderer.flac_migration import wavs
        from epub_tts_narrator.renderer.stored_audio import audio_exists, store
        wav, accepted, clips = self.add()
        for path in wavs(self.directory):
            store(path)
        self.assertFalse(wav.exists())
        self.assertTrue(audio_exists(wav))

        def kept_take(text, generate, directory, request, verifier, config, *, notify, purpose):
            return Path(directory) / "accepted-take.wav", {
                "report": {"passed": True, "reference_text": text}, "request_hash": "h-" + text,
                "engine_metadata": {"description_applied": True}}
        # Then adding the clips again reads them in their kept form: the same joined reference and evidence.
        with patch.object(reference_clips, "verified_take", kept_take):
            again = reference_clips.add_clips(
                self.first, self.first_accepted, self.scripts, designer=None, prompt="p", directory=self.directory,
                request=self.request, verifier=None, config={"render": {"max_attempts": 4}}, label="Mara",
                notify=lambda message: None)
        self.assertEqual((again[0], again[1]["audio_sha256"], again[2]), (wav, accepted["audio_sha256"], clips))
        # And a join made again from FLAC clips is the same recording.
        rejoined = reference_clips.join_wavs([clip_path for clip_path in (
            self.first, self.directory / "clip-2" / "accepted-take.wav", self.directory / "clip-3" / "accepted-take.wav")],
            self.directory / "rejoined.wav", gains_db=accepted["report"]["gains_db"])
        self.assertEqual(file_hash(rejoined), accepted["audio_sha256"])

    def test_each_clip_keeps_the_script_it_read_whatever_the_recognizer_heard(self):
        # The recognizer spells a name its own way; Drama 3 must be given the script, never that spelling.
        self.first_accepted["report"]["reference_text"] = "first wurds"
        heard = self.fake_take

        def misheard(text, *args, **kwargs):
            wav, accepted = heard(text, *args, **kwargs)
            accepted["report"]["reference_text"] = text.replace("words", "wurds")
            return wav, accepted
        self.fake_take = misheard
        _wav, accepted, clips = self.add()
        self.assertEqual(accepted["report"]["reference_text"], "first words second words third words")
        self.assertEqual(reference_clips.sample_text(accepted, "first words"),
                         "first words second words third words")
        self.assertEqual([clip["reference_text"] for clip in clips], ["first words", "second words", "third words"])

    def test_an_extra_clip_that_fails_verification_is_left_out(self):
        self.failing.add("second words")
        _wav, accepted, clips = self.add()
        self.assertEqual([clip["index"] for clip in clips], [1, 3])
        self.assertEqual(accepted["report"]["reference_text"], "first words third words")

    def test_a_joined_recording_that_fails_an_audio_check_leaves_the_first_clip_alone(self):
        with patch("epub_tts_narrator.renderer.quality.acoustic_check",
                   return_value=({"duration_seconds": 4.0}, ["internal_silence_stall"])):
            wav, accepted, clips = self.add()
        self.assertEqual((wav, accepted, clips), (self.first, self.first_accepted, []))

    def test_missing_clips_after_the_hosted_voice_was_removed_need_a_fresh_voice(self):
        for name in ("gemini-voice-cleanup.json", "elevenlabs-voice-cleanup.json"):
            with self.subTest(name=name):
                (self.directory / name).write_text("{}")
                with self.assertRaises(reference_clips.FreshVoiceRequired):
                    self.add()
                self.assertEqual(self.calls, [])
                (self.directory / name).unlink()


class ClipVoiceDesignerTests(AddClipsTests):
    """A designer that saves its first clip's voice to speak the others (ElevenLabs)."""

    class Designer:
        def __init__(self, *, refuse=None, fail_speaking=None):
            self.refuse, self.fail_speaking = refuse, fail_speaking
            self.spoken, self.released, self.checked = [], [], 0

        def check_clip_voice(self):
            self.checked += 1
            if self.refuse:
                raise RuntimeError(self.refuse)

        def speak_clip(self, prompt, text, path, *, seed, first):
            if text == self.fail_speaking:
                raise RenderBlocked("HTTP 401: missing the permission text_to_speech")
            self.spoken.append((text, first.get("generated_voice_id")))
            write_tone(path, 1, rate=44100)
            return {"description_applied": True}

        def release_clip_voice(self, directory):
            self.released.append(Path(directory))
            return "hosted-1"

    def setUp(self):
        super().setUp()
        self.first_accepted["engine_metadata"]["generated_voice_id"] = "preview-0"
        self.designer = self.Designer()
        self.notes = []

    def fake_take(self, text, generate, directory, request, verifier, config, *, notify, purpose):
        if text in self.failing:
            raise SpeechVerificationFailed("failed", request=request, report={})
        Path(directory).mkdir(parents=True, exist_ok=True)
        wav = Path(directory) / "accepted-take.wav"
        metadata = generate(wav, 7)
        return wav, {"report": {"passed": True, "reference_text": text}, "request_hash": "h-" + text,
                     "engine_metadata": metadata}

    def add(self):
        with patch.object(reference_clips, "verified_take", self.fake_take):
            return reference_clips.add_clips(
                self.first, self.first_accepted, self.scripts, designer=self.designer, prompt="p",
                directory=self.directory, request=self.request, verifier=None,
                config={"render": {"max_attempts": 4}}, label="Mara", notify=self.notes.append)

    def test_every_clip_is_joined_from_verified_clips_without_transcribing_the_long_recording(self):
        _wav, accepted, clips = self.add()
        self.assertEqual([clip["index"] for clip in clips], [1, 2, 3])
        # Each extra clip continues the first clip's preview, then the temporary voice is deleted once.
        self.assertEqual(self.designer.spoken, [("second words", "preview-0"), ("third words", "preview-0")])
        self.assertEqual(self.designer.released, [self.directory])
        self.assertEqual(self.designer.checked, 1)

    def test_a_key_that_cannot_delete_voices_keeps_one_clip_and_says_why(self):
        self.designer = self.Designer(refuse="needs the voices_write permission")
        wav, accepted, clips = self.add()
        self.assertEqual((wav, accepted, clips), (self.first, self.first_accepted, []))
        self.assertEqual(self.designer.spoken, [])
        self.assertTrue(any("voices_write" in note for note in self.notes))

    def test_a_provider_refusal_keeps_the_clips_made_so_far(self):
        self.designer = self.Designer(fail_speaking="third words")
        _wav, accepted, clips = self.add()
        self.assertEqual([clip["index"] for clip in clips], [1, 2])
        self.assertEqual(self.designer.released, [self.directory])
        self.assertTrue(any("text_to_speech" in note for note in self.notes))

    def test_an_interruption_keeps_the_temporary_voice_for_the_rerun(self):
        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt
        with patch.object(self.designer, "speak_clip", interrupted), self.assertRaises(KeyboardInterrupt):
            self.add()
        self.assertEqual(self.designer.released, [])


class RecheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.wav = write_tone(Path(temp.name) / "joined.wav", 2, rate=44100)
        self.joined = {"passed": True, "basis": "joined_verified_clips", "reference_text": "words",
                       "clips": [{"index": 1, "audio_sha256": "a"}], "reasons": []}

    def test_a_joined_reference_is_rechecked_by_its_audio_and_keeps_its_clip_evidence(self):
        with patch("epub_tts_narrator.renderer.quality.validate_audio",
                   side_effect=AssertionError("a joined reference is not transcribed again")):
            report = reference_clips.recheck(self.wav, "words", self.joined, None, None)
        self.assertEqual((report["passed"], report["reasons"], report["clips"]), (True, [], self.joined["clips"]))
        self.assertAlmostEqual(report["metrics"]["duration_seconds"], 2.0)

    def test_a_joined_reference_that_fails_a_current_audio_gate_fails_the_recheck(self):
        with patch("epub_tts_narrator.renderer.quality.acoustic_check",
                   return_value=({"duration_seconds": 2.0}, ["audio_too_quiet"])):
            report = reference_clips.recheck(self.wav, "words", self.joined, None, None)
        self.assertEqual((report["passed"], report["reasons"]), (False, ["audio_too_quiet"]))

    def test_an_ordinary_reference_is_verified_in_full(self):
        with patch("epub_tts_narrator.renderer.quality.validate_audio", return_value={"passed": True}) as full:
            reference_clips.recheck(self.wav, "words", {"passed": True}, "verifier", {"x": 1})
        full.assert_called_once_with(self.wav, "words", "verifier", {"x": 1}, purpose="reference")


class SummaryTests(unittest.TestCase):
    def test_the_summary_names_the_clip_count_and_says_when_a_gemini_voice_kept_fewer(self):
        config = {"casting": {"reference_clips": 3}}
        three = {"creation": {"designer": GEMINI, "reference_clips": [{}, {}, {}]}}
        one = {"creation": {"designer": GEMINI}}
        local = {"creation": {"designer": {"engine": "drama3_mlx"}}}
        self.assertEqual(reference_clips.clip_summary(three, config), "3 reference clips")
        self.assertTrue(reference_clips.clip_summary(one, config).startswith("1 reference clip (fewer than the 3"))
        self.assertEqual(reference_clips.clip_summary(local, config), "1 reference clip")


@unittest.skipUnless(FFMPEG, "FFmpeg is required for reference verification")
class AutomaticCreationTests(unittest.TestCase):
    """Render-time voice creation with the real Gemini request-state and cleanup lifecycle."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config = deepcopy(DEFAULTS)
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="fixture-series")
        self.config["render"].update(max_attempts=2, ffmpeg=FFMPEG, ffprobe=FFPROBE or "ffprobe")
        self.config["quality"] = validate_policy({})
        self.config["casting"]["reference_clips"] = 3
        self.work = self.root / "work"
        self.transcripts = {}
        self.engine = ReferencePlaybackEngine(self.transcripts)
        self.verifier = TranscriptVerifier(self.transcripts)
        self.remote = FixtureGemini(self.transcripts)
        self.store = VoiceStore(self.root / "voices", "fixture-series")
        self.bundle = speech_bundle()
        self.profile = {"id": "v1", "description": "A warm, clear adult voice.", "traits": []}
        original = reference_clips.join_wavs

        def join_and_register(paths, output, **kwargs):
            joined = original(paths, output, **kwargs)
            self.transcripts[pcm_hash(joined)] = " ".join(self.transcripts[pcm_hash(path)] for path in paths)
            return joined
        joining = patch.object(reference_clips, "join_wavs", side_effect=join_and_register)
        joining.start()
        self.addCleanup(joining.stop)

    def ensure(self):
        lock = self.store.lock()
        try:
            return workflow.ensure_voice(self.store, "v1", self.profile, self.engine, self.verifier,
                                         self.config, self.work, designer=self.remote, notify=lambda message: None,
                                         bundle=self.bundle)
        finally:
            lock.rmdir()

    def test_render_time_creation_saves_clips_of_one_hosted_voice_joined(self):
        selected = self.ensure()
        clips = selected["creation"]["reference_clips"]
        self.assertGreaterEqual(len(clips), 2)
        self.assertEqual(self.remote.events, [("create", "voice_fixture_1")]
                         + [("synthesize", "voice_fixture_1")] * len(clips) + [("delete", "voice_fixture_1")])
        self.assertEqual(selected["reference_text"], " ".join(clip["reference_text"] for clip in clips))

    def test_an_interruption_between_clips_starts_again_with_one_fresh_voice(self):
        original, made = self.remote.create_voice, []

        def interrupted(prompt, text, path, *, seed):
            made.append(text)
            if len(made) == 2:
                raise KeyboardInterrupt
            return original(prompt, text, path, seed=seed)
        with patch.object(self.remote, "create_voice", interrupted), self.assertRaises(KeyboardInterrupt):
            self.ensure()
        self.assertIn(("delete", "voice_fixture_1"), self.remote.events)
        self.remote.events.clear()
        selected = self.ensure()
        clips = selected["creation"]["reference_clips"]
        # Every saved clip comes from the one fresh voice; none from the deleted one.
        self.assertEqual(self.remote.events, [("create", "voice_fixture_2")]
                         + [("synthesize", "voice_fixture_2")] * len(clips) + [("delete", "voice_fixture_2")])
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_fixture_2")


if __name__ == "__main__":
    unittest.main()
