"""A voice sample's background noise and its clips' levels: checked when made, levelled or warned about once saved."""

from array import array
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

from epub_tts_narrator.renderer import reference_clips, reference_levels
from epub_tts_narrator.renderer.voices import VoiceStore
from test_renderer_samples import bundle as sample_bundle, row

RATE = 44100


def clip(seconds=3.0, speech=8000, noise=10, seed=1):
    """Speech-like audio: 0.3 s of a loud wave, then 0.1 s of low noise (the gaps between words)."""
    samples, state = array("h"), seed
    for index in range(int(RATE * seconds)):
        if index % int(RATE * 0.4) < int(RATE * 0.3):
            samples.append(speech if index % 50 < 25 else -speech)
        else:
            state = (state * 1103515245 + 12345) % 2 ** 31
            samples.append((state % (2 * noise + 1)) - noise or 1)
    return samples


def write(path, samples):
    reference_levels.write_wav(path, samples, RATE)
    return Path(path)


class MeasureTests(unittest.TestCase):
    def test_noise_close_under_the_speech_fails_and_quiet_gaps_pass(self):
        clean = reference_levels.measure(clip(noise=10), RATE)
        hissy = reference_levels.measure(clip(noise=600), RATE)
        self.assertGreater(clean["noise_margin_db"], 50)
        self.assertFalse(reference_levels.noisy(clean))
        self.assertLess(hissy["noise_margin_db"], reference_levels.MIN_NOISE_MARGIN_DB)
        self.assertTrue(reference_levels.noisy(hissy))
        self.assertIn("dB below its speech", reference_levels.describe(hissy))

    def test_digital_silence_is_not_counted_as_noise(self):
        padded = array("h", bytes(2 * RATE)) + clip(noise=10) + array("h", bytes(2 * RATE))
        self.assertGreater(reference_levels.measure(padded, RATE)["noise_margin_db"], 50)

    def test_the_stdlib_measure_matches_numpys(self):
        audio = clip(noise=300) + array("h", bytes(RATE)) + clip(speech=4000, seed=2)
        fast = reference_levels.measure(audio, RATE)
        with unittest.mock.patch.object(reference_levels, "_numpy", return_value=None):
            slow = reference_levels.measure(audio, RATE)
        for key in fast:
            self.assertAlmostEqual(fast[key], slow[key], places=1)

    def test_clips_are_brought_down_to_the_quietest_ones_level(self):
        self.assertEqual(reference_levels.matched_gains([-21.8, -14.9, -15.4]), [0.0, -6.9, -6.4])
        self.assertEqual(reference_levels.matched_gains([-20.0, -20.6]), [0.0, 0.0], "within the tolerance")


class GainTests(unittest.TestCase):
    def test_new_clips_are_brought_to_one_level_each_kept_as_its_own_file(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [write(Path(temp) / "first.wav", clip(speech=3000)),
                     write(Path(temp) / "second.wav", clip(speech=9000, seed=2))]
            gains = reference_levels.clip_gains(paths)
            self.assertEqual(gains[0], 0.0)
            self.assertAlmostEqual(gains[1], -9.54, delta=0.3)
            matched = reference_clips.level_matched(paths[1], gains[1], "Mara", 2)
            self.assertNotEqual(matched, paths[1])
            levels = [reference_levels.measure_file(path)["speech_dbfs"] for path in (paths[0], matched)]
        self.assertAlmostEqual(levels[0], levels[1], delta=0.3)


class LoudnessTests(unittest.TestCase):
    def test_loudness_follows_the_standards_reference_tone(self):
        import math
        # BS.1770: a full-scale 997 Hz sine in one channel measures -3.01 LUFS; 20 dB lower, 20 less.
        tone = array("h", (round(3276.7 * math.sin(2 * math.pi * 997 * n / RATE)) for n in range(RATE * 2)))
        self.assertAlmostEqual(reference_levels.loudness(tone, RATE)["lufs"], -23.01, delta=0.1)
        self.assertAlmostEqual(reference_levels.loudness(tone + array("h", bytes(RATE * 6)), RATE)["lufs"], -23.01,
                               delta=0.5, msg="silence is gated out")
        self.assertIsNone(reference_levels.loudness(array("h", bytes(RATE * 2)), RATE))
        self.assertIsNone(reference_levels.loudness(tone[:1000], RATE))

    def test_every_clip_is_brought_to_the_target_up_or_down(self):
        gains = reference_levels.sample_gains([{"lufs": -27.0, "peak_dbfs": -9.0}, {"lufs": -18.0, "peak_dbfs": -1.0},
                                               {"lufs": -23.3, "peak_dbfs": -5.0}])
        self.assertEqual(gains, [4.0, -5.0, 0.0])

    def test_a_clip_with_a_sharp_peak_is_never_clipped_and_the_others_stay_beside_it(self):
        gains = reference_levels.sample_gains([{"lufs": -31.0, "peak_dbfs": -7.0}, {"lufs": -27.0, "peak_dbfs": -9.0}])
        self.assertEqual(gains, [6.0, 2.0])
        self.assertEqual(reference_levels.sample_gains([{"lufs": -30.0, "peak_dbfs": 0.0}]), [0.0])
        self.assertEqual(reference_levels.sample_gains([None, {"lufs": -30.0, "peak_dbfs": -9.0}]), [0.0, 0.0])


class ReviewBookTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = VoiceStore(self.root / "voices", "fixture-series")
        self.bundle = sample_bundle([row(voice="v1"), row(voice="v2", ident="s2", role="r2")])
        self.messages = []

    def publish(self, voice_id, clips, *, verification=None):
        """A saved reference made of ``clips`` (sample arrays), each its own file, as reference_clips saves one."""
        recorded = [{"index": number, "reference_text": f"Clip {number} words.", "audio_sha256": f"{number:064x}",
                     "request_hash": f"r{number}"} for number in range(1, len(clips) + 1)]
        recording = [{"audio": write(self.root / f"{voice_id}-reference-clip-{number}.wav", samples),
                      "text": item["reference_text"]}
                     for number, (samples, item) in enumerate(zip(clips, recorded), 1)]
        text = " ".join(item["reference_text"] for item in recorded)
        report = verification or {"passed": True, "purpose": "reference", "basis": reference_clips.CLIPS_BASIS,
                                  "reasons": [],
                                  "clips": [{"index": item["index"], "audio_sha256": item["audio_sha256"],
                                             "request_hash": item["request_hash"]} for item in recorded]}
        creation = {"description_applied": True, **({"reference_clips": recorded} if len(clips) > 1 else {})}
        if len(clips) == 1:
            return self.store.publish(voice_id, {"id": voice_id}, recording[0]["audio"], text, {"engine": "fixture"},
                                      report, creation)
        return self.store.publish(voice_id, {"id": voice_id}, recording, None, {"engine": "fixture"}, report,
                                  creation)

    def review(self):
        return reference_levels.review_book(self.bundle, {}, store=self.store, notify=self.messages.append)

    def test_a_voice_whose_clips_differ_in_level_is_saved_again_at_one_level(self):
        before = self.publish("v1", [clip(speech=2500), clip(speech=9000, seed=2), clip(speech=9000, seed=3)])
        self.assertEqual(self.review()["relevelled"], ["v1"])
        after = self.store.load("v1")
        self.assertNotEqual(after["asset_hash"], before["asset_hash"])
        self.assertEqual(after["creation"]["reference_levels"]["from_asset_hash"], before["asset_hash"])
        from epub_tts_narrator.renderer.reference_parts import clips as voice_clips, scripts
        self.assertEqual(len(voice_clips(after)), 3, "still three clip files")
        levels = [reference_levels.measure_file(part["reference_audio"])["speech_dbfs"] for part in voice_clips(after)]
        self.assertLess(max(levels) - min(levels), 1.5)
        self.assertEqual(scripts(after), scripts(before))
        self.assertTrue(any("clips were brought to matched levels" in message for message in self.messages))
        self.assertEqual(self.review(), {"relevelled": [], "noisy": []}, "checked once")

    def lufs(self, voice_id):
        from epub_tts_narrator.renderer.reference_parts import clips as voice_clips
        return [reference_levels.clip_loudness(part["reference_audio"])["lufs"]
                for part in voice_clips(self.store.load(voice_id))]

    def test_a_new_sample_is_kept_at_the_common_loudness_and_a_copy_is_kept_as_it_was(self):
        from epub_tts_narrator.renderer.reference_parts import alike, recording_sha256
        quiet = write(self.root / "quiet-sample.wav", clip(speech=900))
        report = {"passed": True, "purpose": "reference", "reasons": []}
        for voice_id, level in (("v1", False), ("v2", True)):
            self.store.publish(voice_id, {"id": voice_id}, quiet, "Words.", {"engine": "fixture"}, report,
                               {"description_applied": True}, level=level)
        copied, levelled = self.store.load("v1"), self.store.load("v2")
        self.assertLess(self.lufs("v1")[0], -26)
        self.assertAlmostEqual(self.lufs("v2")[0], reference_levels.TARGET_LUFS, delta=0.1)
        self.assertNotIn("sample_level", copied["creation"])
        self.assertNotEqual(recording_sha256(copied), recording_sha256(levelled))
        self.assertTrue(alike(copied, levelled))
        self.assertTrue(alike(levelled, copied))

    def test_a_saved_voice_is_levelled_once_when_asked_and_what_was_cloned_from_it_still_is(self):
        from epub_tts_narrator.renderer.reference_parts import recording_sha256, same_recording, scripts
        before = self.publish("v1", [clip(speech=900), clip(speech=1000, seed=2)])
        self.assertEqual(self.review()["relevelled"], [], "never without being asked: its lines would render again")
        self.assertGreater(reference_levels.sample_level(before)["gain_db"], 1)
        after = reference_levels.level_voice(self.store, "v1")
        self.assertEqual(self.store.load("v1")["asset_hash"], after["asset_hash"])
        for lufs in self.lufs("v1"):
            self.assertAlmostEqual(lufs, reference_levels.TARGET_LUFS, delta=0.1)
        self.assertEqual(scripts(after), scripts(before))
        self.assertEqual(after["verification"], before["verification"])
        self.assertTrue(same_recording(after, recording_sha256(before)))
        self.assertIsNone(reference_levels.level_voice(self.store, "v1"), "done")
        self.assertIsNotNone(self.store.load_candidate("v1", before["candidate_id"]), "its earlier recording stays")

    def test_takes_of_a_joined_recording_are_not_taken_for_the_levelled_clips(self):
        from epub_tts_narrator.renderer.reference_parts import identity, same_recording
        creation = {"split_from": {"exact": True, "reference_sha256": "a" * 64, "reference_text": "Both."}}
        changed = reference_levels.levelled_creation(creation, {"from": ["b" * 64]})
        voice = {"creation": changed, "clips": [{"reference_sha256": digit * 64, "reference_text": "One."}
                                                for digit in "cd"]}
        self.assertIn("clips", identity(voice))
        self.assertTrue(same_recording(voice, "a" * 64))
        self.assertTrue(same_recording(voice, "b" * 64))

    def test_a_small_level_difference_leaves_a_chosen_voice_alone_and_writes_nothing(self):
        before = self.publish("v1", [clip(speech=7000), clip(speech=9000, seed=2)])
        files = sorted(path.relative_to(self.store.directory) for path in self.store.directory.rglob("*"))
        self.assertEqual(self.review(), {"relevelled": [], "noisy": []})
        self.assertEqual(self.store.load("v1")["asset_hash"], before["asset_hash"])
        self.assertEqual(sorted(path.relative_to(self.store.directory) for path in self.store.directory.rglob("*")),
                         files, "no lock lease and no checks file when every voice passes")

    def test_a_bundle_without_a_cast_is_not_checked(self):
        self.assertEqual(reference_levels.review_book({}, {}, store=self.store),
                         {"relevelled": [], "noisy": []})

    def test_a_noisy_voice_in_use_is_only_warned_about_each_time_until_it_is_accepted(self):
        before = self.publish("v1", [clip(noise=900)])
        self.publish("v2", [clip()])
        for start in (1, 2):  # measured the first time, remembered the second
            self.messages.clear()
            self.assertEqual(self.review(), {"relevelled": [], "noisy": ["v1"]}, start)
            self.assertEqual(len(self.messages), 1)
            self.assertIn("may have background noise", self.messages[0])
            self.assertIn("accept its take again", self.messages[0])
            self.assertEqual(self.store.load("v1")["asset_hash"], before["asset_hash"], "still in use, unchanged")
            self.assertIsNone(self.store.regeneration_status("v1"))
        # Cast's list says it from what the review remembered.
        found = reference_levels.saved_checks(self.store)[before["asset_hash"]]["clips"]
        self.assertIn("may have background noise", reference_levels.noise_warning(before, found))
        self.assertIn("cast that earlier book", reference_levels.noise_warning({**before, "inherited": True}, found))

    def test_a_noisy_clip_of_several_is_kept_and_levelled_like_the_others(self):
        self.publish("v1", [clip(speech=3000), clip(speech=9000, noise=900, seed=2), clip(speech=9000, seed=3)])
        self.assertEqual(self.review(), {"relevelled": ["v1"], "noisy": ["v1"]})
        self.assertIn("1 of its 3 clips", self.messages[0])
        from epub_tts_narrator.renderer.reference_parts import scripts
        self.assertEqual(scripts(self.store.load("v1")), ["Clip 1 words.", "Clip 2 words.", "Clip 3 words."])
        self.messages.clear()
        self.assertEqual(self.review(), {"relevelled": [], "noisy": ["v1"]}, "the levelled copy is warned about too")

    def test_a_noisy_voice_is_warned_about_while_the_voices_are_in_use(self):
        self.publish("v1", [clip(noise=900)])
        lock = self.store.lock()
        try:
            self.assertEqual(self.review()["noisy"], ["v1"])
        finally:
            lock.rmdir()
        self.assertEqual(reference_levels.saved_checks(self.store), {})

    def test_noise_a_person_heard_and_accepted_stays_their_choice(self):
        failed = {"passed": False, "reasons": [reference_levels.REASON]}
        self.publish("v1", [clip(noise=900)], verification={
            "passed": True, "purpose": "reference", "reasons": [], "reference_text": "Clip 1 words.",
            "text_confirmation_method": "manual_casting_acceptance", "ordinary_verification_passed": False,
            "original_failed_report": failed})
        self.assertEqual(self.review()["noisy"], [])
        self.assertIsNotNone(self.store.load("v1"))

    def test_a_noisy_clip_of_several_is_the_persons_choice_once_accepted(self):
        noisy = self.publish("v1", [clip(speech=6000), clip(speech=6000, noise=900, seed=2)])
        report = reference_levels.noise_report(noisy)
        self.assertEqual(report["reasons"], [f"clip 2: {reference_levels.REASON}"])
        self.assertIn("dB below its speech", reference_levels.describe_worst(noisy))
        accepted = {**noisy, "verification": {
            **noisy["verification"], "text_confirmation_method": "manual_casting_acceptance",
            "ordinary_verification_passed": False, "current_failed_report": report}}
        self.assertTrue(reference_levels.kept_noise(accepted))
        self.assertIsNone(reference_levels.noise_report(accepted))
        self.assertIsNone(reference_levels.noise_warning(accepted, report["noise"]))
        self.assertIsNone(reference_levels.noise_report(self.publish("v2", [clip()])), "a clean voice")

    def test_a_noisy_voice_sample_fails_before_it_is_transcribed_and_a_chapter_take_is_not_judged_by_it(self):
        from epub_tts_narrator.renderer import quality

        class Verifier:
            identity = {"backend": "fixture"}
            calls = 0

            def transcribe(self, path):
                Verifier.calls += 1
                raise AssertionError("not transcribed")
        hissy = write(self.root / "hissy-voice-sample.wav", clip(noise=900))
        report = quality._checked_audio_report(hissy, "Clip words.", Verifier(), purpose="reference")
        self.assertEqual(report["reasons"], [reference_levels.REASON])
        self.assertLess(report["metrics"]["noise"]["noise_margin_db"], reference_levels.MIN_NOISE_MARGIN_DB)
        self.assertEqual(Verifier.calls, 0)
        try:
            speech = quality._checked_audio_report(hissy, "Clip words.", Verifier(), purpose="speech")
        except AssertionError:
            speech = {"reasons": []}  # Reached recognition: the noise check did not stop it.
        self.assertNotIn(reference_levels.REASON, speech["reasons"])

    def test_the_voice_sample_key_carries_the_noise_check_and_a_chapter_takes_does_not(self):
        from epub_tts_narrator.renderer import quality

        class Verifier:
            identity = {"backend": "fixture"}
        with unittest.mock.patch.object(reference_levels, "MIN_NOISE_MARGIN_DB", 31.0):
            speech = quality.validation_key("Words.", Verifier())
            reference = quality.validation_key("Words.", Verifier(), purpose="reference")
        self.assertEqual(speech, quality.validation_key("Words.", Verifier()))
        self.assertNotEqual(reference, quality.validation_key("Words.", Verifier(), purpose="reference"))


if __name__ == "__main__":
    unittest.main()
