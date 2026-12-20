"""A saved voice sample is sent with the words it read, never the recognizer's transcript."""

from pathlib import Path
import tempfile
import unittest
import uuid

from epub_tts_narrator.name_pronunciations import save_definition
from epub_tts_narrator.renderer.common import write_json
from epub_tts_narrator.renderer.reference_clips import join_wavs
from epub_tts_narrator.renderer.sample_scripts import problems, review_book
from epub_tts_narrator.renderer.stored_audio import audio_hash
from epub_tts_narrator.renderer.voices import VoiceStore
from test_renderer_reference_clips import write_tone


ENGINE = {"engine": "fixture"}


class SampleFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.book = self.root / "book"
        self.book.mkdir()
        # The book's source is all a saved reading needs of it.
        write_json(self.book / "source.json", {"book": {"id": "book-1", "title": "A Book"}})
        self.work = self.book / "render-work"
        self.config = {"render": {"work_dir": str(self.work)}}
        self.bundle = {"directory": str(self.book),
                       "cast": {"voices": [{"id": "mara"}], "roles": [], "characters": [
                           {"id": "c1", "name": "Mara", "voice_id": "mara"}]}}
        self.store = VoiceStore(self.book / "voices", "fixture-series")
        # Two clips joined with the half-second pause a joined sample has.
        clips = [write_tone(self.root / f"clip-{index}-of-mara.wav", 1, rate=44100, value=value)
                 for index, value in ((1, 3000), (2, 3000))]
        self.wav = join_wavs(clips, self.root / "joined-sample-of-mara.wav")
        self.notes = []

    def clip_take(self, first_hash, index, request_hash, audio, script):
        folder = self.work / "casting-candidates" / first_hash
        path = folder / ("accepted.json" if index == 1 else f"clip-{index}/accepted.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"request_hash": request_hash, "audio_sha256": audio, "request": {"text": script}})

    def saved_voice(self, heard, clips=None, requested="Lord Thedeim gave us the keys to the east gate."):
        """A voice saved the old way: its text is what the recognizer heard."""
        creation = {"method": "casting_candidate", "requested_reference_text": requested,
                    "reference_text": heard, "description_applied": True}
        report = {"passed": True, "reference_text": heard}
        if clips:
            creation["reference_clips"] = clips
            report.update(basis="joined_verified_clips", expected_text=heard)
        candidate_id = uuid.uuid4().hex
        lock = self.store.lock()
        try:
            self.store.publish_candidate("mara", {"id": "mara", "name": "Mara"}, self.wav, heard, ENGINE,
                                         report, creation, candidate_id=candidate_id)
            return self.store.select_candidate("mara", candidate_id)
        finally:
            lock.rmdir()

    def restore(self):
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        return done["restored"], done["unknown"]

    def choose_reading(self, word="Thedeim"):
        save_definition(self.book, word, None, say_as="Theddium", status="confirmed", source="manual")

    def joined_voice(self):
        clips = [{"index": 1, "reference_text": "Lord Theodame gave us the keys to the east gate.",
                  "audio_sha256": "a" * 64, "request_hash": "f" * 64},
                 {"index": 2, "reference_text": "Is Torlan available?", "audio_sha256": "b" * 64,
                  "request_hash": "e" * 64}]
        self.clip_take("f" * 64, 1, "f" * 64, "a" * 64, "Lord Thedeim gave us the keys to the east gate.")
        self.clip_take("f" * 64, 2, "e" * 64, "b" * 64, "Is Torlon available?")
        return self.saved_voice(" ".join(clip["reference_text"] for clip in clips), clips)

    def trimmed(self):
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        return done["restored"], done["trimmed"], done["remake"], done["unknown"]



class RestoreTests(SampleFixture):
    def test_a_joined_sample_is_saved_again_with_every_clips_script_and_selected(self):
        old = self.joined_voice()
        restored, unknown = self.restore()
        self.assertEqual((restored, unknown), (["mara"], []))
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"],
                         "Lord Thedeim gave us the keys to the east gate. Is Torlon available?")
        self.assertEqual([clip["reference_text"] for clip in current["creation"]["reference_clips"]],
                         ["Lord Thedeim gave us the keys to the east gate.", "Is Torlon available?"])
        self.assertEqual(current["creation"]["reference_clips"][1]["heard_text"], "Is Torlan available?")
        self.assertEqual(current["creation"]["sample_script"]["heard_text"], old["reference_text"])
        self.assertEqual(current["verification"]["expected_text"], current["reference_text"])
        # The same recording; the old candidate stays as it was.
        self.assertEqual(audio_hash(current["reference_audio"]), audio_hash(old["reference_audio"]))
        self.assertEqual(self.store.load_candidate("mara", old["candidate_id"])["reference_text"],
                         old["reference_text"])
        self.assertTrue(self.notes)

    def test_restoring_twice_changes_nothing_more(self):
        self.joined_voice()
        self.restore()
        selected = self.store.load("mara")
        self.assertEqual(self.restore(), ([], []))
        self.assertEqual(self.store.load("mara")["asset_hash"], selected["asset_hash"])
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]), {})

    def test_a_one_clip_sample_takes_its_requested_script(self):
        self.saved_voice("Lord Theedum gave us the keys to the east gate.")
        self.assertEqual(self.restore(), (["mara"], []))
        self.assertEqual(self.store.load("mara")["reference_text"], "Lord Thedeim gave us the keys to the east gate.")

    def test_a_sample_already_saved_with_its_script_is_left_alone(self):
        saved = self.saved_voice("Lord Thedeim gave us the keys to the east gate.")
        self.assertEqual(self.restore(), ([], []))
        self.assertEqual(self.store.load("mara")["asset_hash"], saved["asset_hash"])

    def test_a_joined_sample_whose_extra_clip_lost_its_script_keeps_only_its_first_clip(self):
        # The first clip's script is the voice's requested text, so it survives the lost casting take.
        self.joined_voice()
        (self.work / "casting-candidates" / ("f" * 64) / "clip-2" / "accepted.json").unlink()
        self.assertEqual(self.trimmed(), ([], ["mara"], [], []))
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"], "Lord Thedeim gave us the keys to the east gate.")
        self.assertEqual([clip["index"] for clip in current["creation"]["reference_clips"]], [1])
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]), {})

    def test_a_clip_take_that_is_not_the_one_the_sample_joined_is_not_trusted(self):
        self.joined_voice()
        self.clip_take("f" * 64, 2, "e" * 64, "c" * 64, "Some other words entirely.")
        self.assertIn("mara", problems(self.bundle, self.config, self.store, ["mara"]))
        self.assertEqual(self.trimmed(), ([], ["mara"], [], []))
        self.assertEqual(self.store.load("mara")["reference_text"], "Lord Thedeim gave us the keys to the east gate.")

    def test_a_sample_with_no_known_script_is_named_and_left_unchanged(self):
        saved = self.joined_voice()
        folder = self.work / "casting-candidates" / ("f" * 64)
        (folder / "clip-2" / "accepted.json").unlink()
        (folder / "accepted.json").unlink()
        record = dict(saved["creation"]); record.pop("requested_reference_text")
        lock = self.store.lock()
        try:
            candidate_id = uuid.uuid4().hex
            self.store.publish_candidate("mara", saved["profile"], self.wav, saved["reference_text"], ENGINE,
                                         saved["verification"], record, candidate_id=candidate_id)
            saved = self.store.select_candidate("mara", candidate_id)
        finally:
            lock.rmdir()
        self.assertEqual(self.trimmed(), ([], [], [], ["mara"]))
        self.assertEqual(self.store.load("mara")["asset_hash"], saved["asset_hash"])

    def test_render_is_told_which_samples_still_hold_a_transcript(self):
        self.joined_voice()
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]),
                         {"mara": "its sample still holds the recognizer's transcript"})

    def test_a_clip_that_says_a_word_with_a_chosen_reading_is_left_out_of_the_sample(self):
        old = self.joined_voice()
        self.choose_reading()
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        self.assertEqual((done["restored"], done["trimmed"], done["remake"]), ([], ["mara"], []))
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"], "Is Torlon available?")
        self.assertEqual([clip["index"] for clip in current["creation"]["reference_clips"]], [2])
        self.assertNotEqual(audio_hash(current["reference_audio"]), audio_hash(old["reference_audio"]))
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]), {})

    def test_a_sample_whose_every_clip_says_a_word_with_a_chosen_reading_is_made_again_in_cast(self):
        self.saved_voice("Lord Theedum gave us the keys to the east gate.")
        self.choose_reading()
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        self.assertEqual(done["remake"], ["mara"])
        self.assertIsNone(self.store.load("mara"))
        self.assertIsNotNone(self.store.regeneration_status("mara"))


if __name__ == "__main__":
    unittest.main()


class PersonCorrectionTests(SampleFixture):
    """A person corrects the words a saved sample is sent with (cast T)."""

    def correct(self, texts):
        from epub_tts_narrator.renderer.samples import ruled_words
        from epub_tts_narrator.renderer.sample_scripts import corrected
        lock = self.store.lock()
        try:
            return corrected(self.store, "mara", self.store.load("mara"), texts, ruled=ruled_words(self.bundle))
        finally:
            lock.rmdir()

    def test_a_clips_words_are_corrected_on_the_same_recording_and_kept_by_later_repairs(self):
        from epub_tts_narrator.renderer.sample_scripts import clips_of
        old = self.joined_voice()
        self.restore()
        self.correct(["Lord Thedeim gave us the keys to the east gate.", "Is Torlan available?"])
        current = self.store.load("mara")
        self.assertEqual([clip["text"] for clip in clips_of(current)],
                         ["Lord Thedeim gave us the keys to the east gate.", "Is Torlan available?"])
        self.assertEqual(current["reference_text"],
                         "Lord Thedeim gave us the keys to the east gate. Is Torlan available?")
        self.assertEqual(current["creation"]["sample_script"]["basis"], "user")
        # What the recognizer first heard stays beside it.
        self.assertEqual(current["creation"]["sample_script"]["heard_text"], old["reference_text"])
        self.assertEqual(audio_hash(current["reference_audio"]), audio_hash(old["reference_audio"]))
        # The casting folder's script never replaces a person's words.
        self.assertEqual(self.trimmed(), ([], [], [], []))
        self.assertEqual(self.store.load("mara")["asset_hash"], current["asset_hash"])

    def test_a_clip_left_out_joins_the_rest_again(self):
        self.joined_voice()
        self.restore()
        self.correct(["Lord Thedeim gave us the keys to the east gate.", ""])
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"], "Lord Thedeim gave us the keys to the east gate.")
        self.assertEqual([clip["index"] for clip in current["creation"]["reference_clips"]], [1])

    def test_words_with_a_chosen_reading_unchanged_words_and_no_clip_are_refused(self):
        self.joined_voice()
        self.restore()
        self.choose_reading("Torlan")
        with self.assertRaisesRegex(ValueError, "Clip 2 says 'Torlan'.*Leave that clip out"):
            self.correct(["Lord Thedeim gave us the keys to the east gate.", "Is Torlan available?"])
        with self.assertRaisesRegex(ValueError, "Nothing changed"):
            self.correct(["Lord Thedeim gave us the keys to the east gate.", "Is Torlon available?"])
        with self.assertRaisesRegex(ValueError, "keep at least one"):
            self.correct(["", " "])
        with self.assertRaisesRegex(ValueError, "one text per clip"):
            self.correct(["Lord Thedeim gave us the keys to the east gate."])

    def test_one_clip_plays_on_its_own(self):
        from epub_tts_narrator.renderer.reference_levels import read_samples
        from epub_tts_narrator.renderer.sample_scripts import clip_audio
        from epub_tts_narrator.renderer.stored_audio import materialize
        self.joined_voice()
        path = clip_audio(self.store.load("mara"), 1, self.root / "previews", "mara")
        self.assertIn("mara", path.name)
        self.assertIn("sample-clip", path.name)
        with materialize(path) as wav:
            samples, rate = read_samples(wav)
        self.assertAlmostEqual(len(samples) / rate, 1.0, delta=0.05)
