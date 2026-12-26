"""A saved voice sample is sent with the words it read, never the recognizer's transcript."""

from pathlib import Path
import tempfile
import unittest
import uuid

from epub_tts_narrator.name_pronunciations import save_definition
from epub_tts_narrator.renderer.common import write_json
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
        # Two clips joined with the half-second pause of a sample saved before clips were kept apart.
        import wave
        self.wav = self.root / "joined-sample-of-mara.wav"
        tone = (3000).to_bytes(2, "little", signed=True) * 44100
        with wave.open(str(self.wav), "wb") as audio:
            audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(tone + bytes(2 * 22050) + tone)
        self.notes = []

    def clip_take(self, first_hash, index, request_hash, audio, script):
        folder = self.work / "casting-candidates" / first_hash
        path = folder / ("accepted.json" if index == 1 else f"clip-{index}/accepted.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"request_hash": request_hash, "audio_sha256": audio, "request": {"text": script}})

    def saved_voice(self, heard, clips=None, requested="Lord Thedeim gave us the keys to the east gate."):
        """A voice saved the old way: its text is what the recognizer heard; several clips joined in one file."""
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

    def split(self):
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        return done["split"], done["left"]

    def clip_seconds(self, voice):
        from epub_tts_narrator.renderer.reference_levels import read_samples
        from epub_tts_narrator.renderer.reference_parts import clips
        from epub_tts_narrator.renderer.stored_audio import materialize
        seconds = []
        for clip in clips(voice):
            with materialize(clip["reference_audio"]) as wav:
                samples, rate = read_samples(wav)
            seconds.append(round(len(samples) / rate, 2))
        return seconds



class RestoreTests(SampleFixture):
    def test_a_joined_sample_is_kept_as_its_clip_files_each_with_its_script_and_selected(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        old = self.joined_voice()
        self.assertEqual(self.split(), (["mara"], []))
        current = self.store.load("mara")
        self.assertEqual(scripts(current), ["Lord Thedeim gave us the keys to the east gate.", "Is Torlon available?"])
        self.assertEqual(self.clip_seconds(current), [1.0, 1.0], "the two clips the recording joined")
        self.assertEqual([clip["reference_text"] for clip in current["creation"]["reference_clips"]],
                         ["Lord Thedeim gave us the keys to the east gate.", "Is Torlon available?"])
        self.assertEqual(current["creation"]["reference_clips"][1]["heard_text"], "Is Torlan available?")
        self.assertEqual(current["creation"]["sample_script"]["heard_text"], old["reference_text"])
        # The old candidate stays as it was.
        self.assertEqual(self.store.load_candidate("mara", old["candidate_id"])["reference_text"],
                         old["reference_text"])
        # Its lines were sent the recognizer's words with the clips: they render again with the scripts.
        self.assertEqual(self.notes, ["Voice clips: Mara (mara)'s recording, saved as 2 clips joined, is now kept "
                                      "as 2 separate clip files; its lines render again with them, since its clips "
                                      "were sent with other words than the scripts they read."])

    def test_restoring_twice_changes_nothing_more(self):
        self.joined_voice()
        self.split()
        selected = self.store.load("mara")
        self.assertEqual(self.restore(), ([], []))
        self.assertEqual(self.split(), ([], []))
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
        self.assertEqual(self.split(), (["mara"], []))
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"], "Lord Thedeim gave us the keys to the east gate.")
        self.assertEqual(self.clip_seconds(current), [1.0], "one clip is one file")
        self.assertEqual([clip["index"] for clip in current["creation"]["reference_clips"]], [1])
        self.assertIn("now kept as one clip (1 left out: there is no record of the words read there", self.notes[0])
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]), {})

    def test_a_clip_take_that_is_not_the_one_the_sample_joined_is_not_trusted(self):
        self.joined_voice()
        self.clip_take("f" * 64, 2, "e" * 64, "c" * 64, "Some other words entirely.")
        self.assertIn("mara", problems(self.bundle, self.config, self.store, ["mara"]))
        self.assertEqual(self.split(), (["mara"], []))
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
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        self.assertEqual((done["left"], done["unknown"]), (["mara"], ["mara"]))
        self.assertEqual(self.store.load("mara")["asset_hash"], saved["asset_hash"])
        self.assertIn("it is used as one recording, one clip", self.notes[0])

    def test_render_is_told_which_samples_still_hold_a_transcript(self):
        self.joined_voice()
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]),
                         {"mara": "its sample still holds the recognizer's transcript"})

    def test_a_clip_that_says_a_word_with_a_chosen_reading_is_left_out_of_the_sample(self):
        old = self.joined_voice()
        self.choose_reading()
        done = review_book(self.bundle, self.config, store=self.store, notify=self.notes.append)
        self.assertEqual((done["split"], done["restored"], done["trimmed"], done["remake"]), (["mara"], [], ["mara"], []))
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"], "Is Torlon available?")
        self.assertEqual(self.clip_seconds(current), [1.0])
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


class UnrecordedWordsTests(SampleFixture):
    """A recording with no record of the words it read: a person confirms or corrects what the recognizer heard."""

    HEARD = ["Lord Theodame gave us the keys to the east gate.", "Is Torlan available?"]

    def lost(self, *, first_too=True):
        """A joined voice whose casting takes are gone (and, with ``first_too``, no record of its first script)."""
        clips = [{"index": number + (2 if first_too else 1), "reference_text": text, "audio_sha256": "a" * 64,
                  "request_hash": f"{number}" * 64} for number, text in enumerate(self.HEARD)]
        return self.saved_voice(" ".join(self.HEARD), clips)

    def scripts(self, voice=None):
        from epub_tts_narrator.renderer.sample_scripts import saved_scripts
        return saved_scripts(self.bundle, self.config, voice or self.store.load("mara"))[0]

    def give(self, texts):
        from epub_tts_narrator.renderer.sample_scripts import corrected
        lock = self.store.lock()
        try:
            voice = self.store.load("mara")
            return corrected(self.store, "mara", voice, texts, scripts=self.scripts(voice))
        finally:
            lock.rmdir()

    def test_each_joined_clip_starts_from_what_was_heard_and_plays_alone(self):
        from epub_tts_narrator.renderer.sample_scripts import clip_audio, clips_of
        from epub_tts_narrator.renderer.stored_audio import locate
        voice = self.lost()
        rows = clips_of(voice, self.scripts(voice))
        self.assertEqual([(row["index"], row["text"], row["recorded"]) for row in rows],
                         [(1, self.HEARD[0], False), (2, self.HEARD[1], False)])
        path = clip_audio(voice, 1, self.root / "previews", "mara", self.scripts(voice))
        self.assertEqual(locate(path).suffix, ".flac")
        self.assertIn("clip-2-of-2", Path(path).name)
        self.assertEqual(self.clip_seconds({"reference_audio": path, "reference_text": "x"}), [1.0])

    def test_confirming_the_words_unchanged_keeps_the_clips_apart_and_usable(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        old = self.lost()
        self.assertIn("mara", problems(self.bundle, self.config, self.store, ["mara"]))
        self.give(self.HEARD)
        current = self.store.load("mara")
        self.assertEqual((scripts(current), self.clip_seconds(current)), (self.HEARD, [1.0, 1.0]))
        self.assertEqual(current["creation"]["sample_script"]["basis"], "user")
        self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]), {})
        self.assertEqual(self.split(), ([], []), "no later review changes the person's words")
        self.assertIsNotNone(self.store.load_candidate("mara", old["candidate_id"]), "the old take stays")
        with self.assertRaisesRegex(ValueError, "Nothing changed"):
            self.give(self.HEARD)

    def test_a_clip_is_corrected_or_left_out_and_a_known_script_is_kept(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        from epub_tts_narrator.renderer.sample_scripts import clips_of
        voice = self.lost(first_too=False)
        rows = clips_of(voice, self.scripts(voice))
        self.assertEqual([(row["text"], row["recorded"]) for row in rows],
                         [("Lord Thedeim gave us the keys to the east gate.", True), (self.HEARD[1], False)])
        self.give([rows[0]["text"], "Is Torlon available?"])
        self.assertEqual(scripts(self.store.load("mara")), [rows[0]["text"], "Is Torlon available?"])
        self.lost()
        self.give(["", "Is Torlon available?"])
        current = self.store.load("mara")
        self.assertEqual((scripts(current), self.clip_seconds(current)), (["Is Torlon available?"], [1.0]))

    def test_one_clip_and_a_joined_recording_that_cannot_be_told_apart_are_given_whole(self):
        from epub_tts_narrator.renderer.sample_scripts import clips_of
        for clips in ([{"index": 2, "reference_text": self.HEARD[0]}],
                      [{"index": number, "reference_text": "Words."} for number in (2, 3, 4)]):
            voice = self.saved_voice(self.HEARD[0], clips)
            (row,) = clips_of(voice, self.scripts(voice))
            self.assertEqual((row["text"], row["recorded"]), (self.HEARD[0], False))
            self.give([self.HEARD[0]])
            current = self.store.load("mara")
            self.assertEqual((current["reference_text"], current["reference_sha256"]),
                             (self.HEARD[0], voice["reference_sha256"]), "the same recording and words")
            self.assertEqual(problems(self.bundle, self.config, self.store, ["mara"]), {})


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
        from epub_tts_narrator.renderer.reference_parts import clips
        from epub_tts_narrator.renderer.sample_scripts import clips_of
        old = self.joined_voice()
        self.split()
        before = self.store.load("mara")
        self.correct(["Lord Thedeim gave us the keys to the east gate.", "Is Torlan available?"])
        current = self.store.load("mara")
        self.assertEqual([clip["text"] for clip in clips_of(current)],
                         ["Lord Thedeim gave us the keys to the east gate.", "Is Torlan available?"])
        self.assertEqual(current["creation"]["sample_script"]["basis"], "user")
        # What the recognizer first heard stays beside it.
        self.assertEqual(current["creation"]["sample_script"]["heard_text"], old["reference_text"])
        self.assertEqual([audio_hash(clip["reference_audio"]) for clip in clips(current)],
                         [audio_hash(clip["reference_audio"]) for clip in clips(before)], "the same clips")
        # The casting folder's script never replaces a person's words.
        self.assertEqual(self.trimmed(), ([], [], [], []))
        self.assertEqual(self.store.load("mara")["asset_hash"], current["asset_hash"])

    def test_a_clip_left_out_leaves_the_others_as_they_are(self):
        self.joined_voice()
        self.split()
        self.correct(["Lord Thedeim gave us the keys to the east gate.", ""])
        current = self.store.load("mara")
        self.assertEqual(current["reference_text"], "Lord Thedeim gave us the keys to the east gate.")
        self.assertEqual([clip["index"] for clip in current["creation"]["reference_clips"]], [1])

    def test_words_with_a_chosen_reading_unchanged_words_and_no_clip_are_refused(self):
        self.joined_voice()
        self.split()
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
        self.split()
        path = Path(clip_audio(self.store.load("mara"), 1))
        self.assertIn("mara", path.name)
        self.assertIn("reference-clip-2-of-2", path.name)
        with materialize(path) as wav:
            samples, rate = read_samples(wav)
        self.assertAlmostEqual(len(samples) / rate, 1.0, delta=0.05)
