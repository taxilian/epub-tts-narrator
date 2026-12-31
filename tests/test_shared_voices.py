"""The shared voices (``renderer/shared_voices``): a voice published from one book and imported into another, from the
session, the cast flows, the terminal screen and the web page, with throwaway books and no models."""

import array
import asyncio
import contextlib
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest import mock
import wave

from epub_tts_narrator import ui_flows
from epub_tts_narrator.renderer import cast_flows, stored_audio
from epub_tts_narrator.renderer.book_context import resolve_book_config
from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.renderer.common import digest, file_hash, read_json, write_json
from epub_tts_narrator.renderer.quality import validation_key
from epub_tts_narrator.renderer.reference_parts import alike, clips, recording_sha256, scripts
from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
from epub_tts_narrator.renderer.shared_voices import RECORD, library_for
from epub_tts_narrator.renderer.speech_traits import accent_cues, save_accent, save_speech_traits
from cast_tui_fixtures import FakePlayer
import test_book_voice_workflow as book_fixtures

SCRIPTS = ["The harbor lay quiet under the morning fog.", "Nobody had crossed the bridge since winter.",
           "She counted the lanterns twice and then once more."]


def tone(path, frames, level, *, rate=44100):
    samples = array.array("h", [level if (index // 40) % 2 else -level for index in range(frames)])
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(samples.tobytes())
    return path


@unittest.skipUnless(book_fixtures.FFMPEG, "FFmpeg is required for fixture voice normalization")
class SharedVoiceFixture(book_fixtures.BookFixture):
    """Two books of different series; Mara of the first has an accepted recording of three clips."""

    def setUp(self):
        super().setUp()
        self.shared = self.root / "shared-voices"
        self.config["voices"]["shared_directory"] = str(self.shared)
        self.first, self.second = self.publish(1), self.publish(2)
        self.voice = self.first["cast"]["characters"][0]["voice_id"]
        self.other = self.second["cast"]["characters"][0]["voice_id"]
        self.name = self.first["cast"]["characters"][0]["name"]
        for book in (self.first, self.second):
            with contextlib.closing(self.session(book)) as session:
                session.generate_missing()
        self.recorded = self.record_clips(self.first, self.voice)
        config = resolve_book_config(self.first, self.config)
        save_accent(self.first, config, self.voice, "strong Welsh accent")
        save_speech_traits(self.first, config, self.voice, "Low and unhurried, with crisp consonants.")
        self.library = library_for(self.config)

    def record_clips(self, book, voice_id, texts=SCRIPTS):
        """Accept a recording of one file per script, as a hosted designer's is kept."""
        with contextlib.closing(self.session(book)) as session:
            made = session.store.load(voice_id)
            folder = self.root / "made-clips"
            folder.mkdir(exist_ok=True)
            recording = [{"audio": tone(folder / f"mara-clip-{number}.wav", 44100 + 8000 * number, 3000 + number),
                          "text": text} for number, text in enumerate(texts, 1)]
            key = validation_key(" ".join(texts), self.verifier, self.config["quality"], purpose="reference")
            creation = {**deepcopy(made["creation"]), "validation_key": key, "verifier": self.verifier.identity,
                        "quality": deepcopy(self.config["quality"]), "request_hash": "a" * 64,
                        "pitch_shift": {"semitones": -3, "source": {"candidate_id": "b" * 32}},
                        "requested_description": "A low, dry contralto with a harsh rasp."}
            taken = session.store.publish_candidate(
                voice_id, made["profile"], recording, None, made["created_with"],
                {"passed": True, "reasons": [], "heard_text": "the harbour lay quite under"}, creation,
                candidate_id="c" * 32)
            session.accept(voice_id, taken["candidate_id"])
            return session.store.load(voice_id)

    def publish_mara(self, name="Dry contralto", description="Low, dry and a little harsh.", **more):
        with contextlib.closing(self.session(self.first)) as session:
            return session.publish_shared_voice(self.voice, name=name, description=description, **more)

    @staticmethod
    def rendering(book):
        """The lock a render of ``book`` holds."""
        return contextlib.closing(mock.Mock(close=acquire_directory_lock(
            Path(book["directory"]) / ".audio-render.lock").rmdir))


class PublishAndImportTests(SharedVoiceFixture):
    def test_a_voice_of_three_clips_goes_from_one_book_to_another_whole(self):
        source = self.snapshot(Path(self.first["directory"]))
        published = self.publish_mara()
        self.assertEqual(self.snapshot(Path(self.first["directory"])), source, "publishing only reads the book")
        folder = self.shared / published["id"]
        audio = sorted(path.name for path in folder.iterdir() if path.name != RECORD)
        self.assertEqual(audio, [f"Dry contralto-shared-reference-clip-{number}-of-3.flac" for number in (1, 2, 3)],
                         "three clips are three FLAC files with a name that says what they are")
        self.assertEqual(scripts(published), SCRIPTS)
        self.assertEqual((published["accent"], published["speech_traits"]),
                         ("strong Welsh accent", "Low and unhurried, with crisp consonants."))
        self.assertEqual(published["source"], {"kind": "book", "book": "Journey 1", "character": self.name})
        self.assertEqual(set(published["creation"]) & {"pitch_shift", "request_hash", "derived_from"}, set(),
                         "nothing that names a take or file of the book")

        shutil.rmtree(self.first["directory"])  # the shared voice needs its book no more
        with contextlib.closing(self.session(self.second)) as session:
            before = session.store.load(self.other)
            result = session.import_shared_voice(self.other, published["id"], expected=published["sha256"])
            row = next(row for row in session.rows() if row["voice_id"] == self.other)
        self.assertEqual((result["clips"], result["accent"]), (3, "strong Welsh accent"))
        selected = row["selected"]
        self.assertEqual(scripts(selected), SCRIPTS)
        self.assertTrue(alike(selected, self.recorded))
        for clip in clips(selected):
            path = Path(clip["reference_audio"])
            self.assertTrue(path.is_relative_to(self.second["directory"]))
            self.assertEqual(stored_audio.audio_hash(path), clip["reference_sha256"])
            self.assertEqual(stored_audio.locate(path).suffix, ".flac")
        config = resolve_book_config(self.second, self.config)
        self.assertEqual(accent_cues(self.second, config)[self.other], "strong Welsh accent")
        self.assertEqual((row["prompt"], row["speech_traits"]),
                         ("Low, dry and a little harsh.", "Low and unhurried, with crisp consonants."))
        self.assertEqual(row["label"], self.second["cast"]["characters"][0]["name"])
        self.assertIn(before["asset_hash"], [take["asset_hash"] for take in row["candidates"]], "the old take stays")
        self.assertEqual(selected["creation"]["shared_voice"]["name"], "Dry contralto")
        # And the book needs the shared voice no more.
        self.library.remove(published["id"])
        with contextlib.closing(self.session(self.second)) as session:
            self.assertEqual(session.store.load(self.other)["asset_hash"], selected["asset_hash"])

    def test_a_voice_without_an_accent_clears_the_one_the_character_had(self):
        save_accent(self.first, resolve_book_config(self.first, self.config), self.voice, "")
        save_accent(self.second, resolve_book_config(self.second, self.config), self.other, "Texan accent")
        published = self.publish_mara()
        self.assertEqual(published["accent"], "")
        with contextlib.closing(self.session(self.second)) as session:
            session.import_shared_voice(self.other, published["id"])
        self.assertNotIn(self.other, accent_cues(self.second, resolve_book_config(self.second, self.config)))

    def test_an_import_waits_for_a_render_of_the_book_and_publishing_does_not(self):
        published = self.publish_mara()
        with self.rendering(self.second), contextlib.closing(self.session(self.second)) as session:
            before = session.store.load(self.other)
            self.assertIn("is being rendered, and importing a voice changes it", session.import_refused(self.other))
            with self.assertRaisesRegex(ValueError, "is being rendered"):
                session.import_shared_voice(self.other, published["id"])
            self.assertEqual(session.store.load(self.other)["asset_hash"], before["asset_hash"])
        with self.rendering(self.first):
            self.publish_mara(name="Published during a render")

    def test_a_voice_following_another_is_refused_as_cast_f_refuses_it(self):
        narrator = next(role["voice_id"] for role in self.second["cast"]["roles"] if role["id"] == "narrator_main")
        published = self.publish_mara()
        with contextlib.closing(self.session(self.second)) as session:
            session.share_voice(self.other, narrator)
            with self.assertRaisesRegex(ValueError, "stop sharing"):
                session.import_shared_voice(self.other, published["id"])

    def test_a_voice_using_another_recording_is_published_with_its_own_accent(self):
        narrator = next(role["voice_id"] for role in self.first["cast"]["roles"] if role["id"] == "narrator_main")
        with contextlib.closing(self.session(self.first)) as session:
            session.share_voice(narrator, self.voice)
            save_accent(self.first, resolve_book_config(self.first, self.config), narrator, "soft Irish accent")
            published = session.publish_shared_voice(narrator, name="Shared", description="As the narrator sounds.")
        self.assertTrue(alike(published, self.recorded))
        self.assertEqual((scripts(published), published["accent"]), (SCRIPTS, "soft Irish accent"))

    def test_an_inherited_voice_is_published_from_the_later_book(self):
        later = self.publish(3, self.first)
        with contextlib.closing(self.session(later)) as session:
            self.assertTrue(session.store.load(self.voice)["inherited"])
            published = session.publish_shared_voice(self.voice, name="Inherited", description="Low.")
        self.assertEqual(scripts(published), SCRIPTS)
        self.assertEqual((published["accent"], published["source"]["book"]), ("strong Welsh accent", "Journey 3"))

    def test_cast_levels_the_samples_a_person_marks_and_the_shared_copy_is_level_from_the_start(self):
        from epub_tts_narrator.renderer.reference_levels import TARGET_LUFS, clip_loudness, sample_level
        published = self.publish_mara()
        for clip in clips(published):
            self.assertAlmostEqual(clip_loudness(clip["reference_audio"])["lufs"], TARGET_LUFS, delta=0.6)
        with contextlib.closing(self.session(self.first)) as session:
            controller = CastController(session, FakePlayer())
            self.addCleanup(controller.close)
            flow = cast_flows.level_samples(controller)
            wait = next(flow)
            question = flow.send(wait.compute())
            self.assertIn(self.voice, [option.value for option in question.choices])
            self.assertIn(self.voice, question.selected)
            self.assertIn("rendered again", question.help)
            with self.assertRaises(StopIteration) as ended:
                flow.send([self.voice])
            ended.exception.value.work()
            deadline = time.monotonic() + 20
            while any(job.active for job in controller.jobs.jobs()) and time.monotonic() < deadline:
                time.sleep(0.01)
            levelled = session.store.load(self.voice)
            self.assertNotEqual(levelled["asset_hash"], self.recorded["asset_hash"])
            self.assertTrue(alike(levelled, self.recorded))
            self.assertEqual(sample_level(levelled)["gain_db"], 0.0)
            self.assertNotIn(self.voice, [item["voice_id"] for item in session.uneven_samples()[0]])
            self.assertEqual(session.level_samples([self.voice]), [], "once")

    def test_the_same_recording_is_not_imported_twice_and_a_changed_one_is_not_taken_unseen(self):
        published = self.publish_mara()
        with contextlib.closing(self.session(self.second)) as session:
            self.library.edit(published["id"], description="Changed after it was chosen.")
            with self.assertRaisesRegex(ValueError, "changed meanwhile"):
                session.import_shared_voice(self.other, published["id"], expected=published["sha256"])
            session.import_shared_voice(self.other, published["id"])
            with self.assertRaisesRegex(ValueError, "already uses the shared voice"):
                session.import_shared_voice(self.other, published["id"])

    def test_a_recording_accepted_since_the_questions_is_not_published_unseen(self):
        with self.assertRaisesRegex(ValueError, "another accepted take now"):
            self.publish_mara(expected_recording="0" * 64)
        self.assertEqual(self.library.voices(), [])

    def test_a_sample_without_a_record_of_its_words_is_never_published_with_a_transcript(self):
        with contextlib.closing(self.session(self.first)) as session:
            with mock.patch("epub_tts_narrator.renderer.sample_scripts.clip_scripts", return_value=(None, False)):
                with self.assertRaisesRegex(ValueError, "no record of the words it read"):
                    session.shareable_voice(self.voice)

    def test_a_clip_saying_a_word_this_book_reads_its_own_way_is_left_out(self):
        published = self.publish_mara()
        with mock.patch("epub_tts_narrator.renderer.samples.ruled_words", return_value=("lanterns",)), \
                contextlib.closing(self.session(self.second)) as session:
            self.assertEqual(session.usable_shared_clips(published), ([0, 1], [(3, "lanterns")]))
            result = session.import_shared_voice(self.other, published["id"])
            self.assertEqual(scripts(session.store.load(self.other)), SCRIPTS[:2])
        self.assertEqual(result["clips"], 2)
        with mock.patch("epub_tts_narrator.renderer.samples.ruled_words", return_value=("the", "since", "lanterns")), \
                contextlib.closing(self.session(self.second)) as session:
            with self.assertRaisesRegex(ValueError, "Every clip"):
                session.import_shared_voice(self.other, published["id"])


class LibraryTests(SharedVoiceFixture):
    def test_a_taken_name_is_refused_and_replaced_only_when_asked(self):
        first = self.publish_mara()
        with self.assertRaisesRegex(ValueError, "already a shared voice named “Dry contralto”"):
            self.publish_mara(name="dry  CONTRALTO")
        self.assertEqual([voice["id"] for voice in self.library.voices()], [first["id"]])
        second = self.publish_mara(name="Dry contralto", description="Again.", replace=first["id"])
        self.assertEqual([(voice["id"], voice["description"]) for voice in self.library.voices()],
                         [(second["id"], "Again.")])
        other = self.publish_mara(name="Another")
        with self.assertRaisesRegex(ValueError, "already a shared voice"):
            self.library.edit(other["id"], name="DRY contralto")
        self.assertEqual(sorted(path.name for path in self.shared.iterdir() if path.is_dir()),
                         sorted([second["id"], other["id"]]), "nothing half-made is left behind")

    def test_missing_and_damaged_clips_are_named_and_hide_no_other_voice(self):
        good, missing, damaged, broken, newer = (
            self.publish_mara(name=name) for name in ("Good", "Missing", "Damaged", "Broken", "Newer"))
        stored_audio.locate(clips(missing)[1]["reference_audio"]).unlink()
        path = stored_audio.locate(clips(damaged)[0]["reference_audio"])
        path.write_bytes(path.read_bytes()[:-400] + b"\0" * 400)
        (self.shared / broken["id"] / RECORD).write_text("{", encoding="utf-8")
        record = read_json(self.shared / newer["id"] / RECORD)
        record.update(version=2)
        write_json(self.shared / newer["id"] / RECORD, record)
        found = {voice["name"]: voice["problem"] for voice in self.library.voices()}
        self.assertEqual(found, {
            "Good": None, "Missing": "clip 2 of 3 is missing", "Damaged": "clip 1 of 3 is damaged",
            f"Unreadable voice {broken['id'][:8]}": "its record cannot be read",
            f"Unreadable voice {newer['id'][:8]}": "it was saved by a newer version of this program"})
        with contextlib.closing(self.session(self.second)) as session:
            before = session.store.load(self.other)
            for voice, why in ((missing, "clip 2 of 3 is missing"), (damaged, "is damaged"), (broken, "cannot be read")):
                with self.assertRaisesRegex(ValueError, why):
                    session.import_shared_voice(self.other, voice["id"])
            self.assertEqual(session.store.load(self.other)["asset_hash"], before["asset_hash"])
        for voice in (missing, damaged, broken, newer):
            self.library.remove(voice["id"])
        self.assertEqual([voice["id"] for voice in self.library.voices()], [good["id"]])

    def test_a_record_changed_by_hand_is_not_used(self):
        voice = self.publish_mara()
        path = self.shared / voice["id"] / RECORD
        record = json.loads(path.read_text(encoding="utf-8"))
        record["clips"][0]["text"] = "Other words."
        write_json(path, record)
        self.assertEqual(self.library.voices()[0]["problem"], "its record was changed or damaged")
        # Even one with a correct checksum may name no file outside its folder.
        record["clips"][0]["file"] = "../elsewhere.wav"
        record["sha256"] = digest({key: value for key, value in record.items() if key != "sha256"})
        write_json(path, record)
        self.assertIsNotNone(self.library.voices()[0]["problem"])

    def test_an_edit_keeps_the_clips(self):
        voice = self.publish_mara()
        files = {path.name: file_hash(path) for path in (self.shared / voice["id"]).glob("*.flac")}
        edited = self.library.edit(voice["id"], name=" Harbor   narrator ", description="For quiet books.")
        self.assertEqual((edited["name"], edited["description"]), ("Harbor narrator", "For quiet books."))
        self.assertEqual({path.name: file_hash(path) for path in (self.shared / voice["id"]).glob("*.flac")}, files)
        self.assertEqual(self.library.load(voice["id"])["name"], "Harbor narrator")
        for name, description in (("  ", None), ("x" * 81, None), (None, " \n ")):
            with self.assertRaises(ValueError):
                self.library.edit(voice["id"], name=name, description=description)

    def test_the_folder_must_be_outside_every_book(self):
        for folder in (Path(self.first["directory"]) / "shared", self.root):
            config = deepcopy(self.config)
            config["voices"]["shared_directory"] = str(folder)
            with self.assertRaisesRegex(ValueError, "book"):
                library_for(config, self.first)
        self.config["voices"]["shared_directory"] = "shared-voices"
        with self.assertRaisesRegex(ValueError, "shared_directory"):
            library_for(self.config)


class SharedFlowTests(SharedVoiceFixture):
    """The three cast actions, stepped without a screen over a real casting session."""

    def controller(self, book):
        session = self.session(book)
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(session.close)
        self.addCleanup(controller.close)
        controller.refresh()
        return controller

    @staticmethod
    def through(flow, item):
        """The next question or ending, with every ``Wait`` answered."""
        while isinstance(item, ui_flows.Wait):
            item = flow.answer(item.compute())
        return item

    def begin(self, controller, flow_id, voice_id=None):
        flow, item = ui_flows.begin(cast_flows.FLOWS[flow_id].flow, controller,
                                    {"voice_id": voice_id, "take": None, "job": None})
        return flow, self.through(flow, item)

    def finish(self, controller, ending):
        self.assertIsInstance(ending, ui_flows.Run)
        ending.work()
        self.assertTrue(controller.jobs.wait_idle(20))
        self.assertEqual([job.error for job in controller.jobs.failures()], [])

    def test_publishing_asks_for_a_name_and_starts_from_the_voices_description(self):
        controller = self.controller(self.first)
        flow, ask = self.begin(controller, "publish", self.voice)
        self.assertEqual(ask.initial, self.name)
        self.assertIn("3 clips", ask.title)
        self.assertIn("strong Welsh accent", ask.help)
        ask = flow.answer("Dry contralto")
        self.assertEqual(ask.initial, controller.row(self.voice)["prompt"])
        with self.assertRaisesRegex(ValueError, "Describe the voice"):
            flow.answer("  ")
        ending = flow.answer("Low and dry.")
        self.assertEqual(self.library.voices(), [], "nothing is copied before the last answer")
        self.finish(controller, ending)
        self.assertEqual([(voice["name"], voice["description"]) for voice in self.library.voices()],
                         [("Dry contralto", "Low and dry.")])

    def test_publishing_the_same_recording_or_a_taken_name_asks_first(self):
        first = self.publish_mara()
        controller = self.controller(self.first)
        flow, ask = self.begin(controller, "publish", self.voice)
        self.assertIn("already a shared voice, “Dry contralto”", ask.title)
        ask = flow.answer("new")
        ask = flow.answer("DRY CONTRALTO")
        self.assertIn("already a shared voice named", ask.title)
        ask = flow.answer("rename")
        self.assertIsInstance(ask, ui_flows.Text)
        flow.answer("Dry contralto")
        ask = flow.answer("replace")
        self.finish(controller, flow.answer("The better take."))
        (only,) = self.library.voices()
        self.assertNotEqual(only["id"], first["id"])
        self.assertEqual(only["description"], "The better take.")
        # Publishing it again in its own place starts from the shared voice's own words.
        flow, ask = self.begin(controller, "publish", self.voice)
        ask = flow.answer("update")
        self.assertEqual(ask.initial, "Dry contralto")
        self.assertEqual(flow.answer("Dry contralto").initial, "The better take.")

    def lose_words(self):
        """Mara's accepted recording becomes an older one: three clips joined in one file, their scripts gone."""
        heard = ["The harbour lay quite under the morning fog.", *SCRIPTS[1:]]
        with contextlib.closing(self.session(self.first)) as session:
            path = self.root / "three-joined-clips-of-mara.wav"
            level = (3000).to_bytes(2, "little", signed=True) * 44100
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                audio.writeframes((level + bytes(2 * 22050)) * 2 + level)
            made = session.store.load(self.voice)
            key = validation_key(" ".join(heard), self.verifier, self.config["quality"], purpose="reference")
            creation = {**{name: value for name, value in made["creation"].items() if name != "pitch_shift"},
                        "validation_key": key, "requested_reference_text": "A script no clip here read.",
                        "reference_clips": [{"index": number, "reference_text": text, "audio_sha256": "a" * 64,
                                             "request_hash": "f" * 64} for number, text in enumerate(heard, 2)]}
            taken = session.store.publish_candidate(
                self.voice, made["profile"], path, " ".join(heard), made["created_with"],
                {"passed": True, "reasons": [], "basis": "joined_verified_clips"}, creation, candidate_id="d" * 32)
            session.accept(self.voice, taken["candidate_id"])
        return heard

    def test_a_recording_without_its_words_is_published_once_the_person_confirms_them(self):
        heard = self.lose_words()
        controller = self.controller(self.first)
        with self.assertRaisesRegex(ValueError, "no record of the words"):
            controller.session.publish_shared_voice(self.voice, name="Unconfirmed", description="Low.")
        flow, ask = self.begin(controller, "publish", self.voice)
        self.assertEqual((ask.what, ask.args["draft"].texts), ("sample_text", heard))
        draft = ask.args["draft"]
        draft.set_text(0, SCRIPTS[0])
        ask = self.through(flow, flow.answer(draft))
        self.assertIn("3 clips", ask.title)
        flow.answer("Dry contralto")
        before = controller.session.store.load(self.voice)["candidate_id"]
        ending = flow.answer("Low and dry.")
        self.assertEqual(controller.session.store.load(self.voice)["candidate_id"], before, "nothing saved until then")
        self.finish(controller, ending)
        (shared,) = self.library.voices()
        self.assertEqual((scripts(shared), shared["problem"]), (SCRIPTS, None))
        self.assertEqual(scripts(controller.session.store.load(self.voice)), SCRIPTS, "the book keeps them too")
        controller.refresh()
        self.assertIsInstance(self.begin(controller, "publish", self.voice)[1], ui_flows.Choice, "asked only once")

    def test_words_of_an_earlier_books_recording_are_added_in_that_book(self):
        self.lose_words()
        later = self.controller(self.publish(3, self.first))
        later.toggle_all()
        ending = self.begin(later, "publish", self.voice)[1]
        self.assertIsInstance(ending, ui_flows.Refused)
        self.assertIn("in that book's cast", ending.reason)

    def test_the_web_editor_saves_words_left_as_they_were_heard(self):
        from epub_tts_narrator.web.editor_surfaces import SampleEditor
        heard = self.lose_words()
        controller = self.controller(self.first)
        row = controller.row(self.voice)
        editor = SampleEditor("editor-1", "job-1", controller, row, controller.sample_text(row), title="Sample text",
                              audio_ref=str)
        view = editor.snapshot()
        self.assertEqual((view["changed"], view["savable"], [clip["text"] for clip in view["clips"]]), (False, True, heard))
        self.assertTrue(all("no record of its words" in clip["source"] for clip in view["clips"]))
        self.assertIn("confirmed as the recognizer heard them", view["save_question"])
        draft = editor.result_of_open("save")
        controller.save_sample_text(row, draft)
        self.assertTrue(controller.jobs.wait_idle(20))
        self.assertEqual([job.error for job in controller.jobs.failures()], [])
        controller.refresh()
        row = controller.row(self.voice)
        view = SampleEditor("editor-2", "job-1", controller, row, controller.sample_text(row), title="",
                            audio_ref=str).snapshot()
        self.assertEqual((view["savable"], [clip["source"] for clip in view["clips"]]), (False, ["", "", ""]))

    def test_importing_listens_to_each_clip_before_anything_changes(self):
        voice = self.publish_mara()
        broken = self.publish_mara(name="Broken")
        stored_audio.locate(clips(broken)[0]["reference_audio"]).unlink()
        controller = self.controller(self.second)
        before = controller.row(self.other)["selected"]["asset_hash"]
        flow, ask = self.begin(controller, "import_voice", self.other)
        labels = {option.value: (option.label, option.disabled) for option in ask.choices}
        self.assertTrue(labels[broken["id"]][1])
        self.assertIn("clip 1 of 3 is missing", labels[broken["id"]][0])
        for words in ("Dry contralto", "strong Welsh accent", "3 clips", "Low, dry and a little harsh."):
            self.assertIn(words, labels[voice["id"]][0])
        ask = flow.answer(voice["id"])
        paths = [clip["reference_audio"] for clip in clips(voice)]
        self.assertEqual(flow.answer("clips").audio, paths)
        ask = flow.answer("ended")
        self.assertIn(SCRIPTS[1], next(option.label for option in ask.choices if option.value == "clip-1"))
        self.assertEqual(flow.answer("clip-1").audio, paths[1])
        flow.answer("stopped")
        self.assertIsInstance(flow.answer("back"), ui_flows.Choice)
        flow.answer(voice["id"])
        ask = flow.answer("use")
        self.assertIsInstance(ask, ui_flows.Confirm)
        for words in ("its 3 clips are copied", "strong Welsh accent", "keeps its name", "old takes stay available"):
            self.assertIn(words, ask.message)
        self.assertEqual(controller.session.store.load(self.other)["asset_hash"], before)
        self.finish(controller, flow.answer(True))
        controller.refresh()
        self.assertEqual(scripts(controller.row(self.other)["selected"]), SCRIPTS)
        flow, ask = self.begin(controller, "import_voice", self.other)
        flow.answer(voice["id"])
        self.assertIn("already uses", flow.answer("use").reason)

    def test_importing_is_refused_before_any_dialog(self):
        controller = self.controller(self.second)
        self.assertIn("no shared voices yet", self.begin(controller, "import_voice", self.other)[1].reason)
        self.publish_mara()
        with self.rendering(self.second):
            self.assertIn("is being rendered", self.begin(controller, "import_voice", self.other)[1].reason)
        controller.session.config["voices"]["shared_directory"] = str(Path(self.second["directory"]) / "inside")
        self.assertIn("inside a book", self.begin(controller, "shared_library")[1].reason)

    def test_the_library_is_renamed_described_and_removed_from(self):
        voice, other = self.publish_mara(), self.publish_mara(name="Other")
        controller = self.controller(self.second)
        flow, _ = self.begin(controller, "shared_library")
        flow.answer(voice["id"])
        flow.answer("name")
        with self.assertRaisesRegex(ValueError, "choose another name"):
            flow.answer("other")
        self.finish(controller, flow.answer("Harbor narrator"))
        flow, _ = self.begin(controller, "shared_library")
        flow.answer(voice["id"])
        flow.answer("description")
        self.finish(controller, flow.answer("For quiet books."))
        stored_audio.locate(clips(other)[0]["reference_audio"]).unlink()
        flow, _ = self.begin(controller, "shared_library")
        ask = flow.answer(other["id"])
        self.assertEqual([option.value for option in ask.choices], ["remove", "back"], "a damaged one can only go")
        ask = flow.answer("remove")
        self.assertTrue(ask.danger)
        self.finish(controller, flow.answer(True))
        self.assertEqual([(voice["name"], voice["description"]) for voice in self.library.voices()],
                         [("Harbor narrator", "For quiet books.")])

    def test_the_browser_plays_shared_clips_and_never_sees_their_folder(self):
        from epub_tts_narrator.web.audio import AudioTokens
        from epub_tts_narrator.web.cast_surface import CastSurface
        from epub_tts_narrator.web.flows import FlowSessions, Lanes
        from epub_tts_narrator.web.jobs import Jobs
        from epub_tts_narrator.web.worker import _AudioRefs
        from test_web import settings_for
        from test_web_cast import _Hub, _Surfaces
        self.publish_mara()
        controller = self.controller(self.second)
        surface = CastSurface("cast-1", "job-1", controller, title="Journey 2", audio_ref=_AudioRefs.url)
        surface.lanes = Lanes()
        self.addCleanup(surface.lanes.shutdown)
        hub = _Hub()
        sessions = FlowSessions(hub, _AudioRefs(), _Surfaces())
        jobs = Jobs(hub=_Hub(), settings=settings_for(self.root, shared_voices=self.shared), audio=AudioTokens())
        self.addCleanup(jobs.shutdown)

        def settled(response):
            if response["waiting"] is None:
                return response
            for _ in range(500):  # the list is read on a lane of its own
                if hub.events:
                    return hub.events[-1][1]
                time.sleep(0.02)
            self.fail("the shared voices were never listed")

        def option(ask, words):
            return next(item["id"] for item in ask["options"] if words in item["label"])
        response = settled(sessions.start(surface, "import_voice", {"voice_id": self.other, "take": None, "job": None},
                                          surface.version()))
        flow_id, ask = response["flow_id"], response["ask"]
        ask = sessions.answer(flow_id, ask["ask_id"], option(ask, "Dry contralto"))["ask"]
        self.assertNotIn(str(self.root), json.dumps(ask))
        ask = sessions.answer(flow_id, ask["ask_id"], option(ask, "all 3 clips"))["ask"]
        self.assertEqual(ask["kind"], "play")
        urls = jobs.audio_urls(ask["audio"])
        self.assertEqual(len(urls), 3)
        self.assertTrue(all(url.startswith("/api/audio/") for url in urls))
        played, kind = jobs.audio.get(urls[1].rsplit("/", 1)[1])
        self.assertEqual((played.parent.parent, kind), (self.shared, "audio/flac"))
        self.assertEqual(controller.player.started, [], "nothing plays on the server's computer")
        self.assertEqual(jobs.shown(f"Could not read {self.shared}/x"), "Could not read shared-voices/x")
        without = Jobs(hub=_Hub(), settings=settings_for(self.root), audio=AudioTokens())
        self.addCleanup(without.shutdown)
        self.assertEqual(without.audio_urls(ask["audio"]), [], "no other folder's audio is served")


class SharedScreenTests(SharedVoiceFixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    async def until(self, pilot, ready):
        for _ in range(200):
            await pilot.pause(0.02)
            if ready():
                return
        self.fail("the screen did not get there")

    async def test_the_terminal_publishes_in_one_book_and_imports_in_another(self):
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen, TextEditScreen
        for book, voice_id in ((self.first, self.voice), (self.second, self.other)):
            session = self.session(book)
            self.addCleanup(session.close)
            controller = CastController(session, FakePlayer(), describe_error=str)
            self.addCleanup(controller.close)
            app = CastApp(controller, title="Journey", startup=False)
            async with app.run_test(size=(160, 45)) as pilot:
                target = {"voice_id": voice_id, "take": None, "job": None}
                app._target = lambda target=target: target
                if book is self.first:
                    await pilot.press("S")
                    await self.until(pilot, lambda: isinstance(app.screen, TextEditScreen))
                    await pilot.press("ctrl+s")
                    await self.until(pilot, lambda: "Describe" in getattr(app.screen, "title_text", ""))
                    await pilot.press("ctrl+s")
                    await self.until(pilot, lambda: self.library.voices())
                    continue
                await pilot.press("I")
                await self.until(pilot, lambda: isinstance(app.screen, ChoiceScreen))
                await pilot.press("enter")
                await self.until(pilot, lambda: getattr(app.screen, "title_text", "") == self.name)
                with mock.patch.object(app, "playback") as playback:
                    await pilot.press("enter")
                    await self.until(pilot, lambda: playback.play.called)
                    self.assertEqual(len(playback.play.call_args.args[0]), 3)
                    await self.until(pilot, lambda: isinstance(app.screen, ChoiceScreen))
                    await pilot.press("space")
                    playback.stop.assert_called_once_with()
                    await pilot.press("down", "down", "down", "down", "enter")
                    await self.until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                    await pilot.press("y")
                    await self.until(pilot, lambda: not isinstance(app.screen, ConfirmScreen))
                    controller.jobs.wait_idle(20)
                self.assertEqual([job.error for job in controller.jobs.failures()], [])
                self.assertEqual(scripts(session.store.load(self.other)), SCRIPTS)
        self.assertEqual([voice["name"] for voice in self.library.voices()], [self.name])


class ConfigurationTests(unittest.TestCase):
    def test_the_folder_is_beside_the_configuration_file(self):
        from epub_tts_narrator.config import load_config as load_analyzer_config
        from epub_tts_narrator.renderer.config import load_config
        from epub_tts_narrator.web.settings import web_settings
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            path = root / "epub-tts-narrator.toml"
            for text, folder in (("", "shared-voices"), ('[voices]\nshared_directory = "our voices"\n', "our voices")):
                path.write_text(text, encoding="utf-8")
                config = load_config(path, require_verifier=False, require_engine=False)
                self.assertEqual(config["voices"]["shared_directory"], str(root / folder))
                self.assertEqual(web_settings(config, path).shared_voices, root / folder)
                load_analyzer_config(path)
            self.assertFalse((root / "shared-voices").exists(), "made only when a voice is published")


if __name__ == "__main__":
    unittest.main()
