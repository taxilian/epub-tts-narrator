"""Changed voices made with ZONOS3-Mini's dials or ZONOS3-Small's instruction (``zonos_voice``), with no model."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from epub_tts_narrator.renderer import zonos_voice
from epub_tts_narrator.renderer.workflow import DesignerUnavailable
from epub_tts_narrator.renderer.zonos_voice import MINI, SMALL, TuningDraft, make_tuning, valid_tuning
from test_renderer_voice_changes import FFMPEG, DerivedVoiceCastingTests as DerivedVoiceFixture


class TuningTests(unittest.TestCase):
    def test_a_tuning_holds_only_what_was_moved_and_reads_in_words(self):
        tuning = make_tuning({"age": 2.0, "husky": 1.5, "pitch": 0, "variation": 0.75, "accent_strength": 1.5})
        self.assertEqual(tuning, {"engine": MINI, "values": {"age": 2, "husky": 1.5}})
        self.assertEqual(zonos_voice.words(tuning), "2 older, 1.5 huskier")
        self.assertTrue(valid_tuning(tuning))
        self.assertEqual(zonos_voice.words(make_tuning({})), "no control moved")

    def test_a_wrong_setting_is_refused_by_name(self):
        for values, message in (({"age": 4}, "Age must be a number from -3 to 3"), ({"growl": 1}, "no control 'growl'"),
                                ({"age": True}, "Age must be"), ({"accent": "martian"}, "Accent must be one of"),
                                ({"accent": "mandarin", "accent_strength": 2}, "at most 1.5")):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, message):
                make_tuning(values)
        for wrong in (None, {}, {"engine": MINI}, {"engine": "other", "values": {}},
                      {"engine": MINI, "values": {"age": 0}}, {"engine": SMALL, "values": {}}):
            self.assertFalse(valid_tuning(wrong), wrong)

    def test_a_dial_with_one_direction_runs_both_ways_and_one_with_two_turns_each_up(self):
        self.assertEqual(zonos_voice.doses({"age": -2, "projection": -1.5}), {"identity.age": -2, "delivery.whisper": 1.5})
        self.assertEqual(zonos_voice.doses({"projection": 2}), {"delivery.loud": 2})
        self.assertEqual(zonos_voice.doses({"accent": "mandarin", "accent_strength": 1.5}),
                         {"mandarin.cmn": 1.5, "mandarin_hidden.cmn": 0.5})

    def test_each_model_is_asked_in_its_own_terms(self):
        mini = zonos_voice.request_for("Hello.", make_tuning({"age": 2}), 7)
        self.assertEqual((mini["controls"], mini["seed"]), ({"identity.age": 2}, 7))
        self.assertNotIn("steer_hold", mini, "the released steering file refuses it")
        self.assertNotIn("controls", zonos_voice.request_for("Hello.", make_tuning({}), 7))
        self.assertEqual(make_tuning({"instruction": "  Much   older.\n", "variation": 1.0}, SMALL)["values"],
                         {"instruction": "Much older.", "variation": 1})
        with self.assertRaisesRegex(ValueError, "Say how the voice should change"):
            make_tuning({"instruction": " "}, SMALL)

    def test_the_editor_starts_from_the_last_settings_and_steps_within_each_dials_range(self):
        draft = TuningDraft(make_tuning({"age": 2.5}), base="Mara", direction="older, frail")
        self.assertFalse(draft.changed)
        self.assertTrue(draft.step("age", 1))
        self.assertFalse(draft.step("age", 1), "3 is the end of the dial")
        self.assertIn("past the tested range", draft.value_text("age"))
        self.assertEqual(draft.refusal("accent_strength"), "Choose an accent first: the strength belongs to it")
        draft.set("accent", "welsh")
        draft.set("accent_strength", 2)
        draft.set("accent", "mandarin")
        self.assertEqual(draft.value("accent_strength"), 1.5, "Mandarin goes no further")
        self.assertEqual(draft.summary()[0], "Reads this voice's sample scripts in Mara's voice: 3 older (past the "
                                             "tested range), Mandarin accent 1.5.")
        self.assertIn("still directed: older, frail", draft.summary()[-1])
        draft.put_back("accent")
        self.assertEqual(draft.tuning["values"], {"age": 3})
        draft.reset()
        self.assertIn("same voice speaking again", draft.summary()[1])

    def test_every_dial_has_words_options_and_help(self):
        draft = TuningDraft()
        for field in draft.FIELDS:
            self.assertTrue(draft.LABELS[field] and draft.GROUPS[field] and draft.help_text(field), field)
            self.assertIn(draft.value(field), [value for value, _ in draft.options(field)], field)


class FakeMaker:
    """Says each clip as playable speech the fixture recognizer knows; records what it was asked."""

    made = []
    wrong = ()

    unavailable = None

    def __init__(self, config, clips, tuning, *, notify=None):
        self.clips, self.tuning = clips, tuning
        self.identity = {"engine": tuning["engine"], "model": "stand-in"}
        self.said, self.closed = [], False

    def check(self):
        if FakeMaker.unavailable:
            raise DesignerUnavailable(FakeMaker.unavailable)
        if self.clips:
            FakeMaker.made.append(self)   # else only asked whether it can be used, before anything is changed

    def release_model(self):
        self.closed = True

    def speak_clip(self, prompt, text, output, *, seed, first=None):
        self.said.append(text)
        FakeMaker.engine.synthesize(text, FakeMaker.voice, output, seed=seed)
        return {**self.identity, "description_applied": True, "seed": seed}


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class TunedVoiceCastingTests(unittest.TestCase):
    def setUp(self):
        DerivedVoiceFixture.setUp(self)
        FakeMaker.made, FakeMaker.unavailable = [], None
        FakeMaker.engine = self.engine
        patcher = patch.object(zonos_voice, "Maker", FakeMaker)
        patcher.start()
        self.addCleanup(patcher.stop)

    session = DerivedVoiceFixture.session

    def ready(self):
        session = self.session()
        self.base = FakeMaker.voice = session.ensure_ready("voice_mara")
        return session

    @staticmethod
    def row(session, voice_id="voice_mara_young"):
        return next(row for row in session.rows() if row["voice_id"] == voice_id)

    def test_its_own_script_is_read_in_the_main_voice_and_becomes_the_changed_voices_recording(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        session = self.ready()
        tuning = make_tuning({"age": -2, "pitch": 1})
        session.update_prompt("voice_mara_young", tuning=tuning)
        young = session.regenerate("voice_mara_young")
        maker, = FakeMaker.made
        self.assertTrue(maker.closed)
        shown = [clip["text"] for clip in session.next_scripts("voice_mara_young")["clips"]]
        self.assertEqual((maker.said, scripts(young)), (shown, shown), "the scripts cast shows for it")
        made = young["creation"]
        self.assertEqual((made["method"], made["derived_from"]["tuning"]), ("tuned_clips", tuning))
        self.assertEqual(made["designer"], maker.identity)
        self.assertEqual([clip["text"] for clip in maker.clips], scripts(self.base), "it hears them with their words")
        row = self.row(session)
        self.assertEqual((row["tuning"], row["last_tunings"]), (tuning, {MINI: tuning}))
        self.assertFalse(row["pitch_stale"], "its pitch is one of the dials")
        self.assertFalse(row["clone_stale"])
        # Its lines are directed as before, whichever way its recording was made.
        self.assertEqual(made["derived_from"]["instruction"], "a small girl, high and light")

    def test_effects_shifts_the_recording_zonos3_made_on_top_of_its_own_pitch(self):
        from epub_tts_narrator.renderer.cast_tui_model import EffectsDraft
        from shared_fixtures import pcm_hash

        def transform(source, target, semitones, median=None):  # the real one is tested in test_voice_pitch
            import wave
            with wave.open(str(source)) as audio:
                settings, frames = audio.getparams(), audio.readframes(audio.getnframes())
            with wave.open(str(target), "wb") as audio:
                audio.setparams(settings)
                audio.writeframes(frames[:-200])
            self.transcripts[pcm_hash(target)] = (self.transcripts.get(pcm_hash(source))
                                                  or list(self.transcripts.values())[-1])
        session, voice_id = self.ready(), "voice_mara_young"
        self.assertFalse(EffectsDraft(self.row(session)).pitch_changed)
        tuning = make_tuning({"age": -2, "pitch": 1})
        session.update_prompt(voice_id, tuning=tuning)
        made = session.regenerate(voice_id)
        draft = EffectsDraft(self.row(session))
        self.assertEqual((draft.pitch_reason, draft.pitch, draft.recloned), (None, 0, False))
        with patch("epub_tts_narrator.renderer.pitch_shift._transform", transform):
            session.shift_pitch(voice_id, -3)
        shifted = session.store.load(voice_id)
        self.assertEqual(shifted["creation"]["pitch_shift"]["source"]["asset_hash"], made["asset_hash"])
        row = self.row(session)
        self.assertEqual((row["recording_pitch"], row["tuning"]), (-3, tuning), "g still makes it with its own settings")
        self.assertEqual((row["clone_stale"], row["pitch_stale"]), (False, False))
        self.assertEqual(EffectsDraft(row).pitch, -3)
        session.shift_pitch(voice_id, 0)
        self.assertEqual(session.store.load(voice_id)["asset_hash"], made["asset_hash"])

    def test_a_drama_3_clones_pitch_is_never_shifted_in_its_recording(self):
        session = self.ready()
        session.regenerate("voice_mara_young")
        with self.assertRaisesRegex(ValueError, "cloned from another voice"):
            session.shift_pitch("voice_mara_young", -3)

    def several_clips(self, session):
        """Mara's recording as three clip files, each with its own script."""
        from epub_tts_narrator.renderer import reference_parts
        first = reference_parts.clips(self.base)[0]
        texts = [first["reference_text"], "The gate was open again.", "Nobody had come down the road."]
        folder = self.root / "mara-clips"
        folder.mkdir()
        recording = []
        for index, text in enumerate(texts):
            path = folder / f"mara-clip-{index + 1}.wav"
            self.engine.synthesize(text, self.base, path, seed=100 + index)
            recording.append({"audio": path, "text": text})
        self.base = session.store.publish_candidate(
            "voice_mara", self.base["profile"], recording, None, self.base["created_with"],
            self.base["verification"], {"method": "fixture"}, candidate_id="c" * 32)
        session.store.select_candidate("voice_mara", "c" * 32)
        return texts

    def test_a_changed_voice_reads_its_own_scripts_never_its_main_voices(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        own = ["I was only small when they shut the gate.", "Is anybody there?", "I counted every step home."]
        for engine, values in ((MINI, {"age": -2}), (SMALL, {"instruction": "A small girl."})):
            with self.subTest(engine=engine):
                if engine == MINI:
                    session = self.ready()
                    heard = self.several_clips(session)
                    draft = session._draft("voice_mara_young", None)
                    session._save_draft("voice_mara_young", {
                        **draft, "reference_text": own[0], "sample_source": {"kind": "user"}, "extra_scripts": own[1:]})
                session.update_prompt("voice_mara_young", tuning=make_tuning(values, engine))
                self.assertEqual([clip["text"] for clip in session.next_scripts("voice_mara_young")["clips"]], own)
                young = session.regenerate("voice_mara_young")
                maker = FakeMaker.made[-1]
                self.assertEqual((maker.said, scripts(young)), (own, own))
                self.assertEqual([clip["text"] for clip in maker.clips], heard, "it hears the main voice's")
                self.assertEqual(young["creation"]["requested_reference_text"], own[0])
                self.assertEqual(young["creation"]["sample_source"], {"kind": "user"})
                self.assertEqual(session._draft("voice_mara_young", young)["reference_text"], own[0])

    def test_a_changed_voice_with_no_script_of_its_own_reads_all_its_main_voices(self):
        from epub_tts_narrator.renderer.reference_parts import clip_count, scripts
        for engine, values in ((MINI, {"age": -2}), (SMALL, {"instruction": "A small girl."})):
            with self.subTest(engine=engine):
                if engine == MINI:
                    session = self.ready()
                    texts = self.several_clips(session)
                session.update_prompt("voice_mara_young", tuning=make_tuning(values, engine))
                young = session.regenerate("voice_mara_young")
                self.assertEqual((clip_count(young), scripts(young)), (3, texts))
                self.assertEqual(len(FakeMaker.made[-1].clips), 3)
                self.assertEqual(self.row(session)["base_clips"], 3)

    def test_a_voices_own_take_is_changed_with_either_model_clip_by_clip_and_only_joins_its_takes(self):
        from epub_tts_narrator.renderer.cast_tui_model import candidate_rows
        from epub_tts_narrator.renderer.reference_parts import recording_sha256, scripts
        session = self.ready()
        texts = self.several_clips(session)
        draft = session._draft("voice_mara", session.store.load("voice_mara"))
        for engine, values, words in ((MINI, {"age": 2}, "ZONOS3-Mini: 2 older"),
                                      (SMALL, {"instruction": "Much older."}, "ZONOS3-Small: “Much older.”")):
            with self.subTest(engine=engine):
                tuning = make_tuning(values, engine)
                take = session.modify_take("voice_mara", "c" * 32, instruction="speaking naturally", tuning=tuning)
                maker = FakeMaker.made[-1]
                self.assertEqual((maker.said, [clip["text"] for clip in maker.clips], scripts(take)), (texts,) * 3)
                made = take["creation"]
                self.assertEqual((made["modified_from"]["candidate_id"], made["modified_from"]["tuning"],
                                  made["modified_from"]["reference_sha256"]),
                                 ("c" * 32, tuning, recording_sha256(self.base)))
                self.assertNotIn("derived_from", made)
                self.assertEqual(session.store.load("voice_mara")["candidate_id"], "c" * 32)
                self.assertIn(words, candidate_rows(self.row(session, "voice_mara"))[-1]["designer"])
        self.assertEqual(session._draft("voice_mara", session.store.load("voice_mara")), draft)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            session.modify_take("voice_mara", "d" * 32, instruction="older")

    def test_a_changed_main_voice_makes_a_tuned_voice_stale_too(self):
        session = self.ready()
        session.update_prompt("voice_mara_young", tuning=make_tuning({"age": -2}))
        session.regenerate("voice_mara_young")
        session.regenerate("voice_mara")
        self.assertTrue(self.row(session)["clone_stale"])

    def test_trying_again_makes_another_take_and_each_models_last_settings_are_kept(self):
        session = self.ready()
        mini, small = make_tuning({"age": -2}), make_tuning({"instruction": "A small girl."}, SMALL)
        takes = []
        for tuning in (mini, mini, small):
            session.update_prompt("voice_mara_young", tuning=tuning)
            takes.append(session.regenerate("voice_mara_young")["candidate_id"])
        self.assertEqual(len(set(takes)), 3, "the same settings again are another try")
        self.assertLessEqual(set(takes), {take["candidate_id"] for take in self.row(session)["candidates"]})
        self.assertEqual(self.row(session)["last_tunings"], {MINI: mini, SMALL: small})
        # Back to a Drama 3 clone.
        session.update_prompt("voice_mara_young", tuning="")
        young = session.regenerate("voice_mara_young")
        self.assertEqual(young["creation"]["method"], "derived_clone")
        self.assertIsNone(self.row(session)["tuning"])
        self.assertEqual(self.row(session)["last_tunings"], {MINI: mini, SMALL: small})

    def test_a_take_that_says_other_words_is_never_the_voice(self):
        from epub_tts_narrator.renderer.workflow import SpeechVerificationFailed
        session = self.ready()
        session.update_prompt("voice_mara_young", tuning=make_tuning({"age": -2}))
        self.verifier.wrong = True
        with self.assertRaises(SpeechVerificationFailed):
            session.regenerate("voice_mara_young")
        self.assertIsNone(self.row(session)["selected"])

    def test_only_a_changed_voice_can_be_tuned_and_a_missing_model_is_said(self):
        session = self.ready()
        with self.assertRaisesRegex(ValueError, "Only a changed voice"):
            session.update_prompt("voice_mara", tuning=make_tuning({"age": 2}))
        session.update_prompt("voice_mara_young", tuning=make_tuning({"age": 2}))
        kept = session.store.load("voice_mara_young")
        FakeMaker.unavailable = "ZONOS3-Mini is not installed on this Mac"
        for make in (session.regenerate, lambda voice_id: session.begin_regeneration([voice_id])):
            with self.assertRaisesRegex(DesignerUnavailable, "ZONOS3-Mini is not installed"):
                make("voice_mara_young")
        self.assertEqual(session.store.load("voice_mara_young"), kept)
        self.assertIsNone(session.store.regeneration_status("voice_mara_young"), "nothing was cleared for it")
        self.assertEqual(FakeMaker.made, [])

    def test_a_saved_draft_of_an_unknown_shape_is_refused(self):
        session = self.ready()
        session.update_prompt("voice_mara_young", tuning=make_tuning({"age": 2}))
        path = next(path for path in (session.store.directory / "casting-drafts").glob("*.json")
                    if "tuning" in json.loads(path.read_text()))
        record = json.loads(path.read_text())
        broken = deepcopy(record)
        broken["tuning"]["values"]["age"] = 99
        path.write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError, "tuning"):
            session._draft("voice_mara_young", None)


if __name__ == "__main__":
    unittest.main()
