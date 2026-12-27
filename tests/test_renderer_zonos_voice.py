"""Changed voices made with ZONOS3-Mini's dials or ZONOS3-Small's instruction (``zonos_voice``), with no model."""

from array import array
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from epub_tts_narrator.renderer import auto_serve, zonos_voice
from epub_tts_narrator.renderer.engines import EngineError
from epub_tts_narrator.renderer.workflow import RenderBlocked
from epub_tts_narrator.renderer.zonos_voice import MINI, SMALL, TuningDraft, make_tuning, valid_tuning
from test_renderer_voice_changes import FFMPEG, DerivedVoiceCastingTests as DerivedVoiceFixture

FAKE_PYTHON = """#!{python}
import json, sys, wave
job = json.loads(sys.stdin.readline())
log = open({log!r}, "a")
log.write(json.dumps(job) + "\\n"); log.flush()
if {mode!r} == "no-load":
    print(json.dumps({{"ok": False, "error": "MemoryError: too little"}}), flush=True); sys.exit(1)
print(json.dumps({{"ok": True}}), flush=True)
for line in sys.stdin:
    asked = json.loads(line)
    log.write(json.dumps(asked) + "\\n"); log.flush()
    if {mode!r} == "dies":
        sys.exit(3)
    with wave.open(asked["output"], "wb") as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(44100); out.writeframes(b"\\0\\0" * 441)
    print(json.dumps({{"ok": True, "duration_seconds": 0.01, "sample_rate": 44100}}), flush=True)
"""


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
        small = make_tuning({"instruction": "  Much   older.\n", "variation": 1.0}, SMALL)
        self.assertEqual(zonos_voice.request_for("Hello.", small, 7),
                         {"text": "Hello.", "instruct": "Much older.", "seed": 7, "temperature": 1})
        with self.assertRaisesRegex(ValueError, "Say how the voice should change"):
            make_tuning({"instruction": " "}, SMALL)

    def test_the_editor_starts_from_the_last_settings_and_steps_within_each_dials_range(self):
        draft = TuningDraft(make_tuning({"age": 2.5}), base="Mara", clips=3, direction="older, frail")
        self.assertFalse(draft.changed)
        self.assertTrue(draft.step("age", 1))
        self.assertFalse(draft.step("age", 1), "3 is the end of the dial")
        self.assertIn("past the tested range", draft.value_text("age"))
        self.assertEqual(draft.refusal("accent_strength"), "Choose an accent first: the strength belongs to it")
        draft.set("accent", "welsh")
        draft.set("accent_strength", 2)
        draft.set("accent", "mandarin")
        self.assertEqual(draft.value("accent_strength"), 1.5, "Mandarin goes no further")
        self.assertEqual(draft.summary()[0], "Mara's 3 clips are said again, the same words: 3 older (past the tested "
                                             "range), Mandarin accent 1.5.")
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


class MachineTests(unittest.TestCase):
    """Two speech models at once have crashed the Mac: nothing starts beside another one."""

    LISTING = "\n".join((
        "  11 /venv/bin/python3.12 -m epub_tts_narrator.renderer render Book",
        "  12 /venv/bin/python -m epub_tts_narrator.renderer cast Book",
        "  13 /bin/zsh -c python -m epub_tts_narrator.renderer render Book",
        "  14 /models/env/bin/python -I /app/zonos_worker.py",
        "  15 /venv/bin/python -m epub_tts_narrator.renderer serve --port 1"))

    def test_only_programs_that_hold_a_model_are_named(self):
        self.assertEqual(zonos_voice.model_programs(self.LISTING, {15}), ["render (pid 11)", "zonos_worker (pid 14)"])

    def free(self, status, programs=()):
        with patch.object(auto_serve, "server_status", return_value=status), \
                patch.object(auto_serve, "stop_server") as stop, \
                patch("epub_tts_narrator.renderer.served_design.uses_served_engine", return_value=True):
            try:
                zonos_voice.free_the_mac({}, programs=lambda: list(programs))
            finally:
                self.stopped = stop.called

    def test_an_idle_server_this_program_started_is_stopped_and_nothing_else(self):
        self.free({"state": "ready", "spawned": True, "health": {"idle_seconds": 61}})
        self.assertTrue(self.stopped)
        self.free({"state": "absent"})
        self.assertFalse(self.stopped)
        with self.assertRaisesRegex(EngineError, "still loading"):
            self.free({"state": "loading"})
        with self.assertRaisesRegex(EngineError, r"serve \(pid 9\)"):
            self.free({"state": "ready", "spawned": False}, ["serve (pid 9)"])
        self.assertFalse(self.stopped, "a server a person started is theirs")

    def test_a_server_another_program_may_be_using_is_not_stopped(self):
        idle = {"state": "ready", "spawned": True, "health": {"idle_seconds": 300}}
        with self.assertRaisesRegex(EngineError, r"render \(pid 11\)"):
            self.free(idle, ["render (pid 11)", "serve (pid 15)"])
        self.assertFalse(self.stopped, "a render between two requests keeps its server")
        for health in ({"idle_seconds": 5}, {}):
            with self.subTest(health=health), self.assertRaisesRegex(EngineError, "try again in a minute"):
                self.free({**idle, "health": health})
            self.assertFalse(self.stopped)

    def test_a_working_server_is_left_alone_and_the_voice_is_not_made(self):
        with patch.object(auto_serve, "server_status",
                          return_value={"state": "ready", "spawned": True, "health": {"idle_seconds": 61}}), \
                patch.object(auto_serve, "stop_server", side_effect=auto_serve.AutoServeError("It is working")), \
                patch("epub_tts_narrator.renderer.served_design.uses_served_engine", return_value=True), \
                self.assertRaisesRegex(EngineError, "It is working.*not made"):
            zonos_voice.free_the_mac({}, programs=list)


class MakerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config = {MINI: {"directory": str(self.root / "mini")},
                       SMALL: {"directory": str(self.root / "small"), "environment": str(self.root / "small-env")}}

    def install(self, mode="works", engine=MINI):
        self.log = self.root / "asked.jsonl"
        home = self.root / ("mini/env" if engine == MINI else "small-env") / "bin"
        home.mkdir(parents=True)
        (home / "python").write_text(FAKE_PYTHON.format(python=sys.executable, log=str(self.log), mode=mode))
        (home / "python").chmod(0o755)

    def asked(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_a_model_is_missing_until_its_files_and_its_python_are_there(self):
        self.assertIn("setup_zonos3_mini.py", zonos_voice.missing(self.config))
        self.assertIn("40 GB", zonos_voice.missing(self.config, SMALL))
        self.install()
        self.assertIsNotNone(zonos_voice.missing(self.config))
        for name in zonos_voice.MODEL_FILES:
            path = self.root / "mini" / "models" / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"x")
        self.assertIsNone(zonos_voice.missing(self.config))

    def test_the_model_is_loaded_once_for_every_clip(self):
        self.install()
        with zonos_voice.Maker(self.config, ["/a.flac", "/b.flac"], make_tuning({"age": 2})) as maker:
            for seed in (1, 2):
                made = maker.speak_clip(None, "Hello.", self.root / f"clip-{seed}.wav", seed=seed)
            with self.assertRaisesRegex(EngineError, "already exists"):
                maker.speak_clip(None, "Hello.", self.root / "clip-1.wav", seed=1)
            process = maker._process
        self.assertIsNotNone(process.poll(), "its memory is free again")
        job, *clips = self.asked()
        self.assertEqual((job["engine"], job["clips"]), (MINI, ["/a.flac", "/b.flac"]))
        self.assertEqual([clip["request"]["seed"] for clip in clips], [1, 2])
        self.assertEqual((made["engine"], made["seed"], made["description_applied"]), (MINI, 2, True))

    def test_a_model_that_cannot_load_or_dies_says_so(self):
        self.install("no-load", SMALL)
        with self.assertRaisesRegex(EngineError, "ZONOS3-Small could not be loaded: MemoryError"), \
                zonos_voice.Maker(self.config, ["/a.flac"], make_tuning({"instruction": "Older."}, SMALL)):
            self.fail("it did not load")
        self.install("dies")
        with zonos_voice.Maker(self.config, ["/a.flac"], make_tuning({})) as maker, \
                self.assertRaisesRegex(EngineError, r"could not say the clip: its process ended \(code 3\)"):
            maker.speak_clip(None, "Hello.", self.root / "x.wav", seed=1)

    def test_small_hears_the_longest_recording_and_mini_every_one(self):
        self.assertEqual(zonos_voice.heard_clips(SMALL, ["a", "b", "c"], [3, 9, 5]), ["b"])
        self.assertEqual(zonos_voice.heard_clips(MINI, ["a", "b"], [3, 9]), ["a", "b"])


class WorkerTests(unittest.TestCase):
    """The script the model's own Python runs, with a stand-in for the model."""

    def setUp(self):
        path = Path(zonos_voice.__file__).with_name("zonos_worker.py")
        spec = importlib.util.spec_from_file_location("zonos_worker_under_test", path)
        self.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.worker)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_worker(self, *lines, say):
        class Model:
            def __init__(self, job):
                self.job = job

            def say(self, request):
                return say(request)

            def close(self):
                pass
        answers = io.StringIO()
        with patch.object(self.worker, "Mini", Model), patch.object(sys, "stdout", answers), \
                patch.object(sys, "stderr", io.StringIO()), \
                patch.object(sys, "stdin", io.StringIO("".join(json.dumps(line) + "\n" for line in lines))):
            self.worker.main()
        return [json.loads(line) for line in answers.getvalue().splitlines()]

    def test_a_failed_clip_never_repeats_its_words_and_the_next_one_is_still_said(self):
        def say(request):
            if request["text"] == "DO NOT ECHO":
                print("a library prints DO NOT ECHO")
                raise RuntimeError("cannot say DO NOT ECHO")
            return [0.0, 0.5, 2.0], 44100
        clips = [{"request": {"text": text}, "output": str(self.root / f"{index}.wav")}
                 for index, text in enumerate(("DO NOT ECHO", "Hello."))]
        loaded, failed, said = self.run_worker({"engine": MINI, "model": "m", "clips": []}, *clips, say=say)
        self.assertEqual(loaded, {"ok": True})
        self.assertEqual(failed, {"ok": False, "error": "RuntimeError: cannot say …"})
        self.assertTrue(said["ok"])
        with wave.open(str(self.root / "1.wav")) as audio:
            samples = array("h", audio.readframes(3))
        self.assertEqual(list(samples), [0, 16384, 32767], "loud samples are held at the top, never wrapped")

    def test_several_clips_make_one_voice_at_their_usual_length(self):
        import numpy as np
        voice = self.worker.mean_embedding([np.array([4.0, 0.0]), np.array([0.0, 2.0])])
        self.assertAlmostEqual(float(np.linalg.norm(voice)), 3.0, places=5)
        self.assertAlmostEqual(float(voice[0]), float(voice[1]), places=5)


class SetupTests(unittest.TestCase):
    def test_a_file_that_is_not_the_pinned_one_is_never_kept(self):
        import hashlib
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        self.addCleanup(sys.path.pop, 0)
        import setup_zonos3_mini as setup
        self.assertEqual(set(setup.SHA256), set(zonos_voice.MODEL_FILES), "it installs what cast looks for")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "steer.gguf").write_bytes(b"other bytes")
        target = root / "models-steer.gguf"
        with patch("builtins.print"), self.assertRaisesRegex(SystemExit, "not the expected file"):
            setup.model_file("steer.gguf", target, root)
        self.assertEqual([path.name for path in root.iterdir()], ["steer.gguf"])
        with patch("builtins.print"), \
                patch.dict(setup.SHA256, {"steer.gguf": hashlib.sha256(b"other bytes").hexdigest()}):
            setup.model_file("steer.gguf", target, root)
        self.assertEqual(target.read_bytes(), b"other bytes")


class FakeMaker:
    """Says each clip as playable speech the fixture recognizer knows; records what it was asked."""

    made = []
    wrong = ()

    def __init__(self, config, clips, tuning):
        self.clips, self.tuning = clips, tuning
        self.identity = zonos_voice.identity(tuning["engine"])
        self.said = []
        FakeMaker.made.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        self.closed = True

    def speak_clip(self, prompt, text, output, *, seed, first=None):
        self.said.append(text)
        FakeMaker.engine.synthesize(text, FakeMaker.voice, output, seed=seed)
        return {**self.identity, "description_applied": True, "seed": seed}


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class TunedVoiceCastingTests(unittest.TestCase):
    def setUp(self):
        DerivedVoiceFixture.setUp(self)
        FakeMaker.made = []
        FakeMaker.engine = self.engine
        self.freed = []
        for target, value in (("Maker", FakeMaker), ("missing", lambda config, engine=MINI: None),
                              ("free_the_mac", lambda config, notify=None: self.freed.append(True))):
            patcher = patch.object(zonos_voice, target, value)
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

    def test_the_main_voices_clips_are_said_again_and_become_the_changed_voices_recording(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        session = self.ready()
        tuning = make_tuning({"age": -2, "pitch": 1})
        session.update_prompt("voice_mara_young", tuning=tuning)
        young = session.regenerate("voice_mara_young")
        maker, = FakeMaker.made
        self.assertEqual(self.freed, [True], "no other model is loaded beside it")
        self.assertTrue(maker.closed)
        self.assertEqual(maker.said, scripts(self.base))
        self.assertEqual(scripts(young), scripts(self.base), "the same words, clip by clip")
        made = young["creation"]
        self.assertEqual((made["method"], made["derived_from"]["tuning"]), ("tuned_clips", tuning))
        self.assertEqual(made["designer"], zonos_voice.identity(MINI))
        row = self.row(session)
        self.assertEqual((row["tuning"], row["last_tunings"]), (tuning, {MINI: tuning}))
        self.assertFalse(row["pitch_stale"], "its pitch is one of the dials")
        self.assertFalse(row["clone_stale"])
        # Its lines are directed as before, whichever way its recording was made.
        self.assertEqual(made["derived_from"]["instruction"], "a small girl, high and light")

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

    def test_a_main_voice_of_three_clips_gives_a_changed_voice_of_three(self):
        from epub_tts_narrator.renderer.reference_parts import clip_count, scripts
        for engine, values, hears in ((MINI, {"age": -2}, 3), (SMALL, {"instruction": "A small girl."}, 1)):
            with self.subTest(engine=engine):
                if engine == MINI:
                    session = self.ready()
                    texts = self.several_clips(session)
                session.update_prompt("voice_mara_young", tuning=make_tuning(values, engine))
                young = session.regenerate("voice_mara_young")
                self.assertEqual((clip_count(young), scripts(young)), (3, texts))
                self.assertEqual(len(FakeMaker.made[-1].clips), hears)
                self.assertEqual(self.row(session)["base_clips"], 3)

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
        with patch.object(zonos_voice, "missing", lambda config, engine=MINI: "it is not installed"):
            self.assertEqual(self.row(session)["tuning_missing"],
                             {MINI: "it is not installed", SMALL: "it is not installed"})
            with self.assertRaisesRegex(RenderBlocked, "ZONOS3-Mini cannot make this voice: it is not installed"):
                session.regenerate("voice_mara_young")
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
