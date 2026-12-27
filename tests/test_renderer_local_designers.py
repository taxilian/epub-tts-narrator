"""Voice designers that run on this Mac: their process, the one-model rule, installing, and casting with them.

The worker process, the lock and casting are real; only the model is a stand-in (``fake_voice_designer``).
"""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from audition_fixtures import give_lines, prepare_bundle
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer import local_designer_models, local_designers, speech_memory
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.common import read_json
from epub_tts_narrator.renderer.config import DEFAULTS, load_config, resolve_voice_design, select_voice_designer
from epub_tts_narrator.renderer.engines import EngineError
from epub_tts_narrator.renderer.interrupts import scoped_stop_condition
from epub_tts_narrator.renderer.local_designers import CHANGERS, SPECS, LocalDesigner, Part
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.reference_parts import clips as voice_clips
from epub_tts_narrator.renderer.stored_audio import audio_present
from epub_tts_narrator.renderer.voice_design import create_designer
from epub_tts_narrator.renderer.workflow import DesignerUnavailable
import local_server_guard  # noqa: F401 - gives these tests a speech-model lock of their own
from shared_fixtures import pcm_hash
from test_renderer_voice_design_integration import EXAMPLE, FFMPEG, FFPROBE, ReferenceDesigner, TranscriptVerifier

ROOT = Path(__file__).resolve().parents[1]


def alive(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


class FakeModel(unittest.TestCase):
    """Every designer's model replaced by the stand-in, installed in a temporary folder."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.checkpoint = self.root / "model"
        self.checkpoint.mkdir()
        (self.checkpoint / "config.json").write_text("{}")
        part = Part("checkpoint", "example/voice-designer", "abc123", "model", ("config.json",), "1 GB")
        fakes = [{name: replace(spec, parts=(part,), modules=(), needs_gb=0.1, setup=None,
                                runner="tests.fake_voice_designer:Fake") for name, spec in models.items()}
                 for models in (SPECS, CHANGERS)]
        for patcher in (patch.dict(SPECS, fakes[0]), patch.dict(CHANGERS, fakes[1]), patch.object(speech_memory, "_server", return_value=None),
                        patch.object(speech_memory, "available_memory_gb", return_value=100.0)):
            patcher.start()
            self.addCleanup(patcher.stop)

    @property
    def settings(self):
        return {"checkpoint": str(self.checkpoint), "python": sys.executable}

    def designer(self, name="qwen3", **options):
        designer = LocalDesigner(name, self.settings, **options)
        self.addCleanup(designer.close)
        return designer

    def calls(self):
        path = self.checkpoint / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class LocalDesignerProcessTests(FakeModel):
    def test_a_voice_and_its_other_clips_come_from_one_process_which_then_ends(self):
        designer = self.designer()
        first, second = self.root / "first-clip.wav", self.root / "second-clip.wav"
        metadata = designer.create_voice("A warm, low voice.", "The lantern was lit.", first, seed=7)
        self.assertTrue(metadata["description_applied"])
        self.assertEqual((metadata["sample_rate"], metadata["sample_count"], metadata["seed"]), (24000, 24000, 7))
        self.assertTrue(first.is_file())
        more = designer.speak_clip("A warm, low voice.", "She walked home.", second, seed=8,
                                   first={**metadata, "audio": str(first), "text": "The lantern was lit."})
        self.assertTrue(more["description_applied"])
        self.assertTrue(second.is_file())
        made, continued = self.calls()
        self.assertEqual((made["op"], continued["op"]), ("design", "continue"))
        self.assertEqual(continued["first_text"], "The lantern was lit.")
        self.assertTrue(continued["first_audio_present"])
        self.assertEqual(made["pid"], continued["pid"])
        designer.release_model()
        self.assertFalse(alive(made["pid"]), "its memory is given back")
        designer.create_voice("Another voice.", "Good evening.", self.root / "third.wav", seed=9)
        self.assertNotEqual(self.calls()[-1]["pid"], made["pid"])
        self.assertEqual([path.name for path in self.root.iterdir() if path.name.startswith(".")], [])

    def test_only_one_speech_model_is_ever_loaded(self):
        designer = self.designer()
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        with self.assertRaisesRegex(speech_memory.ModelInUse, "Qwen3-TTS is making a voice"):
            speech_memory.hold_for_drama3(lambda _: None, wait=0)
        other = self.designer("moss")
        with self.assertRaisesRegex(DesignerUnavailable, "MOSS-VoiceGenerator was not started: Qwen3-TTS is making"):
            other.create_voice("A voice.", "Two.", self.root / "two.wav", seed=1)
        self.assertEqual(len(self.calls()), 1)
        designer.release_model()

        drama3 = speech_memory.hold_for_drama3()
        with self.assertRaisesRegex(DesignerUnavailable, "Drama 3 is loaded by another command"):
            other.check()
        with self.assertRaisesRegex(DesignerUnavailable, "only one speech model"):
            other.create_voice("A voice.", "Two.", self.root / "two.wav", seed=1)
        self.assertEqual(len(self.calls()), 1)
        drama3.release()
        other.check()
        other.create_voice("A voice.", "Two.", self.root / "two.wav", seed=1)

    def test_drama_3_waits_for_the_voice_being_made(self):
        designer, held = self.designer(), []
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        with patch.object(speech_memory, "POLL_SECONDS", 0.02):
            told = []
            waiting = threading.Thread(target=lambda: held.append(speech_memory.hold_for_drama3(told.append, wait=20)))
            waiting.start()
            time.sleep(0.2)
            self.assertEqual(held, [])
            designer.release_model()
            waiting.join(10)
        self.assertEqual(len(held), 1)
        held[0].release()
        self.assertIn("Qwen3-TTS is making a voice", told[0])

    def test_too_little_free_memory_refuses_before_loading(self):
        with patch.object(speech_memory, "available_memory_gb", return_value=3.0):
            with self.assertRaisesRegex(DesignerUnavailable, "this machine has 3 GB free"):
                self.designer().create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        self.assertEqual(self.calls(), [])

    def test_a_failed_recording_leaves_no_file_and_the_next_take_works(self):
        designer = self.designer()
        for text, words in (("It FAILS.", "length limit"), ("SILENT.", "empty or malformed audio"),
                            ("It HUMS.", "a hum under the whole voice")):
            with self.subTest(text=text), self.assertRaisesRegex(EngineError, words):
                designer.create_voice("A voice.", text, self.root / "take.wav", seed=1)
            self.assertFalse((self.root / "take.wav").exists())
        designer.create_voice("A voice.", "Good.", self.root / "take.wav", seed=2)
        self.assertEqual(len({call["pid"] for call in self.calls()}), 1, "one bad take does not reload the model")

    def test_an_error_never_repeats_the_words_it_was_to_say(self):
        with patch.dict(CHANGERS, {"zonos3_mini": replace(CHANGERS["zonos3_mini"],
                                                          runner="tests.fake_voice_designer:Quoting")}):
            with self.assertRaisesRegex(EngineError, "cannot say …$"):
                self.designer("zonos3_mini").change({"engine": "zonos3_mini", "values": {}}, [], "DO NOT ECHO",
                                                    self.root / "clip.wav", seed=1)

    def test_a_very_quiet_recording_is_raised_to_the_level_of_an_ordinary_one(self):
        import numpy as np
        import soundfile as sf
        designer = self.designer()
        peaks = {}
        for text in ("Good.", "It WHISPERS."):
            path = self.root / f"{len(peaks)}-take.wav"
            designer.create_voice("A voice.", text, path, seed=1)
            peaks[text] = float(np.abs(sf.read(path)[0]).max())
        self.assertAlmostEqual(peaks["Good."], 0.12, places=2)  # loud enough: kept as the model made it
        self.assertAlmostEqual(peaks["It WHISPERS."], 0.0892, places=2)  # a -24 dBFS sine

    def test_a_model_that_ends_is_reported_and_started_again(self):
        designer = self.designer()
        with self.assertRaisesRegex(EngineError, "Qwen3-TTS ended before it could make the recording"):
            designer.create_voice("A voice.", "It ENDS.", self.root / "take.wav", seed=1)
        designer.create_voice("A voice.", "Good.", self.root / "take.wav", seed=2)
        self.assertEqual(len({call["pid"] for call in self.calls()}), 2)

    def test_a_model_that_cannot_load_says_why_and_leaves_nothing_loaded(self):
        (self.checkpoint / "load-fails").touch()
        with self.assertRaisesRegex(EngineError, "could not load: ValueError: these weights"):
            self.designer().create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        speech_memory.hold_for_designer("Another").release()

    def test_stopping_the_program_ends_the_model_at_once(self):
        class Stopped(Exception):
            pass
        started = time.monotonic()
        with scoped_stop_condition(lambda: len(self.calls()) == 1, Stopped), self.assertRaises(Stopped):
            self.designer().create_voice("A voice.", "It HANGS.", self.root / "one.wav", seed=1)
        self.assertLess(time.monotonic() - started, 30)
        self.assertFalse(alive(self.calls()[0]["pid"]))
        speech_memory.hold_for_designer("Another").release()

    def test_the_model_ends_when_the_program_that_started_it_is_killed(self):
        script = textwrap.dedent(f"""
            import json, os, subprocess, sys, time
            process = subprocess.Popen([sys.executable, "-m", "epub_tts_narrator.renderer.local_designer_worker"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
            for message in ({{"runner": "tests.fake_voice_designer:Fake", "settings": {{"checkpoint": {str(self.checkpoint)!r}}}}},
                            {{"op": "design", "description": "A voice.", "text": "It HANGS.", "seed": 1, "output": "x"}}):
                process.stdin.write(json.dumps(message) + "\\n")
            process.stdin.flush()
            while not os.path.exists({str(self.checkpoint / "calls.jsonl")!r}):
                time.sleep(0.05)
            os._exit(0)
        """)
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                       timeout=60, stderr=subprocess.DEVNULL)
        pid, deadline = self.calls()[0]["pid"], time.monotonic() + 10
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(alive(pid))

    def test_bad_words_or_seed_or_an_existing_file_start_nothing(self):
        designer, output = self.designer(), self.root / "take.wav"
        for description, text, seed in (("", "Hello.", 1), ("A voice.", "", 1), ("A voice.\x00", "Hello.", 1),
                                        ("<|system|>", "Hello.", 1), ("A voice.", "<|end|>", 1),
                                        ("A" * 4001, "Hello.", 1), ("A voice.", "x" * 1001, 1),
                                        ("A voice.", "Hello.", -1), ("A voice.", "Hello.", True)):
            with self.subTest(description=description[:9], text=text[:9], seed=seed), self.assertRaises(EngineError):
                designer.create_voice(description, text, output, seed=seed)
        output.write_bytes(b"kept")
        with self.assertRaisesRegex(EngineError, "already exists"):
            designer.create_voice("A voice.", "Hello.", output, seed=1)
        self.assertEqual(output.read_bytes(), b"kept")
        self.assertEqual(self.calls(), [])

    def test_identity_names_the_weights_and_settings_never_the_folders(self):
        (self.checkpoint / "model.safetensors").write_bytes(b"weights")
        record = self.checkpoint / ".cache/huggingface/download/model.safetensors.metadata"
        record.parent.mkdir(parents=True)
        record.write_text("revision-1\nchecksum-1\n1.0\n")
        first = self.designer().identity
        self.assertEqual(first["engine"], "qwen3_voice_design")
        self.assertEqual(first["model_files"]["checkpoint"]["model.safetensors"], "7:checksum-1")
        self.assertEqual(first["model_revisions"], {"checkpoint": "revision-1"})
        self.assertNotIn(str(self.root), json.dumps(first))
        record.write_text("revision-2\nchecksum-2\n1.0\n")
        self.assertNotEqual(self.designer().identity, first)


class InstallingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def settings(self, name):
        return local_designers.resolve_paths(name, SPECS[name].settings, self.root)

    def test_every_designer_says_what_to_install_and_starts_nothing(self):
        for name, spec in SPECS.items():
            with self.subTest(name), patch.object(local_designers.subprocess, "Popen") as popen:
                designer = LocalDesigner(name, self.settings(name))
                for action in (designer.check, lambda: designer.create_voice("A voice.", "Hi.", self.root / "a.wav",
                                                                              seed=1)):
                    with self.assertRaises(DesignerUnavailable) as caught:
                        action()
                    words = str(caught.exception)
                    self.assertIn(f"{spec.label} is not installed on this Mac", words)
                    for part in spec.parts:
                        self.assertIn(part.repo, words)
                        self.assertIn(part.revision, words)
                        self.assertIn(str(self.root / part.default), words)
                    if spec.requirements:
                        self.assertIn(spec.requirements, words)
                        self.assertTrue((ROOT / spec.requirements).is_file())
                popen.assert_not_called()

    def test_zonos3_mini_is_installed_by_its_own_script_and_is_no_designer(self):
        self.assertNotIn("zonos3_mini", SPECS)
        settings = local_designers.resolve_paths("zonos3_mini", CHANGERS["zonos3_mini"].settings, self.root)
        words = local_designers.not_installed("zonos3_mini", settings)
        self.assertIn("ZONOS3-Mini is not installed on this Mac", words)
        self.assertIn(f"scripts/setup_zonos3_mini.py {self.root / 'models/zonos3-mini'}", words)
        home = self.root / "models/zonos3-mini"
        site = home / "env/lib/python3.12/site-packages"
        for path in (home / "env/bin/python", *(site / name for name in CHANGERS["zonos3_mini"].modules),
                     *(home / "models" / name for name in CHANGERS["zonos3_mini"].parts[0].files)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
        self.assertIsNone(local_designers.not_installed("zonos3_mini", settings))
        (home / "models/steer.gguf").unlink()
        self.assertIsNotNone(local_designers.not_installed("zonos3_mini", settings))

    def test_an_interrupted_download_is_not_installed(self):
        settings = self.settings("zonos3")
        python = Path(settings["python"])
        site = python.parent.parent / "lib/python3.12/site-packages"
        folder = Path(settings["checkpoint"])
        for path in (python, *(site / module for module in SPECS["zonos3"].modules),
                     *(folder / name for name in SPECS["zonos3"].parts[0].files), folder / "model-1.safetensors"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
        (folder / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}))
        words = local_designers.not_installed("zonos3", settings)
        self.assertIn("hf download", words)
        self.assertNotIn("uv venv", words, "the environment is there")
        (folder / "model-2.safetensors").write_text("x")
        self.assertIsNone(local_designers.not_installed("zonos3", settings))

    def test_paths_come_from_the_toml_and_an_environments_python_keeps_its_link(self):
        environment = self.root / "designer-env/bin"
        environment.mkdir(parents=True)
        (environment / "python").symlink_to(sys.executable)
        path = self.root / "epub-tts-narrator.toml"
        path.write_text('[voice_design]\ntype = "moss"\n[moss]\npython = "designer-env/bin/python"\n'
                        'checkpoint = "elsewhere/moss"\n[engine]\ncheckpoint = "models/drama"\n'
                        '[verification]\nmodel = "models/asr"\n')
        config = load_config(path)
        self.assertEqual(config["moss"]["python"], str(environment / "python"))
        self.assertEqual(config["moss"]["checkpoint"], str(self.root / "elsewhere/moss"))
        self.assertEqual(config["qwen3"]["checkpoint"], str(self.root / "models/qwen3-voice-design"))
        self.assertIsNone(config["qwen3"]["python"])
        resolved = resolve_voice_design(config)
        self.assertEqual(resolved, {"type": "moss", **config["moss"]})
        self.assertEqual(resolve_voice_design({**config, "voice_design": resolved}), resolved)
        self.assertEqual(select_voice_designer(config, "zonos3")["voice_design"], {"type": "zonos3", **config["zonos3"]})
        self.assertIsInstance(create_designer(resolved, config), LocalDesigner)

    def test_bad_settings_are_named(self):
        base = '[engine]\ncheckpoint = "models/drama"\n[verification]\nmodel = "models/asr"\n'
        path = self.root / "epub-tts-narrator.toml"
        for text, words in (('[qwen3]\ntemperature = 5\n', "qwen3.temperature"), ('[moss]\ncheckpoint = ""\n', "moss.checkpoint"),
                            ('[zonos3]\ncheckpoint = "voices/model"\n[voices]\ndirectory = "voices"\n', "must not overlap")):
            path.write_text(text + base)
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                load_config(path)

    def test_the_older_qwen_setting_keeps_working(self):
        designer = create_designer({"type": "qwen3_mlx", "checkpoint": str(self.root), "language": "English",
                                    "temperature": 0.5, "max_tokens": 512, "options": {}})
        self.assertEqual(designer.identity["engine"], "qwen3_voice_design")
        self.assertEqual(designer.settings["temperature"], 0.5)
        for config in ({"type": "random"}, {"type": "qwen3_mlx", "checkpoint": "x", "unknown": True},
                       {"type": "qwen3_mlx", "checkpoint": "x", "options": {"random": True}},
                       {"type": "moss", "unknown": True}):
            with self.subTest(config=config), self.assertRaises(EngineError):
                create_designer(config)


class SpokenWordsVerifier(TranscriptVerifier):
    """Hears whatever the stand-in model was last asked to say."""

    def __init__(self, calls):
        super().__init__({})
        self.said = calls

    def transcribe(self, path):
        self.transcripts = {pcm_hash(path): self.said()[-1]["text"]}
        return super().transcribe(path)


class DramaEngine(ReferenceDesigner):
    """This program's own Drama 3, holding the speech-model lock once it has loaded."""

    identity = {"engine": "drama_fixture", "model": "local-design-and-clone"}
    _memory_hold = None

    def load(self):
        self._memory_hold = speech_memory.hold_for_drama3()

    def close(self):
        super().close()
        if self._memory_hold is not None:
            self._memory_hold.release()
            self._memory_hold = None


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class CastingWithLocalDesignersTests(FakeModel):
    def setUp(self):
        super().setUp()
        export_bundle(read_json(EXAMPLE / "reviewed.json"), self.root / "book")
        self.bundle = prepare_bundle(load_bundle(self.root / "book"))
        self.config = deepcopy(DEFAULTS)
        self.config["engine"]["checkpoint"] = str(self.root / "drama-model")
        self.config["verification"]["model"] = str(self.root / "asr-model")
        self.config["render"].update(max_attempts=2, ffmpeg=FFMPEG, ffprobe=FFPROBE or "ffprobe")
        self.config["quality"] = validate_policy({})
        for name in (*SPECS, *CHANGERS):
            self.config[name] = self.settings
        self.engine = DramaEngine({})
        self.addCleanup(self.engine.close)
        self.said = []

    def session(self):
        session = CastingSession(self.bundle, self.config, engine_factory=lambda _: self.engine,
                                 verifier_factory=lambda *_args, **_kwargs: SpokenWordsVerifier(self.calls),
                                 notify=self.said.append)
        self.addCleanup(session.close)
        return session

    def test_every_designer_makes_a_verified_voice_with_clips_that_carry_on_from_the_first(self):
        session = self.session()
        session.update_prompt("voice_mara", "A warm, low voice.", "The lantern will show us the way home.")
        scripts = [{"text": "She set the lamp down gently.", "source": None},
                   {"text": "The road was longer than before.", "source": None}]
        for name, spec in SPECS.items():
            with self.subTest(name), patch(
                    "epub_tts_narrator.renderer.reference_clips.plan_scripts", return_value=deepcopy(scripts)):
                before = len(self.calls())
                voice = session.regenerate("voice_mara", voice_designer=name)
                self.assertEqual(voice["creation"]["designer"]["engine"], spec.engine)
                self.assertEqual(voice["created_with"], self.engine.identity, "Drama 3 speaks the book with it")
                clips = voice_clips(voice)
                self.assertEqual([clip["reference_text"] for clip in clips],
                                 ["The lantern will show us the way home.", *(script["text"] for script in scripts)])
                self.assertTrue(all(audio_present(clip["reference_audio"]) for clip in clips))
                calls = self.calls()[before:]
                self.assertEqual([call["op"] for call in calls], ["design", "continue", "continue"])
                self.assertTrue(all(call["first_text"] == "The lantern will show us the way home."
                                    for call in calls[1:]))
                self.assertFalse(alive(calls[0]["pid"]))
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(len(session.store.list_candidates("voice_mara")), len(SPECS), "every take is kept")

    def test_a_changed_voice_says_its_main_voices_clips_again_with_either_zonos3(self):
        from epub_tts_narrator.renderer.reference_parts import scripts
        from epub_tts_narrator.renderer.zonos_voice import MINI, SMALL, make_tuning
        cast, block = self.bundle["cast"], self.bundle["source"]["blocks"][0]
        mara = next(role for role in cast["roles"] if role["voice_id"] == "voice_mara")
        cast["voices"].append({"id": "voice_mara_old", "description": "Mara, very old.", "traits": [], "derived_from": {
            "voice_id": "voice_mara", "kind": "age", "instruction": "old, frail",
            "evidence": [{"block_id": block["id"], "quote": block["text"]}]}})
        cast["roles"].append({"id": "mara_old", "kind": "dialogue", "character_id": mara["character_id"],
                              "voice_id": "voice_mara_old", "description": "Mara, old."})
        give_lines(self.bundle, "voice_mara_old")
        session = self.session()
        base = session.regenerate("voice_mara", voice_designer="qwen3")
        for engine, values, op in ((MINI, {"age": 3}, "change"), (SMALL, {"instruction": "Very old."}, "continue")):
            with self.subTest(engine=engine):
                asked = len(self.calls())
                session.update_prompt("voice_mara_old", tuning=make_tuning(values, engine))
                old = session.regenerate("voice_mara_old")
                calls = self.calls()[asked:]
                self.assertEqual({call["op"] for call in calls}, {op})
                self.assertEqual([call["text"] for call in calls], scripts(base))
                self.assertEqual(scripts(old), scripts(base))
                self.assertEqual(len({call["pid"] for call in calls}), 1, "one model for the whole voice")
                self.assertFalse(alive(calls[-1]["pid"]), "its memory is given back")
                if engine == MINI:
                    self.assertTrue(all(call["clips"] == ["RIFF"] * len(scripts(base)) for call in calls))
                else:
                    self.assertEqual({call["description"] for call in calls}, {"Very old."})
                    self.assertTrue({call["first_text"] for call in calls} <= set(scripts(base)))
        self.assertFalse(self.engine.calls, "Drama 3 made none of them")

    def test_this_programs_own_drama_3_is_unloaded_first(self):
        self.engine.load()
        voice = self.session().regenerate("voice_mara", voice_designer="qwen3")
        self.assertEqual(voice["creation"]["designer"]["engine"], "qwen3_voice_design")
        self.assertTrue(self.engine.closed)

    def test_a_designer_that_cannot_be_used_changes_nothing_and_no_other_is_used(self):
        session = self.session()
        kept = session.regenerate("voice_mara", voice_designer="qwen3")
        calls = len(self.calls())
        drama3 = speech_memory.hold_for_drama3()
        with self.assertRaisesRegex(DesignerUnavailable, "only one speech model"):
            session.regenerate("voice_mara", voice_designer="moss")
        drama3.release()
        (self.checkpoint / "config.json").unlink()
        with self.assertRaisesRegex(DesignerUnavailable, "MOSS-VoiceGenerator is not installed on this Mac"):
            session.regenerate("voice_mara", voice_designer="moss")
        self.assertEqual(session.store.load("voice_mara")["asset_hash"], kept["asset_hash"])
        self.assertEqual(len(self.calls()), calls)
        self.assertEqual(self.engine.calls, [])

    def test_a_bulk_run_stops_before_it_clears_any_voice(self):
        self.config["voice_design"] = {"type": "moss"}
        session = self.session()
        kept = session.regenerate("voice_mara")
        (self.checkpoint / "config.json").unlink()
        with self.assertRaises(DesignerUnavailable):
            session.regenerate_many([voice["id"] for voice in self.bundle["cast"]["voices"]])
        self.assertEqual(session.store.load("voice_mara")["asset_hash"], kept["asset_hash"])
        self.assertIsNone(session.store.regeneration_status("voice_mara"))
        self.assertEqual(self.engine.calls, [])

    def test_a_failed_generation_keeps_the_voice_and_frees_the_memory(self):
        session = self.session()
        kept = session.regenerate("voice_mara", voice_designer="qwen3")
        session.update_prompt("voice_mara", "A warm, low voice.", "This one FAILS every time.")
        with self.assertRaises((ValueError, RuntimeError)):
            session.regenerate("voice_mara", voice_designer="qwen3")
        self.assertEqual([call["text"] for call in self.calls()].count("This one FAILS every time."), 2)
        self.assertEqual(session.store.load("voice_mara")["asset_hash"], kept["asset_hash"])
        self.assertFalse(alive(self.calls()[-1]["pid"]))
        speech_memory.hold_for_designer("Another").release()


class RunnerTests(unittest.TestCase):
    """What each model is asked, with the model itself replaced."""

    def setUp(self):
        import numpy as np
        self.np = np
        mx = ModuleType("mlx.core")
        mx.random = SimpleNamespace(seed=Mock())
        mx.concatenate = np.concatenate
        mlx = ModuleType("mlx")
        mlx.core = mx
        utils = ModuleType("mlx_audio.utils")
        utils.load_audio = lambda path, sample_rate: np.ones(4)
        patcher = patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mx, "mlx_audio": ModuleType("mlx_audio"),
                                           "mlx_audio.utils": utils})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.mx = mx

    def result(self, seconds=2, rate=24000, tokens=25):
        return iter([SimpleNamespace(audio=self.np.full(int(seconds * rate), 0.1), sample_rate=rate,
                                     token_count=tokens)])

    def test_qwen_gets_the_description_as_its_instruction_and_a_cut_recording_is_refused(self):
        runner = local_designer_models.Qwen3({**SPECS["qwen3"].settings, "checkpoint": "x"})
        runner.model = SimpleNamespace(generate_voice_design=Mock(return_value=self.result()))
        _audio, rate = runner.design("A warm voice.", "Good evening.", 42)
        call = runner.model.generate_voice_design.call_args.kwargs
        self.assertEqual((call["instruct"], call["text"], call["language"], rate),
                         ("A warm voice.", "Good evening.", "English", 24000))
        self.mx.random.seed.assert_called_once_with(42)
        runner.model.generate_voice_design.return_value = self.result(tokens=2048)
        with self.assertRaisesRegex(ValueError, "length limit"):
            runner.design("A warm voice.", "Good evening.", 42)

    def test_qwen_carries_on_from_the_first_clips_codes(self):
        np = self.np

        class Model:
            sample_rate = 24000
            config = SimpleNamespace(talker_config=SimpleNamespace(num_code_groups=3))
            speech_tokenizer = SimpleNamespace(encode=lambda audio: np.array([[[1, 2], [3, 4], [5, 6]]]))
            talker = SimpleNamespace(
                get_input_embeddings=lambda: lambda codes: codes[..., None] * 1.0,
                code_predictor=SimpleNamespace(codec_embedding=[lambda codes: codes[..., None] * 10.0,
                                                                lambda codes: codes[..., None] * 100.0]))

            def _prepare_generation_inputs(self, text):
                self.text = text
                return np.zeros((1, 1, 1)), "trailing", np.full((1, 1, 1), 0.5)

            def generate_voice_design(self, text, **options):
                self.prompt = self._prepare_generation_inputs(text)
                return iter([SimpleNamespace(audio=np.ones(24000), sample_rate=24000, token_count=12)])
        runner = local_designer_models.Qwen3({**SPECS["qwen3"].settings, "checkpoint": "x"})
        runner.model = model = Model()
        runner.continue_voice("A warm voice.", "First.", "first.wav", "Second.", 3)
        self.assertEqual(model.text, "First. Second.")
        self.assertEqual(model.prompt[0].ravel().tolist(), [0, 531.5, 642.5], "one frame a step: padding and all codes")
        self.assertNotIn("_prepare_generation_inputs", vars(model), "the next voice starts from nothing")

    def test_moss_words_follow_its_own_processor(self):
        words = local_designer_models.moss_words
        self.assertEqual(words('He said, "Wait...\nplease!!" [sigh] {x}'), "He said, Wait. please!")
        self.assertEqual(words("low-pitched, (warm) “old”", description=True), "low，pitched, (warm) “old”")

    def test_mini_hears_every_clip_once_and_refuses_a_recording_without_an_end(self):
        np = self.np
        rows = {b"one": np.array([4.0, 0.0]), b"two": np.array([0.0, 2.0])}
        voice = local_designer_models.mean_embedding(list(rows.values()))
        self.assertAlmostEqual(float(np.linalg.norm(voice)), 3.0, places=5, msg="at their usual length")
        self.assertAlmostEqual(float(voice[0]), float(voice[1]), places=5)
        modules = {name: ModuleType(name) for name in ("torch", "zonos3", "zonos3.tts", "zonos3.tts.plan",
                                                       "zonos3.generation", "zonos3_mlx", "zonos3_mlx.audio_io")}
        modules["torch"].from_numpy = lambda array: array
        modules["zonos3.tts.plan"].Speaker = lambda kind, vector: (kind, vector.tolist())
        modules["zonos3.generation"].SAMPLE_RATE = 44100
        modules["zonos3_mlx.audio_io"].decode_pcm = lambda data: data
        heard, results = [], [SimpleNamespace(eos_frame=9, pcm=np.array([0.5, 2.0])),
                              SimpleNamespace(eos_frame=9, pcm=np.array([0.5])),
                              SimpleNamespace(eos_frame=None, pcm=None)]

        def submit(embed, clip):
            heard.append(clip)
            return SimpleNamespace(result=lambda: rows[clip])
        runner = local_designer_models.Zonos3Mini({"checkpoint": "x"})
        runner.model = SimpleNamespace(engine=SimpleNamespace(speaker_encoder=SimpleNamespace(embed=None)),
                                       submit=submit, synthesize=Mock(side_effect=results))
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
            clips = [Path(folder) / f"mara-clip-{name}.wav" for name in ("one", "two")]
            for clip, data in zip(clips, rows):
                clip.write_bytes(data)
            audio, rate = runner.change(clips, {"text": "Hello."})
            runner.change(clips, {"text": "Again."})
            self.assertEqual(heard, [b"one", b"two"], "the voice is kept for the other clips")
            with self.assertRaisesRegex(ValueError, "did not come to an end"):
                runner.change(clips[:1], {"text": "Endless."})
        self.assertEqual((audio.tolist(), rate), ([0.5, 1.0], 44100))
        self.assertEqual(runner.model.synthesize.call_args_list[0].args[1][0], "embedding")

    def test_moss_and_zonos_continue_from_the_first_clip_and_refuse_a_cut_recording(self):
        moss = local_designer_models.Moss({"checkpoint": "x", "audio_tokenizer": "codec"})
        moss.model = SimpleNamespace(generate=Mock(return_value=self.result()))
        moss.continue_voice("Warm.", "First.", "first.wav", "Second.", 1)
        call = moss.model.generate.call_args.kwargs
        self.assertEqual((call["mode"], call["ref_audio"], call["ref_text"], call["text"], call["instruction"],
                          call["audio_tokenizer_source"]),
                         ("continuation", "first.wav", "First. ", "Second.", "Warm.", "codec"))
        moss.model.generate.return_value = self.result(seconds=79)
        with self.assertRaisesRegex(ValueError, "length limit"):
            moss.design("Warm.", "First.", 1)
        zonos = local_designer_models.Zonos3({"checkpoint": "x", "temperature": 0.9})
        zonos.model = SimpleNamespace(generate=Mock(return_value=self.result()))
        zonos.continue_voice("Warm.", "First.", "first.wav", "Second.", 1)
        call = zonos.model.generate.call_args
        self.assertEqual(call.kwargs["temperature"], 0.9)
        self.assertEqual((call.args, call.kwargs["instruct"], call.kwargs["ref_audio"], call.kwargs["ref_text"]),
                         (("Second.",), "Warm.", "first.wav", "First."))
        zonos.model.generate.return_value = self.result(seconds=8)
        with self.assertRaisesRegex(ValueError, "length limit"):
            zonos.design("Warm.", "First.", 1)


if __name__ == "__main__":
    unittest.main()
