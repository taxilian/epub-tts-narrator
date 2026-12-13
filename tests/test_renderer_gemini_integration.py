"""Gemini casting selection leaves local rendering and saved voices intact."""

from epub_tts_narrator.renderer import stored_audio as kept_audio
import base64
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from epub_tts_narrator.renderer.book_context import resolve_book_config
from epub_tts_narrator.renderer.bundle import load_bundle
from audition_fixtures import prepare_bundle, prepare_document
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.cli import main, parser
from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.config import DEFAULTS, load_config, select_voice_designer, resolve_voice_design
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.voice_prompts import (
    audiobook_voice_prompt, voice_prompt_description,
)
from epub_tts_narrator.renderer.gemini_voice_design import GeminiVoiceDesigner, _RequestFailure
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.config import load_config as load_analyzer_config
from test_contracts import valid_document
from test_renderer_voice_design_integration import (
    EXAMPLE, FFMPEG, FFPROBE, ReferenceDesigner, ReferencePlaybackEngine, TranscriptVerifier,
)


SECRET = "fixture-gemini-key-do-not-echo"
LEGACY_CONTEXT = "audiobook narrator portraying a character in a book: "


def legacy_voice_prompt(prompt):
    return LEGACY_CONTEXT + voice_prompt_description(prompt)


class GeminiSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config_path = self.root / "epub-audiobook.toml"
        self.base_config = ('[engine]\ncheckpoint="./tts-model"\n'
                            '[verification]\nmodel="./asr-model"\n')
        self.config_path.write_text(self.base_config)
        self.bundle = self.root / "bundle"
        export_bundle(prepare_document(valid_document()), self.bundle)

    def add_gemini(self, fields=None):
        self.config_path.write_text(self.base_config + "[gemini]\n" + (
            fields if fields is not None else f'api_key="{SECRET}"\n'))

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main([str(arg) for arg in args])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_local_default_requires_no_gemini_credentials(self):
        config = load_config(self.config_path)
        self.assertEqual(config["voice_design"]["type"], "auto")
        self.assertEqual(resolve_voice_design(config)["type"], "engine")
        self.assertIsNone(config["gemini"]["api_key"])
        selected = select_voice_designer(config, None)
        self.assertEqual(selected, config)
        self.assertIsNot(selected, config)
        selected["engine"]["type"] = "fixture"
        self.assertNotEqual(selected["engine"], config["engine"])
        self.assertEqual(select_voice_designer(config, "local")["voice_design"], {"type": "engine"})

    def test_gemini_is_selected_per_run_from_global_file(self):
        self.add_gemini('api_key="' + SECRET + '"\nmodel="gemini-3.8-flash-tts"\n'
                        'language_code="en-GB"\ntimeout_seconds=150\n')
        original = self.config_path.read_bytes()
        with patch.dict("os.environ", {"GEMINI_API_KEY": "wrong-environment-key"}):
            config = load_config(self.config_path)
            selected = select_voice_designer(config, "gemini")
        self.assertEqual(selected["voice_design"], {"type": "gemini", **config["gemini"]})
        self.assertEqual(selected["voice_design"]["api_key"], SECRET)
        self.assertEqual(selected["voice_design"]["language_code"], "en-GB")
        self.assertEqual(selected["voice_design"]["timeout_seconds"], 150)
        self.assertEqual(config["voice_design"]["type"], "auto")
        self.assertEqual(self.config_path.read_bytes(), original)

    def test_explicit_gemini_requires_file_credentials_even_when_environment_has_key(self):
        config = load_config(self.config_path)
        with patch.dict("os.environ", {"GEMINI_API_KEY": SECRET, "GOOGLE_API_KEY": SECRET}):
            with self.assertRaisesRegex(ValueError, r"gemini\.api_key") as raised:
                select_voice_designer(config, "gemini")
        self.assertNotIn(SECRET, str(raised.exception))
        for value in (None, "", "   "):
            config["gemini"]["api_key"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"gemini\.api_key"):
                select_voice_designer(config, "gemini")

    def test_omitted_choice_preserves_existing_local_designer(self):
        config = deepcopy(DEFAULTS)
        config["voice_design"].update(type="qwen3_mlx", checkpoint="/fixture/local-model")
        selected = select_voice_designer(config, None)
        self.assertEqual(selected["voice_design"], config["voice_design"])
        local = select_voice_designer(config, "local")
        self.assertEqual(local["voice_design"], {"type": "engine"})
        self.assertEqual(config["voice_design"]["type"], "qwen3_mlx")

    def test_combined_global_config_is_accepted_by_analyzer(self):
        self.add_gemini()
        with self.config_path.open("a") as stream:
            stream.write('[provider]\nmodel="fixture-analysis-model"\napi_key="fixture-analysis-key"\n')
        renderer = load_config(self.config_path)
        analyzer = load_analyzer_config(self.config_path)
        self.assertEqual(renderer["gemini"]["api_key"], SECRET)
        self.assertEqual(analyzer["provider"]["model"], "fixture-analysis-model")
        self.assertNotIn("gemini", analyzer)

    def test_invalid_gemini_settings_do_not_echo_key(self):
        for field in ('timeout_seconds="' + SECRET + '"', 'model=42', 'language_code=[]'):
            with self.subTest(field=field):
                self.add_gemini(f'api_key="{SECRET}"\n{field}\n')
                with self.assertRaises(ValueError) as raised:
                    load_config(self.config_path)
                self.assertNotIn(SECRET, str(raised.exception))

    def test_parser_accepts_designer_option_only_for_cast(self):
        args = parser().parse_args(["cast", str(self.bundle)])
        self.assertIsNone(args.voice_designer)
        for choice in ("local", "gemini"):
            args = parser().parse_args(["cast", str(self.bundle), "--voice-designer", choice])
            self.assertEqual(args.voice_designer, choice)
        for command in ("render", "create-voices", "voices", "plan"):
            with self.subTest(command=command), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    parser().parse_args([command, str(self.bundle), "--voice-designer", "gemini"])
                self.assertEqual(raised.exception.code, 2)

    def test_cli_passes_explicit_gemini_to_casting_without_editing_config(self):
        self.add_gemini()
        original = self.config_path.read_bytes()
        with patch("epub_tts_narrator.renderer.audition.casting_command", return_value=0) as casting:
            status, stdout, stderr = self.run_cli(
                "cast", self.bundle, "--config", self.config_path,
                "--voice-designer", "gemini", "--action", "generate-missing")
        self.assertEqual(status, 0, stderr)
        args, _, config = casting.call_args.args
        self.assertEqual(args.action, "generate-missing")
        self.assertEqual(config["voice_design"]["type"], "gemini")
        self.assertEqual(config["voice_design"]["api_key"], SECRET)
        self.assertEqual(config["engine"]["type"], DEFAULTS["engine"]["type"])
        self.assertNotIn(SECRET, stdout + stderr)
        self.assertEqual(self.config_path.read_bytes(), original)

    def test_cli_default_prefers_gemini_with_configured_credentials(self):
        self.add_gemini()
        with patch("epub_tts_narrator.renderer.audition.casting_command", return_value=0) as casting:
            status, stdout, stderr = self.run_cli(
                "cast", self.bundle, "--config", self.config_path, "--action", "generate-missing")
        self.assertEqual(status, 0, stderr)
        self.assertEqual(resolve_voice_design(casting.call_args.args[2])["type"], "gemini")
        self.assertNotIn(SECRET, stdout + stderr)

    def test_cli_missing_gemini_key_stops_before_casting(self):
        with patch("epub_tts_narrator.renderer.audition.casting_command") as casting:
            status, stdout, stderr = self.run_cli(
                "cast", self.bundle, "--config", self.config_path,
                "--voice-designer", "gemini", "--action", "generate-missing")
        self.assertEqual(status, 2)
        self.assertIn("gemini.api_key", stderr)
        self.assertNotIn(SECRET, stdout + stderr)
        casting.assert_not_called()


class GeminiFixtureDesigner(ReferenceDesigner):
    identity = {"engine": "gemini_voice_design", "model": "gemini-3.8-flash-tts"}
    capabilities = {"voice_design": True}

    def create_voice(self, prompt, text, path, *, seed):
        result = super().create_voice(prompt, text, path, seed=seed)
        return {**result, "external_voice_id": "voice_fixture_gemini"}


class GeminiContextUpgradeRecoveryTests(unittest.TestCase):
    def setUp(self):
        from test_renderer_jev_casting_recovery import Fixture
        normalize = patch("epub_tts_narrator.renderer.workflow.normalize_clip",
                          side_effect=lambda raw, wav, **kwargs: shutil.copyfile(raw, wav))
        normalize.start()
        self.addCleanup(normalize.stop)
        self.fixture = Fixture(self, gemini=True)
        self.fixture.designer.identity["engine"] = "gemini_voice_design"

    def test_old_context_pending_verification_keeps_recording_and_remote_voice(self):
        fixture = self.fixture
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            path, record = fixture.pending()
        self.assertTrue(record["request"]["prompt"].startswith(LEGACY_CONTEXT))
        remote = path.parent / "gemini-voice.json"
        original_remote, original_audio = remote.read_bytes(), kept_audio.read_bytes(path.parent / record["audio_file"])
        fixture.verdict = "passed"
        resumed = fixture.new_session()
        with patch.object(resumed, "_prepare_gemini_request", side_effect=AssertionError("Must reuse the remote voice")):
            selected = fixture.run(resumed)
        self.assertEqual(len(fixture.designer.calls), 1)
        self.assertEqual(selected["candidate_id"], record["request"]["nonce"])
        self.assertEqual(selected["creation"]["requested_description"], record["request"]["prompt"])
        self.assertEqual(read_json(path)["request"], record["request"])
        self.assertEqual(remote.read_bytes(), original_remote)
        self.assertEqual(kept_audio.read_bytes(selected["reference_audio"]), original_audio)

    def test_old_context_selected_voice_is_reused_without_designing_again(self):
        fixture = self.fixture
        fixture.verdict = "passed"
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            selected = fixture.run()
        original_audio = kept_audio.read_bytes(selected["reference_audio"])
        resumed = fixture.new_session()
        with patch.object(resumed, "_generate_locked", side_effect=AssertionError("Must retain the accepted voice")):
            reused = fixture.run(resumed)
        self.assertEqual(reused, selected)
        self.assertEqual(kept_audio.read_bytes(reused["reference_audio"]), original_audio)
        self.assertEqual(len(fixture.designer.calls), 1)

    def test_explicit_regeneration_removes_old_context_and_creates_a_new_candidate(self):
        fixture = self.fixture
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            path, record = fixture.pending()
        previous = path.read_bytes()
        fixture.verdict = "passed"
        selected = fixture.run(fixture.new_session(), "regenerate")
        self.assertEqual(len(fixture.designer.calls), 2)
        self.assertNotEqual(selected["candidate_id"], record["request"]["nonce"])
        self.assertEqual(fixture.designer.calls[-1][0], voice_prompt_description(record["request"]["prompt"]))
        self.assertEqual(path.read_bytes(), previous)

    def test_non_gemini_pending_verification_uses_unwrapped_description_for_new_design(self):
        from test_renderer_jev_casting_recovery import Fixture
        fixture = Fixture(self, gemini=False)
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            path, record = fixture.pending()
        previous = path.read_bytes()
        fixture.verdict = "passed"
        selected = fixture.run(fixture.new_session())
        self.assertEqual(len(fixture.engine.calls), 2)
        self.assertEqual(fixture.engine.calls[-1][0], voice_prompt_description(record["request"]["prompt"]))
        self.assertNotEqual(selected["candidate_id"], record["request"]["nonce"])
        self.assertEqual(selected["creation"]["requested_description"], fixture.engine.calls[-1][0])
        self.assertEqual(path.read_bytes(), previous)

    def test_old_context_without_remote_state_starts_new_design_with_unwrapped_description(self):
        fixture = self.fixture
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            path, record = fixture.pending()
        (path.parent / "gemini-voice.json").unlink()
        original = path.read_bytes()
        fixture.verdict = "passed"
        selected = fixture.run(fixture.new_session())
        self.assertEqual(len(fixture.designer.calls), 2)
        self.assertEqual(fixture.designer.calls[-1][0], voice_prompt_description(record["request"]["prompt"]))
        self.assertNotEqual(selected["candidate_id"], record["request"]["nonce"])
        self.assertEqual(path.read_bytes(), original)

    def test_old_context_with_changed_remote_state_blocks_without_new_design(self):
        fixture = self.fixture
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            path, _ = fixture.pending()
        state_path = path.parent / "gemini-voice.json"
        original = read_json(state_path)
        for changed in ({**original, "voice_id": "voice_different_remote"},
                        {**original, "request_fingerprint": "0" * 64}):
            with self.subTest(changed=changed):
                write_json(state_path, changed)
                fixture.verdict = "passed"
                with self.assertRaisesRegex(ValueError, "Cannot safely resume pending voice verification"):
                    fixture.run(fixture.new_session())
                self.assertEqual(len(fixture.designer.calls), 1)


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class GeminiCastingIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config = deepcopy(DEFAULTS)
        self.config["engine"]["checkpoint"] = str(self.root / "drama-model")
        self.config["verification"]["model"] = str(self.root / "asr-model")
        self.config["voices"]["series_id"] = "gemini-casting-fixture"
        self.config["render"].update(max_attempts=1, ffmpeg=FFMPEG, ffprobe=FFPROBE or "ffprobe")
        self.config["quality"] = validate_policy({})
        self.config["gemini"]["api_key"] = SECRET
        self.config = select_voice_designer(self.config, "gemini")
        # One clip per voice unless a test asks for more (see the reference-clip tests).
        self.config["casting"]["reference_clips"] = 1
        self.transcripts = {}
        self.engine = ReferencePlaybackEngine(self.transcripts)
        self.designer = GeminiFixtureDesigner(self.transcripts)
        self.verifier = TranscriptVerifier(self.transcripts)
        self.factory_calls = []
        self.deleted_voices = []
        self.notices = []
        self.bundle = self.make_bundle("book-one")

    def make_bundle(self, name):
        destination = self.root / name
        export_bundle(read_json(EXAMPLE / "reviewed.json"), destination)
        return prepare_bundle(load_bundle(destination))

    def session(self, bundle=None, config=None, designer_factory=None):
        def factory(settings):
            self.factory_calls.append(deepcopy(settings))
            return self.designer
        session = CastingSession(
            prepare_bundle(bundle or self.bundle), config or self.config,
            engine_factory=lambda _: self.engine,
            verifier_factory=lambda *_args, **_kwargs: self.verifier,
            designer_factory=designer_factory or factory, notify=self.notices.append,
        )
        self.addCleanup(session.close)
        return session

    def test_gemini_reference_is_verified_and_bound_to_local_clone_engine(self):
        session = self.session()
        prompt = "A warm adult female voice, clear and gently paced."
        text = "The lantern will guide our journey home."
        session.update_prompt("voice_mara", prompt, text)
        selected = session.regenerate("voice_mara")
        self.assertEqual(len(self.designer.calls), 1)
        self.assertEqual(self.designer.calls[0]["prompt"], prompt)
        self.assertEqual(self.designer.calls[0]["text"], text)
        self.assertEqual(self.factory_calls, [self.config["voice_design"]])
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(selected["created_with"], self.engine.identity)
        self.assertEqual(selected["creation"]["designer"], self.designer.identity)
        self.assertEqual(selected["creation"]["external_voice_id"], "voice_fixture_gemini")
        self.assertTrue(selected["verification"]["passed"])
        self.assertGreater(len(self.verifier.calls), 0)
        self.assertEqual(selected["reference_text"], text)
        self.assertNotIn(SECRET, json.dumps(selected))
        self.assertNotIn(SECRET, "\n".join(self.notices))
        for path in self.root.rglob("*.json"):
            with self.subTest(path=path.relative_to(self.root)):
                self.assertNotIn(SECRET, path.read_text())

    def test_existing_gemini_reference_is_reused_in_later_book_without_remote_designer(self):
        first = self.session()
        legacy_prompt = "An established voice from the earlier book."
        first.update_prompt("voice_mara", legacy_prompt)
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=lambda prompt: prompt):
            selected = first.ensure_ready("voice_mara")
        self.assertEqual(selected["creation"]["requested_description"], legacy_prompt)
        before = kept_audio.read_bytes(selected["reference_audio"])
        later_bundle = self.make_bundle("book-two")
        local = select_voice_designer(self.config, "local")
        local["gemini"]["api_key"] = None
        later_config = resolve_book_config(later_bundle, local)
        later_config["_voice_parents"] = [self.bundle["directory"]]
        later = self.session(
            bundle=later_bundle, config=later_config,
            designer_factory=lambda _: self.fail("An inherited voice must not be recreated"))
        reused = later.ensure_ready("voice_mara")
        self.assertEqual(reused["asset_hash"], selected["asset_hash"])
        self.assertEqual(reused["reference_audio"], selected["reference_audio"])
        self.assertTrue(reused["inherited"])
        self.assertEqual(reused["creation"], selected["creation"])
        self.assertEqual(kept_audio.read_bytes(reused["reference_audio"]), before)
        self.assertEqual(len(self.designer.calls), 1)
        self.assertEqual(self.engine.calls, [])

    def remote_designer(self, responses, calls):
        designer = GeminiVoiceDesigner(SECRET)

        def post(endpoint, payload):
            calls.append((endpoint, deepcopy(payload)))
            if endpoint == "/voices":
                # The association is present even if the process stops before
                # the normal attempt record can be written.
                requests = list(self.root.rglob("casting-request.json"))
                self.assertTrue(requests)
                for path in requests:
                    self.assertNotIn(SECRET, path.read_text())
                response = responses.pop(0)
                if isinstance(response, BaseException):
                    raise response
                return response
            self.assertEqual(endpoint, "/interactions")
            text = payload["input"][0]["content"][0]["text"]
            path = self.root / f"remote-fixture-{len(calls)}.wav"
            self.designer.write_audio(text, path, payload["generation_config"]["seed"])
            return {"status": "completed", "steps": [{"type": "model_output", "content": [{
                "type": "audio", "mime_type": "audio/wav",
                "data": base64.b64encode(path.read_bytes()).decode("ascii"),
            }]}]}

        designer._post = post

        def cleanup_request(request, **kwargs):
            if request.get_method() == "GET":
                return io.BytesIO(json.dumps({"voices": []}).encode())
            self.assertEqual(request.get_method(), "DELETE")
            self.deleted_voices.append(request.full_url.rsplit("/", 1)[-1])
            return io.BytesIO(b"")

        designer._opener = SimpleNamespace(open=cleanup_request)
        return designer

    def pending_remote_voice(self, *, interrupted=False):
        calls = []
        error = KeyboardInterrupt() if interrupted else _RequestFailure("Gemini request timed out")
        designer = self.remote_designer([error], calls)
        session = self.session(designer_factory=lambda _: designer)
        with self.assertRaises(KeyboardInterrupt if interrupted else (ValueError, RuntimeError)):
            session.ensure_ready("voice_mara")
        paths = list(self.root.rglob("gemini-voice-pending.json"))
        self.assertEqual(len(paths), 1)
        return paths[0], calls

    def test_authored_description_is_sent_without_auto_context_or_spoken_sample_changes(self):
        calls = []
        designer = self.remote_designer([{"id": "voice_context_fixture"}], calls)
        session = self.session(designer_factory=lambda _: designer)
        prompt = "A character actor portraying a creature with a thin, high rasp and clipped diction."
        script = "I will meet you at the gate."
        session.update_prompt("voice_mara", prompt, script)
        selected = session.regenerate("voice_mara")
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/interactions"])
        self.assertEqual(calls[0][1]["voice"]["prompted"]["input"], prompt)
        self.assertEqual(calls[1][1]["input"][0]["content"][0]["text"], script)
        self.assertEqual(selected["creation"]["requested_description"], prompt)
        self.assertEqual(selected["reference_text"], script)
        self.assertEqual(session.rows()[0]["prompt"], prompt)

    def clip_session(self, calls, responses):
        """A three-clip casting session whose joined recordings the fixture recognizer knows."""
        from epub_tts_narrator.renderer import reference_clips
        from shared_fixtures import pcm_hash
        original = reference_clips.join_wavs

        def join_and_register(paths, output, **kwargs):
            joined = original(paths, output, **kwargs)
            self.transcripts[pcm_hash(joined)] = " ".join(self.transcripts[pcm_hash(path)] for path in paths)
            return joined
        joining = patch.object(reference_clips, "join_wavs", side_effect=join_and_register)
        joining.start()
        self.addCleanup(joining.stop)
        config = deepcopy(self.config)
        config["casting"]["reference_clips"] = 3
        designer = self.remote_designer(responses, calls)
        return self.session(config=config, designer_factory=lambda _: designer)

    def test_three_reference_clips_come_from_one_hosted_voice_and_are_saved_joined(self):
        calls = []
        session = self.clip_session(calls, [{"id": "voice_clips_fixture"}])
        script = "I will meet you at the gate."
        session.update_prompt("voice_mara", "A warm adult female voice, clear and gently paced.", script)
        selected = session.regenerate("voice_mara")
        clips = selected["creation"]["reference_clips"]
        endpoints = [endpoint for endpoint, _ in calls]
        # One hosted voice, created once, speaks every clip; then it is deleted once.
        self.assertEqual(endpoints, ["/voices"] + ["/interactions"] * len(clips))
        self.assertGreaterEqual(len(clips), 2)
        self.assertEqual(self.deleted_voices, ["voice_clips_fixture"])
        spoken = [payload["input"][0]["content"][0]["text"] for endpoint, payload in calls if endpoint == "/interactions"]
        self.assertEqual(spoken[0], script)
        self.assertEqual([clip["reference_text"] for clip in clips], spoken)
        self.assertEqual(selected["reference_text"], " ".join(spoken))
        # Extra clips are other book speech of the same character, never one segment twice.
        segments = [clip["sample_source"]["segment_ids"] for clip in clips[1:]]
        flat = [segment for group in segments for segment in group]
        self.assertEqual(len(flat), len(set(flat)))
        # The saved reference is every clip in order with half-second pauses.
        import wave
        with kept_audio.open_wave(selected["reference_audio"]) as audio:
            rate, frames = audio.getframerate(), audio.getnframes()
        self.assertEqual(frames, len(clips) * rate + (len(clips) - 1) * rate // 2)
        self.assertEqual(selected["creation"]["requested_reference_text"], script)

    def test_one_reference_clip_setting_keeps_the_single_recording(self):
        calls = []
        session = self.clip_session(calls, [{"id": "voice_single_fixture"}])
        session.config["casting"]["reference_clips"] = 1
        session.update_prompt("voice_mara", "A warm adult female voice.", "I will meet you at the gate.")
        selected = session.regenerate("voice_mara")
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/interactions"])
        self.assertNotIn("reference_clips", selected["creation"])

    def test_gemini_receives_a_young_character_described_by_sound_while_the_edit_keeps_its_words(self):
        calls = []
        designer = self.remote_designer([{"id": "voice_young_fixture"}], calls)
        session = self.session(designer_factory=lambda _: designer)
        prompt = "An adult actor voicing a nine-year-old boy: boyish, high and quick, about 9, curious."
        session.update_prompt("voice_mara", prompt, "I will meet you at the gate.")
        selected = session.regenerate("voice_mara")
        sent = calls[0][1]["voice"]["prompted"]["input"]
        self.assertEqual(sent, "A voice actor voicing a male: light, bright, high and quick, curious.")
        # The exact prompt sent is recorded; the user's own casting edit is unchanged.
        self.assertEqual(selected["creation"]["requested_description"], sent)
        self.assertEqual(session.rows()[0]["prompt"], prompt)

    def test_restart_missing_voice_preparation_confirms_absence_and_creates_fresh(self):
        pending, calls = self.pending_remote_voice()
        designer = self.remote_designer([{"id": "voice_restart_fresh"}], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        selected = restarted.ensure_ready("voice_mara")
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_restart_fresh")
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/voices", "/interactions"])
        cleanup = read_json(pending.parent / "gemini-voice-cleanup.json")
        self.assertTrue(cleanup["remote_deleted"])
        self.assertTrue(cleanup["confirmed_absent"])
        self.assertEqual(cleanup["voice_ids"], [])
        self.assertEqual(list(self.root.rglob("gemini-voice-pending.json")), [pending])
        self.assertFalse(list(self.root.rglob("gemini-cleanup-pending.json")))

    def test_interrupted_create_is_associated_before_any_attempt_record_exists(self):
        pending, calls = self.pending_remote_voice(interrupted=True)
        self.assertTrue((pending.parent / "casting-request.json").is_file())
        self.assertEqual(list(pending.parent.glob("attempt-*.json")), [])
        designer = self.remote_designer([{"id": "voice_after_interrupt"}], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        selected = restarted.ensure_ready("voice_mara")
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_after_interrupt")
        self.assertEqual(calls[0][0], "/voices")

    def test_missing_voice_preparation_cleans_repaired_id_before_new_creation(self):
        pending, calls = self.pending_remote_voice()
        value = read_json(pending)
        value["voice_id"] = "voice_repaired"
        write_json(pending, value)
        original = pending.read_bytes()
        designer = self.remote_designer([{"id": "voice_replacement"}], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        selected = restarted.ensure_ready("voice_mara")
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/voices", "/interactions"])
        self.assertEqual(calls[-1][1]["generation_config"]["speech_config"], [{"voice": "voice_replacement"}])
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_replacement")
        self.assertTrue(selected["verification"]["passed"])
        self.assertEqual(pending.read_bytes(), original)
        self.assertEqual(self.deleted_voices, ["voice_repaired", "voice_replacement"])
        for path in self.root.rglob("*.json"):
            self.assertNotIn(SECRET, path.read_text())

    def test_repaired_old_context_is_cleaned_before_creation_with_current_guidance(self):
        with patch("epub_tts_narrator.renderer.casting.audiobook_voice_prompt", side_effect=legacy_voice_prompt):
            pending, calls = self.pending_remote_voice()
        request_path = pending.parent / "casting-request.json"
        request = read_json(request_path)
        original_request = request_path.read_bytes()
        state = read_json(pending)
        state["voice_id"] = "voice_old_context_repaired"
        write_json(pending, state)
        designer = self.remote_designer([{"id": "voice_current_context"}], calls)
        selected = self.session(designer_factory=lambda _: designer).ensure_ready("voice_mara")
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/voices", "/interactions"])
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_current_context")
        self.assertEqual(selected["creation"]["requested_description"], audiobook_voice_prompt(request["prompt"]))
        self.assertEqual(request_path.read_bytes(), original_request)
        self.assertTrue(pending.exists())
        self.assertEqual(self.deleted_voices, ["voice_old_context_repaired", "voice_current_context"])

    def test_repaired_remote_id_cannot_be_reused_for_changed_description(self):
        pending, calls = self.pending_remote_voice()
        value = read_json(pending)
        value["voice_id"] = "voice_repaired"
        write_json(pending, value)
        designer = self.remote_designer([{"id": "voice_changed_prompt"}], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        prompt = "A completely different voice, low and gravelly."
        restarted.update_prompt("voice_mara", prompt)
        selected = restarted.ensure_ready("voice_mara")
        self.assertTrue(pending.exists())
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_changed_prompt")
        self.assertEqual(selected["creation"]["requested_description"], audiobook_voice_prompt(prompt))
        self.assertEqual(self.deleted_voices, ["voice_repaired", "voice_changed_prompt"])

    def test_pending_other_character_does_not_prevent_generation(self):
        pending, calls = self.pending_remote_voice()
        designer = self.remote_designer([{"id": "voice_lena_remote"}], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        selected = restarted.ensure_ready("voice_lena")
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_lena_remote")
        self.assertTrue(pending.exists())
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/voices", "/interactions"])

    def test_corrupt_pending_association_blocks_automatic_missing_voice_preparation(self):
        pending, calls = self.pending_remote_voice()
        path = pending.parent / "casting-request.json"
        request = read_json(path)
        request["voice_id"] = "voice_another_character"
        write_json(path, request)
        designer = self.remote_designer([], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        with self.assertRaisesRegex(ValueError, "Cannot identify the pending Gemini creation"):
            restarted.ensure_ready("voice_mara")
        self.assertEqual(len(calls), 1)
        self.assertTrue(pending.exists())

    def test_cleanup_journal_failure_keeps_original_pending_marker_and_blocks_creation(self):
        pending, calls = self.pending_remote_voice()
        value = read_json(pending)
        value["voice_id"] = "voice_repaired"
        write_json(pending, value)
        designer = self.remote_designer([{"id": "voice_after_cleanup_retry"}], calls)
        restarted = self.session(designer_factory=lambda _: designer)
        with patch("epub_tts_narrator.renderer.gemini_voice_design._write_state", side_effect=OSError("disk fixture")):
            with self.assertRaisesRegex(ValueError, "cleanup.*pending"):
                restarted.ensure_ready("voice_mara")
        self.assertTrue(pending.exists())
        self.assertEqual(read_json(pending)["voice_id"], "voice_repaired")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.deleted_voices, [])
        self.assertTrue(any("disk fixture" in notice for notice in self.notices))
        selected = self.session(designer_factory=lambda _: designer).ensure_ready("voice_mara")
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_after_cleanup_retry")
        self.assertEqual([endpoint for endpoint, _ in calls], ["/voices", "/voices", "/interactions"])
        self.assertEqual(self.deleted_voices, ["voice_repaired", "voice_after_cleanup_retry"])

    def test_explicit_regeneration_after_verification_failure_creates_a_fresh_remote_voice(self):
        calls = []
        designer = self.remote_designer([{"id": "voice_bad_take"}, {"id": "voice_new_take"}], calls)
        session = self.session(designer_factory=lambda _: designer)
        self.verifier.wrong = True
        with self.assertRaises((ValueError, RuntimeError)):
            session.ensure_ready("voice_mara")
        self.assertEqual(list(self.root.rglob("gemini-voice-pending.json")), [])
        self.verifier.wrong = False
        selected = session.regenerate("voice_mara")
        self.assertEqual(selected["creation"]["remote_voice_id"], "voice_new_take")
        self.assertEqual([endpoint for endpoint, _ in calls],
                         ["/voices", "/interactions", "/voices", "/interactions"])

    def test_failed_gemini_replacement_preserves_selected_voice(self):
        session = self.session()
        selected = session.ensure_ready("voice_mara")
        before = kept_audio.read_bytes(selected["reference_audio"])
        self.designer.error = RuntimeError("Gemini request failed")
        with self.assertRaises((ValueError, RuntimeError)):
            session.regenerate("voice_mara")
        current = session.store.load("voice_mara")
        self.assertEqual(current["asset_hash"], selected["asset_hash"])
        self.assertEqual(kept_audio.read_bytes(current["reference_audio"]), before)
        self.assertEqual(self.engine.calls, [])


if __name__ == "__main__":
    unittest.main()
