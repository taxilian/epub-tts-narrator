"""Renderer CLI tests exercise commands against fixture bundles without loading speech models."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from epub_tts_narrator.renderer.cli import chapter_numbers, doctor, main
from epub_tts_narrator.renderer.config import load_config
from epub_tts_narrator.cli import export_bundle
from test_contracts import valid_document
from audition_fixtures import prepare_document
from shared_fixtures import publish_cast_voices


class RendererCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = self.root / "renderer.toml"
        self.config.write_text(
            '[engine]\ncheckpoint="./tts-model"\n'
            '[verification]\nmodel="./asr-model"\n'
            '[voices]\nseries_id="test-series"\n'
        )
        self.bundle = self.root / "bundle"
        export_bundle(prepare_document(valid_document()), self.bundle)

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main([str(a) for a in args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_plan_never_initializes_model(self):
        with patch("epub_tts_narrator.renderer.engines.create_engine") as factory:
            status, output, error = self.run_cli("plan", self.bundle, "--config", self.config)
        self.assertEqual(status, 0, error)
        factory.assert_not_called()
        self.assertEqual(json.loads(output)["voices"], 2)

    def test_manual_pronunciation_set_and_list_need_no_analysis_provider_or_engine(self):
        from epub_tts_narrator.pronunciations import load_pronunciations

        with (patch("epub_tts_narrator.pronunciation_workflow.create_pronunciation_proposer",
                    side_effect=AssertionError("No pronunciation proposer")) as proposer,
              patch("epub_tts_narrator.pronunciation_workflow.OpenAICompatibleClient",
                    side_effect=AssertionError("No analysis network")) as client,
              patch("epub_tts_narrator.renderer.engines.create_engine",
                    side_effect=AssertionError("No TTS")) as engine):
            status, _, error = self.run_cli("pronunciations", self.bundle, "--config", self.config,
                                            "--action", "set", "--word", "Mara", "--say-as", "Mahrah")
            self.assertEqual(status, 0, error)
            status, _, error = self.run_cli("pronunciations", self.bundle, "--config", self.config,
                                            "--action", "list")

        self.assertEqual(status, 0, error)
        self.assertEqual(load_pronunciations(self.bundle)[0]["pronunciation"],
                         {"alphabet": "respelling", "value": "Mahrah"})
        proposer.assert_not_called()
        client.assert_not_called()
        engine.assert_not_called()

    def test_pronunciation_review_startup_needs_no_provider_and_generates_no_audio(self):
        with (patch("builtins.input", return_value="q"),
              patch("epub_tts_narrator.pronunciation_workflow.create_pronunciation_proposer",
                    side_effect=AssertionError("No pronunciation proposer")) as proposer,
              patch("epub_tts_narrator.pronunciation_workflow.OpenAICompatibleClient",
                    side_effect=AssertionError("No analysis network")) as client,
              patch("epub_tts_narrator.renderer.engines.create_engine",
                    side_effect=AssertionError("No TTS")) as engine):
            status, _, error = self.run_cli("pronunciations", self.bundle, "--config", self.config)

        self.assertEqual(status, 0, error)
        self.assertFalse((self.bundle / "pronunciations.json").exists())
        proposer.assert_not_called()
        client.assert_not_called()
        engine.assert_not_called()

    def test_scoped_pronunciation_without_saved_annotations_fails_without_generating_them(self):
        for scope in (("--class", "special"), ("--class", "name", "--name-id", "N1")):
            with self.subTest(scope=scope):
                status, _, error = self.run_cli("pronunciations", self.bundle, "--config", self.config,
                                                *scope, "--action", "set", "--word", "Mara",
                                                "--phonemes", "M AA1 R AH0")

                self.assertEqual(status, 2)
                self.assertIn("saved name-script.json annotations", error)
                self.assertFalse((self.bundle / "name-script.json").exists())
                self.assertFalse((self.bundle / "scoped-pronunciations.json").exists())

    def test_retired_pronunciation_discovery_is_rejected_before_provider_or_registry_work(self):
        with (patch("epub_tts_narrator.pronunciation_workflow.create_pronunciation_proposer",
                    side_effect=AssertionError("No pronunciation proposer")) as proposer,
              contextlib.redirect_stderr(io.StringIO())):
            with self.assertRaises(SystemExit):
                main(["pronunciations", str(self.bundle), "--action", "discover"])

        proposer.assert_not_called()
        self.assertFalse((self.bundle / "pronunciations.json").exists())

    def test_censorship_is_optional_in_shared_config_and_validated(self):
        from epub_tts_narrator.config import load_config as analyzer_config
        original = self.config.read_text()
        self.assertFalse(load_config(self.config)["censorship"]["enabled"])
        self.config.write_text(original + '[censorship]\nenabled=true\nwords=["Shit", "fuck"]\npreserve_ms=30\n')
        self.assertEqual(load_config(self.config)["censorship"]["words"], ["fuck", "shit"])
        self.assertEqual(load_config(self.config)["censorship"]["preserve_ms"], 30)
        analyzer_config(self.config)
        for field, value in (("enabled", '"yes"'), ("preserve_ms", "-1"),
                             ("max_preserved_fraction", "0.9"), ("words", '["two words"]')):
            with self.subTest(field=field):
                self.config.write_text(original + f'[censorship]\n{field}={value}\n')
                with self.assertRaisesRegex(ValueError, "censorship"):
                    load_config(self.config)

    def test_history_reuse_defaults_to_tolerant_and_accepts_only_known_modes(self):
        original = self.config.read_text()
        self.assertEqual(load_config(self.config)["render"]["history_reuse"], "tolerant")
        self.config.write_text(original + '[render]\nhistory_reuse="strict"\n')
        self.assertEqual(load_config(self.config)["render"]["history_reuse"], "strict")
        self.config.write_text(original + '[render]\nhistory_reuse="sometimes"\n')
        with self.assertRaisesRegex(ValueError, "history_reuse"):
            load_config(self.config)

    def test_assemble_censorship_flags_are_per_run_and_model_free_without_missing_alignment(self):
        self.config.write_text(self.config.read_text() + '[censorship]\nenabled=true\n')
        before = self.config.read_bytes()
        result = {"chapters": [{"number": 1, "audio_file": "saved.m4a"}]}
        for flag, expected in (("--censor", True), ("--no-censor", False)):
            with self.subTest(flag=flag), \
                 patch("epub_tts_narrator.renderer.workflow.assemble", return_value=result) as assemble, \
                 patch("epub_tts_narrator.renderer.engines.create_engine", side_effect=AssertionError("No TTS")), \
                 patch("epub_tts_narrator.renderer.verification.create_verifier", side_effect=AssertionError("No ASR")):
                code, output, error = self.run_cli("assemble", self.bundle, "--config", self.config,
                                                   flag, "--chapters-only", "--chapters", "1")
            self.assertEqual(code, 0, error)
            self.assertIn("Completed chapter 1: saved.m4a", output)
            self.assertIs(assemble.call_args.args[1]["censorship"]["enabled"], expected)
            self.assertTrue(assemble.call_args.kwargs["chapters_only"])
            self.assertEqual(self.config.read_bytes(), before)

    def test_assemble_censorship_does_not_require_synthesis_model_config(self):
        self.config.write_text('[censorship]\nenabled=true\n')
        with patch("epub_tts_narrator.renderer.workflow.assemble", return_value={"chapters": []}) as assemble:
            code, _, error = self.run_cli("assemble", self.bundle, "--config", self.config, "--chapters-only")
        self.assertEqual(code, 0, error)
        self.assertTrue(assemble.call_args.args[1]["censorship"]["enabled"])

    def test_chapter_server_maintenance_flag_is_explicit_and_defaults_off(self):
        for flags, expected in (([], False), (["--maintenance"], True)):
            with self.subTest(maintenance=expected), patch("epub_tts_narrator.renderer.chapter_server.serve") as serve:
                status, _, error = self.run_cli("serve-chapters", "--config", self.config, *flags)
            self.assertEqual(status, 0, error)
            self.assertIs(serve.call_args.kwargs["maintenance"], expected)

    def test_cache_report_is_read_only_and_never_initializes_models(self):
        checkpoint = self.root / "tts-model"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"model_type":"fish_drama3"}')
        (checkpoint / "model.safetensors").write_bytes(b"fixture weights; never loaded")
        original_config = self.config.read_text()
        for model in ("fishaudio/drama-3", "mlx-community/fish-audio-drama-3-4bit"):
            with self.subTest(model=model):
                self.config.write_text(original_config.replace(
                    '[engine]\n', '[engine]\nmodel=' + json.dumps(model) + '\n'))
                before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
                with (patch("epub_tts_narrator.renderer.engines.Drama3MLXEngine._load",
                            side_effect=AssertionError("No TTS")),
                      patch("epub_tts_narrator.renderer.mlx_audio_engine.MLXAudioDrama3Engine._load",
                            side_effect=AssertionError("No TTS")),
                      patch("epub_tts_narrator.renderer.model_setup.ModelSetup.ensure",
                            side_effect=AssertionError("No downloads")),
                      patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine",
                            side_effect=AssertionError("No local server")),
                      patch("epub_tts_narrator.renderer.verification.create_verifier",
                            side_effect=AssertionError("No ASR"))):
                    status, output, error = self.run_cli("cache-report", self.bundle,
                        "--config", self.config, "--chapters", "1", "--max-examples", "2")
                self.assertEqual(status, 0, error)
                self.assertGreater(json.loads(output)["summary"]["missing_voice_requests"], 0)
                self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_cache_report_rejects_invalid_example_limit_before_engine_creation(self):
        with patch("epub_tts_narrator.renderer.pool.create_render_engine") as factory:
            status, _, error = self.run_cli("cache-report", self.bundle,
                "--config", self.config, "--max-examples", "0")
        self.assertEqual(status, 2)
        self.assertIn("--max-examples must be", error)
        factory.assert_not_called()

    def test_cache_report_for_pool_never_contacts_workers_or_exposes_credentials(self):
        self.config.write_text(self.config.read_text() + '\n[[render_pool.workers]]\n'
            'name="other"\ntype="fish_http"\nurl="http://127.0.0.1:9999/v1/tts"\n'
            'api_key="private-worker-key"\n')
        with patch("epub_tts_narrator.renderer.fish_http.FishHTTPEngine.__init__",
                   side_effect=AssertionError("No worker connection")):
            status, output, error = self.run_cli("cache-report", self.bundle,
                                                "--config", self.config)
        self.assertEqual(status, 0, error)
        self.assertGreater(json.loads(output)["summary"]["missing_voice_requests"], 0)
        self.assertNotIn("private-worker-key", output + error)

    def test_unknown_engine_key_warns_and_plan_continues_with_same_configuration(self):
        expected = load_config(self.config)
        self.config.write_text(self.config.read_text().replace(
            '[engine]\n', '[engine]\nold_option="unused-model-setting"\n'))
        before = self.config.read_bytes()
        with patch("epub_tts_narrator.renderer.engines.create_engine") as factory:
            status, output, error = self.run_cli("plan", self.bundle, "--config", self.config)
        self.assertEqual(status, 0, error)
        self.assertIn("Warning: ignoring unknown configuration key engine.old_option.", error)
        self.assertNotIn("unused-model-setting", error)
        self.assertEqual(json.loads(output)["voices"], 2)
        factory.assert_not_called()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(load_config(self.config), expected)
        self.assertEqual(self.config.read_bytes(), before)

    def test_unknown_quality_fields_warn_without_dropping_known_thresholds(self):
        self.config.write_text(self.config.read_text()
                               + '[quality]\nmax_wer=0.1\nobsolete_threshold="private-value"\n')
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            config = load_config(self.config)
        self.assertEqual(config["quality"]["max_wer"], 0.1)
        self.assertNotIn("obsolete_threshold", config["quality"])
        self.assertIn("quality.obsolete_threshold", error.getvalue())
        self.assertNotIn("private-value", error.getvalue())

    def test_chapter_ranges_are_deduplicated_in_source_order(self):
        self.assertEqual(chapter_numbers("5, 1-3,3,2-4", 5), [1, 2, 3, 4, 5])
        self.assertEqual(chapter_numbers(" 3 ", 5), [3])
        for value in ("", "0", "-1", "2-1", "1,", "1,,2", "x", "1.5", "1-9999999999"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                chapter_numbers(value, 5)

    def test_chapter_aliases_resolve_to_manifest_boundaries(self):
        cases = (
            ("39-end", 92, list(range(39, 93))),
            ("start-3", 5, [1, 2, 3]),
            ("start-end", 5, [1, 2, 3, 4, 5]),
            ("start", 5, [1]),
            ("end", 5, [5]),
            (" END , 2-4, start, 4-end ", 5, [1, 2, 3, 4, 5]),
            ("start-end", 1, [1]),
        )
        for value, maximum, expected in cases:
            with self.subTest(value=value, maximum=maximum):
                self.assertEqual(chapter_numbers(value, maximum), expected)
        for value in ("end-start", "3-start", "end-2", "start-6", "39-end", "start-", "-end", "ending"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                chapter_numbers(value, 5)

    def test_plan_chapter_override_does_not_edit_global_config(self):
        before = self.config.read_bytes()
        for selection in ("1,1-1", "start-end"):
            with self.subTest(selection=selection):
                status, output, error = self.run_cli("plan", self.bundle, "--config", self.config,
                                                   "--chapters", selection)
                self.assertEqual(status, 0, error)
                # The spoken opening (numbered last+2) plays first, then
                # chapter 1, then the spoken ending.
                self.assertEqual([c["number"] for c in json.loads(output)["chapter_titles"]], [3, 1, 2])
                self.assertEqual(self.config.read_bytes(), before)

    def test_invalid_chapter_selection_stops_before_loading_models(self):
        with patch("epub_tts_narrator.renderer.engines.create_engine") as engine:
            status, _, error = self.run_cli("render", self.bundle, "--config", self.config,
                                             "--chapters", "2")
        self.assertEqual(status, 2)
        self.assertIn("--chapters", error)
        engine.assert_not_called()

    def test_render_stops_before_any_model_when_a_voice_has_no_recording(self):
        with (patch("epub_tts_narrator.renderer.model_setup.ModelSetup.ensure") as setup,
              patch("epub_tts_narrator.renderer.engines.create_engine") as engine,
              patch("epub_tts_narrator.renderer.workflow.render") as render):
            status, _, error = self.run_cli("render", self.bundle, "--config", self.config, "--chapters-only")
        self.assertEqual(status, 1, error)
        self.assertIn("have no recording yet", error)
        self.assertIn("make them in cast", error)
        setup.assert_not_called()
        engine.assert_not_called()
        render.assert_not_called()

    def test_chapters_only_passes_per_run_options_and_closes_models(self):
        publish_cast_voices(self.bundle, self.config)
        engine, verifier = Mock(), Mock()
        with (patch("epub_tts_narrator.renderer.model_setup.ModelSetup.ensure"),
              patch("epub_tts_narrator.renderer.engines.create_engine", return_value=engine),
              patch("epub_tts_narrator.renderer.verification.create_verifier", return_value=verifier),
              patch("epub_tts_narrator.renderer.workflow.render") as render):
            render.return_value = {"status": "chapters_complete", "chapter_count": 1,
                                   "chapters": [{"number": 1, "title": "Chapter One",
                                                 "audio_file": "/fixture/chapter.mp3"}]}
            status, output, error = self.run_cli("render", self.bundle, "--config", self.config,
                "--chapters", "1", "--chapters-only", "--chapter-format", "mp3", "--allow-review")
        self.assertEqual(status, 0, error)
        self.assertIn("Completed chapter audio", output)
        self.assertIn("Chapter 1: /fixture/chapter.mp3", output)
        config = render.call_args.args[1]
        self.assertEqual(config["render"]["chapter_numbers"], [1])
        self.assertEqual(config["render"]["chapter_format"], "mp3")
        self.assertIs(config["render"]["allow_review"], True)
        self.assertEqual(render.call_args.kwargs, {"chapters_only": True})
        engine.close.assert_called_once()
        verifier.close.assert_called_once()

    def test_chapters_only_summary_hides_chapters_that_produced_no_audio(self):
        publish_cast_voices(self.bundle, self.config)
        engine, verifier = Mock(), Mock()
        with (patch("epub_tts_narrator.renderer.model_setup.ModelSetup.ensure"),
              patch("epub_tts_narrator.renderer.engines.create_engine", return_value=engine),
              patch("epub_tts_narrator.renderer.verification.create_verifier", return_value=verifier),
              patch("epub_tts_narrator.renderer.workflow.render") as render):
            render.return_value = {"status": "chapters_complete", "chapter_count": 1,
                                   "chapters": [{"number": 1, "title": "Divider", "audio_file": None}]}
            status, output, error = self.run_cli("render", self.bundle, "--config", self.config,
                                                 "--chapters", "1", "--chapters-only", "--chapter-format", "mp3",
                                                 "--allow-review")
        self.assertEqual(status, 0, error)
        self.assertIn("Completed chapter audio", output)
        self.assertNotIn("Chapter 1 /", output)
        self.assertNotIn("empty", output)

    def test_assemble_chapters_only_summary_hides_chapters_without_audio(self):
        self.config.write_text(self.config.read_text() + '[render]\nrequire_cover=false\n')
        with (patch("epub_tts_narrator.renderer.engines.create_engine") as engine,
              patch("epub_tts_narrator.renderer.verification.create_verifier") as verifier,
              patch("epub_tts_narrator.renderer.workflow.assemble", create=True) as assemble):
            assemble.return_value = {"chapters": [{"number": 1, "audio_file": None}]}
            status, output, error = self.run_cli("assemble", self.bundle, "--config", self.config,
                                                 "--chapters", "1", "--chapters-only", "--chapter-format", "mp3")
        self.assertEqual(status, 0, error)
        self.assertNotIn("Completed chapter 1", output)
        self.assertNotIn("empty", output)
        engine.assert_not_called()
        verifier.assert_not_called()

    def test_single_book_remote_render_summary_hides_chapters_without_audio(self):
        self.config.write_text(self.config.read_text()
                               + '[remote_chapters]\nurl = "https://fixture.example"\n')
        result = {"chapters": [{"number": 1, "audio_file": None},
                               {"number": 1, "audio_file": "/work/remote-chapters/chapter-0001.m4a"}]}
        with patch("epub_tts_narrator.renderer.chapter_client.render_remote", return_value=result) as render:
            status, output, error = self.run_cli("render", self.bundle, "--config", self.config,
                                                 "--chapters", "1", "--chapters-only")
        self.assertEqual(status, 0, error)
        render.assert_called_once()
        self.assertEqual([line for line in output.splitlines() if "chapter" in line.lower()],
                         ["Completed chapter 1: /work/remote-chapters/chapter-0001.m4a"])

    def test_plan_display_lists_only_chapters_with_speech_work(self):
        plan = {"book": {"title": "Fixture"}, "chapters": [
            {"number": 1, "title": "One", "chunks": [{"chunk_id": "c1"}]},
            {"number": 2, "title": "Truly empty", "chunks": []}],
            "voice_ids": ["v1"], "partial_book": False, "review_items": 0, "errors": []}
        with patch("epub_tts_narrator.renderer.workflow.make_render_plan", return_value=plan):
            status, output, error = self.run_cli("plan", self.bundle, "--config", self.config)
        self.assertEqual(status, 0, error)
        record = json.loads(output)
        self.assertEqual(record["chapters"], 1)
        self.assertEqual(record["chunks"], 1)
        self.assertEqual(record["chapter_titles"], [{"number": 1, "title": "One"}])

    def test_assemble_does_not_create_any_model(self):
        self.config.write_text(self.config.read_text() + '[render]\nrequire_cover=false\n')
        with (patch("epub_tts_narrator.renderer.engines.create_engine") as engine,
              patch("epub_tts_narrator.renderer.verification.create_verifier") as verifier,
              patch("epub_tts_narrator.renderer.workflow.assemble", create=True) as assemble):
            status, output, error = self.run_cli("assemble", self.bundle, "--config", self.config,
                                               "--chapters", "1", "--chapter-format", "mp3")
        self.assertEqual(status, 0, error)
        self.assertIn("Completed audiobook", output)
        self.assertEqual(assemble.call_args.args[1]["render"]["chapter_format"], "mp3")
        engine.assert_not_called()
        verifier.assert_not_called()

    def test_review_notes_need_no_override_and_missing_speech_still_blocks(self):
        self.config.write_text(self.config.read_text() + '[render]\nrequire_cover=false\n')
        document = valid_document()
        document["segments"][1]["attribution"]["review_required"] = True
        flagged = self.root / "flagged"
        export_bundle(document, flagged, allow_review=True)
        with patch("epub_tts_narrator.renderer.workflow.assemble", create=True) as assemble:
            status, _, error = self.run_cli("assemble", flagged, "--config", self.config)
            self.assertEqual(status, 0, error)
            assemble.assert_called_once()
            status, _, error = self.run_cli("assemble", flagged, "--config", self.config, "--allow-review")
            self.assertEqual(status, 0, error)
        document["segments"][1].update(role_id=None, voice_id=None)
        document["segments"][1]["attribution"].update(basis="unresolved")
        unassigned = self.root / "unassigned"
        export_bundle(document, unassigned, allow_review=True)
        with patch("epub_tts_narrator.renderer.workflow.assemble", create=True) as assemble:
            status, _, error = self.run_cli("assemble", unassigned, "--config", self.config, "--allow-review")
        self.assertEqual(status, 2)
        self.assertIn("Missing voice", error)
        assemble.assert_not_called()

    def test_omitted_review_flag_preserves_global_setting(self):
        with self.config.open("a") as stream:
            stream.write('[render]\nallow_review=true\nrequire_cover=false\n')
        with patch("epub_tts_narrator.renderer.workflow.assemble", create=True) as assemble:
            status, _, error = self.run_cli("assemble", self.bundle, "--config", self.config)
        self.assertEqual(status, 0, error)
        self.assertIs(assemble.call_args.args[1]["render"]["allow_review"], True)

    def test_failed_render_closes_verifier_and_engine_even_if_cleanup_fails(self):
        publish_cast_voices(self.bundle, self.config)
        self.config.write_text(self.config.read_text() + '[render]\nrequire_cover=false\n')
        engine, verifier = Mock(), Mock()
        verifier.close.side_effect = RuntimeError("cleanup fixture")
        with (patch("epub_tts_narrator.renderer.model_setup.ModelSetup.ensure"),
              patch("epub_tts_narrator.renderer.engines.create_engine", return_value=engine),
              patch("epub_tts_narrator.renderer.verification.create_verifier", return_value=verifier),
              patch("epub_tts_narrator.renderer.workflow.render", side_effect=RuntimeError("render fixture"))):
            status, _, error = self.run_cli("render", self.bundle, "--config", self.config)
        self.assertEqual(status, 2)
        self.assertIn("render fixture", error)
        self.assertIn("cleanup fixture", error)
        engine.close.assert_called_once()
        verifier.close.assert_called_once()

    def test_fatal_failure_reports_type_location_and_redacts_configured_secrets(self):
        self.config.write_text(self.config.read_text() + '\n[[render_pool.workers]]\n'
            'name="other"\ntype="fish_http"\nurl="http://127.0.0.1:9999/v1/tts"\n'
            'api_key="private-worker-key"\n')
        with patch("epub_tts_narrator.renderer.cli.load_bundle",
                   side_effect=RuntimeError("unreadable bundle: private-worker-key")):
            status, _, error = self.run_cli("render", self.bundle, "--config", self.config)
        self.assertEqual(status, 2)
        self.assertIn("Renderer stopped: RuntimeError: unreadable bundle: [REDACTED]", error)
        self.assertNotIn("private-worker-key", error)
        self.assertIn("at _main (", error)
        self.assertRegex(error, r"cli\.py:\d+")
        self.assertNotIn("bundle = load_bundle", error)

    def test_provider_failure_reports_type_location_and_keeps_cache_note(self):
        from epub_tts_narrator.provider import ProviderError
        with patch("epub_tts_narrator.renderer.cli.load_bundle",
                   side_effect=ProviderError("provider unreachable fixture")):
            status, _, error = self.run_cli("render", self.bundle, "--config", self.config)
        self.assertEqual(status, 2)
        self.assertIn("Renderer stopped: ProviderError: provider unreachable fixture", error)
        self.assertIn("at _main (", error)
        self.assertIn("Validated text-model responses remain cached", error)

    def test_render_loudness_and_encoding_defaults_and_validation(self):
        settings = load_config(self.config)["render"]
        self.assertIs(settings["normalize_loudness"], True)
        self.assertEqual((settings["target_lufs"], settings["true_peak_db"]), (-20.0, -1.5))
        self.assertEqual((settings["aac_bitrate"], settings["mp3_bitrate"]), ("128k", "128k"))
        before = self.config.read_text()
        invalid = {"normalize_loudness": ("1", '"true"'),
                   "target_lufs": ("nan", "inf", "true", "-41", "-9"),
                   "true_peak_db": ("nan", "true", "-10", "1"),
                   "aac_bitrate": ('""', '"0k"', '"128"', '"1M"', "128"),
                   "mp3_bitrate": ('"-1k"', '"128k -y"', '"1000k"', "false")}
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    self.config.write_text(before + f"[render]\n{key}={value}\n")
                    with self.assertRaisesRegex(ValueError, key):
                        load_config(self.config)
        self.config.write_text(before + '[render]\nnormalize_loudness=false\ntarget_lufs=-24\n'
                               'true_peak_db=-2\naac_bitrate="96k"\nmp3_bitrate="192k"\n')
        self.assertEqual(load_config(self.config)["render"]["aac_bitrate"], "96k")

    def test_series_mismatch_blocks_voice_creation_before_model(self):
        manifest_path = self.bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["provenance"]["series"] = {"series_id": "another-series"}
        manifest_path.write_text(json.dumps(manifest))
        with patch("epub_tts_narrator.renderer.engines.create_engine") as factory:
            status, output, error = self.run_cli("create-voices", self.bundle, "--config", self.config)
        self.assertEqual(status, 2)
        self.assertIn("series", error)
        factory.assert_not_called()
        self.assertFalse((self.root / "voices").exists())

    def test_pause_normalization_settings_have_defaults_and_strict_types(self):
        settings = load_config(self.config)["render"]
        self.assertIs(settings["normalize_pauses"], True)
        self.assertIs(settings["normalize_take_pauses"], True)
        self.assertEqual((settings["sentence_pause_ms"], settings["clause_pause_ms"]), (500, 250))
        before = self.config.read_text()
        invalid = {
            "paragraph_synthesis": ("1", '"true"'),
            "max_paragraph_chars": ("319", "1501", "1000.0", "true"),
            "normalize_pauses": ("1", '"true"'),
            "normalize_take_pauses": ("1", '"true"'),
            "sentence_pause_ms": ("-1", "5001", "220.0", "true", "nan"),
            "clause_pause_ms": ("-1", "5001", "100.0", "false", "inf"),
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    self.config.write_text(before + f"[render]\n{key}={value}\n")
                    with self.assertRaisesRegex(ValueError, key):
                        load_config(self.config)
        self.config.write_text(before + '[render]\nnormalize_pauses=false\n'
                               'sentence_pause_ms=300\nclause_pause_ms=0\n')
        settings = load_config(self.config)["render"]
        self.assertIs(settings["normalize_pauses"], False)
        self.assertEqual((settings["sentence_pause_ms"], settings["clause_pause_ms"]), (300, 0))
        # These controls also remain valid in the one shared global file when
        # the analyzer reads it; no book-specific configuration is required.
        from epub_tts_narrator.config import load_config as load_analyzer_config
        load_analyzer_config(self.config)

    def test_config_paths_are_relative_to_file_not_cwd_or_environment(self):
        with patch.dict("os.environ", {"AUDIOBOOK_OUTPUT_DIR": "/wrong", "FISH_CHECKPOINT": "/wrong"}):
            config = load_config(self.config)
        self.assertEqual(config["engine"]["checkpoint"], str(self.root / "tts-model"))
        self.assertEqual(config["render"]["output_dir"], str(self.root / "audiobook"))

    def test_config_rejects_pauses_outside_assembly_contract(self):
        with self.config.open("a") as stream:
            stream.write('[render]\nparagraph_pause_ms=5001\n')
        with self.assertRaisesRegex(ValueError, "paragraph_pause"):
            load_config(self.config)

    def test_both_tools_reject_global_voice_aliases_including_empty_table(self):
        from epub_tts_narrator.config import load_config as load_analyzer_config
        original = self.config.read_text()
        for policy in ('[voices.aliases]\n', '[voices.aliases]\nsource="target"\n'):
            self.config.write_text(original + policy)
            for loader in (load_config, load_analyzer_config):
                with self.subTest(policy=policy, loader=loader.__module__), self.assertRaisesRegex(
                        ValueError, "book-specific.*global configuration"):
                    loader(self.config)

    def test_config_rejects_model_and_work_overlap(self):
        with self.config.open("a") as stream:
            stream.write('[render]\nwork_dir="./tts-model/work"\n')
        with self.assertRaisesRegex(ValueError, "overlap"):
            load_config(self.config)

    def test_doctor_reports_missing_models_without_loading_them(self):
        with patch("epub_tts_narrator.renderer.engines.create_engine") as factory:
            status, output, _ = self.run_cli("doctor", "--config", self.config)
        self.assertEqual(status, 2)
        self.assertFalse(json.loads(output)["ready"])
        factory.assert_not_called()

    def test_doctor_says_which_local_voice_designers_are_missing_and_needs_only_the_chosen_one(self):
        status, output, _ = self.run_cli("doctor", "--config", self.config)
        report = json.loads(output)
        self.assertEqual(set(report["local_voice_designers"]), {"qwen3", "fireredtts3", "moss", "zonos3"})
        self.assertIn("hf download", report["local_voice_designers"]["moss"])
        self.assertNotIn("voice_designer", report["checks"])
        with self.config.open("a") as stream:
            stream.write('[voice_design]\ntype="moss"\n')
        status, output, _ = self.run_cli("doctor", "--config", self.config)
        self.assertEqual(status, 2)
        self.assertIs(json.loads(output)["checks"]["voice_designer"], False)

    def test_preset_plugin_can_have_options_without_a_checkpoint(self):
        self.config.write_text(
            '[engine]\ntype="future-plugin"\n[engine.options]\nvoice="stock-a"\n'
            '[verification]\nmodel="./asr-model"\n[voices]\nseries_id="test"\n'
        )
        config = load_config(self.config)
        self.assertIsNone(config["engine"]["checkpoint"])
        self.assertEqual(config["engine"]["options"], {"voice": "stock-a"})

    def set_reference_model(self, toml_value):
        self.config.write_text(
            '[engine]\ncheckpoint="./tts-model"\n'
            '[verification]\nmodel="./asr-model"\n'
            f'reference_model={toml_value}\n'
            '[voices]\nseries_id="test-series"\n')

    def test_reference_model_is_optional_and_relative_to_config_file(self):
        self.assertIsNone(load_config(self.config)["verification"]["reference_model"])
        self.set_reference_model('"./parakeet-model"')
        with patch.dict("os.environ", {"REFERENCE_MODEL": "/wrong"}):
            config = load_config(self.config)
        self.assertEqual(config["verification"]["reference_model"], str(self.root / "parakeet-model"))

    def test_reference_model_rejects_blank_or_nonpath_values(self):
        for value in ('""', '"   "', "true", "42", "[]"):
            with self.subTest(value=value):
                self.set_reference_model(value)
                with self.assertRaisesRegex(ValueError, "verification.reference_model"):
                    load_config(self.config)

    def test_reference_model_cannot_overlap_writable_stores(self):
        for value in ('"./voices"', '"./voices/model"', '"./render-work/model"',
                      '"./audiobook/model"', '"."'):
            with self.subTest(value=value):
                self.set_reference_model(value)
                with self.assertRaisesRegex(ValueError, "distinct|overlap"):
                    load_config(self.config)

    def test_doctor_reports_optional_reference_model_files_without_loading_models(self):
        self.set_reference_model('"./parakeet-model"')
        config = load_config(self.config)
        with (patch("epub_tts_narrator.renderer.engines.create_engine") as engine,
              patch("epub_tts_narrator.renderer.cli.metadata.version", return_value="test"),
              patch("epub_tts_narrator.renderer.cli.shutil.which", return_value="/usr/bin/fixture")):
            missing = doctor(config)
            reference = self.root / "parakeet-model"
            reference.mkdir()
            (reference / "config.json").write_text("{}")
            config_only = doctor(config)
            (reference / "model.safetensors").write_bytes(b"fixture weights")
            available = doctor(config)
        self.assertFalse(missing["reference_verification"]["available"])
        self.assertFalse(missing["checks"]["reference_asr_config"])
        self.assertFalse(missing["checks"]["reference_asr_weights"])
        self.assertFalse(config_only["reference_verification"]["available"])
        self.assertTrue(available["reference_verification"]["available"])
        self.assertEqual(available["reference_verification"]["model"], str(reference))
        self.assertTrue(available["checks"]["reference_asr_config"])
        self.assertTrue(available["checks"]["reference_asr_weights"])
        engine.assert_not_called()

    def test_doctor_names_what_cohere_transcribe_lacks_and_needs_no_whisper(self):
        from epub_tts_narrator.renderer.cohere_asr import FILES
        config = load_config(self.config)
        model = self.root / "cohere-model"
        config["verification"].update(type="mlx_cohere", model=str(model))
        self.assertFalse(doctor(config)["checks"]["recognizer_files"])
        for name in (*FILES, "model.safetensors"):
            (model / name).parent.mkdir(parents=True, exist_ok=True)
            (model / name).write_text("{}")
        report = doctor(config)
        self.assertTrue(report["checks"]["recognizer_files"] and report["checks"]["recognizer_weights"])
        self.assertNotIn("mlx-whisper", report["packages"])
        self.assertFalse([name for name in report["checks"] if name.startswith("whisper_")])

    def test_doctor_does_not_require_unconfigured_reference_model(self):
        report = doctor(load_config(self.config))
        self.assertEqual(report["reference_verification"],
                         {"configured": False, "model": None, "available": None})
        self.assertNotIn("reference_asr_config", report["checks"])
        self.assertNotIn("reference_asr_weights", report["checks"])
