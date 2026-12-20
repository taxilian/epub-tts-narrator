"""Staged rendering retains verified chapters across independent runs and failures."""

from pathlib import Path
from copy import deepcopy
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from epub_tts_narrator.renderer.assembly import probe_audio
from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
from epub_tts_narrator.renderer.common import digest, file_hash, read_json, write_json
from epub_tts_narrator.renderer.voices import VoiceStore
from epub_tts_narrator.renderer.workflow import RenderBlocked, assemble
from shared_fixtures import render_after_casting as render
from epub_tts_narrator.cli import export_bundle
from shared_fixtures import renderer_config
from test_chapter_export import chapter_document
from test_renderer_workflow import FixtureEngine, FixtureVerifier, FFMPEG, FFPROBE
from audition_fixtures import prepare_bundle
from epub_tts_narrator.renderer.stored_audio import audio_hash
from epub_tts_narrator.renderer import stored_audio


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg and ffprobe are required")
class StagedWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        document = chapter_document([
            ("CHAPTER ONE", "heading", "p"),
            ("The lantern shone above the quiet harbor.", "narration", "p"),
            ("CHAPTER TWO", "heading", "p"),
            ("At dawn the boat returned safely to shore.", "narration", "p"),
        ])
        export_bundle(document, self.root / "bundle")
        self.bundle = prepare_bundle(load_bundle(self.root / "bundle"))
        self.config = renderer_config(self.root, series_id="staged-fixture")
        self.engine = FixtureEngine({})
        self.verifier = FixtureVerifier(self.engine.fixture_transcripts)
        self.messages = []

    def chapters(self):
        return render(self.bundle, self.config, self.engine, self.verifier,
                      chapters_only=True, notify=self.messages.append)

    def package(self):
        return assemble(self.bundle, self.config, notify=self.messages.append)

    def checkpoint(self, number=1):
        return self.root / "work" / "completed-chapters" / f"chapter-{number:04d}.json"

    def stale_checkpoint_with_newer_accepted_take(self, request_hash, *, seed_offset=1000):
        checkpoint = self.checkpoint()
        stale = checkpoint.read_bytes()
        directory = self.root / "work" / "clips" / request_hash
        accepted = read_json(directory / "accepted.json")
        stored_audio.remove_audio((directory / accepted["audio_file"]))
        write = self.engine._write

        def replacement_take(text, path, seed):
            return write(text, path, seed + seed_offset)

        with patch.object(self.engine, "_write", side_effect=replacement_take):
            self.chapters()
        checkpoint.write_bytes(stale)

    def test_chapters_only_then_model_free_assembly_preserve_exact_audio_and_sync(self):
        result = self.chapters()
        self.assertEqual(result["status"], "chapters_complete")
        self.assertEqual(result["chapter_count"], 2)
        self.assertFalse((self.root / "output").exists())
        for chapter in result["chapters"]:
            self.assertTrue(Path(chapter["audio_file"]).is_file())
        count = len(self.engine.speech_calls), len(self.verifier.calls)
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("No ASR/TTS")):
            final = self.package()
        self.assertEqual(count, (len(self.engine.speech_calls), len(self.verifier.calls)))
        self.assertEqual(final["status"], "complete")
        self.assertFalse(final["partial_book"])
        for c in result["chapters"]:
            self.assertEqual(audio_hash(c["audio_file"]),
                             audio_hash(self.root / "output" / "chapters" / f"chapter-{c['number']:04d}.m4a"))
        output = self.root / "output"
        book_path = output / final["audio"]["audiobook"]["path"]
        self.assertEqual(len(probe_audio(book_path, ffprobe=FFPROBE)["chapters"]), 2)
        sync = read_json(output / "sync.json")
        self.assertEqual(len(sync["segments"]), 4)
        self.assertEqual(len(read_json(output / "verification.json")), 4)
        self.assertTrue(all(c["normalization"]["status"] == "normalized" for c in sync["chapters"]))

    def test_local_completed_chapters_have_stable_work_links_before_and_after_assembly(self):
        self.chapters()
        checkpoint = read_json(self.checkpoint(1))
        self.assertTrue(checkpoint["audio_file"].endswith("/chapter-0001.m4a"))
        self.assertTrue(stored_audio.audio_exists(self.root / "work" / "chapters" / checkpoint["cache_key"] / "chapter-0001.wav"))
        for number in (1, 2):
            link = self.root / "work" / "chapter-links" / f"chapter-{number:02d}.m4a"
            self.assertTrue(link.is_symlink())
            self.assertFalse(os.path.isabs(os.readlink(link)))
            self.assertTrue(link.resolve().is_file())
            self.assertEqual(link.resolve(), Path(read_json(self.checkpoint(number))["audio_file"]).resolve())
            self.assertNotIn("/output/", os.readlink(link))
        first_target = os.readlink(self.root / "work" / "chapter-links/chapter-01.m4a")
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("No ASR/TTS")):
            self.chapters()
        self.assertEqual(os.readlink(self.root / "work" / "chapter-links/chapter-01.m4a"), first_target)
        self.package()
        self.assertEqual(os.readlink(self.root / "work" / "chapter-links/chapter-01.m4a"), first_target)
        for number in (1, 2):
            self.assertTrue((self.root / "output" / "chapter-links" / f"chapter-{number:02d}.m4a").is_symlink())

    def test_selected_chapters_from_separate_runs_assemble_with_original_numbers(self):
        self.config["render"]["chapter_numbers"] = [2]
        second = self.chapters()
        self.assertEqual(second["chapters"][0]["number"], 2)
        self.assertTrue(second["partial_book"])
        second_path = second["chapters"][0]["audio_file"]
        self.config["render"]["chapter_numbers"] = []
        with self.assertRaisesRegex(RenderBlocked, "have not finished rendering: 1"):
            self.package()
        self.config["render"]["chapter_numbers"] = [1]
        self.chapters()
        self.config["render"]["chapter_numbers"] = []
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("No generation")):
            result = self.chapters()
        self.assertEqual(result["chapters"][1]["audio_file"], second_path)
        final = self.package()
        self.assertFalse(final["partial_book"])
        self.assertEqual([c["number"] for c in final["audio"]["chapters"]], [1, 2])

    def test_partial_book_keeps_source_chapter_filenames(self):
        self.config["render"]["chapter_numbers"] = [2]
        self.chapters()
        final = self.package()
        self.assertTrue(final["partial_book"])
        self.assertTrue((self.root / "output" / "chapters" / "chapter-0002.m4a").is_file())
        self.assertFalse((self.root / "output" / "chapters" / "chapter-0001.m4a").exists())
        self.assertEqual(final["audio"]["chapters"][0]["ordinal"], 1)

    def test_assembly_can_make_mp3_chapters_from_saved_pcm_without_models(self):
        chapters = self.chapters()
        self.config["render"]["chapter_format"] = "mp3"
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("No ASR/TTS")):
            final = self.package()
        self.assertEqual(final["audio"]["chapter_format"], "mp3")
        for chapter in chapters["chapters"]:
            self.assertTrue(Path(chapter["audio_file"]).is_file())
            encoded = self.root / "output" / "chapters" / f"chapter-{chapter['number']:04d}.mp3"
            streams = probe_audio(encoded, ffprobe=FFPROBE)["streams"]
            self.assertEqual(next(s for s in streams if s["codec_type"] == "audio")["codec_name"], "mp3")
        self.assertEqual(final["audio"]["audiobook"]["codec"], "aac")

    def test_recasting_a_voice_blocks_stale_assembly_and_renders_new_speech(self):
        self.chapters()
        store = VoiceStore(self.config["voices"]["directory"], "staged-fixture")
        voice_id = make_plan(self.bundle, self.config)["voice_ids"][0]
        old = store.load(voice_id)
        reference = self.root / "replacement.wav"
        self.engine._write(old["reference_text"], reference, 1234)
        store.publish_candidate(voice_id, old["profile"], reference, old["reference_text"],
                                self.engine.identity, {"passed": True}, {"fixture": True},
                                candidate_id="a" * 32)
        store.select_candidate(voice_id, "a" * 32)
        self.assertNotEqual(old["asset_hash"], store.load(voice_id)["asset_hash"])
        with self.assertRaisesRegex(RenderBlocked, "is stale"):
            self.package()
        before = len(self.engine.speech_calls)
        self.chapters()
        self.assertEqual(len(self.engine.speech_calls) - before, 4)
        self.assertEqual(self.package()["status"], "complete")

    def test_later_interruption_preserves_first_chapter_and_skips_it_on_resume(self):
        self.engine.interrupt_speech_number = 3
        with self.assertRaises(KeyboardInterrupt):
            self.chapters()
        first = read_json(self.checkpoint())
        self.assertTrue(Path(first["audio_file"]).is_file())
        self.assertFalse(self.checkpoint(2).exists())
        checksum = audio_hash(first["audio_file"])
        self.engine.interrupt_speech_number = None
        self.chapters()
        self.assertEqual(audio_hash(first["audio_file"]), checksum)
        self.assertEqual(len(self.engine.speech_calls), 5)
        self.assertTrue(any("Reusing completed chapter 1 / 2" in item for item in self.messages))
        self.assertFalse((self.root / "work" / ".render.lock").exists())

    def test_failed_final_encoding_preserves_all_completed_chapters_for_assembly(self):
        with patch("epub_tts_narrator.renderer.workflow.package_audio", side_effect=ValueError("encoding failed")):
            with self.assertRaisesRegex(ValueError, "encoding failed"):
                render(self.bundle, self.config, self.engine, self.verifier, notify=self.messages.append)
        self.assertTrue(self.checkpoint(1).is_file())
        self.assertTrue(self.checkpoint(2).is_file())
        self.assertFalse((self.root / "output").exists())
        self.assertEqual(self.package()["status"], "complete")

    def test_changed_pacing_recomposes_without_tts_or_asr(self):
        first = self.chapters()
        before = {str(path): path.read_bytes()
                  for path in (self.root / "work" / "clips").rglob("accepted.json")}
        self.config["render"]["sentence_pause_ms"] += 20
        with patch.object(self.engine, "synthesize", side_effect=AssertionError("No TTS")), \
             patch.object(self.verifier, "transcribe", side_effect=AssertionError("No ASR")):
            second = self.chapters()
        self.assertNotEqual(first["chapters"][0]["cache_directory"],
                            second["chapters"][0]["cache_directory"])
        self.assertEqual(before, {str(path): path.read_bytes()
                                  for path in (self.root / "work" / "clips").rglob("accepted.json")})

    def test_deleted_chapter_directory_is_rebuilt_without_new_tts_or_asr(self):
        first = self.chapters()
        folder = Path(first["chapters"][0]["cache_directory"])
        pcm_hash = audio_hash(folder / "chapter-0001.wav")
        untouched_checkpoint = self.checkpoint(2).read_bytes()
        accepted = {str(path): path.read_bytes()
                    for path in (self.root / "work" / "clips").rglob("accepted.json")}
        shutil.rmtree(folder)
        with (patch.object(self.engine, "synthesize", side_effect=AssertionError("No TTS")),
              patch.object(self.verifier, "transcribe", side_effect=AssertionError("No ASR"))):
            rebuilt = self.chapters()
        self.assertEqual(rebuilt["chapters"][0]["audio_file"], first["chapters"][0]["audio_file"])
        self.assertTrue(Path(rebuilt["chapters"][0]["audio_file"]).is_file())
        self.assertEqual(audio_hash(folder / "chapter-0001.wav"), pcm_hash)
        self.assertEqual(self.checkpoint(2).read_bytes(), untouched_checkpoint)
        self.assertEqual(accepted, {str(path): path.read_bytes()
                                   for path in (self.root / "work" / "clips").rglob("accepted.json")})

    def test_deleted_chapter_output_does_not_hide_invalid_checkpoint_verification(self):
        first = self.chapters()
        original = read_json(self.checkpoint())
        shutil.rmtree(Path(first["chapters"][0]["cache_directory"]))
        for corruption in ("missing_entry", "failed_report", "wrong_chunk"):
            with self.subTest(corruption=corruption):
                record = deepcopy(original)
                del record["record_sha256"]
                if corruption == "missing_entry":
                    record["acceptance"].pop()
                elif corruption == "failed_report":
                    record["acceptance"][0]["report"]["passed"] = False
                else:
                    record["acceptance"][0]["chunk_id"] = "different-chunk"
                write_json(self.checkpoint(), dict(record, record_sha256=digest(record)))
                with self.assertRaisesRegex(RenderBlocked, "verification"):
                    self.chapters()

    def test_link_collision_does_not_overwrite_ordinary_file_or_abort_chapter(self):
        first = self.chapters()
        link = self.root / "work" / "chapter-links/chapter-01.m4a"
        link.unlink()
        link.write_text("keep this file")
        original = link.read_text()
        resumed = self.chapters()
        self.assertEqual(link.read_text(), original)
        self.assertFalse(link.is_symlink())
        self.assertEqual(resumed["chapters"][0]["audio_file"], first["chapters"][0]["audio_file"])
        self.assertTrue(any("Chapter link not created" in message for message in self.messages))

    def test_assembly_rejects_changed_generation_or_normalization_settings(self):
        self.chapters()
        for section, name, value in (
            ("render", "seed", 123), ("render", "paragraph_pause_ms", 900),
            ("render", "target_lufs", -22), ("engine", "temperature", 0.1),
        ):
            with self.subTest(section=section, name=name):
                old = self.config[section].get(name)
                self.config[section][name] = value
                with self.assertRaisesRegex(RenderBlocked, "is stale"):
                    self.package()
                self.config[section][name] = old
        self.assertFalse((self.root / "output").exists())

    def test_changed_quality_or_verifier_reuses_completed_chapters_without_models_or_encoding(self):
        original = self.chapters()
        checkpoints = [self.checkpoint(number).read_bytes() for number in (1, 2)]
        self.config["quality"]["min_duration_seconds"] = 2.0
        self.config["verification"]["language"] = "fr"
        self.verifier = FixtureVerifier(self.engine.fixture_transcripts, version=2)
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("No ASR/TTS")), \
             patch("epub_tts_narrator.renderer.workflow.prepare_chapter", side_effect=AssertionError("No reencoding")):
            resumed = self.chapters()
            final = self.package()
        self.assertEqual(original["chapters"], resumed["chapters"])
        self.assertEqual(checkpoints, [self.checkpoint(number).read_bytes() for number in (1, 2)])
        self.assertEqual(final["status"], "complete")
        self.assertEqual(self.verifier.calls, [])
        self.assertEqual(final["verification_policy"], "preserve_successful_acceptance")
        self.assertEqual(final["verification_provenance"]["reports"], "verification.json")

    def test_separately_accepted_chapters_can_assemble_across_verifier_changes(self):
        self.config["render"]["chapter_numbers"] = [1]
        self.chapters()
        self.config["render"]["chapter_numbers"] = [2]
        self.verifier = FixtureVerifier(self.engine.fixture_transcripts, version=2)
        self.config["quality"]["max_wer"] = 0.05
        self.chapters()
        self.config["render"]["chapter_numbers"] = []
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("No ASR/TTS")):
            self.assertEqual(self.package()["status"], "complete")

    def test_deleting_one_accepted_clip_regenerates_only_it_in_completed_chapter(self):
        self.chapters()
        clip_directory = next((self.root / "work" / "clips").iterdir())
        accepted = read_json(clip_directory / "accepted.json")
        stored_audio.remove_audio((clip_directory / accepted["audio_file"]))
        before = len(self.engine.speech_calls), len(self.verifier.calls)
        with self.assertRaisesRegex(RenderBlocked, "saved clip.*removed"):
            self.package()
        self.chapters()
        self.assertEqual(len(self.engine.speech_calls) - before[0], 1)
        self.assertEqual(len(self.verifier.calls) - before[1], 1)
        self.assertEqual(self.package()["status"], "complete")

    def test_title_retag_still_rejects_changed_accepted_audio(self):
        self.chapters()
        self.bundle["chapters"][0]["entry"]["title"] = "Chapter Eight"
        record = read_json(self.checkpoint())
        request_hash = record["acceptance"][0]["request_hash"]
        clip_directory = self.root / "work" / "clips" / request_hash
        accepted = read_json(clip_directory / "accepted.json")
        wav = clip_directory / accepted["audio_file"]
        wav.write_bytes(stored_audio.read_bytes(wav)[:-2] + b"xx")
        with patch.object(self.engine, "synthesize", side_effect=AssertionError("No TTS")), \
             patch.object(self.verifier, "transcribe", side_effect=AssertionError("No ASR")):
            for action in (self.package, self.chapters):
                with self.subTest(action=action), self.assertRaisesRegex(RenderBlocked, "Cached audio changed"):
                    action()

    def test_changed_constituent_clip_is_not_hidden_by_complete_chapter(self):
        self.chapters()
        clip_directory = next((self.root / "work" / "clips").iterdir())
        accepted = read_json(clip_directory / "accepted.json")
        wav = clip_directory / accepted["audio_file"]
        wav.write_bytes(stored_audio.read_bytes(wav)[:-2] + b"xx")
        for action in (self.package, self.chapters):
            with self.subTest(action=action), self.assertRaisesRegex(RenderBlocked, "Cached audio changed"):
                action()

    def test_newer_accepted_take_makes_completed_chapter_stale_and_rebuilds_from_cache(self):
        self.chapters()
        record = read_json(self.checkpoint())
        request_hash = record["acceptance"][0]["request_hash"]
        self.stale_checkpoint_with_newer_accepted_take(request_hash)
        before = len(self.engine.speech_calls), len(self.verifier.calls)
        with patch.object(self.engine, "synthesize", side_effect=AssertionError("No TTS")), \
             patch.object(self.verifier, "transcribe", side_effect=AssertionError("No ASR")):
            with self.assertRaisesRegex(RenderBlocked, "saved clip.*removed"):
                self.package()
            self.assertEqual(self.chapters()["status"], "chapters_complete")
            self.assertEqual(self.package()["status"], "complete")
        self.assertEqual(before, (len(self.engine.speech_calls), len(self.verifier.calls)))

    def test_stale_checkpoint_scan_does_not_hide_changed_later_clip(self):
        document = chapter_document([
            ("CHAPTER ONE", "heading", "p"),
            ("The first lantern shone above the quiet harbor.", "narration", "p"),
            ("A second lantern marked the return channel.", "narration", "p"),
        ])
        export_bundle(document, self.root / "two-clip-bundle")
        self.bundle = prepare_bundle(load_bundle(self.root / "two-clip-bundle"))
        self.chapters()
        record = read_json(self.checkpoint())
        first_hash = record["acceptance"][0]["request_hash"]
        second_hash = record["acceptance"][1]["request_hash"]
        self.stale_checkpoint_with_newer_accepted_take(first_hash)

        second_directory = self.root / "work" / "clips" / second_hash
        second_accepted = read_json(second_directory / "accepted.json")
        second_wav = second_directory / second_accepted["audio_file"]
        second_wav.write_bytes(stored_audio.read_bytes(second_wav)[:-2] + b"xx")
        with self.assertRaisesRegex(RenderBlocked, f"Invalid saved chapter clip {second_hash}: Cached audio changed"):
            self.package()

    def test_changed_normalization_reuses_verified_clips_and_replaces_chapter_checkpoint(self):
        old = self.chapters()
        before = len(self.engine.speech_calls), len(self.verifier.calls)
        self.config["render"]["target_lufs"] = -22
        current = self.chapters()
        self.assertEqual(before, (len(self.engine.speech_calls), len(self.verifier.calls)))
        self.assertNotEqual(old["chapters"][0]["audio_file"], current["chapters"][0]["audio_file"])
        self.assertTrue(Path(old["chapters"][0]["audio_file"]).is_file())
        self.assertEqual(self.package()["status"], "complete")

    def test_corrupt_pcm_or_index_cannot_be_assembled_or_silently_regenerated(self):
        result = self.chapters()
        wav = Path(result["chapters"][0]["cache_directory"]) / "chapter-0001.wav"
        original = stored_audio.read_bytes(wav)
        wav.write_bytes(original[:-2] + b"xx")
        for action in (self.package, self.chapters):
            with self.assertRaisesRegex(RenderBlocked, "PCM failed integrity"):
                action()
        wav.write_bytes(original)
        index = read_json(self.checkpoint())
        index["acceptance"][0]["report"]["passed"] = False
        write_json(self.checkpoint(), index)
        with self.assertRaisesRegex(RenderBlocked, "Checkpoint integrity"):
            self.package()

    def test_checkpoint_without_complete_verification_is_rejected_even_with_updated_checksum(self):
        self.chapters()
        record = read_json(self.checkpoint())
        del record["record_sha256"]
        record["acceptance"] = record["acceptance"][:-1]
        write_json(self.checkpoint(), dict(record, record_sha256=digest(record)))
        with self.assertRaisesRegex(RenderBlocked, "Incomplete chapter verification"):
            self.package()

    def test_atomic_publication_never_overwrites_existing_output(self):
        self.chapters()
        output = self.root / "output"
        output.mkdir()
        keep = output / "keep.txt"
        keep.write_text("keep")
        with self.assertRaisesRegex(RenderBlocked, "Output already exists"):
            self.package()
        self.assertEqual(keep.read_text(), "keep")
        # Chapter rendering can still use a different stage without touching a completed output.
        self.assertEqual(self.chapters()["status"], "chapters_complete")

    def test_failed_publication_leaves_no_partial_book_and_can_resume(self):
        self.chapters()
        with patch("epub_tts_narrator.renderer.workflow.os.rename", side_effect=OSError("publication interrupted")):
            with self.assertRaisesRegex(OSError, "publication interrupted"):
                self.package()
        self.assertFalse((self.root / "output").exists())
        self.assertFalse((self.root / ".output.publish.lock").exists())
        self.assertEqual(self.package()["status"], "complete")

    def test_malformed_checkpoint_reports_a_controlled_failure(self):
        self.chapters()
        for value in (None, "bad", []):
            with self.subTest(value=value):
                write_json(self.checkpoint(), value)
                with self.assertRaisesRegex(RenderBlocked, "Checkpoint must be a JSON object"):
                    self.package()


if __name__ == "__main__":
    unittest.main()
