"""Cleanup keeps resumable speech and all voice assets; deletion fails closed."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.renderer.cleanup import (
    clean_take_intermediates, cleanup_work, discard_interrupted_raw,
)
from epub_tts_narrator.renderer.audio_naming import descriptive_audio_filename
from epub_tts_narrator.renderer.common import digest, file_hash, read_json, write_json


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name) / "work"
        self.work.mkdir()

    def take(self, *, kind="speech", accepted=True, number=1, text="Hello there."):
        request = {"kind": kind, "text": text, "voice_asset_hash": "voice-identity"}
        directory = self.work / "clips" / digest(request)
        directory.mkdir(parents=True, exist_ok=True)
        wav = directory / f"attempt-{number:03d}.wav"
        wav.write_bytes(b"normalized speech bytes " + str(number).encode())
        raw = directory / f"attempt-{number:03d}-raw.wav"
        raw.write_bytes(b"redundant raw audio " * 10)
        record = {"request": request, "request_hash": digest(request), "attempt": number,
                  "audio_file": wav.name, "audio_sha256": file_hash(wav),
                  "report": {"passed": accepted}, "validation_key": "original policy"}
        write_json(directory / f"attempt-{number:03d}.json", record)
        if accepted:
            write_json(directory / "accepted.json", record)
        return directory, record

    def chapter(self, *, name="Chapter one", checkpoint=None, empty=False, context=None, recorded=False):
        identity = {"context": context or {"book": "a book", "voices": {"v": "asset"}},
                    "settings": {"chapter_format": "m4a"}, "chapter": {"title": name}}
        directory = self.work / "chapters" / digest(identity)
        directory.mkdir(parents=True, exist_ok=True)
        wav_name = "chapter-0007.wav" if recorded else "chapter.wav"
        encoded_name = "chapter-0007.m4a" if recorded else "chapter.m4a"
        (directory / wav_name).write_bytes(b"chapter pcm")
        if not empty:
            (directory / encoded_name).write_bytes(b"encoded chapter")
        record = {"format": "audiobook-renderer-chapter", "version": 1, "identity": identity,
                  "chapter": {"frames": 0 if empty else 100, "sample_rate": 44100},
                  "pcm_sha256": file_hash(directory / wav_name),
                  "encoded_sha256": None if empty else file_hash(directory / encoded_name)}
        if recorded:
            record.update(wav_file=wav_name, encoded_file=None if empty else encoded_name)
        write_json(directory / "chapter.json", dict(record, record_sha256=digest(record)))
        if checkpoint:
            self.checkpoint(checkpoint, directory, identity["context"], empty=empty)
        return directory

    def checkpoint(self, name, directory, context, *, empty=False):
        chapter = read_json(directory / "chapter.json")
        encoded_name = chapter.get("encoded_file", "chapter.m4a")
        record = {"format": "audiobook-chapter-checkpoint", "version": 1,
                  "cache_key": directory.name, "context": context, "acceptance": [],
                  "audio_file": None if empty else str(directory / encoded_name)}
        path = self.work / "completed-chapters" / (name + ".json")
        write_json(path, dict(record, record_sha256=digest(record)))
        return path

    def mixture(self, *, recorded=True):
        key = "b" * 64
        directory = self.work / "mixes" / key
        directory.mkdir(parents=True)
        name = (f"key-{key[:16]}-voice0-voice1-simultaneous-mix.wav" if recorded else "mix.wav")
        (directory / name).write_bytes(b"simultaneous mix")
        record = {"format": "audiobook-renderer-mix", "version": 1, "identity": {"sample_rate": 44100},
                  "frames": 4, "audio_sha256": file_hash(directory / name), "peak_amplitude": 30000}
        if recorded:
            record["audio_file"] = name
        write_json(directory / "mix.json", dict(record, record_sha256=digest(record)))
        return directory, record

    def speech_index(self, directory, record):
        identity = {"version": 1, "kind": "speech", "text": record["request"]["text"],
                    "voice": {"kind": "reference", "reference_sha256": "a" * 64,
                              "reference_text": "Reference transcript."}}
        entry = {"format": "audiobook-speech-cache", "version": 1, "identity": identity,
                 "request_hash": record["request_hash"],
                 "accepted_sha256": file_hash(directory / "accepted.json"),
                 "audio_sha256": record["audio_sha256"]}
        path = self.work / "speech-cache" / (digest(identity) + ".json")
        write_json(path, dict(entry, record_sha256=digest(entry)))
        return path

    def snapshot(self):
        return {str(path.relative_to(self.work)): path.read_bytes()
                for path in self.work.rglob("*") if path.is_file() and not path.is_symlink()}

    def test_accepted_cleanup_preserves_exact_normalized_and_failed_takes(self):
        directory, accepted = self.take(number=2)
        _, failed = self.take(accepted=False, number=1)
        for suffix in ("-recovery-raw.wav", "-regenerated-0123456789abcdef.wav"):
            (directory / ("attempt-002" + suffix)).write_bytes(b"orphan winner source")
        # Unknown names, unfinished attempts, and normalized failures survive.
        for name in ("attempt-003-raw.wav", "debug.wav", "attempt-001-regenerated-nothex.wav"):
            (directory / name).write_bytes(b"keep")
        protected = {path.name: path.read_bytes() for path in directory.iterdir()
                     if path.suffix == ".json" or path.name in {
                         "attempt-001.wav", "attempt-002.wav", "attempt-003-raw.wav",
                         "debug.wav", "attempt-001-regenerated-nothex.wav"}}
        report = clean_take_intermediates(directory)
        self.assertEqual(report["files_removed"], 4)
        self.assertEqual(set(report["categories"]), {"speech_intermediates"})
        self.assertTrue(report["preserves_resumability"])
        self.assertEqual(protected, {path.name: path.read_bytes() for path in directory.iterdir()})
        self.assertEqual(read_json(directory / "accepted.json"), accepted)
        self.assertEqual(file_hash(directory / failed["audio_file"]), failed["audio_sha256"])

    def test_contextual_take_cleanup_uses_recorded_audio_names(self):
        # Given an accepted take whose normalized and RAW names carry request context.
        request = {"kind": "speech", "chunk": {"chunk_id": "chunk-42"}}
        directory = self.work / "clips" / digest(request)
        directory.mkdir(parents=True)
        normalized = directory / "attempt-001-chunk-42-voice-mara-take.wav"
        raw = directory / "attempt-001-chunk-42-voice-mara-raw.wav"
        unrelated = directory / "attempt-001-other-voice-raw.wav"
        for path, data in ((normalized, b"normalized"), (raw, b"raw"), (unrelated, b"unrelated")):
            path.write_bytes(data)
        record = {"request": request, "request_hash": digest(request), "attempt": 1,
                  "audio_file": normalized.name, "raw_file": raw.name,
                  "audio_sha256": file_hash(normalized), "report": {"passed": True}}
        write_json(directory / "attempt-001.json", record)
        write_json(directory / "accepted.json", record)

        # When cleaning accepted intermediates.
        report = clean_take_intermediates(directory)

        # Then only the exact accepted RAW source is removed; all other artifacts survive.
        self.assertEqual(report["files_removed"], 1)
        self.assertFalse(raw.exists())
        self.assertEqual(normalized.read_bytes(), b"normalized")
        self.assertEqual(unrelated.read_bytes(), b"unrelated")
        self.assertEqual(read_json(directory / "accepted.json"), record)

    def test_discard_interrupted_raw_recognizes_contextual_pending_take(self):
        # Given a pending take with no normalized output and a contextual RAW orphan.
        request = {"kind": "speech", "chunk": {"chunk_id": "chunk-42"}}
        directory = self.work / "clips" / digest(request)
        directory.mkdir(parents=True)
        raw = directory / "attempt-1001-chunk-42-voice-mara-raw.wav"
        raw.write_bytes(b"interrupted raw")
        record = {"request": request, "request_hash": digest(request), "attempt": 1001,
                  "audio_file": None, "raw_file": raw.name, "audio_sha256": None,
                  "report": {"passed": False, "reasons": ["generation_incomplete"]}}
        write_json(directory / "attempt-1001.json", record)

        # When discarding interrupted generation before a fresh attempt.
        removed = discard_interrupted_raw(directory)

        # Then the owned orphan is removed and its attempt record remains.
        self.assertEqual(removed, 1)
        self.assertFalse(raw.exists())
        self.assertEqual(read_json(directory / "attempt-1001.json"), record)

    def test_winner_acceptance_is_sufficient_without_attempt_record(self):
        directory, _ = self.take()
        (directory / "attempt-001.json").unlink()
        self.assertEqual(clean_take_intermediates(directory)["files_removed"], 1)
        self.assertTrue((directory / "accepted.json").is_file())

    def test_cumulative_attempts_beyond_per_run_limit_remain_resumable_after_cleanup(self):
        directory, _ = self.take(number=1000)
        self.take(number=11, accepted=False)
        self.take(number=999, accepted=False)
        protected = {path.name: path.read_bytes() for path in directory.iterdir()
                     if not path.name.endswith("-raw.wav")}
        self.assertEqual(clean_take_intermediates(directory)["files_removed"], 3)
        self.assertEqual(protected, {path.name: path.read_bytes() for path in directory.iterdir()})
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)

    def test_discard_recognizes_high_attempts_but_rejects_noncanonical_names(self):
        directory, _ = self.take(number=1000)
        self.take(number=11, accepted=False)
        unknown = directory / "attempt-0011-raw.wav"
        unknown.write_bytes(b"not a canonical owned filename")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(before, self.snapshot())
        unknown.unlink()
        self.assertEqual(cleanup_work(self.work, discard_render_cache=True)["files_removed"], 7)
        self.assertFalse(directory.exists())

    def test_interrupted_raw_cleanup_keeps_normalized_takes_records_and_unknown_files(self):
        directory, failed = self.take(number=2, accepted=False)
        self.take(number=3)
        names = ["attempt-001-raw.wav", "attempt-001-recovery-raw.wav",
                 "attempt-1000-regenerated-0123456789abcdef.wav"]
        for name in names:
            (directory / name).write_bytes(b"interrupted synthesis")
        for name in ("attempt-001-generation.json", "attempt-0001-raw.wav", "debug.wav"):
            (directory / name).write_bytes(b"preserve unknown file")
        before = self.snapshot()
        self.assertEqual(discard_interrupted_raw(directory), 3)
        self.assertEqual(self.snapshot(), {name: data for name, data in before.items()
                                          if Path(name).name not in names})
        self.assertEqual(discard_interrupted_raw(directory), 0)
        self.assertEqual(file_hash(directory / failed["audio_file"]), failed["audio_sha256"])

    def test_interrupted_raw_cleanup_keeps_failure_json_when_no_normalized_audio_exists(self):
        directory, failure = self.take(number=1000, accepted=False)
        (directory / failure["audio_file"]).unlink()
        record_path = directory / "attempt-1000.json"
        record_bytes = record_path.read_bytes()
        self.assertEqual(discard_interrupted_raw(directory), 1)
        self.assertEqual(record_path.read_bytes(), record_bytes)

    def test_interrupted_raw_cleanup_preserves_success_even_if_normalized_audio_was_removed(self):
        directory, accepted = self.take(number=1000)
        (directory / accepted["audio_file"]).unlink()
        (directory / "attempt-001-raw.wav").write_bytes(b"unfinished")
        self.assertEqual(discard_interrupted_raw(directory), 1)
        self.assertTrue((directory / "attempt-1000-raw.wav").is_file())
        # Either durable successful record is enough to protect its raw audio.
        for removed in ("accepted.json", "attempt-1000.json"):
            path = directory / removed
            contents = path.read_bytes()
            path.unlink()
            self.assertEqual(discard_interrupted_raw(directory), 0)
            self.assertTrue((directory / "attempt-1000-raw.wav").is_file())
            path.write_bytes(contents)

    def test_interrupted_raw_cleanup_excludes_reference_directory_from_any_known_record(self):
        for accepted in (False, True):
            directory, _ = self.take(kind="create_voice", accepted=accepted)
            (directory / "attempt-1000-raw.wav").write_bytes(b"unfinished reference")
            before = self.snapshot()
            self.assertEqual(discard_interrupted_raw(directory), 0)
            self.assertEqual(self.snapshot(), before)

    def test_interrupted_raw_cleanup_preflights_unsafe_files_before_any_deletion(self):
        directory, _ = self.take(accepted=False)
        orphan = directory / "attempt-002-raw.wav"
        orphan.write_bytes(b"safe but must survive failed preflight")
        unsafe = directory / "attempt-999-raw.wav"
        target = self.work / "outside.wav"
        target.write_bytes(b"never delete")
        unsafe.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "nonregular files or symlinks"):
            discard_interrupted_raw(directory)
        self.assertTrue(orphan.is_file())
        self.assertTrue(unsafe.is_symlink())
        self.assertEqual(target.read_bytes(), b"never delete")
        unsafe.unlink()
        unsafe.mkdir()
        with self.assertRaisesRegex(ValueError, "nonregular files or symlinks"):
            discard_interrupted_raw(directory)
        self.assertTrue(orphan.is_file())

    def test_interrupted_raw_cleanup_preserves_everything_when_metadata_is_corrupt(self):
        directory, _ = self.take(accepted=False)
        (directory / "attempt-002-raw.wav").write_bytes(b"unfinished")
        (directory / "attempt-003.json").write_text("{}")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "request metadata"):
            discard_interrupted_raw(directory)
        self.assertEqual(self.snapshot(), before)

    def test_interrupted_raw_cleanup_rejects_symlinked_normalized_audio_before_deletion(self):
        directory, failure = self.take(accepted=False)
        orphan = directory / "attempt-002-raw.wav"
        orphan.write_bytes(b"unfinished")
        normalized = directory / failure["audio_file"]
        contents = normalized.read_bytes()
        target = self.work / "outside.wav"
        target.write_bytes(contents)
        normalized.unlink()
        normalized.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "nonregular files or symlinks"):
            discard_interrupted_raw(directory)
        self.assertTrue(orphan.is_file())
        self.assertEqual(target.read_bytes(), contents)

    def test_dry_run_is_exact_preview_and_repeat_is_noop(self):
        directory, _ = self.take()
        before = self.snapshot()
        preview = cleanup_work(self.work, dry_run=True)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(preview["files"], [{"path": f"clips/{directory.name}/attempt-001-raw.wav",
                                           "bytes": len(b"redundant raw audio " * 10),
                                           "category": "speech_intermediates"}])
        result = cleanup_work(self.work)
        self.assertEqual(preview["files"], result["files"])
        self.assertEqual(preview["bytes_removed"], result["bytes_removed"])
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)

    def test_space_estimate_excludes_audio_with_a_retained_hard_link(self):
        directory, accepted = self.take()
        raw = directory / "attempt-001-raw.wav"
        raw.unlink()
        normalized = directory / accepted["audio_file"]
        raw.hardlink_to(normalized)
        preview = cleanup_work(self.work, dry_run=True)
        self.assertEqual(preview["bytes_removed"], normalized.stat().st_size)
        self.assertEqual(preview["estimated_bytes_freed"], 0)
        result = cleanup_work(self.work)
        self.assertEqual(result["estimated_bytes_freed"], 0)
        self.assertEqual(file_hash(normalized), accepted["audio_sha256"])

    def test_space_estimate_counts_all_removed_hard_links_only_once(self):
        directory, _ = self.take()
        raw = directory / "attempt-001-raw.wav"
        (directory / "attempt-001-recovery-raw.wav").hardlink_to(raw)
        allocation = raw.stat().st_blocks * 512
        preview = cleanup_work(self.work, dry_run=True)
        self.assertEqual(preview["bytes_removed"], 2 * raw.stat().st_size)
        self.assertEqual(preview["estimated_bytes_freed"], allocation)
        result = cleanup_work(self.work)
        self.assertEqual(result["estimated_bytes_freed"], allocation)

    def test_never_rendered_work_is_noop_without_creating_it(self):
        missing = self.work / "not-yet-rendered"
        for discard in (False, True):
            for dry_run in (False, True):
                with self.subTest(discard=discard, dry_run=dry_run):
                    report = cleanup_work(missing, discard_render_cache=discard, dry_run=dry_run)
                    self.assertEqual(report["files_removed"], 0)
                    self.assertEqual(report["files"], [])
                    self.assertFalse(missing.exists())
        missing.write_bytes(b"not a directory")
        with self.assertRaises(ValueError):
            cleanup_work(missing)

    def test_work_cleanup_rejects_misplaced_request_but_standalone_helper_accepts_named_directory(self):
        directory, _ = self.take()
        misplaced = directory.with_name("0" * 64)
        directory.rename(misplaced)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "request identity"):
            cleanup_work(self.work)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(clean_take_intermediates(misplaced)["files_removed"], 1)

    def test_failed_and_pending_directories_lose_only_raw_output_of_saved_takes(self):
        directory, record = self.take(accepted=False)
        record["report"] = {"passed": False, "text_judge": {"decision": "unavailable"}}
        write_json(directory / "attempt-001.json", record)
        # An interrupted generation has no normalized take yet: its raw stays.
        interrupted = {**record, "attempt": 2, "audio_file": None, "audio_sha256": None,
                       "report": {"passed": False, "reasons": ["generation_incomplete"]}}
        write_json(directory / "attempt-002.json", interrupted)
        (directory / "attempt-002-raw.wav").write_bytes(b"not yet normalized")
        before = self.snapshot()
        report = cleanup_work(self.work, dry_run=True)
        self.assertEqual([item["path"] for item in report["files"]],
                         [str((directory / "attempt-001-raw.wav").relative_to(self.work))])
        self.assertEqual(before, self.snapshot())
        self.assertEqual(clean_take_intermediates(directory)["files_removed"], 1)
        after = self.snapshot()
        del before[str((directory / "attempt-001-raw.wav").relative_to(self.work))]
        self.assertEqual(before, after)

    def test_hosted_generation_raw_and_unaccepted_reference_directories_are_kept(self):
        directory, _ = self.take(accepted=False)
        (directory / "attempt-001-generation.json").write_text("{}")
        reference, _ = self.take(kind="create_voice", accepted=False, text="A sample.")
        before = self.snapshot()
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)
        self.assertEqual(clean_take_intermediates(reference)["files_removed"], 0)
        self.assertEqual(before, self.snapshot())

    def test_clip_repair_part_raws_go_once_the_part_take_is_recorded(self):
        directory, _ = self.take()
        (directory / "attempt-001-raw.wav").unlink()
        folder = directory / "clip-repair-parts"
        folder.mkdir()
        for start in (1, 2):
            (folder / f"part-001-start-{start:03d}-raw.wav").write_bytes(b"float part output")
        (folder / "part-001-take.wav").write_bytes(b"normalized part")
        (folder / "part-002-start-001-raw.wav").write_bytes(b"unfinished part")
        finished = {"raw_file": "part-001-start-002-raw.wav", "audio_file": "part-001-take.wav",
                    "audio_sha256": file_hash(folder / "part-001-take.wav")}
        body = {"phase": "parts", "parts": [finished, {"raw_file": "part-002-start-001-raw.wav"}]}
        write_json(directory / "clip-repair.json", dict(body, record_sha256=digest(body)))
        report = clean_take_intermediates(directory)
        self.assertEqual(report["files_removed"], 2)
        self.assertEqual(sorted(path.name for path in folder.iterdir()),
                         ["part-001-take.wav", "part-002-start-001-raw.wav"])
        body["parts"][0]["audio_sha256"] = "f" * 64
        write_json(directory / "clip-repair.json", dict(body, record_sha256=digest(body)))
        (folder / "part-001-start-001-raw.wav").write_bytes(b"float part output")
        with self.assertRaisesRegex(ValueError, "checksum"):
            clean_take_intermediates(directory)
        self.assertTrue((folder / "part-001-start-001-raw.wav").exists())

    def test_reference_samples_are_never_pruned_even_in_clips(self):
        for kind in ("create_voice", "reference", "casting"):
            with self.subTest(kind=kind):
                directory, _ = self.take(kind=kind)
                before = self.snapshot()
                self.assertEqual(clean_take_intermediates(directory)["files_removed"], 0)
                self.assertEqual(before, self.snapshot())
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "voice/reference"):
            cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(before, self.snapshot())

    def test_all_voice_and_published_buckets_are_out_of_scope_in_both_modes(self):
        self.take()
        for folder in ("voices", "voice-candidates", "casting-candidates", "casting-drafts",
                       "reference-work", "sample-imports", "published", "runs"):
            path = self.work / folder / "voice" / "reference.wav"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"irreplaceable voice sample")
        (self.work / "status.json").write_text('{"status":"complete"}')
        protected = {key: value for key, value in self.snapshot().items() if not key.startswith("clips/")}
        cleanup_work(self.work)
        cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(self.snapshot(), protected)

    def test_request_acceptance_and_normalized_checksum_corruption_abort_before_deletion(self):
        directory, original = self.take(number=2)
        _, failed = self.take(accepted=False, number=1)
        for changes in ({"request_hash": "wrong"}, {"audio_sha256": "f" * 64},
                        {"audio_file": "../outside.wav"}, {"attempt": True},
                        {"request": None}, {"audio_sha256": None}):
            with self.subTest(changes=changes):
                write_json(directory / "accepted.json", {**original, **changes})
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    cleanup_work(self.work)
                self.assertEqual(before, self.snapshot())
        write_json(directory / "accepted.json", original)
        (directory / failed["audio_file"]).write_bytes(b"modified failure")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "checksum"):
            cleanup_work(self.work)
        self.assertEqual(before, self.snapshot())

    def test_missing_normalized_raw_is_retained_with_failed_generation_record(self):
        directory, accepted = self.take()
        record = dict(accepted, attempt=2, audio_file=None, audio_sha256=None,
                      report={"passed": False, "reasons": ["generation_error"]})
        write_json(directory / "attempt-002.json", record)
        raw = directory / "attempt-002-raw.wav"
        raw.write_bytes(b"potentially useful interrupted take")
        self.assertEqual(clean_take_intermediates(directory)["files_removed"], 1)
        self.assertTrue(raw.is_file())

    def test_wrong_attempt_request_aborts_instead_of_deleting_raw(self):
        directory, accepted = self.take(number=2)
        _, failed = self.take(accepted=False, number=1)
        failed["request"] = dict(failed["request"], kind="create_voice")
        failed["request_hash"] = digest(failed["request"])
        write_json(directory / "attempt-001.json", failed)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "reference"):
            cleanup_work(self.work)
        self.assertEqual(before, self.snapshot())

    def test_symlinked_raw_normalized_acceptance_and_attempt_metadata_are_rejected(self):
        directory, _ = self.take()
        for name in ("attempt-001-raw.wav", "attempt-001.wav", "accepted.json", "attempt-001.json"):
            with self.subTest(name=name):
                path = directory / name
                data = path.read_bytes()
                target = self.work / ("outside-" + name)
                target.write_bytes(data)
                path.unlink()
                path.symlink_to(target)
                with self.assertRaises(ValueError):
                    cleanup_work(self.work)
                self.assertTrue(path.is_symlink())
                self.assertEqual(target.read_bytes(), data)
                path.unlink()
                path.write_bytes(data)

    def test_symlinked_work_or_store_or_clip_directory_is_rejected(self):
        directory, _ = self.take()
        alias = self.work.parent / "alias"
        alias.symlink_to(self.work, target_is_directory=True)
        with self.assertRaises(ValueError):
            cleanup_work(alias)
        alias.unlink()
        for path in (directory, self.work / "clips"):
            with self.subTest(path=path):
                target = self.work.parent / "relocated"
                path.rename(target)
                path.symlink_to(target, target_is_directory=True)
                with self.assertRaises(ValueError):
                    cleanup_work(self.work)
                path.unlink()
                target.rename(path)

    def test_every_checkpoint_protects_its_chapter_even_with_an_old_voice_context(self):
        current = self.chapter(checkpoint="current")
        old = self.chapter(name="Older voice version", checkpoint="old",
                           context={"voices": {"v": "old asset"}})
        obsolete = self.chapter(name="Unreferenced complete revision")
        empty = self.chapter(name="Empty unreferenced chapter", empty=True)
        protected = {key: value for key, value in self.snapshot().items()
                     if obsolete.name not in key and empty.name not in key}
        report = cleanup_work(self.work)
        self.assertEqual(report["files_removed"], 5)
        self.assertEqual(report["directories_removed"], 2)
        self.assertEqual(report["categories"]["obsolete_chapters"]["files_removed"], 5)
        self.assertFalse(obsolete.exists())
        self.assertFalse(empty.exists())
        self.assertTrue(current.is_dir())
        self.assertTrue(old.is_dir())
        self.assertEqual(protected, self.snapshot())

    def test_default_cleanup_uses_signed_numbered_chapter_audio_names(self):
        # Given referenced and obsolete chapter caches with signed numbered audio.
        current = self.chapter(recorded=True, checkpoint="current")
        obsolete = self.chapter(name="Obsolete numbered chapter", recorded=True)
        current_record = read_json(current / "chapter.json")
        protected = {key: value for key, value in self.snapshot().items() if obsolete.name not in key}

        # When cleaning obsolete chapters through the public default operation.
        report = cleanup_work(self.work)

        # Then only the obsolete signed WAV, encoding, and record are removed.
        self.assertEqual(report["files_removed"], 3)
        self.assertEqual(report["directories_removed"], 1)
        self.assertEqual(report["categories"]["obsolete_chapters"]["files_removed"], 3)
        self.assertFalse(obsolete.exists())
        self.assertEqual(protected, self.snapshot())
        self.assertTrue((current / current_record["wav_file"]).is_file())
        self.assertTrue((current / current_record["encoded_file"]).is_file())

    def test_explicit_discard_removes_signed_numbered_chapter_audio(self):
        # Given a current chapter whose signed record uses numbered audio names.
        directory = self.chapter(recorded=True, checkpoint="current")
        record = read_json(directory / "chapter.json")

        # When explicitly discarding the render cache.
        report = cleanup_work(self.work, discard_render_cache=True)

        # Then exactly the checkpoint and record-owned chapter artifacts are removed.
        removed = {item["path"] for item in report["files"]}
        self.assertEqual(removed, {"completed-chapters/current.json",
                                   f"chapters/{directory.name}/chapter.json",
                                   f"chapters/{directory.name}/{record['wav_file']}",
                                   f"chapters/{directory.name}/{record['encoded_file']}"})
        self.assertFalse(directory.exists())

    def test_numbered_chapter_cleanup_refuses_unknown_audio_without_deletion(self):
        # Given foreign audio beside an otherwise valid numbered chapter cache.
        directory = self.chapter(recorded=True, checkpoint="current")
        foreign = directory / "unrelated-voice.wav"
        foreign.write_bytes(b"audio that must not be deleted")
        before = self.snapshot()

        for discard in (False, True):
            with self.subTest(discard=discard):
                # When either public cleanup mode sees the unrecognized file.
                with self.assertRaisesRegex(ValueError, "unrecognized files"):
                    cleanup_work(self.work, discard_render_cache=discard)

                # Then every audio file and record remains byte-identical.
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(foreign.read_bytes(), b"audio that must not be deleted")

    def test_numbered_chapter_cleanup_refuses_tampered_recorded_audio(self):
        # Given a signed numbered chapter and one changed audio payload at a time.
        directory = self.chapter(recorded=True, checkpoint="current")
        record = read_json(directory / "chapter.json")
        for field in ("wav_file", "encoded_file"):
            path = directory / record[field]
            original = path.read_bytes()
            path.write_bytes(b"tampered chapter audio")
            before = self.snapshot()
            for discard in (False, True):
                with self.subTest(field=field, discard=discard):
                    # When the recorded checksum no longer matches the physical file.
                    with self.assertRaisesRegex(ValueError, "invalid checksum"):
                        cleanup_work(self.work, discard_render_cache=discard)

                    # Then fail-closed preflight leaves the entire cache untouched.
                    self.assertEqual(self.snapshot(), before)
            path.write_bytes(original)

    def test_incomplete_chapters_and_staging_are_retained_by_default(self):
        for name in ("a" * 64, ".chapter-abcd1234"):
            folder = self.work / "chapters" / name
            folder.mkdir(parents=True)
            (folder / "chapter.wav").write_bytes(b"incomplete PCM")
        before = self.snapshot()
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)
        self.assertEqual(before, self.snapshot())

    def chapter_staging(self, names, suffix="a1b2c3d4"):
        directory = self.work / "chapters" / (".chapter-" + suffix)
        (directory / "ready").mkdir(parents=True)
        for name in names:
            path = directory / "ready" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("interrupted chapter " + name).encode())
        return directory

    def test_orphaned_chapter_assembly_staging_has_an_exact_resumable_cleanup_preview(self):
        self.chapter(checkpoint="current", recorded=True)
        protected = self.snapshot()
        layouts = (
            ("chapter-0007.wav", descriptive_audio_filename("loudness-normalized", "chapter-0007", suffix=".wav")),
            (".compose-1234abcd/chapter-0007.wav", ".compose-1234abcd/masked-0.wav",
             ".compose-1234abcd/effect-2.wav"),
            ("chapter-0007.wav", ".chapter-1234abcd/chapter-0007.m4a"),
            ("chapter-0007.wav", "chapter-0007.m4a", ".chapter-1234abcd/chapter-0007.m4a"),
            ("chapter-10000.wav", ".chapter-1234abcd/chapter-10000.mp3"),
        )
        for index, names in enumerate(layouts):
            with self.subTest(layout=names):
                staging = self.chapter_staging(names, suffix=f"{index:08d}")
                before = self.snapshot()
                obsolete = {path: data for path, data in before.items() if path not in protected}
                preview = cleanup_work(self.work, dry_run=True)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual({item["path"] for item in preview["files"]}, set(obsolete))
                self.assertEqual(preview["categories"], {
                    "interrupted_chapters": {"files_removed": len(obsolete),
                                             "bytes_removed": sum(map(len, obsolete.values()))}})
                self.assertTrue(preview["preserves_resumability"])
                removed = cleanup_work(self.work)
                self.assertEqual(removed["files"], preview["files"])
                self.assertFalse(staging.exists())
                self.assertEqual(self.snapshot(), protected)
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)

    def test_unknown_chapter_staging_contents_are_retained_as_a_whole(self):
        layouts = (
            ("chapter-0007.wav", "voice-reference.wav"),
            ("chapter-0007.wav", "chapter-0008.m4a"),
            ("chapter-0007.wav", ".chapter-1234abcd/unknown.m4a"),
            ("chapter-0007.wav", ".chapter-1234abcd/ready/chapter-0007.m4a"),
            ("chapter-0007.wav", "loudness-normalized-chapter-0007.wav"),
            ("chapter-0007.wav", "chapter-0007.m4a", "chapter-0007.mp3"),
            ("chapter-0007.wav", ".compose-1234abcd/chapter-0007.wav", "chapter-0007.m4a"),
            ("chapter-00007.wav",),
        )
        for index, names in enumerate(layouts):
            with self.subTest(layout=names):
                self.chapter_staging(names, suffix=f"{index:08d}")
                before = self.snapshot()
                self.assertEqual(cleanup_work(self.work)["files_removed"], 0)
                self.assertEqual(self.snapshot(), before)

    def test_symlinked_chapter_staging_audio_blocks_every_planned_deletion(self):
        self.chapter(name="Obsolete chapter")
        staging = self.chapter_staging(("chapter-0007.wav", ".chapter-1234abcd/chapter-0007.m4a"))
        encoded = staging / "ready" / ".chapter-1234abcd" / "chapter-0007.m4a"
        encoded.unlink()
        target = self.work / "saved-chapter.m4a"
        target.write_bytes(b"keep the real recording")
        encoded.symlink_to(target)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "nonregular files or symlinks"):
            cleanup_work(self.work)
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(encoded.is_symlink())

    def test_completed_staging_requires_its_valid_signed_chapter_record(self):
        current = self.chapter(checkpoint="current", recorded=True)
        staging = self.chapter_staging(("chapter-0007.wav", "chapter-0007.m4a"))
        ready = staging / "ready"
        for name in ("chapter-0007.wav", "chapter-0007.m4a", "chapter.json"):
            (ready / name).write_bytes((current / name).read_bytes())
        preview = cleanup_work(self.work, dry_run=True)
        self.assertEqual(preview["files_removed"], 3)
        (ready / "chapter.json").write_text("{}")
        before = self.snapshot()
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)
        self.assertEqual(self.snapshot(), before)

    def test_corrupt_or_missing_checkpoint_reference_blocks_all_cleanup(self):
        directory, _ = self.take()
        current = self.chapter(checkpoint="current")
        self.chapter(name="Obsolete")
        path = self.work / "completed-chapters" / "current.json"
        original = read_json(path)
        variants = []
        bad = deepcopy(original)
        bad["record_sha256"] = "0" * 64
        variants.append(bad)
        for changes in ({"cache_key": "0" * 64}, {"context": {"different": "context"}},
                        {"audio_file": "/some/other/place/chapter.m4a"}):
            bad = {key: value for key, value in {**original, **changes}.items() if key != "record_sha256"}
            variants.append(dict(bad, record_sha256=digest(bad)))
        for record in variants:
            with self.subTest(record=record):
                write_json(path, record)
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    cleanup_work(self.work)
                self.assertEqual(before, self.snapshot())
                self.assertTrue((directory / "attempt-001-raw.wav").is_file())
        write_json(path, original)
        (current / "chapter.m4a").unlink()
        with self.assertRaises((ValueError, OSError)):
            cleanup_work(self.work)
        self.assertTrue((directory / "attempt-001-raw.wav").is_file())

    def test_corrupt_obsolete_chapter_is_preserved_and_prevents_partial_cleanup(self):
        self.take()
        obsolete = self.chapter()
        (obsolete / "chapter.wav").write_bytes(b"altered")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "checksum"):
            cleanup_work(self.work)
        self.assertEqual(before, self.snapshot())

    def test_default_keeps_simultaneous_mixes(self):
        folder = self.work / "mixes" / ("f" * 64)
        folder.mkdir(parents=True)
        (folder / "mix.wav").write_bytes(b"simultaneous mix")
        before = self.snapshot()
        self.assertEqual(cleanup_work(self.work)["files_removed"], 0)
        self.assertEqual(before, self.snapshot())

    def test_finder_metadata_does_not_block_cleanup_and_is_deleted_only_with_its_cache(self):
        take, accepted = self.take()
        index = self.speech_index(take, accepted)
        current = self.chapter(checkpoint="current")
        obsolete = self.chapter(name="Obsolete")
        mixes = self.work / "mixes"
        mixes.mkdir()
        directories = [self.work, index.parent, self.work / "clips", self.work / "chapters", mixes,
                       self.work / "completed-chapters", take, current, obsolete]
        for path in directories:
            (path / ".DS_Store").write_bytes(b"Finder metadata")
        preview = cleanup_work(self.work, dry_run=True)
        self.assertIn(f"chapters/{obsolete.name}/.DS_Store", [item["path"] for item in preview["files"]])
        cleanup_work(self.work)
        self.assertFalse(obsolete.exists())
        for path in directories[:-1]:
            self.assertTrue((path / ".DS_Store").is_file())
        cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(list(self.work.iterdir()), [self.work / ".DS_Store"])

    def test_symlinked_finder_metadata_is_not_followed_or_deleted(self):
        target = self.work / "voice.wav"
        target.write_bytes(b"protected reference")
        obsolete = self.chapter()
        link = obsolete / ".DS_Store"
        link.symlink_to(target)
        for discard in (False, True):
            with self.subTest(discard=discard), self.assertRaises(ValueError):
                cleanup_work(self.work, discard_render_cache=discard)
            self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_bytes(), b"protected reference")

    def test_default_cleanup_retains_success_index_and_explicit_discard_removes_it(self):
        directory, record = self.take()
        index = self.speech_index(directory, record)
        index_bytes = index.read_bytes()
        reference = self.work / "voices" / "reference.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"keep the original voice")
        cleanup_work(self.work)
        self.assertEqual(index.read_bytes(), index_bytes)
        self.assertTrue((directory / record["audio_file"]).is_file())
        preview = cleanup_work(self.work, discard_render_cache=True, dry_run=True)
        self.assertIn(str(index.relative_to(self.work)), [item["path"] for item in preview["files"]])
        self.assertEqual(index.read_bytes(), index_bytes)
        result = cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(result["files"], preview["files"])
        self.assertFalse(index.parent.exists())
        self.assertFalse(directory.exists())
        self.assertEqual(reference.read_bytes(), b"keep the original voice")

    def test_stale_success_index_can_be_discarded_after_its_audio_was_removed(self):
        directory, record = self.take()
        index = self.speech_index(directory, record)
        (directory / record["audio_file"]).unlink()
        cleanup_work(self.work, discard_render_cache=True)
        self.assertFalse(index.exists())
        self.assertFalse(directory.exists())

    def test_invalid_success_index_aborts_before_removing_other_cache_files(self):
        directory, record = self.take()
        index = self.speech_index(directory, record)
        original = read_json(index)
        variants = [{**original, "record_sha256": "0" * 64}]
        for changes in ({"identity": {"kind": "create_voice"}},
                        {"request_hash": "../voices"}, {"accepted_sha256": "invalid"},
                        {"audio_sha256": None}):
            changed = {key: value for key, value in {**original, **changes}.items()
                       if key != "record_sha256"}
            variants.append(dict(changed, record_sha256=digest(changed)))
        for variant in variants:
            write_json(index, variant)
            before = self.snapshot()
            for discard in (False, True):
                with self.subTest(variant=variant, discard=discard), self.assertRaises(ValueError):
                    cleanup_work(self.work, discard_render_cache=discard)
                self.assertEqual(self.snapshot(), before)

    def test_unknown_or_symlinked_success_index_entries_abort_all_cleanup(self):
        directory, record = self.take()
        index = self.speech_index(directory, record)
        target = self.work / "voices" / "reference.wav"
        target.parent.mkdir()
        target.write_bytes(b"protected voice")
        unknown = index.parent / "reference.wav"
        for form in ("file", "directory", "symlink"):
            if form == "file":
                unknown.write_bytes(b"unrecognized file")
            elif form == "directory":
                unknown.mkdir()
            else:
                unknown.symlink_to(target)
            before = self.snapshot()
            for discard in (False, True):
                with self.subTest(form=form, discard=discard), self.assertRaises(ValueError):
                    cleanup_work(self.work, discard_render_cache=discard)
                self.assertEqual(self.snapshot(), before)
            if form == "directory":
                unknown.rmdir()
            else:
                unknown.unlink()
        contents = index.read_bytes()
        index.unlink()
        index.symlink_to(target)
        for discard in (False, True):
            with self.subTest(discard=discard), self.assertRaises(ValueError):
                cleanup_work(self.work, discard_render_cache=discard)
            self.assertTrue(index.is_symlink())
            self.assertEqual(target.read_bytes(), b"protected voice")
        index.unlink()
        index.write_bytes(contents)

    def test_symlinked_success_index_store_is_never_traversed(self):
        directory, record = self.take()
        index = self.speech_index(directory, record)
        moved = self.work / "voices"
        index.parent.rename(moved)
        index.parent.symlink_to(moved, target_is_directory=True)
        before = self.snapshot()
        for discard in (False, True):
            with self.subTest(discard=discard), self.assertRaises(ValueError):
                cleanup_work(self.work, discard_render_cache=discard)
            self.assertEqual(self.snapshot(), before)
            self.assertTrue(index.parent.is_symlink())

    def test_explicit_discard_removes_only_render_stores_including_failed_speech(self):
        self.take(accepted=False)
        self.chapter(checkpoint="current")
        mixture = self.work / "mixes" / ("a" * 64)
        mixture.mkdir(parents=True)
        (mixture / "mix.wav").write_bytes(b"mix")
        (mixture / "mix.json").write_text("{}")
        partial = self.work / "chapters" / ".chapter-abcd1234" / "ready"
        partial.mkdir(parents=True)
        (partial / "normalized.wav").write_bytes(b"partial staging file")
        self.chapter_staging(("chapter-0007.wav", ".chapter-1234abcd/chapter-0007.mp3"))
        before = self.snapshot()
        preview = cleanup_work(self.work, discard_render_cache=True, dry_run=True)
        self.assertFalse(preview["preserves_resumability"])
        self.assertEqual(before, self.snapshot())
        result = cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(preview["files"], result["files"])
        self.assertEqual(result["files_removed"], len(before))
        self.assertEqual(list(self.work.iterdir()), [])

    def test_explicit_discard_refuses_unknown_files_before_deleting_anything(self):
        directory, _ = self.take()
        foreign = directory / "character-reference.wav"
        foreign.write_bytes(b"voice sample that must not be deleted")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(before, self.snapshot())

    def test_explicit_discard_removes_recorded_mixture_audio_by_its_validated_record(self):
        # Given a signed mixture record naming its descriptive audio file.
        directory, record = self.mixture()

        # When discarding the render cache.
        report = cleanup_work(self.work, discard_render_cache=True)

        # Then exactly the recorded audio and its record are removed.
        removed = {item["path"] for item in report["files"]}
        self.assertEqual(removed, {f"mixes/{directory.name}/mix.json",
                                   f"mixes/{directory.name}/{record['audio_file']}"})
        self.assertFalse(directory.exists())

    def test_explicit_discard_refuses_unknown_audio_beside_a_recorded_mixture(self):
        directory, record = self.mixture()
        foreign = directory / "unrelated-voice.wav"
        foreign.write_bytes(b"audio that must not be deleted")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "unrecognized mixes cache file"):
            cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(foreign.read_bytes(), b"audio that must not be deleted")

    def test_explicit_discard_refuses_recorded_mixture_audio_that_changed(self):
        directory, record = self.mixture()
        (directory / record["audio_file"]).write_bytes(b"changed mix bytes")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "invalid checksum"):
            cleanup_work(self.work, discard_render_cache=True)
        self.assertEqual(before, self.snapshot())

    def test_explicit_discard_still_removes_a_signed_mixture_without_recorded_name(self):
        # Given an older signed mixture record whose legacy mix.wav is intact.
        directory, record = self.mixture(recorded=False)

        # When discarding the render cache.
        report = cleanup_work(self.work, discard_render_cache=True)

        # Then the legacy audio is checksum-verified against its record and removed.
        removed = {item["path"] for item in report["files"]}
        self.assertEqual(removed, {f"mixes/{directory.name}/mix.json",
                                   f"mixes/{directory.name}/mix.wav"})
        self.assertFalse(directory.exists())

    def test_explicit_discard_refuses_symlinks_in_every_store(self):
        target = self.work / "voices" / "reference.wav"
        target.parent.mkdir()
        target.write_bytes(b"protected voice")
        for store, relative in (("clips", "a" * 64 + "/attempt-001-raw.wav"),
                                ("chapters", "a" * 64 + "/chapter.wav"),
                                ("mixes", "a" * 64 + "/mix.wav"),
                                ("completed-chapters", "chapter.json")):
            with self.subTest(store=store):
                path = self.work / store / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(target)
                with self.assertRaises(ValueError):
                    cleanup_work(self.work, discard_render_cache=True)
                self.assertTrue(path.is_symlink())
                self.assertEqual(target.read_bytes(), b"protected voice")
                path.unlink()


if __name__ == "__main__":
    unittest.main()
