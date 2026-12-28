"""Pending analysis progress must checkpoint durably and never fake completion."""

from copy import deepcopy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from epub_tts_narrator.analysis_progress import (
    CACHE_DIRNAME, PENDING_DIRNAME, PROGRESS_VERSION, STAGES, _options_fingerprint,
    analysis_options_fingerprint, analysis_running, create_pending, equivalent_options_fingerprints, inspect_pending,
    is_pending_directory, is_unfinished_directory, pending_identity, resume_document)
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.pipeline import fingerprint, write_json
from test_contracts import valid_document

CLIENT_IDENTITY = {"model": "fixture-model", "base_url": "http://127.0.0.1:8000/v1"}
OPTIONS_FINGERPRINT = fingerprint({"chunk_chars": 2400})


def run_identity(source=None):
    return pending_identity(source if source is not None else valid_document(),
                            CLIENT_IDENTITY, OPTIONS_FINGERPRINT)


def state_path(output):
    return Path(output) / PENDING_DIRNAME / "state.json"


class AnalysisProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "book-01"

    def advance(self, handle, count):
        document = valid_document()
        for stage in STAGES[:count]:
            handle.begin_stage(stage)
            handle.complete_stage(stage, deepcopy(document))
        return document

    def test_pending_directory_records_stage_checkpoints_and_resumes_from_the_last_completed_stage(self):
        document = valid_document()
        with create_pending(self.output, run_identity()) as handle:
            self.assertTrue(is_pending_directory(self.output))
            pending = self.output / PENDING_DIRNAME
            self.assertTrue((pending / "state.json").is_file())
            self.assertTrue((pending / "snapshots").is_dir())
            self.assertTrue((pending / "lease").is_file())
            owner = json.loads((pending / "owner.json").read_text(encoding="utf-8"))
            self.assertEqual(owner["format"], "analysis-progress-owner")
            self.assertEqual(owner["pid"], os.getpid())
            self.assertTrue(owner["token"])
            handle.begin_stage("analyzed")
            record = inspect_pending(self.output)
            self.assertEqual(record["status"], "running")
            self.assertEqual(record["current_stage"], "analyzed")
            self.assertEqual(record["completed_stages"], [])
            handle.complete_stage("analyzed", deepcopy(document))
        record = inspect_pending(self.output)
        self.assertEqual(record["scope"], "analysis-progress")
        self.assertEqual(record["version"], PROGRESS_VERSION)
        self.assertEqual(record["completed_stages"], ["analyzed"])
        self.assertIsNone(record["current_stage"])
        entry = record["snapshots"]["analyzed"]
        snapshot = self.output / PENDING_DIRNAME / entry["path"]
        self.assertEqual(entry["path"], "snapshots/analyzed.json")
        self.assertEqual(entry["sha256"], hashlib.sha256(snapshot.read_bytes()).hexdigest())
        resumed, next_stage = resume_document(self.output, run_identity())
        self.assertEqual(resumed, document)
        self.assertEqual(next_stage, "speech-normalized-1")

    def test_a_damaged_progress_record_is_never_trusted_and_the_run_starts_again(self):
        for mutate in ("completed_stages", "non-finite"):
            with self.subTest(mutate=mutate):
                output = Path(self.temporary.name) / f"book-{mutate}"
                with create_pending(output, run_identity()) as handle:
                    handle.begin_stage("analyzed")
                    handle.complete_stage("analyzed", valid_document())
                path = state_path(output)
                record = json.loads(path.read_text(encoding="utf-8"))
                if mutate == "completed_stages":
                    record["completed_stages"].append("speakers-decided")
                    text = json.dumps(record)
                else:
                    text = path.read_text(encoding="utf-8").replace(": null", ": NaN")
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError) as raised:
                    inspect_pending(output)
                self.assertIn("state.json", str(raised.exception))
                said = []
                self.assertEqual(resume_document(output, run_identity(), log=said.append), (None, "analyzed"))
                self.assertIn("starts again", said[0])
                self.assertEqual(inspect_pending(output)["completed_stages"], [])
                archive = next((output / PENDING_DIRNAME / "archives").iterdir())
                self.assertEqual((archive / "state.json").read_text(encoding="utf-8"), text)
                self.assertTrue((archive / "snapshots" / "analyzed.json").is_file())

    def test_whatever_an_ended_run_left_is_taken_up(self):
        def empty(output):
            output.mkdir()

        def no_record(output):
            (output / PENDING_DIRNAME).mkdir(parents=True)

        def only_answers(output):
            (output / CACHE_DIRNAME).mkdir(parents=True)

        def finder(output):
            output.mkdir()
            (output / ".DS_Store").write_bytes(b"x")
        for leave in (empty, no_record, only_answers, finder):
            with self.subTest(leave=leave.__name__):
                output = Path(self.temporary.name) / leave.__name__
                leave(output)
                self.assertTrue(is_unfinished_directory(output))
                self.assertIn(resume_document(output, run_identity()), (None, (None, "analyzed")))
                with create_pending(output, run_identity()) as handle:
                    self.assertTrue(analysis_running(output))
                    self.advance(handle, 1)
                self.assertFalse(analysis_running(output))
                self.assertEqual(resume_document(output, run_identity())[1], "speech-normalized-1")

    def test_a_damaged_last_snapshot_gives_way_to_the_stage_before_it(self):
        for damage in ("missing", "changed", "every"):
            with self.subTest(damage=damage):
                output = Path(self.temporary.name) / f"book-{damage}"
                with create_pending(output, run_identity()) as handle:
                    document = self.advance(handle, 3)
                snapshots = output / PENDING_DIRNAME / "snapshots"
                for stage in STAGES[:3] if damage == "every" else STAGES[2:3]:
                    if damage == "missing":
                        (snapshots / f"{stage}.json").unlink()
                    else:
                        (snapshots / f"{stage}.json").write_text("{", encoding="utf-8")
                kept = 0 if damage == "every" else 2
                resumed, stage = resume_document(output, run_identity())
                self.assertEqual((resumed, stage), (document if kept else None, STAGES[kept]))
                with create_pending(output, run_identity()) as handle:
                    handle.begin_stage(stage)
                    handle.complete_stage(stage, deepcopy(document))
                self.assertEqual(resume_document(output, run_identity())[1], STAGES[kept + 1])

    def test_stage_sequence_enforces_ordered_begin_and_single_completion(self):
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", valid_document())
            with self.assertRaises(ValueError):
                handle.begin_stage("samples-prepared-1")
            with self.assertRaises(ValueError):
                handle.begin_stage("analyzed")
            with self.assertRaises(ValueError):
                handle.complete_stage("analyzed", valid_document())
            with self.assertRaises(ValueError):
                handle.begin_stage("nonsense-stage")
            with self.assertRaises(ValueError):
                handle.complete_stage("nonsense-stage", valid_document())
            # Completing without a begin is the crash-recovery path: begin only
            # records intent, completion is authoritative.
            handle.complete_stage("speech-normalized-1", valid_document())
            for stage in STAGES[2:]:
                handle.begin_stage(stage)
                handle.complete_stage(stage, valid_document())
            with self.assertRaises(ValueError):
                handle.begin_stage(STAGES[0])
            with self.assertRaises(ValueError):
                handle.complete_stage(STAGES[-1], valid_document())

    def test_snapshot_written_without_a_state_update_is_redone_on_resume(self):
        document = valid_document()
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", deepcopy(document))
        # A crash here leaves the snapshot but not the state update.
        orphan = self.output / PENDING_DIRNAME / "snapshots" / "speech-normalized-1.json"
        write_json(orphan, valid_document())
        resumed, next_stage = resume_document(self.output, run_identity())
        self.assertEqual(resumed, document)
        self.assertEqual(next_stage, "speech-normalized-1")
        with create_pending(self.output, run_identity()) as handle:
            record = inspect_pending(self.output)
            self.assertEqual(record["completed_stages"], ["analyzed"])
            handle.begin_stage("speech-normalized-1")
            handle.complete_stage("speech-normalized-1", valid_document())
        record = inspect_pending(self.output)
        self.assertEqual(record["completed_stages"], ["analyzed", "speech-normalized-1"])

    def test_progress_made_with_other_options_or_another_version_is_set_aside(self):
        from unittest.mock import patch
        with create_pending(self.output, run_identity()) as handle:
            self.advance(handle, 1)
        alternate = pending_identity(valid_document(), CLIENT_IDENTITY, fingerprint({"chunk_chars": 1200}))
        said = []
        self.assertEqual(resume_document(self.output, alternate, log=said.append), (None, "analyzed"))
        self.assertIn("the book or the analysis settings changed", said[0])
        with create_pending(self.output, alternate) as handle:
            self.advance(handle, 1)
        with patch("epub_tts_narrator.analysis_progress.ANALYZER_VERSION", "9"):
            newer = pending_identity(valid_document(), CLIENT_IDENTITY, alternate["options_fingerprint"])
        self.assertEqual(resume_document(self.output, newer), (None, "analyzed"))
        self.assertEqual(len(list((self.output / PENDING_DIRNAME / "archives").iterdir())), 2)

    def test_source_change_archives_progress_and_restarts_from_current_source(self):
        for completed in (0, 1):
            with self.subTest(completed=completed):
                output = Path(self.temporary.name) / f"book-source-{completed}"
                with create_pending(output, run_identity()) as handle:
                    document = self.advance(handle, completed)
                corrected = valid_document()
                corrected["source"]["book"]["title"] = "Corrected Book"
                self.assertEqual(resume_document(output, run_identity(corrected)), (None, "analyzed"))
                record = inspect_pending(output)
                self.assertEqual(record["identity"], run_identity(corrected))
                self.assertEqual(record["completed_stages"], [])
                self.assertEqual(record["snapshots"], {})
                archives = list((output / PENDING_DIRNAME / "archives").iterdir())
                self.assertEqual(len(archives), 1)
                archived = json.loads((archives[0] / "state.json").read_text(encoding="utf-8"))
                self.assertEqual(archived["identity"]["source_fingerprint"],
                                 run_identity()["source_fingerprint"])
                self.assertEqual(archived["completed_stages"], list(STAGES[:completed]))
                if completed:
                    snapshot = json.loads((archives[0] / "snapshots" / "analyzed.json").read_text(
                        encoding="utf-8"))
                    self.assertEqual(snapshot, document)

    @unittest.skipUnless(os.name == "posix", "POSIX fcntl required")
    def test_source_change_cannot_archive_progress_while_its_lease_is_active(self):
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", valid_document())
            before = state_path(self.output).read_bytes()
            corrected = valid_document()
            corrected["source"]["book"]["title"] = "Corrected Book"
            with self.assertRaises(FileExistsError):
                resume_document(self.output, run_identity(corrected))
            self.assertEqual(state_path(self.output).read_bytes(), before)
            self.assertFalse((self.output / PENDING_DIRNAME / "archives").exists())

    def test_source_change_between_resume_and_create_is_refused(self):
        create_pending(self.output, run_identity()).close()
        corrected = valid_document()
        corrected["source"]["book"]["title"] = "Corrected Book"
        self.assertEqual(resume_document(self.output, run_identity(corrected)), (None, "analyzed"))
        self.assertEqual(resume_document(self.output, run_identity()), (None, "analyzed"))
        with self.assertRaises(ValueError) as raised:
            create_pending(self.output, run_identity(corrected))
        self.assertIn("identity.source_fingerprint", str(raised.exception))
        with create_pending(self.output, run_identity()):
            pass

    def test_foreign_content_prevents_pending_directory_recognition(self):
        cases = {
            "manifest": {"manifest.json": "{}"},
            "sibling-file": {"notes.txt": "unrelated"},
            "sibling-dir": {"scripts": {}},
        }
        for name, extra in cases.items():
            with self.subTest(name=name):
                output = Path(self.temporary.name) / f"book-{name}"
                with create_pending(output, run_identity()):
                    pass
                for relative, content in extra.items():
                    path = output / relative
                    if isinstance(content, dict):
                        path.mkdir()
                    else:
                        path.write_text(content, encoding="utf-8")
                self.assertFalse(is_pending_directory(output))
                self.assertIsNone(inspect_pending(output))

    def test_in_output_cache_does_not_make_pending_analysis_look_published(self):
        with create_pending(self.output, run_identity()):
            (self.output / CACHE_DIRNAME).mkdir()
            self.assertTrue(is_pending_directory(self.output))
            self.assertIsNotNone(inspect_pending(self.output))

    @unittest.skipUnless(os.name == "posix", "POSIX fcntl required")
    def test_concurrent_analysis_is_refused_until_the_lease_is_released(self):
        handle = create_pending(self.output, run_identity())
        try:
            with self.assertRaises(FileExistsError) as raised:
                create_pending(self.output, run_identity())
            self.assertIn("Another analysis is running", str(raised.exception))
        finally:
            handle.close()
        with create_pending(self.output, run_identity()) as resumed:
            record = inspect_pending(self.output)
            self.assertEqual(record["status"], "running")
            self.assertEqual(record["completed_stages"], [])
            resumed.begin_stage("analyzed")
            resumed.complete_stage("analyzed", valid_document())
        self.assertEqual(inspect_pending(self.output)["completed_stages"], ["analyzed"])

    def test_resume_never_uses_a_snapshot_that_is_not_a_valid_analysis_document(self):
        self.assertEqual(validate_document(valid_document()), [])
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", {"format": "bogus"})
        self.assertEqual(resume_document(self.output, run_identity()), (None, "analyzed"))

    def test_recorded_snapshots_are_immutable_after_completion(self):
        document = valid_document()
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", deepcopy(document))
        snapshot = self.output / PENDING_DIRNAME / "snapshots" / "analyzed.json"
        before = snapshot.read_bytes()
        other = valid_document()
        other["source"]["book"]["title"] = "Rewritten"
        with create_pending(self.output, run_identity()) as handle:
            with self.assertRaises(ValueError):
                handle.complete_stage("analyzed", other)
        self.assertEqual(snapshot.read_bytes(), before)

    def test_redone_stage_replaces_a_divergent_orphaned_snapshot_and_reuses_identical_content(self):
        document = valid_document()
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", deepcopy(document))
        orphan = self.output / PENDING_DIRNAME / "snapshots" / "speech-normalized-1.json"
        divergent = valid_document()
        divergent["source"]["book"]["title"] = "From A Dead Attempt"
        write_json(orphan, divergent)
        with create_pending(self.output, run_identity()) as handle:
            handle.begin_stage("speech-normalized-1")
            handle.complete_stage("speech-normalized-1", deepcopy(document))
        self.assertNotIn("From A Dead Attempt", orphan.read_text(encoding="utf-8"))
        record = inspect_pending(self.output)
        self.assertEqual(record["completed_stages"], ["analyzed", "speech-normalized-1"])
        self.assertEqual(hashlib.sha256(orphan.read_bytes()).hexdigest(),
                         record["snapshots"]["speech-normalized-1"]["sha256"])
        # An orphan with identical content is reused instead of rewritten.
        reused = Path(self.temporary.name) / "book-reuse"
        with create_pending(reused, run_identity()) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", deepcopy(document))
        reused_orphan = reused / PENDING_DIRNAME / "snapshots" / "speech-normalized-1.json"
        write_json(reused_orphan, valid_document())
        identical = reused_orphan.read_bytes()
        with create_pending(reused, run_identity()) as handle:
            handle.complete_stage("speech-normalized-1", valid_document())
        self.assertEqual(reused_orphan.read_bytes(), identical)

    def test_inspect_returns_none_when_nothing_is_pending(self):
        self.assertIsNone(inspect_pending(self.output))
        self.output.mkdir()
        self.assertIsNone(inspect_pending(self.output))
        manifest_only = Path(self.temporary.name) / "completed-book"
        manifest_only.mkdir()
        (manifest_only / "manifest.json").write_text("{}", encoding="utf-8")
        self.assertFalse(is_pending_directory(manifest_only))
        self.assertIsNone(inspect_pending(manifest_only))

    def test_resume_with_no_completed_stages_starts_from_the_first_stage(self):
        create_pending(self.output, run_identity()).close()
        self.assertEqual(resume_document(self.output, run_identity()), (None, "analyzed"))

    def test_resume_after_every_stage_reports_no_next_stage(self):
        document = valid_document()
        with create_pending(self.output, run_identity()) as handle:
            for stage in STAGES:
                handle.begin_stage(stage)
                handle.complete_stage(stage, deepcopy(document))
        resumed, next_stage = resume_document(self.output, run_identity())
        self.assertEqual(resumed, document)
        self.assertIsNone(next_stage)

    def test_failure_status_is_recorded_and_resume_still_offers_the_next_stage(self):
        for status, kwargs, message in (("failed", {}, "disk went away"),
                                        ("interrupted", {"interrupted": True}, "")):
            with self.subTest(status=status):
                output = Path(self.temporary.name) / f"book-{status}"
                with create_pending(output, run_identity()) as handle:
                    handle.begin_stage("analyzed")
                    handle.complete_stage("analyzed", valid_document())
                    handle.begin_stage("speech-normalized-1")
                    handle.mark_failed(message or "x" * 5000, **kwargs)
                record = inspect_pending(output)
                self.assertEqual(record["status"], status)
                self.assertIsNotNone(record["error"])
                self.assertLessEqual(len(record["error"]), 2012)
                resumed, next_stage = resume_document(output, run_identity())
                self.assertIsNotNone(resumed)
                self.assertEqual(next_stage, "speech-normalized-1")

    def test_identity_accepts_a_document_or_its_source_and_validates_fields(self):
        document = valid_document()
        from_document = run_identity(document)
        from_source = pending_identity(document["source"], CLIENT_IDENTITY, OPTIONS_FINGERPRINT)
        self.assertEqual(from_document, from_source)
        self.assertEqual(from_document["source_fingerprint"], fingerprint(document["source"]))
        self.assertEqual(from_document["prompt_version"], "7")
        self.assertEqual(from_document["analyzer_version"], "0.1.0")
        self.assertEqual(from_document["provider"], CLIENT_IDENTITY)
        self.assertEqual(from_document["options_fingerprint"], OPTIONS_FINGERPRINT)
        cases = {
            "source": ({"not": "a source"}, CLIENT_IDENTITY, OPTIONS_FINGERPRINT,
                       "analysis progress identity source"),
            "provider": (document["source"], "not-an-object", OPTIONS_FINGERPRINT,
                         "analysis progress identity provider"),
            "options": (document["source"], CLIENT_IDENTITY, "nothex",
                        "analysis progress identity options_fingerprint"),
        }
        for name, args in cases.items():
            with self.subTest(field=name):
                with self.assertRaises(ValueError) as raised:
                    pending_identity(*args[:3])
                self.assertIn(args[3], str(raised.exception))

    def test_analysis_options_fingerprint_separates_every_analyze_affecting_input(self):
        settings = {"chunk_chars": 2400, "repair_attempts": 1, "max_request_chars": 8000,
                    "whole_book_discovery": False, "attribution_workers": 5,
                    "identity_consensus": True, "attribution_review": False,
                    "attribution_review_chunk_chars": 4000, "attribution_review_notes": None,
                    "cast_review_notes": "clue", "cast_reconciliation_rounds": 1,
                    "cast_reconciliation_notes": ["a"]}
        policy = {"kind": "standard"}
        base = analysis_options_fingerprint(settings, policy)
        self.assertEqual(base, analysis_options_fingerprint(dict(settings), dict(policy)))
        alternates = {"chunk_chars": 1200, "repair_attempts": 2, "max_request_chars": 4000,
                       "attribution_workers": 1,
                      "identity_consensus": False, "attribution_review": True,
                      "attribution_review_chunk_chars": 2000, "attribution_review_notes": "note",
                       "cast_review_notes": None,
                      "cast_reconciliation_notes": []}
        for field, alternate in alternates.items():
            with self.subTest(field=field):
                changed = dict(settings, **{field: alternate})
                self.assertNotEqual(base, analysis_options_fingerprint(changed, policy))
        for field, alternate in (("whole_book_discovery", True), ("cast_reconciliation_rounds", 3)):
            self.assertEqual(base, analysis_options_fingerprint(dict(settings, **{field: alternate}), policy))
        self.assertNotEqual(base, analysis_options_fingerprint(settings, {"kind": "expressive"}))
        self.assertNotEqual(base, analysis_options_fingerprint(settings, policy, fingerprint({"n": 1})))
        self.assertEqual(analysis_options_fingerprint(settings, policy, None),
                         analysis_options_fingerprint(settings, policy))
        self.assertEqual(pending_identity(valid_document(), CLIENT_IDENTITY, base)["options_fingerprint"],
                         base)

    def test_how_many_requests_run_at_once_is_not_part_of_the_run(self):
        settings, policy = {"chunk_chars": 2400, "attribution_workers": 5}, {"kind": "standard"}
        base = analysis_options_fingerprint(settings, policy)
        for workers in (2, 3, 8):
            self.assertEqual(base, analysis_options_fingerprint(dict(settings, attribution_workers=workers), policy))
        # One at a time is a different run: each batch hears the batches before it.
        self.assertNotEqual(base, analysis_options_fingerprint(dict(settings, attribution_workers=1), policy))

    def test_a_run_saved_with_another_worker_count_resumes_and_is_adopted(self):
        policy = {"kind": "standard"}
        old_settings = {"chunk_chars": 2400, "attribution_workers": 5}
        # How a run was recorded before the worker count entered only as one-at-a-time or parallel.
        recorded = _options_fingerprint(old_settings, policy, None, 5)
        old = pending_identity(valid_document(), CLIENT_IDENTITY, recorded)
        with create_pending(self.output, old) as handle:
            handle.begin_stage("analyzed")
            handle.complete_stage("analyzed", valid_document())
        now = dict(old_settings, attribution_workers=3)
        wanted = pending_identity(valid_document(), CLIENT_IDENTITY, analysis_options_fingerprint(now, policy))
        equivalent = equivalent_options_fingerprints(now, policy)
        document, next_stage = resume_document(self.output, wanted, equivalent)
        self.assertEqual(next_stage, "speech-normalized-1")
        with create_pending(self.output, wanted, equivalent):
            pass
        self.assertEqual(inspect_pending(self.output)["identity"]["options_fingerprint"],
                         wanted["options_fingerprint"])
        self.assertIsNotNone(resume_document(self.output, wanted))  # adopted: no equivalents needed now
        # A run recorded one at a time is never resumed in parallel, or the reverse.
        one = _options_fingerprint(old_settings, policy, None, 1)
        self.assertNotIn(one, equivalent)
        self.assertNotIn(recorded, equivalent_options_fingerprints(dict(old_settings, attribution_workers=1), policy))


if __name__ == "__main__":
    unittest.main()
