"""Rerunning analysis completes saved books without rediscovering their cast."""

import contextlib
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from epub_tts_narrator.analysis_directory import (
    _completed_directory, continuation_directories, continuation_registry,
    fresh_registry, publish_directory,
)
from epub_tts_narrator.audition_scripts import prepare_document_samples
from epub_tts_narrator.analysis_revision import related_directories
from epub_tts_narrator.cli import export_bundle, main, source_from
from epub_tts_narrator.jev import JevError
from epub_tts_narrator.pipeline import CachedRequests, analyze, fingerprint, write_json
from epub_tts_narrator.provider import ProviderError
from epub_tts_narrator.series import link_analysis
from epub_tts_narrator.speaker_completion import complete_speakers, unassigned_segments
import test_directory_cli as directory_fixtures
from shared_fixtures import make_epub, snapshot, skip_rerun_reviews
from test_pipeline import FakeClient


class Terminal(StringIO):
    def isatty(self):
        return True


class CompletionClient:
    model = "fixture"
    base_url = "http://offline.invalid/v1"
    identity = {"provider": "resume-test", "model": "fixture"}

    def __init__(self, *, fail_after=None, uncertain=False):
        self.calls = []
        self.fail_after = fail_after
        self.uncertain = uncertain

    def complete(self, system, payload):
        if payload.get("mode") != "speaker_completion":
            raise AssertionError("A resumed analysis must only complete speakers")
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ProviderError("Fixture timeout")
        self.calls.append(deepcopy(payload))
        unit = payload["target_units"][0]
        evidence = [{"block_id": unit["block_id"], "quote": unit["text"]}]
        roles = {role["kind"]: role["id"] for role in payload["final_cast"]["roles"]}
        pieces = []
        for original in payload["original_segments"]:
            piece = {key: deepcopy(original[key]) for key in ("text", "delivery")}
            # Retry input deliberately omits unconfirmed kind/speaker guesses.
            # This fixture distinguishes quoted speech from its narrative tags.
            piece["kind"] = original.get("kind", "dialogue" if '“' in original["text"] else "narration")
            missing = self.uncertain and original["role_id"] is None
            piece.update(role_id=None if missing else (original["role_id"] or
                         roles["dialogue" if piece["kind"] == "dialogue" else "narration"]),
                         basis="unresolved" if missing else "explicit", reason="The source names the speaker.",
                         evidence=evidence, candidates=[], review_required=missing)
            pieces.append(piece)
        return {"block_id": unit["block_id"], "reason": "Source-bound decision.",
                "evidence": evidence, "segments": pieces}


class TruncatedCompletionClient(CompletionClient):
    """Two complete reviewers cannot outvote a reviewer with no usable answer."""

    def __init__(self, *, failed_block=None):
        super().__init__()
        self.failed_block = failed_block

    def complete(self, system, payload):
        if (payload["reviewer_id"] == "speaker_completion_3"
                and (self.failed_block is None or payload["target_units"][0]["block_id"] == self.failed_block)):
            self.calls.append(deepcopy(payload))
            raise ProviderError("The model output was truncated. Increase the output token limit or reduce the input.")
        return super().complete(system, payload)


class SpeakerJudge:
    """Record the separate suggestion request without using a remote service."""

    def __init__(self, *, fail=False):
        self.calls = []
        self.fail = fail

    def evaluate(self, state, questions):
        self.calls.append((deepcopy(state), deepcopy(questions)))
        if self.fail:
            raise JevError("Fixture suggestion service unavailable")
        return {"answers": {name: {"type": "noul", "noul": .8} for name in questions}}


class AnalyzeResumeTests(unittest.TestCase):
    def setUp(self):
        skip_rerun_reviews(self)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config = self.root / "global.toml"
        self.config.write_text('[provider]\nmodel="fixture"\nbase_url="http://offline.invalid/v1"\n'
                               '[analysis]\nattribution_workers=1\nrepair_attempts=0\n')

    def seed(self, number=1, *, missing=True, missing_all=False, parent=None, prepared=False,
             advisory=False, completed_jury=False, legacy=False, rival=False):
        epub = directory_fixtures.DirectoryCLITests.make_epub(self, number)
        source = source_from(epub)
        document = analyze(source, FakeClient(), self.root / "seed-cache", identity_consensus=False,
                           attribution_review=False, attribution_workers=1)
        path = self.root / f"book-{number:02d}"
        if rival:
            # A second character, earlier proposed for the line as much as Mara, so the text cannot settle it.
            cast = document["cast"]
            mara = next(row for row in cast["roles"] if row["kind"] == "dialogue")
            character = next(row for row in cast["characters"] if row["id"] == mara["character_id"])
            voice = next(row for row in cast["voices"] if row["id"] == mara["voice_id"])
            cast["voices"].append(dict(deepcopy(voice), id=voice["id"] + "_rival"))
            cast["characters"].append(dict(deepcopy(character), id=character["id"] + "_rival", name="Tomas",
                                           aliases=[], voice_id=voice["id"] + "_rival"))
            cast["roles"].append(dict(deepcopy(mara), id=mara["id"] + "_rival", character_id=character["id"] + "_rival",
                                      voice_id=voice["id"] + "_rival", description="Tomas speaking."))
        registry = continuation_registry(parent, source) if parent else fresh_registry(path)
        document = link_analysis(document, registry)
        if missing:
            rows = (document["segments"] if missing_all else
                    [next(item for item in document["segments"] if item["kind"] == "dialogue")])
            for row in rows:
                row.update(role_id=None, voice_id=None)
                row["attribution"].update(basis="unresolved", review_required=True, candidates=[], reason="No consensus.")
                if rival:
                    row["attribution"]["candidates"] = [role["id"] for role in document["cast"]["roles"]
                                                        if role["kind"] == "dialogue"]
        if advisory:
            document["issues"].append({"id": "optional-note", "kind": "casting", "target": document["cast"]["voices"][0]["id"],
                                       "reason": "Optional performance nuance.", "resolved": False})
        if prepared:
            document = prepare_document_samples(document, CachedRequests(FakeClient(), self.root / "audition-cache"))
        if completed_jury:
            document = complete_speakers(document, CachedRequests(
                CompletionClient(uncertain=True), self.root / "completed-jury-cache", repair_attempts=0), workers=1)
        if legacy:
            row = next(item for item in document["segments"] if item["kind"] == "narration" and "They left." in item["text"])
            start = row["text"].index("They")
            row["speech_normalization"] = {"version": 1, "edits": [{
                "start": start, "end": start + len("They"), "original": "They", "replacement": "They",
                "direction": "Read the departure quietly.", "reason": "Persisted legacy delivery choice.",
            }]}
            row["spoken_text"] = row["text"]
            document["provenance"]["speech_normalization"] = {
                "version": 1, "applied_edits": 1, "rejected_edits": 0, "decisions": [],
            }
        publish_directory(document, registry, path, export_bundle, continue_from=parent)
        if legacy:
            from epub_tts_narrator.name_script_state import read_state
            from epub_tts_narrator.name_script_workflow import prepare_name_script
            from epub_tts_narrator.pronunciations import set_pronunciation
            from epub_tts_narrator.scoped_pronunciations import scope_for
            prepare_name_script(path, {}, requests=CachedRequests(FakeClient(), self.root / "name-script-seed-cache",
                                                                   repair_attempts=0))
            pronunciation = {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"}
            set_pronunciation(path, document, "Mara", pronunciation)
            name_id = next(iter(read_state(path)["names"]))
            scope = scope_for(dict(document, directory=path), name_id)
            set_pronunciation(path, document, "Mara", pronunciation, scope=scope)
        (path / "voices").mkdir()
        (path / "voices" / "reference.wav").write_bytes(b"Existing voice remains unchanged")
        return epub, path, document

    def run_cli(self, *args, answers="", client=None, command="analyze"):
        output, error = StringIO(), StringIO()
        with (patch("sys.stdin", Terminal(answers)), contextlib.redirect_stdout(output),
              contextlib.redirect_stderr(error),
              patch("epub_tts_narrator.cli.analyze", side_effect=AssertionError("Must reuse saved analysis")),
              patch("epub_tts_narrator.cli.OpenAICompatibleClient", return_value=client or CompletionClient()) as provider):
            status = main([command, *map(str, args), "--config", str(self.config)])
        return status, output.getvalue(), error.getvalue(), provider

    def enable_jev(self):
        with self.config.open("a") as stream:
            stream.write('[jev]\nenabled=true\napi_key="fixture-suggestion-key"\n'
                         'model="jev-fixture"\ntimeout_seconds=17\n')

    def test_global_jev_settings_reach_unresolved_menu_for_both_commands(self):
        self.enable_jev()
        for number, command in enumerate(("analyze", "resolve-speakers"), 1):
            with self.subTest(command=command):
                _, path, original = self.seed(number, rival=True)
                judge = SpeakerJudge()
                with patch("epub_tts_narrator.cli.JevClient", return_value=judge) as factory:
                    status, _, error, _ = self.run_cli(
                        path, answers="\n", client=CompletionClient(uncertain=True), command=command)
                self.assertEqual(status, 0, error)
                factory.assert_called_once_with("fixture-suggestion-key", model="jev-fixture", timeout_seconds=17.0)
                self.assertEqual(len(judge.calls), 1)
                state, questions = judge.calls[0]
                pending = unassigned_segments(original)[0]
                self.assertEqual(state["target"], {key: pending[key] for key in ("block_id", "start", "end", "text")})
                self.assertTrue(questions)
                self.assertTrue(state["surrounding_source"])
                self.assertIn("JEV", error)
                updated = _completed_directory(path)[0]
                self.assertFalse(unassigned_segments(updated))
                chosen = next(row for row in updated["segments"] if row["attribution"]["basis"] == "user")
                self.assertIn(chosen["role_id"], {candidate["role_id"] for candidate in state["candidates"]})
                self.assertEqual(updated["source"], original["source"])
                self.assertEqual(updated["cast"], original["cast"])

    def test_disabled_jev_does_not_construct_client_for_manual_menu(self):
        for number, command in enumerate(("analyze", "resolve-speakers"), 1):
            with self.subTest(command=command):
                _, path, _ = self.seed(number)
                with patch("epub_tts_narrator.cli.JevClient") as factory:
                    status, _, error, _ = self.run_cli(
                        path, answers="o\n2\n", client=CompletionClient(uncertain=True), command=command)
                self.assertEqual(status, 0, error)
                factory.assert_not_called()
                self.assertFalse(unassigned_segments(_completed_directory(path)[0]))

    def test_fully_resolved_books_do_not_call_jev_even_when_enabled(self):
        self.enable_jev()
        for number, command in enumerate(("analyze", "resolve-speakers"), 1):
            with self.subTest(command=command):
                _, path, _ = self.seed(number, missing=False)
                before = snapshot(path)
                judge = SpeakerJudge()
                with patch("epub_tts_narrator.cli.JevClient", return_value=judge):
                    status, _, error, provider = self.run_cli(path, command=command)
                self.assertEqual(status, 0, error)
                provider.assert_not_called()
                self.assertFalse(judge.calls)
                self.assertEqual(snapshot(path), before)

    def test_jev_failure_keeps_manual_menu_usable_for_both_commands(self):
        self.enable_jev()
        for number, command in enumerate(("analyze", "resolve-speakers"), 1):
            with self.subTest(command=command):
                _, path, original = self.seed(number, rival=True)
                judge = SpeakerJudge(fail=True)
                with patch("epub_tts_narrator.cli.JevClient", return_value=judge):
                    status, _, error, _ = self.run_cli(
                        path, answers="o\n2\n", client=CompletionClient(uncertain=True), command=command)
                self.assertEqual(status, 0, error)
                self.assertEqual(len(judge.calls), 1)
                updated = _completed_directory(path)[0]
                self.assertFalse(unassigned_segments(updated))
                chosen = next(row for row in updated["segments"] if row["attribution"]["basis"] == "user")
                self.assertEqual(chosen["role_id"], original["cast"]["roles"][1]["id"])

    def test_same_epub_and_output_resume_only_missing_speakers_with_original_cast(self):
        epub, path, original = self.seed()
        client = CompletionClient()
        status, output, error, _ = self.run_cli(epub, "-o", path, client=client)
        self.assertEqual(status, 0, error)
        self.assertEqual(len(client.calls), 3)
        updated = _completed_directory(path)[0]
        self.assertEqual(unassigned_segments(updated), [])
        self.assertEqual(updated["cast"], original["cast"])
        self.assertEqual(updated["source"], original["source"])
        self.assertIn("Resuming saved analysis", output)
        self.assertTrue(list((path / ".analysis-revisions").glob("*/revision.json")))
        self.assertEqual((path / "voices/reference.wav").read_bytes(), b"Existing voice remains unchanged")

    def test_directory_input_accepts_omitted_or_matching_output_and_reprompts_after_jury(self):
        for explicit in (False, True):
            with self.subTest(explicit_output=explicit):
                _, path, _ = self.seed(2 if explicit else 1)
                args = [path, "-o", path] if explicit else [path]
                client = CompletionClient(uncertain=True)
                status, _, error, _ = self.run_cli(*args, answers="o\n2\n", client=client)
                self.assertEqual(status, 0, error)
                result = _completed_directory(path)[0]
                self.assertFalse(unassigned_segments(result))
                self.assertTrue(any(row["attribution"]["basis"] == "user" for row in result["segments"]))
                self.assertIn("Speaker number(s)", error)

    def test_advisory_notes_alone_need_no_model_or_analysis_rewrite(self):
        epub, path, _ = self.seed(missing=False, advisory=True)
        self.assertTrue(json.loads((path / "review.json").read_text()))
        before = snapshot(path)
        for args in ([path], [epub, "-o", path]):
            status, output, error, provider = self.run_cli(*args)
            self.assertEqual(status, 0, error)
            provider.assert_not_called()
            self.assertIn("no model calls or analysis changes", output)
            after = snapshot(path)
            hint = after.pop("source-epub.json", None)
            self.assertEqual(after, before)
            if args[0] == epub:
                self.assertEqual(json.loads(hint)["path"], str(epub.resolve()))

    def test_completed_unprepared_legacy_book_needs_no_model_and_preserves_saved_data(self):
        _, path, original = self.seed(missing=False)
        before = snapshot(path)
        client = CompletionClient()
        status, output, error, provider = self.run_cli(path, client=client)
        self.assertEqual(status, 0, error)
        provider.assert_not_called()
        self.assertFalse(client.calls)
        self.assertIn("no model calls or analysis changes", output)
        self.assertEqual(snapshot(path), before)
        updated = _completed_directory(path)[0]
        self.assertEqual(updated["source"], original["source"])
        self.assertEqual(updated["cast"], original["cast"])
        self.assertFalse(any("speech_normalization" in row for row in updated["segments"]))
        self.assertFalse(any((path / name).exists() for name in
                             ("pronunciations.json", "name-script.json", "scoped-pronunciations.json")))
        self.assertEqual((path / "voices/reference.wav").read_bytes(), b"Existing voice remains unchanged")

    def test_speaker_resume_preserves_legacy_speech_edits_and_approved_sidecars(self):
        _, path, original = self.seed(legacy=True)
        sidecars = {name: (path / name).read_bytes() for name in
                    ("pronunciations.json", "name-script.json", "scoped-pronunciations.json")}
        normalized = {row["id"]: deepcopy(row) for row in original["segments"] if "speech_normalization" in row}
        self.assertTrue(normalized)
        client = CompletionClient()
        status, _, error, _ = self.run_cli(path, client=client)
        self.assertEqual(status, 0, error)
        self.assertTrue(client.calls, "The unresolved speaker still requires the active completion stage")
        updated = _completed_directory(path)[0]
        self.assertFalse(unassigned_segments(updated))
        self.assertEqual({row["id"]: row for row in updated["segments"] if row["id"] in normalized}, normalized)
        self.assertEqual(updated["provenance"]["speech_normalization"], original["provenance"]["speech_normalization"])
        self.assertEqual(updated["source"], original["source"])
        self.assertEqual(updated["cast"], original["cast"])
        for name, contents in sidecars.items():
            self.assertEqual((path / name).read_bytes(), contents, name)
        self.assertEqual((path / "voices/reference.wav").read_bytes(), b"Existing voice remains unchanged")

    def test_wrong_epub_cannot_overwrite_existing_book_or_call_model(self):
        _, path, _ = self.seed()
        # A different book: its first chapter's text is not the saved one.
        other = make_epub(self.root / "Other.epub", "Other", "other-book",
                          '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>One</title></head><body>'
                          '<h1>One</h1><p>Tobin the ferryman rowed out alone.</p></body></html>')
        before = snapshot(path)
        status, _, error, provider = self.run_cli(other, "-o", path)
        self.assertEqual(status, 1)
        # The shared "One" heading alone does not make it an edit of this book.
        self.assertIn("different book", error)
        self.assertIn("separate output directory", error)
        provider.assert_not_called()
        self.assertEqual(snapshot(path), before)

    def test_invalid_existing_bundle_is_rejected_before_model_calls(self):
        _, path, _ = self.seed()
        (path / "cast.json").write_text("{}")
        before = snapshot(path)
        status, _, error, provider = self.run_cli(path)
        self.assertEqual(status, 1)
        self.assertIn("checksum mismatch", error)
        provider.assert_not_called()
        self.assertEqual(snapshot(path), before)

    def test_continue_from_must_match_saved_parent_and_parent_is_unchanged(self):
        _, parent, _ = self.seed(missing=False)
        epub, current, _ = self.seed(2, parent=parent)
        original_parent = snapshot(parent)
        status, _, error, provider = self.run_cli(epub, "-o", current, "--continue-from", self.root / "wrong")
        self.assertEqual(status, 1)
        self.assertIn("saved continuation parent", error)
        provider.assert_not_called()
        status, _, error, _ = self.run_cli(epub, "-o", current, "--continue-from", parent)
        self.assertEqual(status, 0, error)
        self.assertEqual(continuation_directories(current), [parent])
        after = snapshot(parent)
        self.assertEqual(after.pop(".voice-profile-refresh.lock.lease"), b"")
        self.assertEqual(after, original_parent)

    def test_parent_revision_refreshes_descendant_links_and_keeps_descendant_voices(self):
        _, parent, _ = self.seed()
        _, child, original = self.seed(2, parent=parent, missing=False)
        old_child_manifest = (child / "manifest.json").read_bytes()
        status, _, error, _ = self.run_cli(parent)
        self.assertEqual(status, 0, error)
        self.assertEqual(continuation_directories(child), [parent])
        self.assertNotEqual((child / "manifest.json").read_bytes(), old_child_manifest)
        self.assertEqual(_completed_directory(child)[0]["cast"], original["cast"])
        self.assertEqual((child / "voices/reference.wav").read_bytes(), b"Existing voice remains unchanged")

    def test_existing_prepared_auditions_refresh_locally_after_human_selection(self):
        _, path, original = self.seed(prepared=True)
        status, _, error, _ = self.run_cli(path, answers="o\n2\n", client=CompletionClient(uncertain=True))
        self.assertEqual(status, 0, error)
        # A request client is available for pending scripts, but this client's
        # protocol rejects audition calls: existing prepared scripts stay local.
        updated = _completed_directory(path)[0]
        self.assertFalse(unassigned_segments(updated))
        self.assertEqual(updated["provenance"]["voice_samples"]["scripts"],
                         original["provenance"]["voice_samples"]["scripts"])

    def test_timeout_preserves_bundle_and_reuses_completed_jury_requests_on_next_run(self):
        _, path, _ = self.seed()
        before = {name: data for name, data in snapshot(path).items()
                  if not name.startswith(".analysis-cache")}
        first = CompletionClient(fail_after=1)
        status, _, error, _ = self.run_cli(path, client=first)
        self.assertEqual(status, 1)
        self.assertIn("Resume cache", error)
        self.assertEqual({name: data for name, data in snapshot(path).items()
                          if not name.startswith(".analysis-cache")}, before)
        retry = CompletionClient()
        status, _, error, _ = self.run_cli(path, client=retry)
        self.assertEqual(status, 0, error)
        self.assertEqual(len(first.calls) + len(retry.calls), 3)

    def test_quitting_unresolved_speakers_saves_progress_and_returns_incomplete(self):
        _, path, _ = self.seed()
        status, _, error, _ = self.run_cli(path, answers="q\n", client=CompletionClient(uncertain=True))
        self.assertEqual(status, 2, error)
        self.assertIn("Speaker selection incomplete", error)
        self.assertEqual(len(unassigned_segments(_completed_directory(path)[0])), 1)

    def test_completed_unresolved_jury_automatically_retries_only_remaining_blocks(self):
        _, path, original = self.seed(completed_jury=True)
        client = CompletionClient()
        status, _, error, provider = self.run_cli(path, client=client)
        self.assertEqual(status, 0, error)
        provider.assert_called_once()
        self.assertEqual(len(client.calls), 3)
        self.assertEqual({call["target_units"][0]["block_id"] for call in client.calls},
                         {row["block_id"] for row in unassigned_segments(original)})
        self.assertIn("Checking remaining speakers", error)
        self.assertNotIn("Speaker number(s)", error)
        updated = _completed_directory(path)[0]
        self.assertFalse(unassigned_segments(updated))
        self.assertEqual(updated["source"], original["source"])
        self.assertEqual(updated["cast"], original["cast"])

    def test_resolve_speakers_retries_completed_jury_then_prompts_if_still_unresolved(self):
        _, path, _ = self.seed(completed_jury=True)
        client = CompletionClient(uncertain=True)
        status, _, error, provider = self.run_cli(path, answers="o\n2\n", client=client, command="resolve-speakers")
        self.assertEqual(status, 0, error)
        provider.assert_called_once()
        self.assertEqual(len(client.calls), 9)
        self.assertIn("Speaker number(s)", error)
        self.assertFalse(unassigned_segments(_completed_directory(path)[0]))

    def test_partial_manual_answers_survive_new_jury_for_remaining_blocks(self):
        _, path, original = self.seed(missing_all=True, completed_jury=True)
        self.assertGreater(len(unassigned_segments(original)), 2)
        first = CompletionClient(uncertain=True)
        status, _, error, provider = self.run_cli(path, answers="o\n1\no\n1\nq\n", client=first)
        self.assertEqual(status, 2, error)
        provider.assert_called_once()
        self.assertGreater(len(first.calls), 0)
        intermediate = _completed_directory(path)[0]
        choices = {row["id"]: row for row in intermediate["segments"] if row["attribution"]["basis"] == "user"}
        self.assertEqual(len(unassigned_segments(intermediate)), len(unassigned_segments(original)) - 2)
        self.assertTrue({row["block_id"] for row in choices.values()} &
                        {row["block_id"] for row in unassigned_segments(intermediate)},
                        "A saved choice and a remaining passage must share one source block")
        answers = "o\n1\n" * len(unassigned_segments(intermediate))
        second = CompletionClient(uncertain=True)
        status, _, error, provider = self.run_cli(path, answers=answers, client=second)
        self.assertEqual(status, 0, error)
        provider.assert_called_once()
        self.assertEqual({call["target_units"][0]["block_id"] for call in second.calls},
                         {row["block_id"] for row in unassigned_segments(intermediate)})
        updated = _completed_directory(path)[0]
        self.assertFalse(unassigned_segments(updated))
        self.assertEqual({row["id"]: row for row in updated["segments"] if row["id"] in choices}, choices)
        self.assertEqual(updated["source"], original["source"])
        self.assertEqual(updated["cast"], original["cast"])

    def test_exhausted_truncation_reaches_manual_prompt_without_accepting_two_votes(self):
        _, path, original = self.seed()
        client = TruncatedCompletionClient()
        status, _, error, _ = self.run_cli(path, answers="o\n1\n", client=client)
        self.assertEqual(status, 0, error)
        self.assertIn("truncated", error)
        self.assertIn("Speaker number(s)", error)
        self.assertEqual(len(client.calls), 4, "One truncated vote gets just one identical retry")
        self.assertEqual({payload["round"] for payload in client.calls}, {1})
        updated = _completed_directory(path)[0]
        self.assertFalse(unassigned_segments(updated))
        chosen = next(row for row in updated["segments"] if row["attribution"]["basis"] == "user")
        narrator = next(role for role in original["cast"]["roles"] if role["kind"] == "narration")
        self.assertEqual(chosen["role_id"], narrator["id"], "Only the human, not two reviewers, chose this performer")
        previous_assigned = {row["id"]: row for row in original["segments"] if row["role_id"] is not None}
        self.assertEqual({row["id"]: row for row in updated["segments"] if row["id"] in previous_assigned},
                         previous_assigned)

    def test_quitting_after_truncation_retries_remaining_block_on_explicit_resume(self):
        _, path, _ = self.seed()
        client = TruncatedCompletionClient()
        status, _, error, _ = self.run_cli(path, answers="q\n", client=client)
        self.assertEqual(status, 2, error)
        self.assertIn("Speaker number(s)", error)
        self.assertEqual(len(client.calls), 4)
        saved = _completed_directory(path)[0]
        self.assertEqual(len(unassigned_segments(saved)), 1)
        retry = CompletionClient()
        status, _, error, provider = self.run_cli(path, client=retry)
        self.assertEqual(status, 0, error)
        provider.assert_called_once()
        self.assertEqual(len(retry.calls), 3)
        self.assertNotIn("Speaker number(s)", error)
        self.assertFalse(unassigned_segments(_completed_directory(path)[0]))

    def test_completed_unresolved_retry_is_fresh_but_interrupted_retry_reuses_valid_votes(self):
        _, path, _ = self.seed(completed_jury=True)
        first = CompletionClient(uncertain=True)
        status, _, error, _ = self.run_cli(path, answers="q\n", client=first)
        self.assertEqual(status, 2, error)
        self.assertEqual(len(first.calls), 9)
        before_interruption = {name: data for name, data in snapshot(path).items()
                               if not name.startswith(".analysis-cache")}
        interrupted = CompletionClient(fail_after=1)
        status, _, error, _ = self.run_cli(path, client=interrupted)
        self.assertEqual(status, 1, error)
        self.assertEqual(len(interrupted.calls), 1)
        self.assertEqual({name: data for name, data in snapshot(path).items()
                          if not name.startswith(".analysis-cache")}, before_interruption)
        self.assertNotEqual(interrupted.calls[0]["completion_retry_token"],
                            first.calls[0]["completion_retry_token"])
        retry = CompletionClient()
        status, _, error, _ = self.run_cli(path, client=retry)
        self.assertEqual(status, 0, error)
        self.assertEqual(len(retry.calls), 2, "The completed first reviewer must be reused after timeout")
        self.assertEqual({call["completion_retry_token"] for call in retry.calls},
                         {interrupted.calls[0]["completion_retry_token"]})
        self.assertFalse(unassigned_segments(_completed_directory(path)[0]))

    def test_truncated_block_keeps_other_automatic_assignments_when_manual_selection_quits(self):
        _, path, original = self.seed(missing_all=True)
        last_block = unassigned_segments(original)[-1]["block_id"]
        client = TruncatedCompletionClient(failed_block=last_block)
        status, _, error, _ = self.run_cli(path, answers="q\n", client=client)
        self.assertEqual(status, 2, error)
        self.assertIn("Speaker number(s)", error)
        saved = _completed_directory(path)[0]
        self.assertEqual({row["block_id"] for row in unassigned_segments(saved)}, {last_block})
        self.assertTrue(all(row["role_id"] is not None for row in saved["segments"] if row["block_id"] != last_block))
        self.assertEqual(saved["source"], original["source"])
        self.assertEqual(saved["cast"], original["cast"])

    def test_source_bound_attribution_edits_skip_speaker_jury_without_refreshing_spelling(self):
        _, path, document = self.seed()
        row = unassigned_segments(document)[0]
        role = next(item for item in document["cast"]["roles"] if item["kind"] == "dialogue")
        edits = self.root / "edits.json"
        write_json(edits, {"source_fingerprint": fingerprint(document["source"]),
                           "cast_fingerprint": fingerprint(document["cast"]),
                           "assignments": [{"segment_id": row["id"], "role_id": role["id"]}]})
        client = CompletionClient()
        status, _, error, provider = self.run_cli(path, "--edits", edits, client=client)
        self.assertEqual(status, 0, error)
        provider.assert_not_called()
        self.assertFalse(client.calls, "A saved human speaker choice must not run another speaker jury")
        updated = _completed_directory(path)[0]
        self.assertFalse(unassigned_segments(updated))
        self.assertEqual(updated["cast"], document["cast"])
        self.assertEqual([row["text"] for row in updated["segments"]], [row["text"] for row in document["segments"]])
        self.assertFalse(any("speech_normalization" in row for row in updated["segments"]))

    def test_cast_edits_are_explicitly_rejected_instead_of_ignored(self):
        _, path, document = self.seed()
        cast = deepcopy(document["cast"])
        cast["voices"][0]["description"] = "A different voice proposal"
        edits = self.root / "cast-edits.json"
        write_json(edits, {"source_fingerprint": fingerprint(document["source"]),
                           "cast_fingerprint": fingerprint(document["cast"]), "cast": cast})
        before = snapshot(path)
        status, _, error, provider = self.run_cli(path, "--edits", edits)
        self.assertEqual(status, 1)
        self.assertIn("attribution edits only", error)
        provider.assert_not_called()
        self.assertEqual(snapshot(path), before)

    def test_directory_input_rejects_different_output_and_force(self):
        _, path, _ = self.seed()
        for args, expected in ((["-o", self.root / "other"], "same directory"), (["--force"], "legacy .json")):
            with self.subTest(args=args):
                status, _, error, provider = self.run_cli(path, *args)
                self.assertEqual(status, 1)
                self.assertIn(expected, error)
                provider.assert_not_called()

    def test_a_check_that_saves_without_saying_so_is_read_again_before_the_speaker_save(self):
        # A check's return value only says whether it changed the book; the book is read again after every
        # check whose save moved the manifest, so the final step never mistakes it for someone else's save.
        from epub_tts_narrator.analysis_revision import revise_directories
        _, path, _ = self.seed(missing=False)

        def saves_quietly(directory, *args, **kwargs):
            document = _completed_directory(path)[0]
            row = next(item for item in document["segments"] if item["kind"] == "dialogue")
            row["delivery"]["direction"] = "quietly, to herself"
            revise_directories({path: document}, progress=lambda _: None)
            return False

        with patch("epub_tts_narrator.gender_review.review_genders", side_effect=saves_quietly):
            status, _, error, _ = self.run_cli(path)
        self.assertEqual(status, 0, error)
        self.assertNotIn("Analysis changed while loading", error)
        saved = _completed_directory(path)[0]
        self.assertIn("quietly, to herself", [row["delivery"]["direction"] for row in saved["segments"]])

    def test_a_check_whose_save_fails_is_reported_and_the_other_checks_still_run(self):
        from epub_tts_narrator.analysis_revision import SaveFailed
        _, path, _ = self.seed(missing=False)
        failure = SaveFailed("Gender check: the changes were not saved: disk full. Rerun analyze on the book.")
        with (patch("epub_tts_narrator.gender_review.review_genders", side_effect=failure),
              patch("epub_tts_narrator.known_speakers.review_known_speakers", return_value=False) as later):
            status, output, error, _ = self.run_cli(path)
        self.assertEqual(status, 1)
        later.assert_called_once()
        self.assertIn("Gender check: the changes were not saved: disk full.", output + error)
        self.assertIn("Checks finished; not saved: each character's gender.", output + error)

    def test_concurrent_revision_between_load_and_hash_inventory_is_not_overwritten(self):
        _, path, _ = self.seed()
        def concurrent_change(paths):
            result = related_directories(paths)
            manifest_path = path / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["concurrent_revision"] = "preserve this newer manifest"
            write_json(manifest_path, manifest, overwrite=True)
            return result
        with patch("epub_tts_narrator.analysis_revision.related_directories", side_effect=concurrent_change):
            status, _, error, provider = self.run_cli(path)
        self.assertEqual(status, 1)
        self.assertIn("Analysis changed while loading", error)
        provider.assert_not_called()
        self.assertEqual(json.loads((path / "manifest.json").read_text())["concurrent_revision"],
                         "preserve this newer manifest")
        self.assertFalse((path / ".analysis-revisions").exists())


if __name__ == "__main__":
    unittest.main()
