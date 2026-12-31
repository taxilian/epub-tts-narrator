"""Exercise the full analysis/correction flow without making API requests."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.contracts import readiness, validate_document
from epub_tts_narrator.pipeline import (
    CachedRequests, DEFAULT_POLICY, align_units, apply_edits, fingerprint, seed_cast,
)
from epub_tts_narrator.provider import OutputTruncatedError
from test_contracts import valid_document
from narrator_fixtures import FakeClient, analyze, result_of


def units_of(source):
    """One unit per paragraph, as the checks that divide a paragraph send them."""
    return [{"unit_id": f"u{index:07}", "block_id": block["id"], "chapter_id": block["chapter_id"], "start": 0,
             "text": block["text"]} for index, block in enumerate(source["blocks"], 1)]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name) / "cache"
        self.source = deepcopy(valid_document()["source"])

    def run_analysis(self, client=None, **kwargs):
        return analyze(self.source, client or FakeClient(), self.cache, **kwargs)

    def test_rerun_uses_only_validated_cache_and_makes_zero_calls(self):
        first_client = FakeClient()
        original = self.run_analysis(first_client)
        self.assertEqual(len(first_client.calls), 3)
        second_client = FakeClient()
        repeated = self.run_analysis(second_client)
        self.assertEqual(second_client.calls, [])
        self.assertEqual(result_of(repeated), result_of(original))
        self.assertEqual(len(list(self.cache.glob("*.json"))), 3)

    def test_changed_model_identity_reuses_provider_independent_cache(self):
        # Model, endpoint and reasoning effort are provenance, not cache keys (ANALYSIS.md).
        self.run_analysis()
        client = FakeClient()
        client.identity = dict(client.identity, model="another-fixture-model")
        self.run_analysis(client)
        self.assertEqual(client.calls, [])

    def test_validation_repairs_use_previous_response_when_it_fits_and_report_progress(self):
        class RepairClient:
            identity = {"model": "offline-repair-fixture"}

            def __init__(self):
                self.calls = []

            def complete(self, system, payload):
                self.calls.append(deepcopy(payload))
                return {"answer": "x" * 500} if len(self.calls) == 1 else {"answer": "valid"}

        def validate(response):
            if response.get("answer") != "valid":
                raise ValueError("Expected valid answer")
            return response

        for budget, expect_previous in ((2000, True), (300, False)):
            with self.subTest(budget=budget):
                client = RepairClient()
                progress = []
                cache = self.cache / str(budget)
                requests = CachedRequests(client, cache, max_request_chars=budget, progress=progress.append)
                result = requests.run("Fixture system", {"task": "Return a valid answer"}, validate)
                self.assertEqual(result, {"answer": "valid"})
                self.assertEqual(len(client.calls), 2)
                correction = client.calls[1]["correction"]
                self.assertEqual("previous_response" in correction, expect_previous)
                if expect_previous:
                    self.assertEqual(correction["previous_response"], {"answer": "x" * 500})
                self.assertEqual(correction["validator_error"], "Expected valid answer")
                self.assertEqual(client.calls[1]["task"], client.calls[0]["task"])
                self.assertLessEqual(len("Fixture system") + len(json.dumps(client.calls[1], ensure_ascii=False)), budget)
                self.assertEqual(progress, ["Repairing validation 1/1: Expected valid answer"])
                failed_paths = list((cache / "failed").glob("*.json"))
                self.assertEqual(len(failed_paths), 1)
                self.assertEqual(json.loads(failed_paths[0].read_text()), {"answer": "x" * 500})
                self.assertEqual(requests.run("Fixture system", {"task": "Return a valid answer"}, validate), result)
                self.assertEqual(len(client.calls), 2)

    def test_validation_repair_progress_preserves_diagnostics_longer_than_240_characters(self):
        class RepairClient(FakeClient):
            def complete(self, system, payload):
                self.calls.append(deepcopy(payload))
                return {"answer": len(self.calls)}

        diagnostic = ("Speech spelling scan batch 166/245: segments[19].edits[5]: "
                      + "fixture spelling mismatch; " * 20
                      + "Copy original exactly and use offsets relative to the segment text.")

        def validate(response):
            if response["answer"] == 1:
                raise ValueError(diagnostic)
            return response

        client, progress = RepairClient(), []
        requests = CachedRequests(client, self.cache, progress=progress.append)
        self.assertEqual(requests.run("Fixture system", {"task": "repair"}, validate), {"answer": 2})
        self.assertEqual(progress, ["Repairing validation 1/1: " + diagnostic])
        self.assertEqual(client.calls[1]["correction"]["validator_error"], diagnostic)

    def test_spelling_repair_guidance_for_control_syntax_in_direction(self):
        class RepairClient(FakeClient):
            def complete(self, system, payload):
                self.calls.append(deepcopy(payload))
                if len(self.calls) == 1:
                    return {"segments": [{"segment_id": "s1", "edits": [
                        {"start": 0, "end": 2, "original": "No", "replacement": "No",
                         "direction": "Shout, then <Slam> lands.", "reason": "beat"}]}]}
                return {"segments": [{"segment_id": "s1", "edits": []}]}

        payload = {"mode": "speech_spelling_scan", "target_segments": [{"segment_id": "s1"}]}

        def validate(response):
            if response["segments"][0]["edits"]:
                raise ValueError("Speech delivery direction must be nonempty plain text without control syntax")
            return response

        client = RepairClient()
        requests = CachedRequests(client, self.cache)
        result = requests.run("Fixture system", payload, validate)
        self.assertEqual(result["segments"][0]["edits"], [])
        guidance = client.calls[1]["correction"]["guidance"]
        self.assertTrue(any("plain words" in item and "<Slam>" in item for item in guidance))
        spelling_guidance = [item for item in guidance if "plain words" in item]
        self.assertEqual(len(spelling_guidance), 1)

    def test_unit_coverage_reports_duplicates_unexpected_ids_and_reordering_boundedly(self):
        units = units_of(self.source)
        for ids, expected in [
            ([units[0]["unit_id"]] * 2, ("Missing IDs (1)", "Duplicate IDs (1): 'u0000001' (2 occurrences)")),
            (["not-a-target", units[1]["unit_id"]], ("Missing IDs (1)", "Unexpected IDs (1): 'not-a-target'")),
            ([units[1]["unit_id"], units[0]["unit_id"]], ("Missing IDs (0)", "First mismatch at units[0].unit_id")),
        ]:
            with self.subTest(ids=ids), self.assertRaises(ValueError) as caught:
                align_units(self.source, seed_cast(), units, {"units": [{"unit_id": value} for value in ids]})
            for value in expected:
                self.assertIn(value, str(caught.exception))
        many = [dict(units[0], unit_id=f"u{index:07}") for index in range(500)]
        returned = [{"unit_id": "x\x00" * 10000 + str(index)} for index in range(500)]
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), many, {"units": returned})
        message = str(caught.exception)
        self.assertLessEqual(len(message), 1800)
        self.assertIn("Expected 500 unit(s), received 500", message)
        self.assertIn("Missing IDs (500)", message)
        self.assertIn("Unexpected IDs (500)", message)

    def test_unknown_role_feedback_bounds_ids_and_hides_malformed_values(self):
        unit = units_of(self.source)[1]
        cast = seed_cast()
        # The early role check need not format the rest of these synthetic
        # records; test both a large cast and escaped, oversized identifier data.
        cast["roles"].extend({"id": f"r{index}" + "\x00" * 10000} for index in range(20))
        piece = {
            "text": unit["text"], "kind": "narration", "role_id": "narrator_main",
            "basis": "explicit", "reason": "Narration.", "evidence": [],
            "candidates": [], "review_required": False,
            "delivery": {"direction": "", "evidence": []},
        }
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [piece]}]}
        for rejected, visible in [
            ("missing\x00" * 10000, '"missing\\u0000'),
            ({"private-value": "must-not-appear"}, "<dict>"),
            (["must-not-appear"], "<list>"),
            (42, "<int>"),
            (False, "<bool>"),
        ]:
            piece["role_id"] = rejected
            before = deepcopy(response)
            with self.subTest(value_type=type(rejected).__name__), self.assertRaises(ValueError) as caught:
                align_units(self.source, cast, [unit], response)
            feedback = str(caught.exception)
            self.assertIn("units[0].segments[0].role_id", feedback)
            self.assertIn('unit "u0000002"', feedback)
            self.assertIn('source block "b2"', feedback)
            self.assertIn(visible, feedback)
            self.assertIn("21 total", feedback)
            self.assertIn("15 additional role ID(s) not shown", feedback)
            self.assertNotIn("must-not-appear", feedback)
            self.assertNotIn("private-value", feedback)
            self.assertNotIn("\x00", feedback)
            self.assertLess(len(feedback), 1800)
            self.assertEqual(response, before)

    def test_request_budget_prevents_api_call(self):
        client = FakeClient()
        with self.assertRaisesRegex(ValueError, "max_request_chars"):
            self.run_analysis(client, max_request_chars=1)
        self.assertEqual(client.calls, [])

    def test_model_cannot_claim_user_correction_or_silently_default_malformed_fields(self):
        for mutation, message in [
            (lambda piece: piece.update(basis="user"), "models cannot claim a user correction"),
            (lambda piece: piece.update(evidence=None), "Evidence and candidates must be arrays"),
            (lambda piece: piece.update(candidates=None), "Evidence and candidates must be arrays"),
            (lambda piece: piece.update(delivery=None), "Delivery must have direction"),
            (lambda piece: piece.update(delivery={"direction": "Urgently", "evidence": []}), "exact source quotations"),
        ]:
            with self.subTest(message=message):
                unit = units_of(self.source)[0]
                piece = {"text": unit["text"], "kind": "narration", "role_id": "narrator_main", "basis": "explicit",
                         "reason": "Narration.", "evidence": [], "candidates": [], "review_required": False,
                         "delivery": {"direction": "", "evidence": []}}
                mutation(piece)
                with self.assertRaisesRegex(ValueError, message):
                    align_units(self.source, seed_cast(), [unit],
                                {"units": [{"unit_id": unit["unit_id"], "segments": [piece]}]})

    def test_evidence_error_uses_response_path_and_both_source_block_ids(self):
        # The first source block becomes validator filler, so a flattened
        # segments[1] error would not identify this response's segments[0].
        unit = units_of(self.source)[1]
        piece = {
            "text": unit["text"], "kind": "narration", "role_id": "narrator_main",
            "basis": "explicit", "reason": "Narration.",
            "evidence": [{"block_id": "b1", "quote": "They left."}],
            "candidates": [], "review_required": False,
            "delivery": {"direction": "", "evidence": []},
        }
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [piece]}]}
        before = deepcopy(response)
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), [unit], response)
        error = str(caught.exception)
        self.assertIn("units[0].segments[0].evidence[0].quote", error)
        self.assertIn("unit 'u0000002'", error)
        self.assertIn("source block 'b2'", error)
        self.assertIn("referenced block 'b1'", error)
        self.assertIn("exact substring", error)
        self.assertIn("correct source block", error)
        self.assertEqual(response, before)
        self.assertEqual(self.source, valid_document()["source"])

        # Correcting the reference, without changing the quotation or source,
        # still returns the same ordinary source-preserving annotation shape.
        piece["evidence"][0]["block_id"] = "b2"
        accepted = align_units(self.source, seed_cast(), [unit], response)
        self.assertEqual(accepted[0]["text"], unit["text"])
        self.assertEqual(accepted[0]["attribution"]["evidence"], piece["evidence"])
        self.assertNotIn("location", accepted[0])

    def test_empty_delivery_evidence_error_names_field_and_safe_repair(self):
        unit = units_of(self.source)[1]
        piece = {
            "text": unit["text"], "kind": "narration", "role_id": "narrator_main",
            "basis": "explicit", "reason": "Narration.", "evidence": [],
            "candidates": [], "review_required": False,
            "delivery": {"direction": "urgently", "evidence": []},
        }
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [piece]}]}
        before = deepcopy(response)
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), [unit], response)
        error = str(caught.exception)
        self.assertIn("units[0].segments[0].delivery.evidence", error)
        self.assertIn("unit 'u0000002'", error)
        self.assertIn("source block 'b2'", error)
        self.assertIn("exact source quotations", error)
        self.assertIn("leave delivery.direction empty", error)
        self.assertEqual(response, before)

        # Explicit user delivery directions retain their existing exception.
        piece["basis"] = "user"
        accepted = align_units(self.source, seed_cast(), [unit], response, allow_user=True)
        self.assertEqual(accepted[0]["delivery"], piece["delivery"])

    def test_delivery_evidence_context_preserves_strict_spelling_validation(self):
        unit = units_of(self.source)[0]
        piece = {
            "text": unit["text"], "kind": "narration", "role_id": "narrator_main",
            "basis": "explicit", "reason": "Narration.", "evidence": [],
            "candidates": [], "review_required": False,
            "delivery": {"direction": "softly", "evidence": [{"block_id": "b1", "quote": "Softly"}]},
        }
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [piece]}]}
        before = deepcopy(response)
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), [unit], response)
        error = str(caught.exception)
        self.assertIn("units[0].segments[0].delivery.evidence[0].quote", error)
        self.assertIn("referenced block 'b1'", error)
        self.assertIn("exact substring", error)
        self.assertEqual(response, before)

        piece["delivery"]["evidence"][0]["quote"] = "softly"
        accepted = align_units(self.source, seed_cast(), [unit], response)
        self.assertEqual(accepted[0]["delivery"], piece["delivery"])
        self.assertEqual(accepted[0]["text"], self.source["blocks"][0]["text"])

    def test_all_empty_delivery_evidence_paths_are_reported_together(self):
        units = units_of(self.source)
        response = {"units": []}
        for unit in units:
            piece = {
                "text": unit["text"], "kind": "narration", "role_id": "narrator_main",
                "basis": "explicit", "reason": "Narration.", "evidence": [],
                "candidates": [], "review_required": False,
                "delivery": {"direction": "softly", "evidence": []},
            }
            response["units"].append({"unit_id": unit["unit_id"], "segments": [piece]})
        before = deepcopy(response)
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), units, response)
        error = str(caught.exception)
        self.assertIn("2 segment(s)", error)
        self.assertIn("units[0].segments[0].delivery.evidence", error)
        self.assertIn("units[1].segments[0].delivery.evidence", error)
        self.assertIn("source block 'b1'", error)
        self.assertIn("source block 'b2'", error)
        self.assertIn("exact source quotations", error)
        self.assertLessEqual(len(error), 2000)
        self.assertEqual(response, before)

        # Fixing one location must still reject the other. Supporting the first
        # and clearing the unsupported second allows the unchanged source text.
        response["units"][0]["segments"][0]["delivery"]["evidence"] = [{"block_id": "b1", "quote": "softly"}]
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), units, response)
        self.assertIn("1 segment(s)", str(caught.exception))
        self.assertIn("units[1].segments[0].delivery.evidence", str(caught.exception))
        response["units"][1]["segments"][0]["delivery"]["direction"] = ""
        accepted = align_units(self.source, seed_cast(), units, response)
        self.assertEqual([item["text"] for item in accepted], [unit["text"] for unit in units])

    def test_many_empty_delivery_evidence_paths_fit_repair_feedback_budget(self):
        self.source["blocks"][0]["text"] = "x" * 60
        unit = units_of(self.source)[0]
        piece = {
            "text": "x", "kind": "narration", "role_id": "narrator_main",
            "basis": "explicit", "reason": "Narration.", "evidence": [],
            "candidates": [], "review_required": False,
            "delivery": {"direction": "urgently", "evidence": []},
        }
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [deepcopy(piece) for _ in range(60)]}]}
        with self.assertRaises(ValueError) as caught:
            align_units(self.source, seed_cast(), [unit], response)
        error = str(caught.exception)
        self.assertIn("60 segment(s)", error)
        self.assertIn("units[0].segments[0].delivery.evidence", error)
        self.assertIn("additional location(s) omitted", error)
        self.assertIn("Check every nonempty delivery direction", error)
        self.assertLessEqual(len(error), 2000)

    def test_boundary_whitespace_recovery_emits_only_exact_source_text(self):
        def aligned(source_text, texts):
            source = deepcopy(self.source)
            source["blocks"] = [dict(source["blocks"][0], text=source_text)]
            source["chapters"][0]["block_ids"] = ["b1"]
            unit = units_of(source)[0]
            response = {"units": [{"unit_id": unit["unit_id"], "segments": [
                {"text": text, "kind": "narration", "role_id": "narrator_main", "basis": "explicit",
                 "reason": "Fixture narrator.", "evidence": [], "candidates": [], "review_required": False,
                 "delivery": {"direction": "", "evidence": []}}
                for text in texts]}]}
            original = deepcopy(response)
            result = align_units(source, seed_cast(), [unit], response)
            self.assertEqual(response, original)
            self.assertEqual("".join(item["text"] for item in result), source_text)
            cursor = 0
            for item in result:
                self.assertEqual(item["start"], cursor)
                self.assertEqual(item["text"], source_text[item["start"]:item["end"]])
                self.assertEqual(item["id"], f"b1:{item['start']}:{item['end']}")
                cursor = item["end"]
            self.assertEqual(cursor, len(source_text))
            return result

        source_text = " \t“Café”—漢字\u00a0said。\n \t"
        for texts in (["“Café”—漢字", "said。"], [" \n“Café”—漢字  ", "\tsaid。 "]):
            result = aligned(source_text, texts)
            self.assertEqual([item["text"] for item in result], [" \t“Café”—漢字", "\u00a0said。\n \t"])
        exact = ["Alpha \t", "Beta \n"]
        self.assertEqual([item["text"] for item in aligned("".join(exact), exact)], exact)
        for source_text, texts in (
            ("Alpha  Beta", ["Alpha Beta"]),
            ("Alpha, Beta", ["Alpha", "Beta"]),
            ("Alpha Beta", ["Alpha"]),
            ("Alpha Beta", ["Beta", "Alpha"]),
            ("Alpha", ["alpha"]),
            ("Café", ["Cafe\u0301"]),
            ("Alpha", [" \t"]),
            ("Alpha", [""]),
        ):
            with self.subTest(source=source_text, texts=texts), self.assertRaises(ValueError):
                aligned(source_text, texts)

    def test_long_attribution_mismatch_reports_actual_divergence_not_segment_start(self):
        prefix = "A matching sentence. " * 16
        expected_text = "Intro. " + prefix + "The fire may not have even been lit."
        expected_offset = expected_text.index("even ")
        mutations = (
            (expected_text[7:].replace("even ", "", 1), expected_offset, "even been"),
            (expected_text[7:].replace("even ", "truly even ", 1), expected_offset, "truly even"),
            (expected_text[7:].replace("even ", "ever ", 1), expected_offset + 3, "ever been"),
        )
        for changed, offset, excerpt in mutations:
            with self.subTest(offset=offset, excerpt=excerpt):
                source = deepcopy(self.source)
                source["blocks"] = [dict(source["blocks"][0], text=expected_text)]
                source["chapters"][0]["block_ids"] = ["b1"]
                unit = units_of(source)[0]
                def piece(text):
                    return {"text": text, "kind": "narration", "role_id": "narrator_main", "basis": "explicit",
                            "reason": "Fixture narrator.", "evidence": [], "candidates": [], "review_required": False,
                            "delivery": {"direction": "", "evidence": []}}
                response = {"units": [{"unit_id": unit["unit_id"], "segments": [piece("Intro. "), piece(changed)]}]}
                original = deepcopy((source, unit, response))
                with self.assertRaises(ValueError) as raised:
                    align_units(source, seed_cast(), [unit], response)
                error = str(raised.exception)
                self.assertIn(f"unit {unit['unit_id']} at offset {offset}", error)
                self.assertIn(f"source block 'b1' offset {offset}", error)
                self.assertIn("units[0].segments[1].text", error)
                self.assertIn(excerpt, error)
                self.assertIn("even been", error)
                self.assertLess(len(error), 1000)
                self.assertEqual((source, unit, response), original)
                response["units"][0]["segments"][1]["text"] = expected_text[7:]
                accepted = align_units(source, seed_cast(), [unit], response)
                self.assertEqual("".join(item["text"] for item in accepted), expected_text)

    def test_mismatch_offsets_account_for_boundary_whitespace_and_source_unit_start(self):
        source = deepcopy(self.source)
        leading = "Earlier block text. "
        unit_text = " \t  " + "Matching words. " * 20 + "even been lit."
        source["blocks"] = [dict(source["blocks"][0], text=leading + unit_text)]
        source["chapters"][0]["block_ids"] = ["b1"]
        unit = {"unit_id": "late_unit", "block_id": "b1", "chapter_id": "ch1", "start": len(leading), "text": unit_text}
        text = "\n " + unit_text.strip().replace("even ", "", 1) + " \t"
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [{"text": text}]}]}
        offset = unit_text.index("even ")
        with self.assertRaises(ValueError) as raised:
            align_units(source, seed_cast(), [unit], response)
        error = str(raised.exception)
        self.assertIn(f"unit late_unit at offset {offset}", error)
        self.assertIn(f"source block 'b1' offset {len(leading) + offset}", error)
        self.assertIn(f"received segment offset {offset - 2}", error)
        self.assertIn("even been lit.", error)

    def test_too_long_attribution_reports_unit_end_and_bounds_escaped_context(self):
        source = deepcopy(self.source)
        text = "Mara " + "\n\t\\" * 1000 + " finished."
        source["blocks"] = [dict(source["blocks"][0], text=text)]
        source["chapters"][0]["block_ids"] = ["b1"]
        unit = {"unit_id": "full_unit", "block_id": "b1", "chapter_id": "ch1", "start": 0, "text": text}
        response = {"units": [{"unit_id": unit["unit_id"], "segments": [{"text": text + " EXTRA"}]}]}
        with self.assertRaises(ValueError) as raised:
            align_units(source, seed_cast(), [unit], response)
        error = str(raised.exception)
        self.assertIn(f"unit full_unit at offset {len(text)}", error)
        self.assertIn("Expected text ends at this unit boundary", error)
        self.assertIn("EXTRA", error)
        self.assertLess(len(error), 1800)
        self.assertNotIn("\n", error)

    def test_repeated_character_mismatch_names_code_points_and_both_run_lengths(self):
        for letter, following in (("s", "a"), ("é", "x")):
            for expected_count, received_count in ((4, 3), (3, 4)):
                with self.subTest(letter=letter, expected=expected_count, received=received_count):
                    source = deepcopy(self.source)
                    text = "“I " + letter * expected_count + following + "w it.”"
                    received = "“I " + letter * received_count + following + "w it.”"
                    source["blocks"] = [dict(source["blocks"][0], text=text)]
                    source["chapters"][0]["block_ids"] = ["b1"]
                    unit = units_of(source)[0]
                    response = {"units": [{"unit_id": unit["unit_id"], "segments": [{"text": received}]}]}
                    original = deepcopy((source, unit, response))
                    with self.assertRaises(ValueError) as raised:
                        align_units(source, seed_cast(), [unit], response)
                    error = str(raised.exception)
                    expected_char = letter if expected_count > received_count else following
                    received_char = following if expected_count > received_count else letter
                    self.assertIn("at offset 6", error)
                    self.assertIn(f"Expected character: {expected_char!r} (U+{ord(expected_char):04X})", error)
                    self.assertIn(f"received character: {received_char!r} (U+{ord(received_char):04X})", error)
                    self.assertIn(f"Consecutive {letter!r} (U+{ord(letter):04X}) run", error)
                    self.assertIn(f"expected {expected_count}, received {received_count}", error)
                    self.assertLess(len(error), 1000)
                    self.assertEqual((source, unit, response), original)
    def test_unresolved_dialogue_remains_unassigned_and_requires_review(self):
        document = self.run_analysis(FakeClient(unresolved=True))
        dialogue = document["segments"][1]
        self.assertIsNone(dialogue["role_id"])
        self.assertIsNone(dialogue["voice_id"])
        self.assertEqual(dialogue["attribution"]["basis"], "unresolved")
        self.assertTrue(dialogue["attribution"]["review_required"])
        self.assertEqual(len(dialogue["attribution"]["candidates"]), 1)
        self.assertEqual(document["readiness"], {"ready": False, "errors": [], "review_count": 1})

    def test_corrections_reject_wrong_or_stale_source_fingerprint(self):
        document = self.run_analysis()
        with self.assertRaisesRegex(ValueError, "source_fingerprint"):
            apply_edits(document, {"source_fingerprint": "wrong"})
        edits = {"source_fingerprint": fingerprint(document["source"]),
                 "cast_fingerprint": fingerprint(document["cast"])}
        modified = deepcopy(document)
        modified["source"]["blocks"][0]["text"] += " Added later."
        with self.assertRaisesRegex(ValueError, "source_fingerprint"):
            apply_edits(modified, edits)

    def test_corrections_reject_missing_or_stale_cast_fingerprint(self):
        document = self.run_analysis()
        edits = {"source_fingerprint": fingerprint(document["source"])}
        with self.assertRaisesRegex(ValueError, "cast_fingerprint"):
            apply_edits(document, edits)
        edits["cast_fingerprint"] = fingerprint(document["cast"])
        reanalyzed = deepcopy(document)
        reanalyzed["cast"]["characters"][0]["description"] = "Character details from another analysis."
        with self.assertRaisesRegex(ValueError, "cast_fingerprint"):
            apply_edits(reanalyzed, edits)

    def test_local_reassignment_resolves_only_requested_segment_and_keeps_original(self):
        original = self.run_analysis(FakeClient(unresolved=True))
        snapshot = deepcopy(original)
        pending = original["segments"][1]
        role_id = pending["attribution"]["candidates"][0]
        edits = {"source_fingerprint": fingerprint(original["source"]),
                 "cast_fingerprint": fingerprint(original["cast"]),
                 "assignments": [{"segment_id": pending["id"], "role_id": role_id}]}
        corrected = apply_edits(original, edits)
        self.assertEqual(original, snapshot)
        self.assertEqual(corrected["segments"][0], original["segments"][0])
        self.assertEqual(corrected["segments"][2], original["segments"][2])
        fixed = corrected["segments"][1]
        role = next(role for role in corrected["cast"]["roles"] if role["id"] == role_id)
        self.assertEqual(fixed["role_id"], role_id)
        self.assertEqual(fixed["voice_id"], role["voice_id"])
        self.assertEqual(fixed["attribution"]["basis"], "user")
        self.assertEqual(fixed["text"], pending["text"])
        self.assertTrue(corrected["readiness"]["ready"])
        self.assertEqual(corrected["provenance"]["corrections"], [edits])

    def test_block_replacement_can_change_boundaries_without_changing_text(self):
        original = self.run_analysis()
        dialogue_role = original["segments"][1]["role_id"]
        edits = {"source_fingerprint": fingerprint(original["source"]),
                 "cast_fingerprint": fingerprint(original["cast"]), "blocks": [{
            "block_id": "b1", "segments": [
                {"text": "Mara ", "role_id": "narrator_main", "kind": "narration"},
                {"text": "said softly, ", "role_id": "narrator_main", "kind": "narration"},
                {"text": "“Hello.”", "role_id": dialogue_role, "kind": "dialogue"},
            ],
        }]}
        corrected = apply_edits(original, edits)
        self.assertEqual(len(corrected["segments"]), 4)
        self.assertEqual(len(original["segments"]), 3)
        self.assertEqual([item["start"] for item in corrected["segments"][:3]], [0, 5, 18])
        self.assertEqual(corrected["segments"][-1], original["segments"][-1])
        self.assertTrue(all(item["attribution"]["basis"] == "user" for item in corrected["segments"][:3]))
        self.assertEqual(corrected["source"], original["source"])
        self.assertTrue(corrected["readiness"]["ready"])
        edits["blocks"][0]["segments"][0]["text"] = "Maria "
        with self.assertRaisesRegex(ValueError, "Text changed"):
            apply_edits(original, edits)

if __name__ == "__main__":
    unittest.main()
