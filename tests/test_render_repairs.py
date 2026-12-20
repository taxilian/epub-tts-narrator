"""Render repairs and the at-a-glance view: listening to a failed passage's takes and accepting one."""

import asyncio
from pathlib import Path
import time
import unittest

from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.take_feedback import export, load as load_feedback
from epub_tts_narrator.renderer.take_review import FailedTakeRepair, TakeReview
from epub_tts_narrator.renderer.heard_variants import effective_variants, recognizer_key, trust_basis
from epub_tts_narrator.run_events import EventBus
from epub_tts_narrator.run_shell_model import STALL_SECONDS, RunModel, repair_hint
from test_renderer_take_selection import TakeSelectionTests


class FixtureRecognizer:
    identity = {"type": "fixture-recognizer", "model": "fixture-v1"}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FailedTakeRepairTests(unittest.TestCase):
    def setUp(self):
        self.fixture = TakeSelectionTests("test_list_takes_returns_all_attempts_with_acceptance_and_eligibility")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.book = self.fixture.root / "book"
        self.book.mkdir()
        write_json(self.book / "source.json", {"book": {"id": "fixture-book"}})
        self.clips, self.directory = self.fixture.clip("render")
        self.work = self.clips.parent
        self.config = {"_heard_variants_directory": str(self.book), "casting": {"player": ["fixture-player"]}}

    def failed_take(self, number, transcript, expected="Kvothe smiled at the fire tonight."):
        record = self.fixture.attempt(self.directory, number)
        record["report"].update({"expected_text": expected, "transcript": transcript, "purpose": "speech"})
        write_json(self.directory / f"attempt-{number:03d}.json", record)
        return record

    def repair(self):
        return FailedTakeRepair(self.work, self.config, FixtureRecognizer(), self.fixture.request_hash)

    def test_takes_list_what_a_listener_needs_and_which_can_teach_the_recognizer(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        self.failed_take(2, "Kvothe smiled at the fire.")
        takes = self.repair().takes()
        self.assertEqual([(row["attempt"], row["passed"], row["eligible"], row["learnable"]) for row in takes],
                         [(1, False, True, True), (2, False, True, False)])
        self.assertEqual(takes[0]["transcript"], "quote smiled at the fire tonight.")
        self.assertEqual(takes[0]["expected_text"], "Kvothe smiled at the fire tonight.")
        self.assertEqual(self.repair().player_command, ["fixture-player"])

    def test_word_differences_name_missing_wrong_and_extra_words_but_not_spelling(self):
        from epub_tts_narrator.renderer.take_review import word_differences
        passage = "The cavalry patrolling the banks rode warily with their hands close to their weapons."
        self.assertEqual(word_differences(passage, "The cavalry patrolling the banks rode warily."),
                         ["missing at the end: \u201cwith their hands close to their weapons.\u201d"])
        # Another spelling of the same sound is not a difference.
        self.assertEqual(word_differences("Lady Polgara went in.", "Lady Pulgera went in."), [])
        self.assertEqual(word_differences("Lady Polgara went in.", "Lady Garion went in."),
                         ["\u201cPolgara\u201d heard as \u201cGarion\u201d"])
        self.assertEqual(word_differences("She went in.", "She went quickly in."),
                         ["extra after \u201cShe went\u201d: \u201cquickly\u201d"])
        self.assertEqual(word_differences("twisted, sprucelike trees and sun-browned grass.",
                                          "Twisted, spruce-like trees and sun browned grass"), [])

    def test_a_finished_take_names_the_take_it_was_finished_from(self):
        self.failed_take(1, "Kvothe smiled.")
        record = self.failed_take(2, "Kvothe smiled at the fire.")
        record["engine_metadata"] = {**record.get("engine_metadata", {}), "completion": {"source_attempt": 1}}
        write_json(self.directory / "attempt-002.json", record)
        self.assertEqual([row["finished_from"] for row in self.repair().takes()], [None, 1])

    def test_accepting_and_learning_records_a_manual_selection_and_a_person_approved_variant(self):
        record = self.failed_take(1, "quote smiled at the fire tonight.")
        outcome = self.repair().accept(1, learn=True)
        self.assertEqual((outcome["attempt"], outcome["basis"]), (1, "manual_take_selection"))
        self.assertEqual(outcome["learned"], [("kvothe", "quote")])
        accepted = read_json(self.directory / "accepted.json")
        self.assertEqual(accepted["audio_sha256"], record["audio_sha256"])
        # The chosen take shows as the one used, although the manual selection keeps its own audio copy.
        self.assertEqual([row["accepted"] for row in self.repair().takes()], [True])
        variants = effective_variants(self.book, recognizer_key(FixtureRecognizer()))
        self.assertEqual(trust_basis(variants[("kvothe", "quote")]), "listened")

    def test_accepting_without_learning_or_with_structural_differences_teaches_nothing(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        self.failed_take(2, "Kvothe smiled at the fire.")
        self.assertEqual(self.repair().accept(1, learn=False)["learned"], [])
        self.assertEqual(self.repair().accept(2, learn=True)["learned"], [])
        self.assertFalse((self.book / "heard-variants.json").exists())

    def test_learning_is_off_when_the_book_turned_heard_variants_off(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        self.config["_heard_variants_directory"] = None
        self.assertFalse(self.repair().takes()[0]["learnable"])
        self.assertEqual(self.repair().accept(1, learn=True)["learned"], [])

    def test_marks_are_saved_per_take_and_shown_without_changing_the_take_used(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        self.failed_take(2, "Kvothe smiled at the fire.")
        review = TakeReview(self.work, self.config, FixtureRecognizer(), self.fixture.request_hash)
        self.assertEqual(review.mark(1, "good")["learned"], [])
        review.mark(2, "bad")
        self.assertEqual([row["verdict"] for row in review.takes()], ["good", "bad"])
        self.assertFalse((self.directory / "accepted.json").exists())
        review.mark(2, None)
        self.assertEqual([row["verdict"] for row in review.takes()], ["good", None])
        self.assertEqual(review.mark(1, "good", learn=True)["learned"], [("kvothe", "quote")])
        with self.assertRaisesRegex(ValueError, "good, bad, truncated, redo or none"):
            review.mark(1, "maybe")

    def test_every_take_shows_including_the_one_verification_accepted(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        passed = self.fixture.attempt(self.directory, 2, passed=True)
        self.fixture.accept(self.directory, passed)
        review = self.repair()
        self.assertEqual([(row["attempt"], row["passed"], row["accepted"]) for row in review.takes()],
                         [(1, False, False), (2, True, True)])
        self.assertEqual(review.rejected_attempts(), [1])
        review.mark(1, "bad")
        self.assertEqual(review.feedback(), {(self.fixture.request_hash, 1): "bad"})

    def test_marking_the_used_take_bad_retires_it_so_the_passage_renders_again(self):
        from epub_tts_narrator.renderer.take_review import retire_all_judged_bad
        self.failed_take(1, "quote smiled at the fire tonight.")
        passed = self.fixture.attempt(self.directory, 2, passed=True)
        self.fixture.accept(self.directory, passed)
        review = self.repair()
        # A bad mark on a take that is not used leaves the used one alone.
        self.assertFalse(review.mark(1, "bad")["retired"])
        self.assertTrue((self.directory / "accepted.json").exists())
        self.assertTrue(review.mark(2, "bad")["retired"])
        self.assertFalse((self.directory / "accepted.json").exists())
        retired = sorted(path.name for path in self.directory.glob("*judged-bad*"))
        self.assertEqual(len(retired), 2)  # The renamed record and its evidence: nothing is deleted.
        evidence = read_json(next(self.directory.glob("judged-bad-*.json")))
        self.assertEqual((evidence["evidence"]["attempt"], evidence["evidence"]["audio_sha256"]),
                         (2, passed["audio_sha256"]))
        self.assertEqual(evidence["retired"], [name for name in retired if name.startswith("accepted.")])
        self.assertEqual(read_json(self.directory / evidence["retired"][0]), passed)
        self.assertEqual([row["accepted"] for row in review.takes()], [False, False])
        self.assertEqual(retire_all_judged_bad(self.work), [])  # Nothing left to retire.

    def test_marking_the_used_take_truncated_retires_it_so_the_rest_is_generated_after_it(self):
        from epub_tts_narrator.renderer.take_feedback import judged_bad_audio, judged_truncated
        self.failed_take(1, "quote smiled at the fire tonight.")
        passed = self.fixture.attempt(self.directory, 2, passed=True)
        self.fixture.accept(self.directory, passed)
        review = self.repair()
        self.assertTrue(review.mark(2, "truncated")["retired"])
        self.assertFalse((self.directory / "accepted.json").exists())
        self.assertEqual(judged_truncated(self.directory, self.fixture.request_hash), [(2, passed["audio_sha256"])])
        self.assertIn(passed["audio_sha256"], judged_bad_audio(self.directory))  # never used as it is
        self.assertEqual(review.feedback(), {(self.fixture.request_hash, 2): "truncated"})

    def test_a_render_retires_every_used_take_marked_bad_before_reusing_anything(self):
        from epub_tts_narrator.renderer.take_feedback import record_verdict
        from epub_tts_narrator.renderer.take_review import retire_all_judged_bad
        from epub_tts_narrator.renderer.take_selection import list_takes
        passed = self.fixture.attempt(self.directory, 1, passed=True)
        self.fixture.accept(self.directory, passed)
        # A mark saved before marks retired anything (or by another tool) is honoured by the render.
        row = list_takes(self.clips, self.fixture.request_hash)[0]
        record_verdict(self.work, self.fixture.request_hash, row, "bad")
        self.assertTrue((self.directory / "accepted.json").exists())
        self.assertEqual(retire_all_judged_bad(self.work), [self.fixture.request_hash])
        self.assertFalse((self.directory / "accepted.json").exists())

    def test_a_take_marked_bad_is_never_a_best_effort_choice(self):
        from epub_tts_narrator.renderer.exhaustion_selection import select_retained
        from test_renderer_recovery_boundaries import FormatClient, valid_choice
        self.failed_take(1, "quote smiled at the fire tonight.")
        self.failed_take(2, "Kvothe smiled at the fire.")
        self.repair().mark(1, "bad")
        client = FormatClient([valid_choice])
        _, record = select_retained(self.directory, self.fixture.request, client)
        self.assertEqual([row["attempt"] for row in client.calls[0]["candidates"]], [2])
        self.assertEqual(record["attempt"], 2)
        (self.directory / "accepted.json").unlink()
        self.repair().mark(2, "bad")
        with self.assertRaisesRegex(ValueError, "marked bad by a person listening"):
            select_retained(self.directory, self.fixture.request, FormatClient([valid_choice]))
        # With a new take, the saved choice that offered take 2 is retired (not deleted) and asked again.
        self.failed_take(3, "Kvothe smiled at the fire tonight, Sal.")
        client = FormatClient([valid_choice])
        _, record = select_retained(self.directory, self.fixture.request, client)
        self.assertEqual(([row["attempt"] for row in client.calls[0]["candidates"]], record["attempt"]), ([3], 3))
        self.assertEqual(len(list(self.directory.glob("exhaustion-selection.history-echo-*.json"))), 1)

    def test_takes_of_one_part_of_a_split_passage_can_be_reviewed(self):
        # A passage split into shorter parts keeps each part's takes in
        # clips/PASSAGE/parts/PART, not directly in clips.
        from epub_tts_narrator.renderer.take_feedback import judged_bad_audio
        from epub_tts_narrator.renderer.take_review import retire_all_judged_bad
        from epub_tts_narrator.renderer.workflow import _take_review
        part = self.clips / ("a" * 64) / "parts" / self.fixture.request_hash
        part.mkdir(parents=True)
        self.directory.rmdir()
        failed = self.fixture.attempt(part, 1)
        passed = self.fixture.attempt(part, 2, passed=True)
        self.fixture.accept(part, passed)
        for review in (_take_review(part, self.config, FixtureRecognizer(), self.fixture.request_hash),
                       TakeReview(self.work, self.config, FixtureRecognizer(), self.fixture.request_hash)):
            self.assertEqual(review.work, self.work)
            self.assertEqual([(row["attempt"], row["accepted"]) for row in review.takes()], [(1, False), (2, True)])
        review.mark(1, "good")
        self.assertIn(f"{self.fixture.request_hash}:1", load_feedback(self.work)["takes"])
        # A bad mark on the part's used take retires it there, and the render finds it too.
        self.assertTrue(review.mark(2, "bad")["retired"])
        self.assertFalse((part / "accepted.json").exists())
        self.assertEqual(judged_bad_audio(part), frozenset({passed["audio_sha256"]}))
        self.fixture.accept(part, passed)
        self.assertEqual(retire_all_judged_bad(self.work), [self.fixture.request_hash])
        self.assertNotEqual(failed["audio_sha256"], passed["audio_sha256"])

    def test_a_used_take_that_is_not_one_of_the_attempts_is_still_shown(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        copied = self.fixture.attempt(self.directory, 2, passed=True)
        (self.directory / "attempt-002.json").unlink()  # e.g. a repaired take: no attempt record has its audio
        self.fixture.accept(self.directory, copied)
        rows = self.repair().takes()
        self.assertEqual([(row["attempt"], row["accepted"], row["eligible"]) for row in rows],
                         [(1, False, True), (2, True, False)])
        self.assertEqual(rows[1]["audio_path"], str(self.directory / copied["audio_file"]))

    def test_using_a_take_also_records_it_as_judged_good(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        self.repair().accept(1)
        entry = load_feedback(self.work)["takes"][f"{self.fixture.request_hash}:1"]
        self.assertEqual((entry["verdict"], entry["passed"], entry["reasons"]), ("good", False, ["text_mismatch"]))

    def test_the_export_lists_every_disagreement_with_what_was_expected_and_heard(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        passed = self.fixture.attempt(self.directory, 2, passed=True)
        review = TakeReview(self.work, self.config, FixtureRecognizer(), self.fixture.request_hash)
        review.mark(1, "good")
        review.mark(2, "bad")
        path, counts = export(self.work)
        self.assertEqual(path, self.work / "take-feedback-review.json")
        self.assertEqual((counts["false_rejection"], counts["false_acceptance"], counts["agreed"]), (1, 1, 0))
        takes = read_json(path)["takes"]
        rejected = next(item for item in takes if item["kind"] == "false_rejection")
        self.assertEqual(rejected["verification"]["transcript"], "quote smiled at the fire tonight.")
        self.assertEqual(rejected["verification"]["expected_text"], "Kvothe smiled at the fire tonight.")
        self.assertEqual(rejected["chunk_id"], "chunk-042")
        self.assertTrue(rejected["audio_matches_judgement"])
        self.assertTrue(rejected["audio_file"].endswith(".wav"))
        review.mark(2, "good")
        _, counts = export(self.work, self.work / "custom.json")
        self.assertEqual((counts["false_acceptance"], counts["agreed"]), (0, 1))
        self.assertEqual(len(read_json(self.work / "custom.json")["takes"]), 1)
        self.assertEqual(passed["attempt"], 2)

    def test_the_take_feedback_command_writes_the_review_for_a_book(self):
        from unittest.mock import patch
        import contextlib, io
        from epub_tts_narrator.renderer import cli
        self.failed_take(1, "quote smiled at the fire tonight.")
        TakeReview(self.work, self.config, FixtureRecognizer(), self.fixture.request_hash).mark(1, "good")
        output = io.StringIO()
        with (patch.object(cli, "load_config", return_value={}), patch.object(cli, "load_bundle", return_value={}),
              patch.object(cli, "resolve_book_config", return_value={"render": {"work_dir": str(self.work)}}),
              contextlib.redirect_stdout(output)):
            self.assertEqual(cli.main(["take-feedback", "book"]), 0)
        self.assertIn("1 take(s) rejected but judged good, 0 passed but judged bad", output.getvalue())
        self.assertTrue((self.work / "take-feedback-review.json").is_file())

    def test_a_missing_take_is_refused(self):
        self.failed_take(1, "quote smiled at the fire tonight.")
        with self.assertRaisesRegex(ValueError, "does not exist"):
            self.repair().accept(7)


class GlanceTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.bus = EventBus(clock=self.clock)
        self.model = RunModel("render", clock=self.clock)
        self.bus.subscribe(self.model.on_event)

    def snapshot(self, key, book, chapter, done, active):
        self.bus.publish("status", scope={"book": book, "chapter": chapter}, data={"key": key, "snapshot": {
            "chapter": chapter, "total_chapters": 9, "done": done, "blocks": 40, "elapsed": 60,
            "remaining": 300, "active": active}})

    def test_books_clips_verification_throughput_and_rejections_at_a_glance(self):
        for book in ("b1", "b2", "b3"):
            self.bus.publish("book", "queued", scope={"book": book}, data={"key": f"/books/{book}", "state": "queued"})
        self.bus.publish("book", "rendering", scope={"book": "b1"}, data={"key": "/books/b1", "state": "rendering"})
        self.snapshot("k1", "b1", 3, 4, [
            {"block": 5, "phase": "gen 1/3", "worker": "gpu-a", "worker_stage": "generating", "elapsed": 2},
            {"block": 6, "phase": "verify 1/3", "worker": None, "worker_stage": None, "elapsed": 1},
            {"block": 7, "phase": "waiting for a worker", "worker": "gpu-a", "worker_stage": "waiting", "elapsed": 1}])
        self.clock.now += 60
        self.snapshot("k1", "b1", 3, 10, [])
        self.bus.log("[b1] Ch 3:   Chunk 4 (audio from gpu-a): Attempt 1/6 rejected: text_mismatch")
        self.bus.log("[b1] === Completed chapter 2 / 9 in 03:00; run elapsed 09:00 (2 / 9 selected chapters ready). ===")
        self.bus.publish("outcome", scope={"book": "b3"}, data={"key": "/books/b3", "succeeded": False})
        glance = self.model.glance()
        self.assertEqual(glance["Accepted"][0], "6")
        self.assertIn("1.2 blocks/min", glance["Accepted"][1])
        self.assertEqual(glance["Rejected takes"][:1], ("1",))
        self.assertEqual(glance["Books"][0], "3")
        self.assertIn("1 rendering", glance["Books"][1])
        self.assertIn("1 failed", glance["Books"][1])
        rows = {row[0]: row for row in self.model.book_rows()}
        # 2 of 9 chapters ready plus a quarter of chapter 3: 25%.
        self.assertEqual(rows["b1"][1:6], (25, "rendering", 2, 9, 1))
        self.assertEqual(rows["b3"][2], "failed")
        self.assertEqual(rows["b3"][7], 1)
        self.assertIsNone(rows["b2"][1])

    def test_block_activity_counts_generating_verifying_and_waiting(self):
        self.snapshot("k", None, 1, 0, [
            {"block": 1, "phase": "gen 1/3", "worker_stage": "generating"},
            {"block": 2, "phase": "verify 2/3", "worker_stage": None},
            {"block": 3, "phase": "normalize", "worker_stage": None},
            {"block": 4, "phase": "waiting for a worker", "worker_stage": "waiting"}])
        self.assertEqual(self.model.activity(), {"generating": 1, "verifying": 2, "waiting": 1, "other": 0})
        self.assertEqual(self.model.glance()["Generating"][0], "1")

    def test_health_reports_stalls_failures_holds_and_the_end(self):
        self.snapshot("k", None, 1, 0, [])
        self.assertEqual(self.model.health(), ("ok", "Running normally"))
        self.clock.now += STALL_SECONDS + 1
        self.assertEqual(self.model.health()[0], "warning")
        self.assertIn("No block accepted", self.model.health()[1])
        self.bus.publish("failure", "x", scope={"chapter": 1}, data={"record": {"number": 1}})
        self.bus.publish("hold", data={"release": lambda: None, "failed": 1})
        self.assertEqual(self.model.health(), ("error", "Waiting for retries: 1 failure(s)"))
        self.model.finish(2)
        self.assertEqual(self.model.health()[0], "error")

    def test_a_single_book_s_unprefixed_lines_belong_to_it(self):
        self.bus.publish("book", "rendering", scope={"book": "solo"}, data={"key": "solo", "state": "rendering"})
        self.bus.log("Reusing completed chapter 1 / 4: One (x.m4a)")
        self.snapshot("k", None, 2, 1, [])
        self.assertEqual(self.model.book_rows()[0][:5], ("solo", 25, "rendering", 1, 4))
        self.assertEqual(self.model.logs[-1][1].scope["book"], "solo")

    def test_a_failed_book_can_go_back_into_the_queue_and_clears_once_it_renders(self):
        requested = []
        self.bus.publish("book", "failed", scope={"book": "b2"},
                         data={"key": "/books/b2", "state": "failed", "retry": lambda: requested.append("b2") or True})
        [item] = self.model.current_failures()
        self.assertEqual((item["kind"], item["state"]), ("book", "failed"))
        self.assertTrue(self.model.retry(item))
        self.assertEqual((requested, item["state"], self.model.current_failures()), (["b2"], "retrying", []))
        self.bus.publish("outcome", scope={"book": "b2"}, data={"key": "/books/b2", "succeeded": True})
        self.assertEqual(item["state"], "retried")
        # Failing again after a retry turns the same entry back into a failure, with its new retry.
        item["state"] = "retrying"
        self.bus.log("[b2] failed: fixture failure again")
        self.bus.publish("book", "failed", scope={"book": "b2"},
                         data={"key": "/books/b2", "state": "failed", "retry": lambda: True})
        self.assertEqual([entry["state"] for entry in self.model.failures], ["failed"])
        self.assertEqual(self.model.failures[0]["error"], "failed: fixture failure again")

    def test_node_slots_list_every_slot_with_its_block_and_idle_ones(self):
        from epub_tts_narrator.renderer.node_activity import NodeActivity, job
        activity = NodeActivity(clock=self.clock)
        owner = object()
        activity.register(owner, "local", "speech", 2, local=True)
        activity.register(owner, "local", "verify", 1, local=True)
        activity.register(owner, "second-mac", "speech", 3, local=False)
        with job("b1", 3, 7):
            with activity.busy("second-mac", "speech"):
                self.clock.now += 4
                with activity.busy("local", "verify", {"book": "b2", "chapter": 1, "block": 2}):
                    nodes = activity.snapshot()
        self.assertEqual([(node["name"], node["role"]) for node in nodes],
                         [("local", "speech"), ("local", "verify"), ("second-mac", "speech")])
        rows = self.model.node_rows(nodes)
        self.assertEqual(len(rows), 6)
        busy = [(name, role, slot, item["book"], item["chapter"], item["block"]) for name, role, slot, item in rows if item]
        self.assertEqual(busy, [("local", "verify", 1, "b2", 1, 2), ("second-mac", "speech", 1, "b1", 3, 7)])
        self.assertEqual(self.model.node_summary(nodes)["second-mac"], {"speech": (1, 3)})
        self.assertEqual(activity.snapshot()[2]["jobs"], [])
        activity.unregister(owner)
        self.assertEqual(activity.snapshot(), [])

    def test_nodes_report_their_own_batch_state_when_probed_and_nothing_when_unreachable(self):
        from epub_tts_narrator.renderer.node_activity import NodeActivity
        activity = NodeActivity(clock=self.clock)
        owner, calls = object(), []

        def batched():
            calls.append("second-mac")
            return {"requests": 9, "rows": 8, "decoding": 6, "prefilling": 1, "waiting": 2}

        def unreachable():
            raise OSError("connection refused")
        activity.register(owner, "second-mac", "speech", 8, local=False, probe=batched)
        activity.register(owner, "third-mac", "speech", 4, local=False, probe=unreachable)
        activity.register(owner, "local", "verify", 1, local=True)
        activity.probe_nodes()
        activity.probe_nodes()  # too soon: not asked again
        self.assertEqual(calls, ["second-mac"])
        self.clock.now += 3
        activity.probe_nodes()
        self.assertEqual(calls, ["second-mac", "second-mac"])
        with activity.busy("second-mac", "speech", {"book": "b", "chapter": 1, "block": 1}):
            rows = self.model.node_work_rows(activity.snapshot())
        self.assertEqual([row[:7] for row in rows],
                         [("second-mac", 8, 6, 1, 2, 9, 1), ("third-mac", None, None, None, None, None, 0)])
        self.assertEqual([row[7]["realtime"] for row in rows], [0, 0])  # nothing made yet
        self.assertNotIn("probe", activity.snapshot()[0])

    def test_each_node_s_speed_is_the_audio_it_made_lately_and_overall_is_their_sum(self):
        from epub_tts_narrator.renderer.node_activity import AUDIO_FRAMES_PER_SECOND, SPEED_WINDOW, NodeActivity
        activity = NodeActivity(clock=self.clock)
        owner = object()
        activity.register(owner, "local", "speech", 8, local=True)
        activity.register(owner, "second-mac", "speech", 8, local=False)
        activity.register(owner, "local", "verify", 1, local=True)
        self.assertEqual(activity.speeds()["overall"], None)  # no time has passed yet
        self.clock.now += 100
        activity.made("local", 150)       # 1.5x real time over 100 s
        activity.made("second-mac", 50)
        activity.made("second-mac", "n/a")  # metadata without a length is ignored
        nodes = activity.snapshot()
        speeds = {name: made for name, *_, made in self.model.node_work_rows(nodes)}
        self.assertEqual(speeds["local"]["realtime"], 1.5)
        self.assertAlmostEqual(speeds["local"]["fps"], 1.5 * AUDIO_FRAMES_PER_SECOND, places=0)
        self.assertEqual(speeds["second-mac"]["realtime"], 0.5)
        self.assertEqual(self.model.overall_speed(nodes)["realtime"], 2.0)
        self.assertNotIn("speed", next(node for node in nodes if node["role"] == "verify"))
        # Only the last SPEED_WINDOW counts: an idle stretch brings it down to nothing.
        self.clock.now += SPEED_WINDOW + 1
        self.assertEqual(activity.speeds()["nodes"]["local"]["audio_seconds"], 0)

    def test_rejected_takes_are_listed_once_and_changed_takes_rebuild_their_chapter(self):
        rebuilt = []
        self.bus.publish("rebuild", scope={"book": "b1"}, data={"handler": lambda number: rebuilt.append(number) or True})
        for _ in range(2):
            self.bus.publish("rejected", "text_mismatch", scope={"book": "b1", "chapter": 3, "block": 4},
                             data={"request_hash": "a" * 64, "attempt": 1, "reasons": ["text_mismatch"],
                                   "detail": "", "review": object()})
        self.assertEqual(len(self.model.visible_rejections()), 1)
        self.assertEqual(self.model.request_rebuild("b1", 2), "now")
        self.assertEqual(rebuilt, [2])
        self.snapshot("k3", "b1", 3, 1, [])
        self.assertEqual(self.model.request_rebuild("b1", 3), "after")
        self.assertEqual(rebuilt, [2])
        self.bus.publish("status_removed", data={"key": "k3"})
        self.assertEqual(rebuilt, [2, 3])
        self.assertIsNone(self.model.request_rebuild("unknown", 1))

    def test_a_finished_run_stays_open_until_every_rejected_take_is_judged(self):
        review = FakeRepair()
        for attempt in (1, 2):
            self.bus.publish("rejected", "text_mismatch", scope={"book": "b1", "chapter": 3, "block": 4},
                             data={"request_hash": review.request_hash, "attempt": attempt,
                                   "reasons": ["text_mismatch"], "detail": "", "review": review})
        self.model.finish(0)
        self.assertEqual(self.model.state, "finished")
        self.assertTrue(self.model.should_hold())
        self.assertEqual(self.model.health(), ("warning", "Finished — 2 rejected take(s) not judged yet (Rejected, 6)"))
        self.assertEqual([self.model.take_verdict(item) for item in self.model.visible_rejections()], [None, None])
        review.mark(1, "good")
        review.mark(2, "bad")
        self.assertTrue(self.model.should_hold())  # Verdicts are read again only once the dialog says so.
        self.model.judgements_changed()
        self.assertEqual([self.model.take_verdict(item) for item in self.model.visible_rejections()], ["bad", "good"])
        self.assertFalse(self.model.should_hold())
        self.assertEqual(self.model.health(), ("ok", "Finished"))

    def test_a_failed_passage_counts_its_rejected_takes_and_how_many_are_judged(self):
        review = FakeRepair()
        self.bus.publish("failure", "Take 2/2 failed", scope={"chapter": 1},
                         data={"record": {"number": 1}, "repair": review})
        self.bus.publish("failure", "lock held", scope={"chapter": 2}, data={"record": {"number": 2}})
        with_takes, without = self.model.current_failures()
        self.assertEqual(self.model.failure_takes(with_takes), (2, 0))
        self.assertIsNone(self.model.failure_takes(without))
        self.assertEqual(len(self.model.unjudged()), 2)
        review.mark(2, "bad")
        self.model.judgements_changed()
        self.assertEqual(self.model.failure_takes(with_takes), (2, 1))
        self.assertEqual(self.model.unjudged(), {(review.request_hash, 1)})

    def test_stopping_marks_unfinished_books_stopped_never_failed(self):
        for book, state in (("b1", "done"), ("b2", "rendering"), ("b3", "queued")):
            self.bus.publish("book", state, scope={"book": book}, data={"key": book, "state": state})
        self.bus.publish("book", "stopped", scope={"book": "b2"}, data={"key": "b2", "state": "stopped"})
        self.assertEqual(self.model.current_failures(), [])
        self.model.finish(130)
        states = {row[0]: row[2] for row in self.model.book_rows()}
        self.assertEqual(states, {"b1": "done", "b2": "stopped", "b3": "stopped"})
        self.assertEqual(self.model.health(), ("warning", "Stopped — R resumes from where it stopped"))
        self.assertIn("2 stopped", self.model.glance()["Books"][1])
        self.assertNotIn("failed", self.model.glance()["Books"][1])
        self.assertTrue(self.model.summary().endswith("stopped"))

    def test_repair_hints_name_the_likely_fix(self):
        def item(error, error_type="RenderBlocked", **extra):
            return {"kind": "chapter", "error": error, "record": {"error_type": error_type}, **extra}
        self.assertIn("Listen to the takes", repair_hint(item("Take 3/3 failed", repair=object())))
        self.assertIn("lock", repair_hint(item("Another render may be running; retry after it finishes")))
        self.assertIn("unavailable", repair_hint(item("x", "VerificationUnavailable")))
        self.assertIn("another layout", repair_hint(item("history echo in take 2")))
        self.assertIn("Retry the chapter", repair_hint(item("odd")))
        # A fault in the renderer's own code: new takes cannot help, even when its words mention a voice.
        fault = {"kind": "chapter", "error": "Chapter 3 stopped on an unexpected error: ValueError: voice missing",
                 "record": {"error_type": "RenderBlocked", "unexpected": True}}
        self.assertIn("fault in the renderer", repair_hint(fault))


class LongPassageTakesTests(unittest.IsolatedAsyncioTestCase):
    """A long passage is never cut off in the Takes dialog: it fits, or it scrolls to its last word."""

    PASSAGE = " ".join(f"Sentence {n} of the long passage rolls on across the grass toward the river." for n in range(30))

    async def asyncSetUp(self):
        __import__("asyncio").get_running_loop().slow_callback_duration = 10

    async def show(self, size):
        from textual.app import App
        from epub_tts_narrator.run_shell_screens import TakesScreen
        repair = FakeRepair()
        rows = repair.takes()
        rows[0].update(expected_text=self.PASSAGE, transcript=self.PASSAGE.rsplit(" toward", 1)[0])
        repair.takes = lambda: rows
        screen = TakesScreen("Chapter 25: every take of this passage", repair, FakePlayer())

        class Host(App):
            def on_mount(self):
                self.push_screen(screen)
        return Host(), screen, size

    async def test_a_passage_too_long_for_the_screen_scrolls_to_its_end(self):
        host, screen, size = await self.show((120, 30))
        async with host.run_test(size=size) as pilot:
            await pilot.pause()
            pane = screen.query_one("#takes-passage")
            self.assertTrue(str(screen.query_one("#takes-expected").render()).endswith("toward the river."))
            self.assertGreater(pane.max_scroll_y, 0)
            await pilot.press("pagedown", "pagedown", "pagedown", "pagedown")
            await pilot.pause()
            self.assertEqual(pane.scroll_y, pane.max_scroll_y)
            self.assertIn("missing at the end", str(screen.query_one("#takes-differs").render()))

    async def test_on_a_large_screen_the_whole_passage_is_shown_at_once(self):
        host, screen, size = await self.show((220, 70))
        async with host.run_test(size=size) as pilot:
            await pilot.pause()
            self.assertEqual(screen.query_one("#takes-passage").max_scroll_y, 0)


class FakeRepair:
    player_command = ["fixture-player"]

    def takes(self):
        return [{"attempt": 1, "passed": False, "accepted": False, "eligible": True, "ineligible_reason": None,
                 "reasons": ["text_mismatch"], "duration_seconds": 2.5, "transcript": "quote smiled",
                 "expected_text": "Kvothe smiled", "audio_path": "/clips/take-1.wav", "learnable": True,
                 "verdict": None},
                {"attempt": 2, "passed": False, "accepted": False, "eligible": False,
                 "ineligible_reason": "history echo", "reasons": ["text_mismatch"], "duration_seconds": 2.0,
                 "transcript": "earlier line", "expected_text": "Kvothe smiled", "audio_path": "/clips/take-2.wav",
                 "learnable": False, "verdict": "bad"}]

    def accept(self, attempt, *, learn=False):
        self.accepted.append((attempt, learn))
        return {"attempt": attempt, "basis": "manual_take_selection", "learned": [("kvothe", "quote")] if learn else []}

    request_hash = "f" * 64
    work = Path("/books/fixture-book/render-work")

    def __init__(self):
        self.accepted, self.marks = [], []

    used = None  # The attempt standing for the take used: a bad mark on it retires it.

    def mark(self, attempt, verdict, *, learn=False):
        self.marks.append((attempt, verdict, learn))
        return {"attempt": attempt, "verdict": verdict, "learned": [],
                "retired": verdict == "bad" and attempt == self.used}

    def rejected_attempts(self):
        return [1, 2]

    def feedback(self):
        verdicts = {}
        for attempt, verdict, _ in self.marks:
            verdicts[(self.request_hash, attempt)] = verdict
        for attempt, _ in self.accepted:
            verdicts[(self.request_hash, attempt)] = "good"
        return {key: value for key, value in verdicts.items() if value}


class FakePlayer:
    def __init__(self):
        self.started, self.stopped = [], 0

    def start(self, path):
        self.started.append(path)

    def stop(self):
        self.stopped += 1


class RepairScreenTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    def make_app(self, command):
        from epub_tts_narrator.renderer.progress import shell_board
        from epub_tts_narrator.run_shell import RunApp
        self.bus = EventBus()
        self.model = RunModel("render — fixture")
        self.bus.subscribe(self.model.on_event)
        self.app = RunApp(self.model, self.bus, command, title="render — fixture")
        board = shell_board(self.bus)
        board.__enter__()
        self.addCleanup(board.__exit__, None, None, None)
        return self.app

    async def wait_for(self, pilot, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("Timed out waiting for the run shell")
            await pilot.pause(0.05)

    def held_render(self, repair, requested):
        """A render that failed one chapter and waits for a retry, as workflow._render does."""
        from epub_tts_narrator.renderer.progress import (
            live_board, report_book_state, report_chapter_failure, report_retry_hold)
        from epub_tts_narrator.renderer.render_chapter_flow import ChapterRetries

        def command():
            retries = ChapterRetries()
            deadline = time.monotonic() + 10

            def give_up():
                if time.monotonic() > deadline:
                    raise TimeoutError("no retry decision")
            with live_board(print) as notify:
                report_book_state(notify, "/books/fixture-book", "rendering")
                report_chapter_failure(notify, {"number": 4, "error_type": "SpeechVerificationFailed",
                                                "error": "Take 3/3 failed", "request_hash": "f" * 64},
                                       retry=lambda: retries.request(3), repair=repair)
                report_retry_hold(notify, retries.release, 1)
                requested.append(retries.wait_for_request(stop_check=give_up, poll=0.05))
                report_retry_hold(notify, None, 0)
                report_book_state(notify, "/books/fixture-book", "done")
            return 0
        return command

    async def test_listen_to_takes_accept_one_learn_and_continue_rendering(self):
        from epub_tts_narrator.run_shell_screens import FailureScreen, TakesScreen
        from epub_tts_narrator.tui_widgets import ChoiceScreen
        repair, player, requested = FakeRepair(), FakePlayer(), []
        app = self.make_app(self.held_render(repair, requested))
        app._player = player
        async with app.run_test(size=(160, 45)) as pilot:
            await self.wait_for(pilot, lambda: bool(self.model.holds))
            self.assertEqual(app.query_one("#tabs").active, "summary")
            await pilot.press("5")
            errors = app.query_one("#errors")
            errors.focus()
            await pilot.press("enter")
            self.assertIsInstance(app.screen, FailureScreen)
            # Resuming is offered after the run; while it runs, retrying is how the chapter renders again.
            self.assertEqual(app.screen.actions, ["retry", "takes", "log", "close"])
            await pilot.press("down", "enter")  # "Listen to the takes"
            await self.wait_for(pilot, lambda: isinstance(app.screen, TakesScreen))
            # The whole passage is there, never cut off to fit: it scrolls when it is longer than the pane.
            self.assertEqual(str(app.screen.query_one("#takes-expected").render()), "Passage: Kvothe smiled")
            await pilot.press("pagedown", "shift+pagedown")
            # What the take got wrong is said in words, not left to comparing the two texts.
            await pilot.press("up")
            await pilot.pause()
            self.assertIn("Differs: \u201cKvothe\u201d heard as \u201cquote\u201d",
                          str(app.screen.query_one("#takes-differs").render()))
            await pilot.press("enter")
            await self.wait_for(pilot, lambda: player.started == ["/clips/take-1.wav"])
            await pilot.press("down", "a")
            self.assertIn("history echo", str(app.screen.query_one("#takes-error").render()))
            await pilot.press("up", "a")
            self.assertIsInstance(app.screen, ChoiceScreen)
            await pilot.press("enter")  # accept and teach the recognizer
            await self.wait_for(pilot, lambda: not app.is_running)
        self.assertEqual(repair.accepted, [(1, True)])
        self.assertEqual(requested, [True])
        self.assertTrue(any("the recognizer learned: kvothe → quote" in event.text for _, event in self.model.logs))
        self.assertEqual(self.model.book_states["fixture-book"]["state"], "done")

    async def test_a_rejected_take_opens_every_take_to_mark_and_change_which_is_used(self):
        from epub_tts_narrator.renderer.progress import live_board, report_book_state, report_rebuild_handler
        from epub_tts_narrator.run_shell_screens import TakesScreen
        from epub_tts_narrator.tui_widgets import ChoiceScreen
        review, player, rebuilt, release = FakeRepair(), FakePlayer(), [], __import__("threading").Event()
        board = []

        def command():
            with live_board(print) as notify:
                board.append(notify.__self__)
                report_book_state(notify, "/books/fixture-book", "rendering")
                report_rebuild_handler(notify, lambda number: rebuilt.append(number) or True)
                notify.__self__.rejected_take({"request_hash": "f" * 64, "attempt": 1, "reasons": ["text_mismatch"],
                                               "detail": "wer 0.33"}, review)
                release.wait(10)
            return 0

        app = self.make_app(command)
        app._player = player
        async with app.run_test(size=(160, 45)) as pilot:
            await self.wait_for(pilot, lambda: bool(self.model.rejections))
            self.model.rejections[0]["scope"].update(chapter=4, block=9)
            await pilot.press("6")
            await pilot.pause()
            table = app.query_one("#rejected")
            self.assertEqual(table.row_count, 1)
            table.focus()
            await pilot.press("enter")
            await self.wait_for(pilot, lambda: isinstance(app.screen, TakesScreen))
            await pilot.press("g")  # learnable: asks whether to teach the recognizer
            self.assertIsInstance(app.screen, ChoiceScreen)
            await pilot.press("down", "enter")
            await self.wait_for(pilot, lambda: review.marks == [(1, "good", False)])
            await pilot.press("down", "b")
            await self.wait_for(pilot, lambda: len(review.marks) == 2)
            await pilot.press("up", "u")
            self.assertIsInstance(app.screen, ChoiceScreen)
            await pilot.press("down", "enter")  # use it, without teaching
            await self.wait_for(pilot, lambda: rebuilt == [4])
            self.assertEqual(review.accepted, [(1, False)])
            self.assertEqual(review.marks[1], (2, "bad", False))
            release.set()
            await self.wait_for(pilot, lambda: not app.is_running)

    async def test_marking_the_used_take_bad_renders_its_passage_again(self):
        from epub_tts_narrator.renderer.progress import live_board, report_book_state, report_rebuild_handler
        from epub_tts_narrator.run_shell_screens import TakesScreen
        review, rebuilt, release = FakeRepair(), [], __import__("threading").Event()
        review.used = 1

        def command():
            with live_board(print) as notify:
                report_book_state(notify, "/books/fixture-book", "rendering")
                report_rebuild_handler(notify, lambda number: rebuilt.append(number) or True)
                notify.__self__.rejected_take({"request_hash": review.request_hash, "attempt": 1,
                                               "reasons": ["text_mismatch"], "detail": ""}, review)
                release.wait(10)
            return 0

        app = self.make_app(command)
        app._player = FakePlayer()
        async with app.run_test(size=(160, 45)) as pilot:
            await self.wait_for(pilot, lambda: bool(self.model.rejections))
            self.model.rejections[0]["scope"].update(chapter=38, block=82)
            await pilot.press("6")
            await pilot.pause()
            app.query_one("#rejected").focus()
            await pilot.press("enter")
            await self.wait_for(pilot, lambda: isinstance(app.screen, TakesScreen))
            await pilot.press("b")
            await self.wait_for(pilot, lambda: rebuilt == [38])
            await self.wait_for(pilot, lambda: "renders this passage again" in str(
                app.screen.query_one("#takes-error").render()))
            self.assertIn("no longer used", str(app.screen.query_one("#takes-error").render()))
            # A bad mark on a take that is not used rebuilds nothing.
            await pilot.press("down", "b")
            await self.wait_for(pilot, lambda: len(review.marks) == 2)
            await pilot.pause()
            self.assertEqual(rebuilt, [38])
            release.set()
            await self.wait_for(pilot, lambda: self.model.state == "finished")

    async def test_a_finished_render_with_unjudged_rejected_takes_stays_open_on_them(self):
        from epub_tts_narrator.renderer.progress import live_board, report_book_state
        from epub_tts_narrator.run_shell_screens import TakesScreen
        review = FakeRepair()

        def command():
            with live_board(print) as notify:
                report_book_state(notify, "/books/fixture-book", "rendering")
                for attempt in (1, 2):
                    notify.__self__.rejected_take({"request_hash": review.request_hash, "attempt": attempt,
                                                   "reasons": ["text_mismatch"], "detail": ""}, review)
                report_book_state(notify, "/books/fixture-book", "done")
            return 0

        app = self.make_app(command)
        app._player = FakePlayer()
        async with app.run_test(size=(160, 45)) as pilot:
            await self.wait_for(pilot, lambda: self.model.state == "finished")
            await pilot.pause()
            self.assertTrue(app.is_running)
            self.assertEqual(app.query_one("#tabs").active, "rejected-tab")
            self.assertIn("2 to judge", str(app.query_one("#tabs").get_tab("rejected-tab").label))
            table = app.query_one("#rejected")
            self.assertEqual([str(table.get_row_at(row)[5]) for row in range(2)], ["not judged", "not judged"])
            table.focus()
            await pilot.press("enter")
            await self.wait_for(pilot, lambda: isinstance(app.screen, TakesScreen))
            await pilot.press("b")  # the highlighted take (the newest, 2)
            await pilot.press("up", "b")
            await self.wait_for(pilot, lambda: {attempt for attempt, _, _ in review.marks} == {1, 2})
            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual([str(table.get_row_at(row)[5]) for row in range(2)], ["bad", "bad"])
            self.assertEqual(str(app.query_one("#tabs").get_tab("rejected-tab").label), "Rejected (2)")
            self.assertFalse(self.model.should_hold())
            await pilot.press("q")
            await self.wait_for(pilot, lambda: not app.is_running)

    async def test_the_rejected_list_scrolls_to_follow_the_highlighted_take(self):
        from epub_tts_narrator.renderer.progress import live_board, report_book_state
        review = FakeRepair()

        def command():
            with live_board(print) as notify:
                report_book_state(notify, "/books/fixture-book", "rendering")
                for attempt in range(1, 61):
                    notify.__self__.rejected_take({"request_hash": review.request_hash, "attempt": attempt,
                                                   "reasons": ["text_mismatch"], "detail": ""}, review)
                report_book_state(notify, "/books/fixture-book", "done")
            return 0

        app = self.make_app(command)
        app._player = FakePlayer()
        async with app.run_test(size=(120, 30)) as pilot:
            await self.wait_for(pilot, lambda: self.model.state == "finished")
            await pilot.pause()
            table = app.query_one("#rejected")
            self.assertEqual(table.row_count, 60)
            table.focus()
            for _ in range(40):
                await pilot.press("down")
            await pilot.pause()
            self.assertEqual(table.cursor_row, 40)
            self.assertGreater(table.scroll_y, 0)  # the list moved to keep the highlighted take on screen
            self.assertLessEqual(table.region.height, 30)
            app.exit()

    async def test_the_summary_drills_into_a_book_and_quitting_always_asks(self):
        from epub_tts_narrator.tui_widgets import ConfirmScreen
        repair, requested = FakeRepair(), []
        app = self.make_app(self.held_render(repair, requested))
        async with app.run_test(size=(160, 45)) as pilot:
            await self.wait_for(pilot, lambda: bool(self.model.holds))
            self.assertIn("Waiting for retries", str(app.query_one("#tile-health").render()))
            books = app.query_one("#books")
            self.assertEqual(books.row_count, 1)
            from epub_tts_narrator.run_shell_screens import failure_text
            self.assertTrue(failure_text(self.model.failures[0], "x")[0].startswith("[fixture-book] Chapter 4"))
            books.focus()
            await pilot.press("enter")
            self.assertEqual((app.query_one("#tabs").active, self.model.filter.book), ("chapters", "fixture-book"))
            for key in ("ctrl+q", "q", "ctrl+c"):
                await pilot.press(key)
                self.assertIsInstance(app.screen, ConfirmScreen, key)
                await pilot.press("escape")
                self.assertTrue(self.model.running)
            await pilot.press("F", "enter")  # Enter on a stopping question keeps waiting
            self.assertTrue(self.model.holds)
            await pilot.press("q", "y")
            await self.wait_for(pilot, lambda: not app.is_running)
        self.assertEqual(requested, [False])


if __name__ == "__main__":
    unittest.main()


class HistoryTakesScreenTests(unittest.IsolatedAsyncioTestCase):
    """The history views of a passage blocked on a name: rows load, play around the word, and choose a way out."""

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    @staticmethod
    def rows():
        def row(where, relation, ok, text):
            return {"work": Path("/work"), "request_hash": "a" * 64, "attempt": 1, "where": where,
                    "relation": relation, "word": {"text": "Riva", "heard": "ɹ eɪ v ə" if not ok else "ɹ iː v ə",
                                                   "ok": ok, "uncertain": False},
                    "in_use": True, "text": text, "audio_path": f"/clips/{where}.wav", "span": (1.0, 1.3)}
        return [row("chapter 26", "reading example from another chapter", False, "the gray city of Riva"),
                row("chapter 29", "latest turn (the voice's previous line)", True, "It was spring.")]

    async def run_screen(self, mode, keys):
        from textual.app import App
        from epub_tts_narrator.run_shell_screens import HistoryTakesScreen

        class History:
            def excerpt(self, row):
                return row["audio_path"] + "-excerpt"
        player, outcome = FakePlayer(), []
        screen = HistoryTakesScreen("What it hears", "intro", History(), self.rows, player, mode=mode)

        class Host(App):
            def on_mount(self):
                self.push_screen(screen, outcome.append)
        async with Host().run_test(size=(200, 40)) as pilot:
            for _ in range(50):
                await pilot.pause(0.05)
                if screen.rows:
                    break
            self.assertIn("MISREAD", str(screen.query_one("#history-table").get_row_at(0)))
            await pilot.press(*keys)
            await pilot.pause(0.2)
        return player, outcome

    async def test_enter_plays_around_the_name_and_a_avoids_the_take(self):
        player, outcome = await self.run_screen("heard", ["enter", "a"])
        self.assertEqual(player.started, ["/clips/chapter 26.wav-excerpt"])
        self.assertEqual(outcome[0]["action"], "avoid")
        self.assertEqual([row["where"] for row in outcome[0]["rows"]], ["chapter 26"])

    async def test_the_stream_renders_again_from_the_highlighted_take(self):
        player, outcome = await self.run_screen("stream", ["down", "r"])
        self.assertEqual(outcome[0]["action"], "stream")
        self.assertEqual(outcome[0]["start"]["where"], "chapter 29")
        # h changes only the failed passage's immediate history.
        player, outcome = await self.run_screen("stream", ["h"])
        self.assertEqual(outcome, [{"action": "immediate"}])
