"""A chosen pronunciation heard with its syllables rearranged is a wrong rendition.

The cases follow takes a listener heard: a name read "seh-NED-ruh" is
transcribed "Sinedra" or "Senedra" when it is right and "Sendera" or
"Sindhara" when the engine moved its consonants, which every word-level
check accepted because Double Metaphone ignores vowels.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.performance_plan import text_sha256
from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.name_shape import (
    NAME_SHAPE_VERSION, REASON, SWEEP_FILENAME, check, heard_right, rearranged, reading_shape, retire_misread, spelling_shape)
from epub_tts_narrator.renderer.quality import validate_audio, validation_key
import test_renderer_reference_consensus as consensus

READING = "S EH2 N EH1 D R AH0"


def performance(text, name, phonemes=READING, alphabet="cmu_arpabet"):
    start = text.index(name)
    field = "replacement" if alphabet == "respelling" else "phonemes"
    return {"version": 1, "text_sha256": text_sha256(text),
            "controls": [{"kind": "pronunciation", "start": start, "end": start + len(name), "text": name,
                          "alphabet": alphabet, field: phonemes}]}


class ShapeTests(unittest.TestCase):
    def test_a_name_spelled_differently_keeps_its_shape(self):
        for heard in ("Sinedra", "Senedra", "Sinidra", "Synedra", "Sanhedra", "Sinatra", "Ce'Nedra"):
            with self.subTest(heard=heard):
                self.assertFalse(rearranged(READING, heard))
                self.assertEqual(spelling_shape(heard), reading_shape(READING))

    def test_boundary_marks_in_a_reading_are_not_sounds(self):
        marked = READING.replace(" N ", " . N ", 1)
        self.assertNotEqual(marked, READING)
        self.assertEqual(reading_shape(marked), reading_shape(READING))
        self.assertFalse(rearranged(marked, "Senedra"))

    def test_a_consonant_moved_across_a_vowel_is_rearranged(self):
        for heard in ("Sendera", "Sendara", "Sindera", "Sindhara", "Sendaria", "Cinderia"):
            with self.subTest(heard=heard):
                self.assertTrue(rearranged(READING, heard))
        self.assertEqual(reading_shape(READING), [1, 1, 2, 0])
        self.assertEqual(spelling_shape("Sendera"), [1, 2, 1, 0])

    def test_a_final_consonant_and_le_is_one_syllable_said_ul(self):
        # "Tupul" read too-pul is transcribed "tuple" when it is right: its "e" is silent, not a vowel.
        for heard in ("tuple", "Tuple", "toople", "tupul", "topple"):
            with self.subTest(heard=heard):
                self.assertFalse(rearranged("T UW1 P AH0 L", heard))
        self.assertEqual(spelling_shape("tuple"), [1, 1, 1])
        self.assertFalse(rearranged("T UW1 P AH0 L Z", "tuples"))
        self.assertFalse(rearranged("T UW1 P AH0 L D", "tupled"))
        self.assertEqual(spelling_shape("Kyle"), spelling_shape("Kile"), "a vowel before le is no syllabic ending")

    def test_what_the_shape_cannot_judge_is_left_alone(self):
        # Other consonants, a dropped syllable or another word: the ordinary checks decided these.
        for heard in ("Zira", "Sandra", "sending", "Cinderius"):
            with self.subTest(heard=heard):
                self.assertFalse(rearranged(READING, heard))
        self.assertEqual(reading_shape("M AY1 L | K IY1"), reading_shape("M AY1 L K IY1"))


class CheckTests(unittest.TestCase):
    def test_the_heard_word_in_place_of_the_name_is_checked(self):
        text = "Ce’Nedra demanded, staring at the parchment."
        found = check(text, "Sendera demanded, staring at the parchment.", performance(text, "Ce’Nedra"))
        self.assertEqual([(item["text"], item["heard"]) for item in found], [("Ce’Nedra", "sendera")])
        self.assertEqual(check(text, "Sinedra demanded, staring at the parchment.", performance(text, "Ce’Nedra")), [])
        self.assertEqual(check(text, text, performance(text, "Ce’Nedra")), [])

    def test_possessives_compare_the_name_itself(self):
        text = "They saw Ce’Nedra’s face."
        perf = performance(text, "Ce’Nedra’s", READING + " Z")
        self.assertEqual(len(check(text, "They saw Sendera's face.", perf)), 1)
        self.assertEqual(check(text, "They saw Sinedra's face.", perf), [])

    def test_a_possessive_heard_as_a_name_ending_in_s_is_checked_whole(self):
        # The recognizer often writes "Ce'Nedra's" as a name ending in s plus an apostrophe.
        text = "Ce’Nedra’s flaming hair had been elaborately arranged."
        perf = performance(text, "Ce’Nedra’s", READING + " Z")
        for heard in ("Cinderius'", "Sindarius'", "Sendarius'"):
            with self.subTest(heard=heard):
                found = check(text, f"{heard} flaming hair had been elaborately arranged.", perf)
                self.assertEqual(len(found), 1)
        for heard in ("Senedris", "Sinedra's", "Sinedras"):
            with self.subTest(heard=heard):
                self.assertEqual(check(text, f"{heard} flaming hair had been elaborately arranged.", perf), [])
        self.assertEqual(heard_right(text, "Senedris flaming hair had been elaborately arranged.", perf), {READING})
        self.assertEqual(heard_right(text, "Cinderius' flaming hair had been elaborately arranged.", perf), set())

    def test_names_in_a_long_paragraph_are_found_where_they_were_heard(self):
        filler = " ".join(["The road ran on under the trees and the wagons creaked."] * 30)
        text = filler + " Then Ce’Nedra laughed. " + filler
        heard = filler + " Then Sendara laughed. " + filler
        self.assertEqual([item["heard"] for item in check(text, heard, performance(text, "Ce’Nedra"))], ["sendara"])

    def test_respellings_and_passages_without_readings_are_not_checked(self):
        text = "Ce’Nedra swallowed hard."
        self.assertEqual(check(text, "Sendera swallowed hard.", performance(text, "Ce’Nedra", "Sen Edra", "respelling")), [])
        self.assertEqual(check(text, "Sendera swallowed hard.", None), [])


class VerificationTests(unittest.TestCase):
    setUp = consensus.ReferenceConsensusTests.setUp
    write_audio = consensus.ReferenceConsensusTests.write_audio
    TEXT = "Ce’Nedra swallowed hard and looked away."
    POLICY = {"max_close_mismatch_fraction": 0.25}

    def test_a_close_transcript_with_the_name_rearranged_is_rejected(self):
        perf = performance(self.TEXT, "Ce’Nedra")
        report = validate_audio(self.audio, self.TEXT, consensus.PrimaryVerifier(
            "Sendera swallowed hard and looked away."), self.POLICY, performance=perf)
        self.assertFalse(report["passed"])
        self.assertEqual(report["reasons"], [REASON])
        # Double Metaphone alone accepted it: "Sendera" and "Sinedra" share their consonants.
        self.assertEqual(report["name_shape"]["passed_method"], "double_metaphone")
        self.assertEqual(report["name_shape"]["words"][0]["heard"], "sendera")
        right = validate_audio(self.audio, self.TEXT, consensus.PrimaryVerifier(
            "Sinedra swallowed hard and looked away."), self.POLICY, performance=perf)
        self.assertTrue(right["passed"], right)

    def test_without_a_chosen_reading_nothing_changes(self):
        report = validate_audio(self.audio, self.TEXT, consensus.PrimaryVerifier(
            "Sendera swallowed hard and looked away."), self.POLICY)
        self.assertTrue(report["passed"], report)
        verifier = consensus.PrimaryVerifier()
        plain = {"version": 1, "text_sha256": text_sha256(self.TEXT), "controls": []}
        # Only passages with a chosen reading carry the check's version in their validation key.
        self.assertEqual(validation_key(self.TEXT, verifier, self.POLICY, performance=plain),
                         validation_key(self.TEXT, verifier, self.POLICY, performance=plain))
        self.assertNotEqual(validation_key(self.TEXT, verifier, self.POLICY, performance=performance(self.TEXT, "Ce’Nedra")),
                            validation_key(self.TEXT, verifier, self.POLICY, performance=plain))


class SweepTests(unittest.TestCase):
    TEXT = "Ce’Nedra swallowed hard."

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name) / "render-work"

    def accepted(self, name, heard, *, metadata=None, folder=None):
        directory = folder or self.work / "clips" / (name * 64)[:64]
        directory.mkdir(parents=True)
        record = {"attempt": 1, "audio_sha256": name * 64, "audio_file": "take.wav",
                  "request": {"kind": "speech", "chunk": {"spoken_text": self.TEXT, "expressive_direction": "",
                                                          "expressive_performance": performance(self.TEXT, "Ce’Nedra")}},
                  "engine_metadata": metadata or {},
                  "report": {"passed": True, "reasons": [], "expected_text": self.TEXT, "transcript": heard,
                             "text_confirmation_method": "close_match"}}
        write_json(directory / "accepted.json", record)
        return directory

    def test_takes_in_use_heard_rearranged_are_retired_once_and_kept_otherwise(self):
        misread = self.accepted("a", "Sendera swallowed hard.")
        right = self.accepted("b", "Sinedra swallowed hard.")
        chosen = self.accepted("c", "Sendera swallowed hard.", metadata={"manual_selection": {}})
        part = self.accepted("d", "Sindhara swallowed hard.",
                             folder=self.work / "clips" / ("e" * 64) / "parts" / ("d" * 64))
        liked = self.accepted("f", "Sendera swallowed hard.")
        write_json(self.work / "take-feedback.json", {"format": "audiobook-take-feedback", "version": 1, "takes": {
            "x:1": {"request_hash": "f" * 64, "attempt": 1, "verdict": "good", "audio_sha256": "f" * 64}}})
        self.assertEqual(sorted(retire_misread(self.work)), sorted([misread, part]))
        for folder in (misread, part):
            self.assertFalse((folder / "accepted.json").exists())
            evidence = read_json(next(folder.glob("name-shape-*.json")))
            self.assertEqual(evidence["evidence"]["reason"], REASON)
            self.assertEqual(read_json(folder / evidence["retired"][0])["audio_sha256"][:1], folder.name[:1])
        for folder in (right, chosen, liked):
            self.assertTrue((folder / "accepted.json").exists())
        self.assertEqual(read_json(self.work / SWEEP_FILENAME)["version"], NAME_SHAPE_VERSION)

    def test_a_best_effort_choice_that_misread_a_chosen_name_is_retired_with_its_choice(self):
        chosen = self.accepted("a", "Sendaria swallowed hard.", metadata={"exhaustion_selection": {}})
        write_json(chosen / "exhaustion-selection.json", {"audit": {}})
        # A sweep under the earlier policy skipped best-effort choices; this one reads them all again.
        write_json(self.work / SWEEP_FILENAME, {"version": NAME_SHAPE_VERSION, "checked_through": 4e9})
        self.assertEqual(retire_misread(self.work), [chosen])
        self.assertFalse((chosen / "accepted.json").exists())
        self.assertFalse((chosen / "exhaustion-selection.json").exists())
        self.assertEqual(len(list(chosen.glob("exhaustion-selection.name-shape-*.json"))), 1)

    def test_a_best_effort_choice_that_lost_the_name_is_retired(self):
        lost = self.accepted("a", "Swallowed hard.", metadata={"exhaustion_selection": {}})
        ordinary = self.accepted("c", "Swallowed hard.")  # verified ordinarily: an unplaced name stays the word check's
        kept = self.accepted("d", "Sinedra swallowed hard.", metadata={"exhaustion_selection": {}})
        self.assertEqual(retire_misread(self.work), [lost])
        self.assertIn("not heard", read_json(next(lost.glob("name-shape-*.json")))["evidence"]["missing"])
        for folder in (ordinary, kept):
            self.assertTrue((folder / "accepted.json").exists())

    def test_a_new_check_version_reads_every_take_again(self):
        old = self.accepted("a", "Sendera swallowed hard.")
        write_json(self.work / SWEEP_FILENAME, {"version": NAME_SHAPE_VERSION - 1, "checked_through": 4e9})
        self.assertEqual(retire_misread(self.work), [old])

    def test_a_later_sweep_reads_only_takes_accepted_since(self):
        old = self.accepted("a", "Sendera swallowed hard.")
        retire_misread(self.work)
        self.accepted("b", "Sendera swallowed hard.")
        # A take accepted before the last sweep is not read again.
        stale = self.accepted("c", "Sendara swallowed hard.")
        os.utime(stale / "accepted.json", (1, 1))
        self.assertEqual(retire_misread(self.work), [self.work / "clips" / ("b" * 64)])
        self.assertTrue((stale / "accepted.json").exists())
        self.assertFalse((old / "accepted.json").exists())




class RecheckTests(unittest.TestCase):
    """A take the shape check rejected under earlier rules is checked again on its saved audio, not remade."""
    TEXT = "Tupul nodded slowly."

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "render-work" / "clips" / ("a" * 64)
        self.directory.mkdir(parents=True)
        self.generated = []
        self.request = {"chunk": {"spoken_text": self.TEXT, "expressive_direction": "",
                                  "expressive_performance": performance(self.TEXT, "Tupul", "T UW1 P AH0 L")}}

    def take(self, *, earlier_rules):
        from unittest import mock
        from test_renderer_stall_recovery import config, write_take
        from epub_tts_narrator.renderer import name_shape
        from epub_tts_narrator.renderer.workflow import verified_take

        def generate(path, seed):
            self.generated.append(path)
            write_take(path, 0.1)
            return {"seed": seed}

        def earlier(report, expected_text, performance, *, purpose="speech"):
            # What version 2 decided: "tuple" heard as the name rearranged.
            return {**report, "passed": False, "reasons": [REASON],
                    "name_shape": {"version": 2, "words": [{"text": "Tupul", "heard": "tuple"}]}}
        verifier = consensus.PrimaryVerifier("Tuple nodded slowly.")
        with mock.patch("epub_tts_narrator.renderer.workflow.normalize_clip",
                        side_effect=lambda raw, wav, **kw: Path(wav).write_bytes(Path(raw).read_bytes())), \
                mock.patch.object(name_shape, "apply", side_effect=earlier if earlier_rules else name_shape.apply):
            return verified_take(self.TEXT, generate, self.directory, self.request, verifier, config(),
                                 purpose="speech", notify=lambda _: None)

    def test_a_correct_take_rejected_under_earlier_rules_is_accepted_without_a_new_take(self):
        from epub_tts_narrator.renderer.workflow import SpeechVerificationFailed
        with self.assertRaises(SpeechVerificationFailed):
            self.take(earlier_rules=True)
        made = len(self.generated)
        _, accepted = self.take(earlier_rules=False)
        self.assertEqual(len(self.generated), made, "nothing new was synthesized")
        self.assertEqual(accepted["attempt"], 1)
        self.assertEqual(read_json(self.directory / "attempt-001.json")["policy_recheck"]["previous_report"]["reasons"],
                         [REASON])

if __name__ == "__main__":
    unittest.main()
