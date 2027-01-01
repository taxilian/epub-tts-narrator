"""A finished line says its numbers digit for digit, starts with its label and skips no words."""

from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.renderer.acceptance_gate import retire_unsaid, refusal, unsaid
from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.opening_label import left_out
from epub_tts_narrator.renderer.quality import notation_equivalence, validate_audio, validation_key
from epub_tts_narrator.renderer.skipped_words import skipped_run
from epub_tts_narrator.renderer.spoken_numbers import (
    changed_number, has_numbers, number_equivalence, says_numbers, wrong_numbers)
from epub_tts_narrator.renderer.exhaustion_selection import NoUsableTake, select_retained
from epub_tts_narrator.renderer.verification import ReferenceTextJudgingVerifier
from test_renderer_exhaustion_advisory import ChooserClient
import test_renderer_exhaustion_candidates as candidates
import test_renderer_jev_verification as jev
import test_renderer_reference_consensus as consensus


class NumberTests(unittest.TestCase):
    def test_every_zero_counts_however_the_number_is_written(self):
        right = ("0.00001", ".00001", "0.00 001", "zero point zero zero zero zero one", "0 point oh oh oh oh one")
        wrong = ("0.0001", "0.000001", "zero point zero zero zero one", "00001", "0.00002", "no number")
        for passage in ("It is 0.00001 farads.", "It is zero point zero zero zero zero one farads."):
            for heard in right:
                self.assertTrue(says_numbers(passage, f"It is {heard} farads."), (passage, heard))
            for heard in wrong:
                self.assertFalse(says_numbers(passage, f"It is {heard} farads."), (passage, heard))
                self.assertIsNone(number_equivalence(passage, f"It is {heard} farads."), (passage, heard))

    def test_the_same_number_said_another_way_is_the_same(self):
        for passage, heard in (("300,000,000 meters", "three hundred million meters"), ("300,000,000 meters", "300 million meters"),
                               ("2400 hertz", "twenty four hundred hertz"), ("52.525 megahertz", "fifty two point five two five megahertz"),
                               ("negative 6", "minus six"), ("the Eighty-third Legion", "the 83rd Legion"),
                               ("Chapter Five-Hundred Five", "Chapter 505"), ("Twenty-four or thirty-five", "24 or 35")):
            with self.subTest(passage=passage):
                self.assertTrue(says_numbers(passage, heard))
        self.assertIsNotNone(notation_equivalence("Answer: 300,000,000 meters.", "Answer three hundred million meters."))

    def test_a_changed_number_is_never_the_same(self):
        for passage, heard in (("300,000,000 meters", "300,000 meters"), ("18650 cells", "101865 cells"), ("25 volts", "2.5 volts"),
                               ("-5 volts", "5 volts"), ("160 or so", "167 or so"), ("10000 ohms", "1000 ohms")):
            with self.subTest(passage=passage):
                self.assertTrue(changed_number(passage, heard))
                self.assertIsNotNone(wrong_numbers(passage, [heard, heard]))
                self.assertIsNone(notation_equivalence(passage, heard))

    def test_a_zero_before_a_colon_is_still_said(self):
        self.assertIsNone(number_equivalence("Question T 5 A 0 5: What?", "Question T 5 A 5. What?"))
        self.assertTrue(says_numbers("Docking at 08:30.", "Docking at eight thirty."))

    def test_words_and_habits_of_writing_are_no_wrong_number(self):
        for passage, heard in (("Go to the second one half", "Go to the second one half"), ("By H0st.", "By Host."),
                               ("A PL-259 plug", "A P L minus 259 plug"), ("on 2026-11-19", "on 2026 November 19th"),
                               ("as early as ninety (90) days", "as early as 90 days"), ("$12,000.00", "twelve thousand dollars")):
            with self.subTest(passage=passage):
                self.assertIsNone(wrong_numbers(passage, [heard]))
        for passage, heard in (("Question T 6 A 3", "Question T6A03"), ("at seven thirty sharp", "at 7.30 sharp")):
            with self.subTest(passage=passage):
                self.assertFalse(changed_number(passage, heard))

    def test_one_recognizer_having_them_right_is_enough_for_a_best_effort_choice(self):
        self.assertIsNone(wrong_numbers("It is 0.001 volts", ["It is 0.01 volts", "It is zero point zero zero one volts"]))
        self.assertIsNone(wrong_numbers("It is 0.001 volts", []))
        self.assertFalse(has_numbers("Nobody said a thing."))


class LabelTests(unittest.TestCase):
    def test_a_label_no_recognizer_heard_is_left_out(self):
        self.assertEqual(left_out("Key Information: You can renew it.", [" You can renew it.", None]), "Key Information")
        self.assertEqual(left_out("Bob: Hey, are you there?", [" Hey, are you there?"]), "Bob")
        self.assertIsNone(left_out("Key Information: You can renew it.", [" You can renew it.", "Key information you can renew it."]))
        self.assertIsNone(left_out("You can renew it.", [" Renew it."]))
        self.assertIsNone(left_out("Bob: Hey, are you there?", []))


class SkippedWordsTests(unittest.TestCase):
    PASSAGE = "Note: The blue lantern is responsible for lighting the harbour at 20 meters."

    def test_words_every_recognizer_missed_are_skipped(self):
        for passage, heard, words in (
                (self.PASSAGE, "Note for lighting the harbour at 20 meters.", "the blue lantern is responsible"),
                (self.PASSAGE, "Note: The blue lantern is responsible.", "for lighting the harbour at twenty meters"),
                ("Note: A drawback of lanterns is smoke.", "Note of lanterns is smoke.", "a drawback"),
                ("It was late. Nobody had seen the ferry leave.", "It was late. Thank you.", "nobody had seen the ferry leave")):
            with self.subTest(heard=heard):
                self.assertEqual(skipped_run(passage, [heard, heard]), words)
                self.assertEqual(skipped_run(passage, [heard, None]), words)

    def test_one_recognizer_hearing_them_is_enough(self):
        self.assertIsNone(skipped_run(self.PASSAGE, ["Note for lighting the harbour at 20 meters.", self.PASSAGE]))
        # Each missed other words, so every word was heard by one of them.
        self.assertIsNone(skipped_run(self.PASSAGE, ["Note for lighting the harbour at 20 meters.",
                                                     "Note: The blue lantern is responsible."]))
        self.assertIsNone(skipped_run(self.PASSAGE, [None, " "]))

    def test_words_written_or_heard_another_way_are_not_skipped(self):
        for passage, heard in (
                ("Tune to 144 to 148 megahertz at 5 watts.", "Tune to 144-148 MHz at 5 W."),
                ("Ask Tor-Vell about the Q S O.", "Ask Torvel about the QSO."),
                ("Oh, well, the harbour or the ferry.", "Well, the harbour, the ferry."),
                ("He met Sinedra Valcourt there.", "He met Cynedra Valkor there."),
                ("The quick brown fox ran home.", "The large grey dog ran home.")):
            with self.subTest(heard=heard):
                self.assertIsNone(skipped_run(passage, [heard]))


def best_effort(expected, heard, second=None, **metadata):
    failed = {"passed": False, "reasons": ["text_mismatch"], "expected_text": expected, "transcript": heard,
              "corroboration": {"transcript": second}}
    return {"attempt": 1, "audio_sha256": "a" * 64, "audio_file": "take.wav", "request": {"kind": "speech"},
            "engine_metadata": {"exhaustion_selection": {}, **metadata},
            "report": {"passed": True, "reasons": [], "expected_text": expected, "transcript": heard,
                       "text_confirmation_method": "llm_exhaustion_selection", "original_failed_report": failed}}


class GateTests(unittest.TestCase):
    PASSAGE = "Answer: 300,000,000 meters."

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name) / "render-work"

    def accept(self, name, record):
        folder = self.work / "clips" / (name * 64)
        folder.mkdir(parents=True)
        write_json(folder / "accepted.json", {**record, "audio_sha256": name * 64})
        write_json(folder / "exhaustion-selection.json", {"audit": {}})
        return folder

    def test_a_best_effort_take_with_a_wrong_number_or_no_label_is_refused(self):
        folder = self.work / "clips" / ("c" * 64)
        self.assertIn("300000000 heard as 300000", refusal(best_effort(self.PASSAGE, "Answer 300,000 meters."), folder))
        self.assertIn('"Answer"', refusal(best_effort(self.PASSAGE, "300,000,000 meters."), folder))
        self.assertIsNone(refusal(best_effort(self.PASSAGE, "300,000 metres.", "Answer 300 million metres."), folder))
        self.assertIsNone(refusal(best_effort(self.PASSAGE, "300 meters.", manual_selection={}), folder))
        skipped = best_effort("Note: The blue lantern is out.", "Note is out.", "Note. Is out.")
        self.assertIn('skips the words "the blue lantern"', refusal(skipped, folder))
        # Ordinary verification compared every word itself.
        ordinary = best_effort(self.PASSAGE, "300,000,000 meters.")
        ordinary["engine_metadata"] = {}
        ordinary["report"] = {"passed": True, "expected_text": self.PASSAGE, "transcript": "300,000,000 meters."}
        self.assertIsNone(unsaid(ordinary))

    def test_only_wrong_best_effort_takes_in_use_are_rendered_again(self):
        wrong = self.accept("a", best_effort(self.PASSAGE, "Answer 300,000 meters."))
        kept = [self.accept("b", best_effort(self.PASSAGE, "Answer 300 million metres.")),
                self.accept("c", best_effort(self.PASSAGE, "300 meters.", manual_selection={})),
                self.accept("d", best_effort(self.PASSAGE, "300 meters."))]
        write_json(self.work / "take-feedback.json", {"format": "audiobook-take-feedback", "version": 1, "takes": {
            "x:1": {"request_hash": "d" * 64, "attempt": 1, "verdict": "good", "audio_sha256": "d" * 64}}})
        self.assertEqual(retire_unsaid(self.work), [wrong])
        self.assertFalse((wrong / "accepted.json").exists())
        self.assertFalse((wrong / "exhaustion-selection.json").exists())
        evidence = read_json(next(wrong.glob("unsaid-*.json")))
        self.assertEqual(len(evidence["retired"]), 2)
        self.assertTrue(all((folder / "accepted.json").exists() for folder in kept))
        self.assertEqual(retire_unsaid(self.work), [])

    def test_takes_an_older_sweep_passed_are_read_again(self):
        skipped = self.accept("a", best_effort("Note: The blue lantern is out.", "Note is out."))
        write_json(self.work / "unsaid-sweep.json", {"version": 1, "checked_through": 4102444800})
        self.assertEqual(retire_unsaid(self.work), [skipped])


class ChooserTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.request = candidates.speech_request(candidates.reference(), "Answer: 300,000,000 meters.")

    def take(self, number, heard, expected="Answer: 300,000,000 meters."):
        candidates.ExhaustionCandidatesTests.candidate(self, number, transcript=heard)
        path = self.directory / f"attempt-{number:03d}.json"
        record = read_json(path)
        record["report"]["expected_text"] = expected
        write_json(path, record)

    def test_the_chooser_is_only_offered_takes_with_the_right_number_and_label(self):
        self.take(1, "Answer 300,000 meters.")
        self.take(2, "300,000,000 meters.")
        self.take(3, "Answer 300 million leaders.")
        client = ChooserClient()
        _, record = select_retained(self.directory, self.request, client)
        self.assertEqual(len(client.calls[0]["candidates"]), 1)
        self.assertEqual(record["attempt"], 3)

    def test_nothing_is_published_when_every_take_is_wrong(self):
        self.take(1, "Answer 300,000 meters.")
        self.take(2, "300,000,000 meters.")
        client = ChooserClient()
        with self.assertRaisesRegex(NoUsableTake, "leaves out the opening.*says a number wrong"):
            select_retained(self.directory, self.request, client)
        self.assertEqual(client.calls, [])

    def test_a_take_that_skips_words_is_never_offered(self):
        text = "Note: The blue lantern is out."
        self.request = candidates.speech_request(candidates.reference(), text)
        self.take(1, "Note is out.", text)
        client = ChooserClient()
        with self.assertRaisesRegex(NoUsableTake, "skips the words"):
            select_retained(self.directory, self.request, client)
        self.assertEqual(client.calls, [])
        # A take set aside for its tone may say every word, so it is tried next.
        from unittest import mock
        from epub_tts_narrator.renderer import clip_recovery
        with mock.patch("epub_tts_narrator.renderer.steady_tone.filtered_fallback", return_value="filtered") as fallback:
            self.assertEqual(clip_recovery.select_or_filter(
                self.directory, self.request, client, None, text, None, {}, notify=lambda _: None), "filtered")
        fallback.assert_called_once()
        self.take(2, "Note the blew lantern is out.", text)
        self.assertEqual(select_retained(self.directory, self.request, client)[1]["attempt"], 2)


class VerificationTests(unittest.TestCase):
    PASSAGE = "Example: 1 microfarad equals 0.000001 farads."

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.audio = Path(temporary.name) / "numbers-fixture-take.wav"
        consensus.ReferenceConsensusTests.write_audio(self)

    def check(self, primary, secondary):
        verifier = ReferenceTextJudgingVerifier(
            consensus.IndependentVerifier(primary=primary, secondary=secondary), jev.Judge("equivalent"))
        return validate_audio(self.audio, self.PASSAGE, verifier, {"max_close_mismatch_fraction": 0.25})

    def test_oh_is_a_zero_inside_codes_years_and_digits(self):
        for passage, transcript in (("Question T 6 C 0 7", "Question T six C O seven"), ("T 6 C 0 2", "T6CO2"),
                                    ("WA 98109", "Washington nine eight one oh nine"), ("in 1905", "in nineteen oh five"),
                                    ("28.300 megahertz", "twenty eight point three hundred megahertz")):
            self.assertTrue(says_numbers(passage, transcript), (passage, transcript))
        for passage, transcript in (("WA 98109", "Washington nine eight one nine"), ("WA 9819", "Washington nine eight one oh nine"),
                                    ("T 6 C 0 7", "T six C O eight"), ("28.300 megahertz", "twenty eight point three megahertz"),
                                    ("I have 1. 5 came", "I have one. Oh, six came")):
            self.assertFalse(says_numbers(passage, transcript), (passage, transcript))

    def test_a_hyphen_between_a_letter_and_a_digit_is_no_minus_sign(self):
        for passage, transcript in (("figure T-2?", "figure T two?"), ("figure T-2?", "figure T2"),
                                    ("RG-59 slash RG-6 \u2014 The TV stuff.", "RG59 slash RG6, the TV stuff.")):
            self.assertIsNotNone(number_equivalence(passage, transcript), (passage, transcript))
        for passage, transcript in (("figure T-2?", "figure T minus two?"), ("figure T-2?", "figure T three?"),
                                    ("it was -2 degrees", "it was two degrees"), ("RG-59", "RG 58")):
            self.assertIsNone(number_equivalence(passage, transcript), (passage, transcript))

    def test_a_year_said_in_two_halves_is_the_year(self):
        for passage, transcript in (("London, 1826", "London, eighteen twenty six."), ("In 1905 he", "in nineteen oh five he")):
            self.assertIsNotNone(number_equivalence(passage, transcript), (passage, transcript))
        for passage, transcript in (("London, 1826", "London, eighteen twenty seven."), ("1826", "180 26"), ("1806", "180 6")):
            self.assertIsNone(number_equivalence(passage, transcript), (passage, transcript))

    def test_no_judge_or_second_recognizer_excuses_another_number(self):
        report = self.check("Example 1 microfarad equals 0.0000001 farads.", "Example 1 microfarad equals 0.000001 farads.")
        self.assertEqual(report["reasons"], ["text_mismatch"])
        self.assertEqual(report["corroboration"]["decision"], "different_number_heard")
        # Both transcripts are kept: a best-effort choice may still use this take.
        self.assertIsNone(unsaid({"report": report}))

    def test_the_right_number_written_in_words_passes(self):
        report = self.check("Example one micro farad equals zero point zero zero zero zero zero one farads.", "")
        self.assertTrue(report["passed"], report)

    def test_only_passages_with_a_number_have_another_validation_key(self):
        from unittest.mock import patch
        verifier = consensus.PrimaryVerifier()
        for text, changes in ((self.PASSAGE, True), ("Nobody said a thing.", False)):
            before = validation_key(text, verifier, {}, purpose="speech")
            with patch("epub_tts_narrator.renderer.spoken_numbers.VERSION", 99):
                self.assertEqual(validation_key(text, verifier, {}, purpose="speech") != before, changes)


if __name__ == "__main__":
    unittest.main()
