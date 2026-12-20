"""The analysis model judges nonexact transcripts by default, in JEV's place, with JEV's own question."""

import json
import unittest
from unittest.mock import patch

from epub_tts_narrator.jev import QUESTIONS, SKIPPED_WORD_QUESTIONS
from epub_tts_narrator.renderer.quality import _judge_reference, validation_key
from epub_tts_narrator.renderer.transcript_judge import AnalysisTranscriptJudge, model_label, question_prompt
from epub_tts_narrator.renderer.verification import ReferenceTextJudgingVerifier, create_verifier
from test_renderer_jev_verification import ALTERNATE, SCRIPT, SPLIT
from test_renderer_reference_consensus import PrimaryVerifier
from test_renderer_verification_factory import fake_primary

PROVIDER = {"model": "vendor/text-model", "base_url": "https://analysis.invalid/v1", "api_key": "PRIVATE-ANALYSIS-KEY"}


class Answers:
    """The analysis model: answers each request from ``answer(system, payload)``, recording every one."""

    def __init__(self, answer):
        self.answer, self.requests = answer, []

    def complete(self, system, payload):
        self.requests.append((system, payload))
        return self.answer(system, payload)


def judged(answers, *, secondary=ALTERNATE):
    judge = AnalysisTranscriptJudge(PROVIDER)
    judge._client._client = answers
    verifier = ReferenceTextJudgingVerifier(PrimaryVerifier(SPLIT), judge)
    report = {"expected_text": SCRIPT, "transcript": SPLIT, "purpose": "speech"}
    report["passed"] = _judge_reference(verifier, report, secondary)
    return judge, report


class AnalysisTranscriptJudgeTests(unittest.TestCase):
    def test_the_analysis_model_is_the_default_judge_and_construction_asks_nothing(self):
        settings = {"model": "/local/whisper", "language": "en"}
        with patch("epub_tts_narrator.renderer.verification.MlxWhisperVerifier", side_effect=lambda *a, **kw: fake_primary()), \
                patch("epub_tts_narrator.provider.OpenAICompatibleClient.complete",
                      side_effect=AssertionError("construction makes no request")):
            verifier = create_verifier(settings, {"enabled": True, "api_key": "PRIVATE-JEV-KEY"}, PROVIDER)
            chosen = create_verifier(dict(settings, text_judge="jev"), {"enabled": True, "api_key": "PRIVATE-JEV-KEY"},
                                     PROVIDER)
            none = create_verifier(dict(settings, text_judge="off"), {"enabled": True, "api_key": "PRIVATE-JEV-KEY"},
                                   PROVIDER)
        self.assertIsInstance(verifier.judge, AnalysisTranscriptJudge)
        identity = verifier.reference_judge_identity
        self.assertEqual((identity["provider"], identity["model"]), ("analysis", "vendor-text-model"))
        self.assertNotIn("PRIVATE", json.dumps(identity))
        self.assertEqual(type(chosen.judge).__name__, "JevTranscriptJudge")
        self.assertIsNone(getattr(none, "judge", None))
        # Its requests run on the review lane, like JEV's, never holding the recognizer.
        from epub_tts_narrator.renderer.pool import _text_review_method
        self.assertTrue(_text_review_method("judge_reference", verifier.judge_reference))
        self.assertTrue(_text_review_method("judge_skipped_word", verifier.judge_skipped_word))
        # Another judge is another validation policy: rejected takes are checked again on their saved audio.
        self.assertNotEqual(validation_key(SCRIPT, verifier, purpose="speech"),
                            validation_key(SCRIPT, chosen, purpose="speech"))

    def test_a_pass_accepts_the_take_with_a_complete_judge_record(self):
        answers = Answers(lambda system, payload: {"pass": True})
        judge, report = judged(answers)
        self.assertTrue(report["passed"], report)
        record = report["text_judge"]
        self.assertEqual((record["decision"], record["model"]), ("equivalent", "vendor-text-model"))
        self.assertEqual({row["recognized_passage"] for row in record["comparisons"]}, {SPLIT, ALTERNATE})
        system, payload = answers.requests[0]
        self.assertEqual(system, question_prompt(QUESTIONS["roughly_same"]))
        self.assertEqual(payload, {"requested_passage": SCRIPT, "recognized_passage": SPLIT})

    def test_a_fail_a_wrong_answer_or_no_answer_never_accepts(self):
        def broken(system, payload):
            raise OSError("PRIVATE connection detail")
        for name, answer in (("fail", lambda system, payload: {"pass": False}),
                             ("unreadable", lambda system, payload: {"verdict": "yes"}),
                             ("no answer", broken)):
            with self.subTest(name):
                answers = Answers(answer)
                _, report = judged(answers, secondary=None)
                self.assertFalse(report["passed"], report)
                self.assertNotIn("PRIVATE", json.dumps(report))
                if name == "unreadable":
                    self.assertEqual(len(answers.requests), 3, "an unreadable answer is asked again, then given up")

    def test_no_answer_keeps_why_in_words_without_any_private_detail(self):
        from epub_tts_narrator.provider import ProviderError

        def limited(system, payload):
            raise ProviderError("PRIVATE body of the refusal", status_code=429, code="rate_limit_exceeded")
        _, report = judged(Answers(limited), secondary=None)
        self.assertFalse(report["passed"], report)
        record = report["text_judge"]
        self.assertEqual(record["decision"], "unavailable")
        self.assertIn("The analysis model did not answer (", record["error"])
        self.assertIn("HTTP 429", record["error"])
        self.assertNotIn("PRIVATE", json.dumps(report))

    def test_the_skipped_word_question_goes_to_the_analysis_model_too(self):
        answers = Answers(lambda system, payload: {"pass": True})
        judge = AnalysisTranscriptJudge(PROVIDER)
        judge._client._client = answers
        record = judge.judge_skipped_word("when it he got to work", "when he got to work", "it", "when [it] he got")
        self.assertEqual(record["decision"], "source_error")
        self.assertEqual(answers.requests[0][0], question_prompt(SKIPPED_WORD_QUESTIONS["source_error"]))

    def test_model_names_are_kept_in_the_record_form(self):
        self.assertEqual(model_label("deepseek-v4.1-flash"), "deepseek-v4.1-flash")
        self.assertEqual(model_label("org/model:latest"), "org-model-latest")


if __name__ == "__main__":
    unittest.main()
