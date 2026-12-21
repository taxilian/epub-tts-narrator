"""Rerunning analyze reviews every spoken line's direction and replaces only the wrong ones."""

from copy import deepcopy
import contextlib
import io
import json
from threading import Lock
import unittest

from epub_tts_narrator import direction_review
from epub_tts_narrator.config import DEFAULTS
from test_attribution_verification_cli import AttributionCLIHarness


class Reviewer:
    """Corrects the direction of the lines in ``fixes`` (spoken text → new direction)."""

    def __init__(self, fixes=None):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.fixes, self.calls, self.lock = dict(fixes or {}), [], Lock()

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        if payload["mode"] != "direction_review":
            raise AssertionError(f"Unexpected request mode: {payload['mode']}")
        rows = []
        for line in payload["text"].splitlines():
            for text, direction in self.fixes.items():
                if text in line:
                    qid = line.split("‹", 1)[1].split(" ", 1)[0]
                    rows.append([qid, direction])
        return {"q": rows}


class DirectionReviewTests(AttributionCLIHarness):
    def review(self, client):
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            published = direction_review.review_book_directions(self.book, config, lambda settings: client,
                                                                lambda message: None)
        return published, output.getvalue()

    def directions(self):
        analysis = json.loads((self.book / "analysis.json").read_text(encoding="utf-8"))
        return {row["text"]: row["delivery"]["direction"] for row in analysis["segments"] if row["kind"] == "dialogue"}

    def directed(self, document):
        for row in document["segments"]:
            if row["kind"] == "dialogue":
                row["delivery"] = {"direction": "furious, shouting", "evidence": []}

    def test_only_a_wrong_direction_is_replaced_and_the_book_is_not_reviewed_twice(self):
        self.make_book(risk=False, prepare=self.directed)
        client = Reviewer({"Hello": "soft, friendly"})
        published, output = self.review(client)
        self.assertTrue(published, output)
        self.assertEqual(self.directions(), {"“Hello.”": "soft, friendly", "They left.": "furious, shouting"})
        self.assertIn("1 corrected", output)
        # The reviewer saw each line's current direction.
        self.assertEqual(sorted(client.calls[0]["d"].values()), ["furious, shouting", "furious, shouting"])

        again = Reviewer({"Hello": "different again"})
        published, output = self.review(again)
        self.assertFalse(published)
        self.assertEqual(again.calls, [])
        self.assertIn("already reviewed", output)

    def test_an_ordinary_line_loses_a_direction_it_does_not_need(self):
        self.make_book(risk=False, prepare=self.directed)
        published, output = self.review(Reviewer({"Hello": ""}))
        self.assertTrue(published, output)
        self.assertEqual(self.directions(), {"“Hello.”": "", "They left.": "furious, shouting"})
        self.assertIn("1 corrected", output)

    def test_the_rule_asks_for_a_feeling_only_and_lets_the_review_clear_one(self):
        from epub_tts_narrator.narrator_prompts import DIRECTIONS, MARKUP, _DELIVERY
        from epub_tts_narrator.rerun_review_prompts import DIRECTION_CHECK
        self.assertIn('or "" when the line needs none', _DELIVERY)
        self.assertNotIn("Give one for every spoken line", _DELIVERY)
        for prompt in (MARKUP, DIRECTIONS, DIRECTION_CHECK):
            self.assertIn(_DELIVERY, prompt)
        self.assertIn('directs an ordinary line that needs none (correct it to "")', DIRECTION_CHECK)

    def test_the_rule_names_emotions_only_never_an_attitude_or_manner(self):
        from epub_tts_narrator import direction_policy
        from epub_tts_narrator.narrator_prompts import _CHANGE, _DELIVERY, _READ
        from epub_tts_narrator.rerun_review_prompts import DIRECTION_CHECK
        self.assertGreaterEqual(direction_policy.VERSION, 3)  # books directed under the attitude rule are directed again
        self.assertIn("A direction names only what the speaker feels", _DELIVERY)
        never = _DELIVERY[_DELIVERY.index("Never a manner"):]
        for word in ("teasing", "wry", "emphatic", "mocking", "smug"):
            self.assertIn(f'"{word}"', never)
        self.assertNotIn("an attitude that colours the voice", _DELIVERY)
        self.assertIn("the emotion of the rest", _CHANGE)
        self.assertIn("never a manner", _READ)
        self.assertIn("names a manner, intent or attitude instead of an emotion", DIRECTION_CHECK)

    def test_a_typed_direction_is_never_sent_or_changed(self):
        def typed(document):
            self.directed(document)
            for row in document["segments"]:
                if row["kind"] == "dialogue":
                    row["delivery"]["basis"] = "user"
        self.make_book(risk=False, prepare=typed)
        client = Reviewer({"Hello": "soft, friendly", "They left": "flat"})
        self.review(client)
        self.assertEqual(client.calls, [])
        self.assertEqual(set(self.directions().values()), {"furious, shouting"})

    def test_a_changed_paragraph_is_reviewed_again(self):
        self.make_book(risk=False, prepare=self.directed)
        self.review(Reviewer())
        document = json.loads((self.book / "analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(direction_review.unreviewed_blocks(document), [])
        row = next(row for row in document["segments"] if row["text"] == "They left.")
        row["delivery"]["direction"] = "something new"
        self.assertEqual(direction_review.unreviewed_blocks(document), [row["block_id"]])


if __name__ == "__main__":
    unittest.main()
