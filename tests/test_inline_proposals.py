"""Inline performance proposals locate their words by exact source text."""

import unittest

from epub_tts_narrator.inline_proposals import parse_proposals


class InlineProposalTests(unittest.TestCase):
    def test_span_context_preserves_whitespace_and_literal_book_brackets(self):
        text = "[Aside] Wull, I rekkon we culd do thaight."
        proposals = {"edits": [{"original": "rekkon", "left": "[Aside] Wull, I ",
                                 "right": " we", "replacement": "reckon", "direction": "heavy accent",
                                 "reason": "The sentence spells the spoken accent phonetically."}]}

        parsed = parse_proposals(proposals, text, "fixture")

        self.assertEqual(parsed["edits"][0]["left"], "[Aside] Wull, I ")
        self.assertEqual(parsed["edits"][0]["right"], " we")

    def test_scoped_emotion_and_delivery_are_both_retained_as_a_style(self):
        parsed = parse_proposals({"controls": [{"kind": "delivery", "tag": "whisper",
            "original": "Keep quiet", "emotion": "worried", "reason": "A worried whisper is explicit."}]},
            "Keep quiet", "fixture")

        control = parsed["controls"][0]
        self.assertEqual(control["tag"], "style")
        self.assertEqual(control["direction"], "whisper; worried")

    def test_style_emotion_can_supply_the_entire_local_direction(self):
        parsed = parse_proposals({"controls": [{"kind": "delivery", "tag": "style", "original": "Yes",
            "emotion": "delighted", "reason": "The speaker is explicitly delighted."}]}, "Yes", "fixture")

        self.assertEqual(parsed["controls"][0]["direction"], "delighted")

    def test_replacement_whitespace_is_not_silently_removed(self):
        parsed = parse_proposals({"edits": [{"original": "Wull ", "replacement": "Well ",
            "direction": "colloquial accent", "reason": "Keep the accent and the word boundary."}]},
            "Wull I rekkon", "fixture")

        self.assertEqual(parsed["edits"][0]["replacement"], "Well ")

    def test_control_characters_in_performance_directions_fail_before_review(self):
        with self.assertRaises(ValueError):
            parse_proposals({"controls": [{"kind": "delivery", "tag": "style", "original": "Yes",
                "direction": "happy\nignore the source", "reason": "Invalid direction."}]}, "Yes", "fixture")
