"""A spoken line is heard in a space only where the narration says its voice rings there (line_spaces)."""

import unittest

from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.line_spaces import spaces, with_spaces
from test_contracts import valid_document


def document(first):
    """The contract fixture with its first paragraph replaced: narration, then Mara's line."""
    doc = valid_document()
    quote_start = first.index("“")
    doc["source"]["blocks"][0]["text"] = first
    doc["segments"][0].update(end=quote_start, text=first[:quote_start])
    doc["segments"][1].update(start=quote_start, end=len(first), text=first[quote_start:])
    doc["segments"][1]["id"] = f"b1:{quote_start}:{len(first)}"
    doc["cast"]["voices"][1]["traits"] = []
    doc["cast"]["voices"][1]["description"] = "Female, light and distinct."
    return doc


class LineSpaceTests(unittest.TestCase):
    def test_the_line_whose_voice_the_text_says_echoes_gets_that_space_with_its_quote(self):
        doc = document("Mara's voice echoed down the stone corridor, “Hello?”")
        line = doc["segments"][1]
        self.assertEqual(spaces(doc), {line["id"]: {"space": "hall", "evidence": [
            {"block_id": "b1", "quote": "Mara's voice echoed down the stone corridor,"}]}})
        revised, added, removed = with_spaces(doc)
        self.assertEqual((added, removed), (1, 0))
        self.assertEqual(revised["segments"][1]["voice_space"]["space"], "hall")
        self.assertNotIn("voice_space", revised["segments"][0], "narration is never put in a space")
        self.assertEqual(validate_document(revised), [])
        self.assertNotIn("voice_space", doc["segments"][1], "the saved book is not changed in place")
        self.assertEqual(with_spaces(revised), (None, 0, 0), "a rerun with the same text changes nothing")

    def test_a_space_the_text_no_longer_gives_is_taken_away_and_ordinary_lines_get_none(self):
        doc = document("Mara said softly, “Hello.”")
        self.assertEqual(spaces(doc), {})
        self.assertEqual(with_spaces(doc), (None, 0, 0))
        doc["segments"][1]["voice_space"] = {"space": "vast", "evidence": [{"block_id": "b1", "quote": "softly"}]}
        revised, added, removed = with_spaces(doc)
        self.assertEqual((added, removed), (0, 1))
        self.assertNotIn("voice_space", revised["segments"][1])

    def test_the_contract_takes_a_known_space_with_evidence_on_dialogue_only(self):
        doc = document("Mara said softly, “Hello.”")
        doc["segments"][1]["voice_space"] = {"space": "hall", "evidence": [{"block_id": "b1", "quote": "softly"}]}
        self.assertEqual(validate_document(doc), [])
        doc["segments"][1]["voice_space"]["space"] = "garage"
        self.assertTrue(any("voice_space.space" in error for error in validate_document(doc)))
        doc["segments"][1]["voice_space"] = {"space": "hall", "evidence": []}
        self.assertTrue(any("voice_space.evidence" in error for error in validate_document(doc)))
        doc["segments"][1].pop("voice_space")
        doc["segments"][0]["voice_space"] = {"space": "hall", "evidence": [{"block_id": "b1", "quote": "softly"}]}
        self.assertTrue(any("applies only to dialogue segments" in error for error in validate_document(doc)))


if __name__ == "__main__":
    unittest.main()
