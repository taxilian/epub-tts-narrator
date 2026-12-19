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

    def test_a_persons_space_is_kept_by_every_rerun_and_none_keeps_the_voices_own_sound(self):
        from epub_tts_narrator.line_spaces import set_space
        doc = document("Mara's voice echoed down the stone corridor, “Hello?”")
        line = doc["segments"][1]
        kept_apart = set_space(doc, line["id"], "none")
        self.assertEqual(kept_apart["segments"][1]["voice_space"], {"space": "none", "basis": "user", "evidence": []})
        self.assertEqual(validate_document(kept_apart), [])
        self.assertEqual(with_spaces(kept_apart), (None, 0, 0), "the text's hall never replaces a person's choice")
        vast = set_space(doc, line["id"], "vast")
        self.assertEqual(with_spaces(vast), (None, 0, 0))
        given_back = set_space(kept_apart, line["id"], None)
        self.assertEqual(given_back["segments"][1]["voice_space"]["space"], "hall")
        self.assertNotIn("basis", given_back["segments"][1]["voice_space"])
        doc["segments"][1]["voice_space"] = {"space": "none", "basis": "analysis", "evidence": [
            {"block_id": "b1", "quote": "Mara"}]}
        self.assertTrue(any("voice_space.space" in error for error in validate_document(doc)),
                        "only a person says a line has no space")
        with self.assertRaises(ValueError):
            set_space(doc, doc["segments"][0]["id"], "hall")

    def test_the_plan_leaves_a_line_a_person_kept_out_of_any_space_in_its_voices_own_sound(self):
        from test_renderer_voice_sound import VoiceSoundRenderTests
        from copy import deepcopy
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
        case = VoiceSoundRenderTests("test_a_space_the_text_gives_a_line_recomposes_its_chapter_from_the_same_takes")
        case.setUp()
        self.addCleanup(case.doCleanups)
        line = case.document["segments"][2]
        for space, expected in (("none", None), ("hall", "hall")):
            revised = deepcopy(case.document)
            revised["segments"][2]["voice_space"] = {"space": space, "basis": "user", "evidence": []}
            export_bundle(revised, case.root / f"{space}-bundle")
            chapter = make_plan(load_bundle(case.root / f"{space}-bundle"), case.config)["chapters"][0]
            self.assertEqual(chapter.get("line_spaces", {}).get(line["id"]), expected)


if __name__ == "__main__":
    unittest.main()
