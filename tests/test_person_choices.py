"""A person's choices for a line survive every rerun that rebuilds it (person_choices)."""

from copy import deepcopy
import unittest

from epub_tts_narrator.attribution_edits import edit_direction, edit_murmur
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.person_choices import carry, chosen, describe, mark
from test_contracts import valid_document


def rebuilt(document):
    """``document`` as a rerun that read its first paragraph again would give it: same lines, no choices."""
    result = deepcopy(document)
    for row in result["segments"]:
        row["delivery"] = {"direction": "", "evidence": []}
        for field in ("overlap", "voice_space", "person_choices", "murmur"):
            row.pop(field, None)
    return result


class PersonChoiceTests(unittest.TestCase):
    def setUp(self):
        self.document = valid_document()
        line = self.document["segments"][1]
        self.document["segments"][1] = edit_direction(line, "Barely above a whisper")
        self.document["segments"][1]["voice_space"] = {"space": "none", "basis": "user", "evidence": []}
        self.document["segments"][0] = mark(self.document["segments"][0], "murmur")  # a murmur a person removed

    def test_a_rebuilt_line_gets_back_every_choice_a_person_made_for_it(self):
        self.assertEqual(validate_document(self.document), [])
        again, report = carry(self.document, rebuilt(self.document))
        self.assertEqual(report, {"restored": 3, "lost": []})
        line = again["segments"][1]
        self.assertEqual(line["delivery"]["direction"], "Barely above a whisper")
        self.assertEqual(line["voice_space"]["space"], "none")
        self.assertTrue(chosen(again["segments"][0], "murmur"), "a removal stays the person's")
        self.assertNotIn("murmur", again["segments"][0])
        self.assertEqual(validate_document(again), [])
        self.assertEqual(describe(report), ["Kept 3 choice(s) you made in review-ui on lines this change rebuilt."])

    def test_a_newer_choice_is_kept_and_a_line_rebuilt_in_another_shape_is_reported(self):
        newer = rebuilt(self.document)
        newer["segments"][1] = edit_direction(newer["segments"][1], "Loudly")
        again, report = carry(self.document, newer)
        self.assertEqual(again["segments"][1]["delivery"]["direction"], "Loudly")
        reshaped = rebuilt(self.document)
        reshaped["segments"][0]["end"] -= 1
        reshaped["segments"][1]["start"] -= 1
        again, report = carry(self.document, reshaped)
        self.assertEqual(report["lost"], ["b1", "b1"])
        self.assertIn("paragraphs b1", describe(report)[-1])

    def test_a_person_removing_a_murmur_is_remembered_by_the_shared_edit(self):
        row = dict(deepcopy(self.document["segments"][0]), murmur={"group": "c1", "until": "s3", "basis": "explicit"})
        removed = edit_murmur(row, remove=True)
        self.assertNotIn("murmur", removed)
        self.assertTrue(chosen(removed, "murmur"))

    def test_the_contract_takes_only_known_choice_names(self):
        self.document["segments"][0]["person_choices"] = ["speaker"]
        self.assertTrue(any("person_choices" in error for error in validate_document(self.document)))


if __name__ == "__main__":
    unittest.main()
