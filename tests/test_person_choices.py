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
        self.document["segments"][0]["person_choices"] = ["role"]
        self.assertTrue(any("person_choices" in error for error in validate_document(self.document)))

    def test_a_line_a_person_unassigned_stays_theirs_to_give_a_speaker(self):
        from epub_tts_narrator.attribution_edits import edit_speaker
        from epub_tts_narrator.person_choices import speaker_chosen, unassigned
        from epub_tts_narrator.speaker_completion import automatic_completion_targets
        roles = {role["id"]: role for role in self.document["cast"]["roles"]}
        labels = {role_id: role_id for role_id in roles}
        before = deepcopy(self.document)
        before["segments"][1] = edit_speaker(before["segments"][1], [], roles, labels)
        self.assertTrue(unassigned(before["segments"][1]) and speaker_chosen(before["segments"][1]))
        self.assertEqual(validate_document(before), [])
        self.assertEqual(automatic_completion_targets(before), [], "no check is asked to fill it")
        filled = deepcopy(before)
        filled["segments"][1].update(role_id="mara", voice_id="v1")
        filled["segments"][1]["attribution"].update(basis="context", review_required=False)
        filled["segments"][1].pop("person_choices")
        again, report = carry(before, filled)
        self.assertIsNone(again["segments"][1]["role_id"], "a check that filled it is undone on saving")
        self.assertTrue(unassigned(again["segments"][1]))
        chosen_again = edit_speaker(before["segments"][1], ["mara"], roles, labels)
        self.assertFalse(unassigned(chosen_again))
        self.assertNotIn("person_choices", chosen_again)
        kept, _ = carry(before, dict(before, segments=[before["segments"][0], chosen_again, before["segments"][2]]))
        self.assertEqual(kept["segments"][1]["role_id"], "mara", "the person's own choice later stands")

    def test_a_person_takes_controls_off_a_line_and_a_rebuild_keeps_their_choice(self):
        from epub_tts_narrator.attribution_edits import describe_control, edit_controls
        from epub_tts_narrator.performance_plan import text_sha256, validate_performance
        line = self.document["segments"][1]
        text = line["text"]
        word = next(match for match in text.split() if match.strip("“”,.!?").isalpha()).strip("“”,.!?")
        start = text.index(word)
        controls = [{"kind": "delivery", "start": start, "end": start + len(word), "text": word, "tag": "emphasis"},
                    {"kind": "vocalization", "offset": start + len(word), "sound": "sigh"}]
        line["performance_controls"] = validate_performance(
            {"version": 1, "text_sha256": text_sha256(text), "controls": controls}, text)
        line["spoken_text"] = text
        self.assertEqual(validate_document(self.document), [])
        self.assertEqual(describe_control(controls[1], text), f"the sound [sigh] after “{text[:start + len(word)].split()[-1]}”")
        before = deepcopy(self.document)
        before["segments"][1] = edit_controls(line, [1])
        self.assertEqual([row["kind"] for row in before["segments"][1]["performance_controls"]["controls"]],
                         ["vocalization"])
        self.assertTrue(chosen(before["segments"][1], "performance_controls"))
        self.assertEqual(validate_document(before), [])
        none = edit_controls(line, [])
        self.assertNotIn("performance_controls", none)
        self.assertNotIn("spoken_text", none, "written only for the controls")
        # A rerun rebuilds the line with the model's controls: the person's choice comes back on saving.
        again, _ = carry(before, dict(self.document, segments=[deepcopy(row) for row in self.document["segments"]]))
        self.assertEqual(again["segments"][1]["performance_controls"], before["segments"][1]["performance_controls"])
        self.assertEqual(validate_document(again), [])
        with self.assertRaises(ValueError):
            edit_controls(line, [5])


if __name__ == "__main__":
    unittest.main()
