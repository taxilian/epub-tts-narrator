"""A changed voice a person's notes ask for goes to the lines it fits on ``analyze BOOK`` (``voice_changes``)."""

import contextlib
from copy import deepcopy
import io
from pathlib import Path
import re
import tempfile
import unittest

from epub_tts_narrator.analysis_directory import (_completed_directory, continuation_registry, fresh_registry,
                                                  publish_directory)
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.config import DEFAULTS
from epub_tts_narrator.series import link_analysis
from epub_tts_narrator.series_notes import STEP_TOPICS
from epub_tts_narrator.voice_changes import review_voice_changes, validate_voice_changes
from test_character_merge import build

BOOK = [
    [("Isa smiled. ", None), ("“Good morning,”", "isa")],
    [("Isa tucked her hair under the cap and pitched her voice low, a boy now. ", None), ("“Fetch the horses,”", "isa")],
    [("The groom nodded. ", None), ("“Aye, lad,”", "groom")],
    [("“And be quick,”", "isa")],
    [("Back in her room Isa let her own voice return. ", None), ("“At last,”", "isa")],
    [("“Together!” ", ("isa", "groom")), ("they cried.", None)],
]
NOTES = "When Isa is pretending to be a boy she should use a derived voice that is pitched lower"


class Client:
    """Names Isa's disguise and answers "c" for her lines in paragraphs 2 to 4, quoting paragraph 2."""

    def __init__(self, disguised=(2, 3, 4)):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.disguised, self.calls = set(disguised), []

    def complete(self, system, payload):
        self.calls.append(deepcopy(payload))
        if payload["mode"] == "voice_change_nominate":
            isa = next(line.split("|")[0] for line in payload["cast"] if line.split("|")[1] == "Isa")
            return {"r": [[isa, "condition", "pitched lower, like a boy", "while she pretends to be a boy", ""]]}
        if payload["mode"] == "voice_change_check":
            rows = []
            for line in payload["text"].splitlines():
                number, _, text = line.partition("|")
                for qid in re.findall(r"⟦(q\d+)⟧", text):
                    rows.append([qid, "c", 2, "pitched her voice low"] if int(number) in self.disguised else [qid, "n"])
            return {"r": rows}
        raise AssertionError(f"Unexpected request mode: {payload['mode']}")


def config():
    return {"analysis": deepcopy(DEFAULTS["analysis"]),
            "provider": {"model": "test-model", "base_url": "https://example.invalid"}}


class VoiceChangeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve() / "book"
        document = build("disguise-book", "The Cap", [("isa", "Isa", ()), ("groom", "The groom", ())], BOOK)
        publish_directory(link_analysis(document, fresh_registry(self.path)), fresh_registry(self.path), self.path,
                          export_bundle)

    def review(self, client, notes=NOTES):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            changed = review_voice_changes(self.path, config(), lambda settings: client, lambda message: None,
                                           notes=notes)
        return changed, output.getvalue()

    def voices(self, document):
        roles = {role["id"]: role for role in document["cast"]["roles"]}
        return {segment["block_id"]: roles[segment["role_id"]]["voice_id"] for segment in document["segments"]
                if segment["kind"] == "dialogue" and segment.get("role_id")}

    def test_the_lines_in_the_disguise_take_a_voice_changed_from_her_own(self):
        self.assertEqual(STEP_TOPICS["voice-changes"], ("voices",), "notes on how characters sound ask for it")
        changed, output = self.review(Client())
        self.assertTrue(changed, output)
        document, _, _ = _completed_directory(self.path)
        isa = next(row for row in document["cast"]["characters"] if row["name"] == "Isa")
        groom = next(row for row in document["cast"]["characters"] if row["name"] == "The groom")
        voices = self.voices(document)
        self.assertEqual((voices["b1"], voices["b5"]), (isa["voice_id"], isa["voice_id"]), "her own voice")
        self.assertEqual(voices["b3"], groom["voice_id"])
        disguise = voices["b2"]
        self.assertEqual(voices["b4"], disguise, "every line of the disguise in one voice")
        record = next(row for row in document["cast"]["voices"] if row["id"] == disguise)
        self.assertEqual({key: record["derived_from"][key] for key in ("voice_id", "kind", "instruction", "through_end")},
                         {"voice_id": isa["voice_id"], "kind": "condition", "instruction": "pitched lower, like a boy",
                          "through_end": False})
        self.assertEqual(record["derived_from"]["evidence"], [{"block_id": "b2", "quote": "pitched her voice low"}])
        self.assertEqual(record["origin"]["kind"], "changed_voice")
        joint = next(row for row in document["segments"] if row["block_id"] == "b6" and row["kind"] == "dialogue")
        self.assertEqual({row["voice_id"] for row in joint["simultaneous_speakers"]},
                         {isa["voice_id"], groom["voice_id"]}, "joint lines are left alone")
        self.assertIn("2 of Isa's line(s) use the changed voice while she pretends to be a boy", output)

    def test_a_line_whose_speaker_a_person_chose_is_never_moved_to_the_changed_voice(self):
        document = build("disguise-book", "The Cap", [("isa", "Isa", ()), ("groom", "The groom", ())], BOOK)
        line = next(row for row in document["segments"] if row["block_id"] == "b4" and row["kind"] == "dialogue")
        line["attribution"].update(basis="user", reason="A person chose Isa.", evidence=[], candidates=[],
                                   review_required=False)
        self.path = self.path.parent / "chosen-book"
        publish_directory(link_analysis(document, fresh_registry(self.path)), fresh_registry(self.path), self.path,
                          export_bundle)
        changed, output = self.review(Client())
        self.assertTrue(changed, output)
        document, _, _ = _completed_directory(self.path)
        isa = next(row for row in document["cast"]["characters"] if row["name"] == "Isa")
        voices = self.voices(document)
        self.assertNotEqual(voices["b2"], isa["voice_id"], "the check's own line moves")
        self.assertEqual(voices["b4"], isa["voice_id"], "the person's line stays where they put it")

    def test_a_rerun_with_the_same_notes_asks_nothing_and_new_notes_ask_again(self):
        self.review(Client())
        again = Client()
        changed, _ = self.review(again)
        self.assertFalse(changed)
        self.assertFalse([call for call in again.calls if call["mode"] == "voice_change_check"],
                         "every line was answered under these notes")
        # New notes: every line is asked again, and a line no longer in the disguise goes back to her own voice.
        changed, output = self.review(Client(disguised=(2, 3)), notes=NOTES + ".")
        self.assertTrue(changed)
        document, _, _ = _completed_directory(self.path)
        isa = next(row for row in document["cast"]["characters"] if row["name"] == "Isa")
        voices = self.voices(document)
        self.assertEqual(voices["b4"], isa["voice_id"])
        self.assertNotEqual(voices["b2"], isa["voice_id"])
        self.assertEqual(sum(1 for voice in document["cast"]["voices"] if voice.get("derived_from")), 1,
                         "the same state keeps its voice")
        self.assertIn("1 line(s) went back to the character's own voice", output)

    def test_notes_asking_for_no_changed_voice_change_nothing(self):
        class Nothing(Client):
            def complete(self, system, payload):
                self.calls.append(payload)
                return {"r": []}
        client = Nothing()
        changed, _ = self.review(client, notes="The crones sound Welsh.")
        self.assertFalse(changed)
        self.assertEqual([call["mode"] for call in client.calls], ["voice_change_nominate"])
        self.assertFalse(self.review(Client(), notes="")[0], "no notes, no request")

    def test_numbered_line_ids_and_inexact_quotes_are_read_and_an_unshown_change_leaves_the_line(self):
        class Loose(Client):
            def complete(self, system, payload):
                if payload["mode"] != "voice_change_check":
                    return super().complete(system, payload)
                self.calls.append(deepcopy(payload))
                rows = []
                for line in payload["text"].splitlines():
                    number, _, text = line.partition("|")
                    for qid in re.findall(r"⟦q(\d+)⟧", text):
                        if int(number) == 2:   # the quote's paragraph given wrongly, and an aside added
                            rows.append([int(qid), "c", 5, "pitched her voice low… (her disguise)"])
                        elif int(number) == 4:   # no quote from the book: left as it is
                            rows.append([int(qid), "c", 4, "she is clearly still in disguise"])
                        else:
                            rows.append([qid, "n"])
                return {"r": rows}
        changed, _ = self.review(Loose())
        self.assertTrue(changed)
        document, _, _ = _completed_directory(self.path)
        isa = next(row for row in document["cast"]["characters"] if row["name"] == "Isa")
        voices = self.voices(document)
        self.assertNotEqual(voices["b2"], isa["voice_id"])
        self.assertEqual(voices["b4"], isa["voice_id"], "a change the text was not shown to back stays as it was")
        record = next(row for row in document["cast"]["voices"] if row["id"] == voices["b2"])
        self.assertEqual(record["derived_from"]["evidence"], [{"block_id": "b2", "quote": "pitched her voice low"}])

    def test_a_revision_moving_a_line_to_another_character_is_refused(self):
        self.review(Client())
        document, registry, _ = _completed_directory(self.path)
        candidate = deepcopy(document)
        line = next(row for row in candidate["segments"] if row["block_id"] == "b1" and row["kind"] == "dialogue")
        line.update(role_id="groom_talk", voice_id="v_groom")
        with self.assertRaisesRegex(ValueError, "between its character's own voices"):
            validate_voice_changes(document, candidate, registry)


class LaterBookTests(unittest.TestCase):
    def test_a_later_book_takes_the_earlier_books_changed_voice_for_the_same_state(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        paths = [root / "book-1", root / "book-2"]
        first = build("disguise-book-1", "The Cap", [("isa", "Isa", ()), ("groom", "The groom", ())], BOOK)
        one = link_analysis(first, fresh_registry(paths[0]))
        publish_directory(one, fresh_registry(paths[0]), paths[0], export_bundle)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(review_voice_changes(paths[0], config(), lambda settings: Client(), lambda message: None,
                                                 notes=NOTES))
        earlier, _, _ = _completed_directory(paths[0])
        isa = next(row for row in earlier["cast"]["characters"] if row["name"] == "Isa")
        disguise = next(row for row in earlier["cast"]["voices"] if row.get("derived_from"))
        second = build("disguise-book-2", "The Return", [("isa", "Isa", ())], [
            [("Isa pitched her voice low again. ", None), ("“Morning, sir,”", "isa")],
            [("Later Isa dropped the act. ", None), ("“Thank goodness,”", "isa")]])
        second["cast"]["characters"][0]["series_identity"] = {
            "character_id": isa["id"], "basis": "context", "review_required": False,
            "reason": "Isa returns.", "evidence": [{"block_id": "b1", "quote": "Isa pitched her voice low again."}]}
        registry = continuation_registry(paths[0], second["source"])
        publish_directory(link_analysis(second, registry), registry, paths[1], export_bundle, continue_from=paths[0])

        class Again(Client):
            def complete(self, system, payload):
                if payload["mode"] == "voice_change_nominate":
                    self.calls.append(deepcopy(payload))
                    option = next(line.split("|") for line in payload["changed_voices"])
                    self.offered = option
                    return {"r": [[option[1], "condition", "pitched lower, like a boy",
                                   "while she pretends to be a boy", option[0]]]}
                if payload["mode"] == "voice_change_check":
                    self.calls.append(deepcopy(payload))
                    return {"r": [[qid, "c", 1, "pitched her voice low again"] if "Morning" in line else [qid, "n"]
                                  for line in payload["text"].splitlines() for qid in re.findall(r"⟦(q\d+)⟧", line)]}
                return super().complete(system, payload)
        client = Again()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(review_voice_changes(paths[1], config(), lambda settings: client, lambda message: None,
                                                 notes=NOTES))
        self.assertEqual(client.offered[2:5], ["condition", "pitched lower, like a boy", "The Cap"])
        document, _, _ = _completed_directory(paths[1])
        line = next(row for row in document["segments"] if row["block_id"] == "b1" and row["kind"] == "dialogue")
        self.assertEqual(line["voice_id"], disguise["id"], "the listener hears the same changed voice")
        carried = next(row for row in document["cast"]["voices"] if row["id"] == disguise["id"])
        self.assertEqual(carried["series_origin"]["kind"], "series_casting_reuse")


if __name__ == "__main__":
    unittest.main()
