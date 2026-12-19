"""Different words said at the same moment are heard over each other, as the text shows (line_overlaps)."""

import unittest
from copy import deepcopy

from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.line_overlaps import overlaps, set_overlap, with_overlaps
from test_contracts import valid_document

ROLES = {"Mara": ("mara", "v1"), "Lena": ("lena", "v2"), None: ("narrator", "vn")}


def document(*paragraphs):
    """A book of paragraphs, each a list of (speaker or None for narration, text) pieces in order."""
    doc = valid_document()
    template = doc["segments"][1]
    doc["cast"]["characters"].append(dict(deepcopy(doc["cast"]["characters"][0]), id="c2", name="Lena",
                                          voice_id="v2", evidence=[]))
    doc["cast"]["roles"].append(dict(doc["cast"]["roles"][1], id="lena", character_id="c2", voice_id="v2",
                                     description="Lena speaking."))
    doc["cast"]["voices"].append(dict(doc["cast"]["voices"][1], id="v2", traits=[]))
    doc["cast"]["voices"][1]["traits"] = []
    doc["cast"]["characters"][0]["evidence"] = []
    blocks, segments = [], []
    for number, pieces in enumerate(paragraphs, 1):
        text, block_id = "", f"b{number}"
        for speaker, piece in pieces:
            role, voice = ROLES[speaker]
            segment = deepcopy(template)
            segment.update(id=f"{block_id}:{len(text)}", block_id=block_id, start=len(text),
                           end=len(text) + len(piece), text=piece, role_id=role, voice_id=voice,
                           kind="dialogue" if speaker else "narration")
            segments.append(segment)
            text += piece
        blocks.append(dict(doc["source"]["blocks"][0], id=block_id, text=text))
    doc["source"]["blocks"], doc["segments"] = blocks, segments
    return doc


def line(doc, text):
    return next(segment for segment in doc["segments"] if segment["text"] == text)


class LineOverlapRuleTests(unittest.TestCase):
    def test_a_line_whose_speaker_cuts_in_interrupts_the_line_before_it(self):
        doc = document([("Mara", "“We should wait for—”")], [("Lena", "“No!”"), (None, " Lena cut in.")])
        cut_in = line(doc, "“No!”")
        self.assertEqual(overlaps(doc), {cut_in["id"]: {"mode": "interrupt", "basis": "analysis", "evidence": [
            {"block_id": "b2", "quote": "Lena cut in."}]}})
        revised, added, removed = with_overlaps(doc)
        self.assertEqual((added, removed), (1, 0))
        self.assertEqual(validate_document(revised), [])
        self.assertNotIn("overlap", line(revised, "“We should wait for—”"), "the line cut into keeps its place")
        self.assertEqual(with_overlaps(revised), (None, 0, 0), "a rerun with the same text changes nothing")

    def test_two_people_saying_different_words_at_the_same_moment_start_together(self):
        doc = document([("Mara", "“Left!”")],
                       [("Lena", "“Right!”"), (None, " They spoke at the same moment.")])
        self.assertEqual(overlaps(doc)[line(doc, "“Right!”")["id"]]["mode"], "together")

    def test_the_rule_needs_the_text_to_say_so_about_the_right_people(self):
        cases = {
            "a tag read between the lines": document(
                [("Mara", "“Wait,”"), (None, " Mara said. "), ("Lena", "“No!”"), (None, " Lena cut in.")]),
            "someone else interrupts": document([("Mara", "“Wait—”")],
                                                [("Lena", "“No!”"), (None, " Mara interrupted herself.")]),
            "negated": document([("Mara", "“Wait.”")],
                                [("Lena", "“Fine.”"), (None, " Lena waited, not interrupting.")]),
            "the same words are said together, not over each other": document(
                [("Mara", "“Run!”")], [("Lena", "“Run!”"), (None, " They shouted at the same moment.")]),
            "the same speaker goes on": document([("Mara", "“Wait.”")],
                                                 [("Mara", "“No.”"), (None, " Mara cut in on herself.")]),
            "nothing about speaking at once": document([("Mara", "“Wait.”")],
                                                       [("Lena", "“No.”"), (None, " Lena shook her head.")]),
        }
        for why, doc in cases.items():
            with self.subTest(why):
                self.assertEqual(overlaps(doc), {})

    def test_an_overlap_the_text_no_longer_gives_is_taken_away_but_a_persons_choice_stays(self):
        doc = document([("Mara", "“Wait.”")], [("Lena", "“No.”"), (None, " Lena shook her head.")])
        lena = line(doc, "“No.”")
        lena["overlap"] = {"mode": "interrupt", "basis": "analysis",
                           "evidence": [{"block_id": "b2", "quote": "Lena shook her head."}]}
        revised, added, removed = with_overlaps(doc)
        self.assertEqual((added, removed), (0, 1))
        self.assertNotIn("overlap", line(revised, "“No.”"))
        chosen = set_overlap(doc, lena["id"], "together")
        self.assertEqual(line(chosen, "“No.”")["overlap"], {"mode": "together", "basis": "user", "evidence": []})
        self.assertEqual(validate_document(chosen), [])
        self.assertEqual(with_overlaps(chosen), (None, 0, 0), "a person's choice is never replaced")
        kept_apart = set_overlap(doc, lena["id"], "none")
        self.assertEqual(validate_document(kept_apart), [])
        given_back = set_overlap(kept_apart, lena["id"], None)
        self.assertNotIn("overlap", line(given_back, "“No.”"))

    def test_the_contract_takes_known_modes_on_dialogue_only(self):
        doc = document([("Mara", "“Wait.”")], [("Lena", "“No.”"), (None, " Lena shook her head.")])
        lena = line(doc, "“No.”")
        lena["overlap"] = {"mode": "none", "basis": "analysis", "evidence": [{"block_id": "b2", "quote": "Lena"}]}
        self.assertTrue(any("overlap.mode" in error for error in validate_document(doc)),
                        "only a person keeps two lines apart")
        lena["overlap"] = {"mode": "interrupt", "basis": "analysis", "evidence": []}
        self.assertTrue(any("overlap.evidence" in error for error in validate_document(doc)))
        lena.pop("overlap")
        line(doc, " Lena shook her head.")["overlap"] = {"mode": "together", "basis": "user", "evidence": []}
        self.assertTrue(any("applies only to dialogue segments" in error for error in validate_document(doc)))
        with self.assertRaises(ValueError):
            set_overlap(doc, line(doc, " Lena shook her head.")["id"], "together")


class ReviewOverlapTests(unittest.TestCase):
    """A person sets how a line meets the line before it in review-ui (``v``); the plan mixes it."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        from epub_tts_narrator.analysis_directory import fresh_registry, publish_directory
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.series import link_analysis
        from test_character_merge import build
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve() / "book"
        document = build("overlap-book", "Over Each Other", [("mara", "Mara", ()), ("lena", "Lena", ())],
                         [[("“We should wait for—” ", "mara")], [("“No,” ", "lena"), ("she said.", None)]])
        publish_directory(link_analysis(document, fresh_registry(self.path)), fresh_registry(self.path),
                          self.path, export_bundle)

    def test_review_ui_saves_a_persons_overlap_and_the_plan_carries_it(self):
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.analysis_revision import related_directories, revise_directories
        from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
        from epub_tts_narrator.review_tui import ReviewApp
        from shared_fixtures import renderer_config
        document = _completed_directory(self.path)[0]
        lena = next(row for row in document["segments"] if row["text"] == "“No,” ")
        app = ReviewApp(self.path, document, revise_directories=revise_directories,
                        related_directories=related_directories)
        app.info_segment_id = lena["id"]
        self.assertEqual((app.voices_kind(), app.can_overlap()), (None, True))
        self.assertEqual(app.voices_text(), "", "an ordinary line shows nothing")
        self.assertTrue(app.set_overlap("interrupt"))
        self.assertEqual(app.voices_text(), "Said over the line before: interrupt (your choice)")
        app.save()
        saved = _completed_directory(self.path)[0]
        self.assertEqual(validate_document(saved), [])
        plan = make_plan(load_bundle(self.path), renderer_config())
        self.assertEqual(plan["chapters"][0]["line_overlaps"], {lena["id"]: "interrupt"})
        narration = next(row for row in saved["segments"] if row["text"] == "she said.")
        app = ReviewApp(self.path, saved, revise_directories=revise_directories,
                        related_directories=related_directories)
        app.info_segment_id = narration["id"]
        self.assertFalse(app.can_overlap())
        self.assertFalse(app.set_overlap("together"))

    def test_review_ui_saves_a_persons_space_for_a_line(self):
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.analysis_revision import related_directories, revise_directories
        from epub_tts_narrator.review_tui import ReviewApp
        document = _completed_directory(self.path)[0]
        lena = next(row for row in document["segments"] if row["text"] == "“No,” ")
        app = ReviewApp(self.path, document, revise_directories=revise_directories,
                        related_directories=related_directories)
        app.info_segment_id = lena["id"]
        self.assertEqual((app.can_set_space(), app.space_text()), (True, ""))
        self.assertTrue(app.set_space("vast"))
        self.assertEqual(app.space_text(), "Heard in: vast (your choice)")
        app.save()
        saved = next(row for row in _completed_directory(self.path)[0]["segments"] if row["id"] == lena["id"])
        self.assertEqual(saved["voice_space"], {"space": "vast", "basis": "user", "evidence": []})


if __name__ == "__main__":
    unittest.main()
