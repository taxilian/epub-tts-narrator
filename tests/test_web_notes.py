"""A book's series notes on the web (``web/notes_surface.py``): the notes screen's flows, as the terminal runs them."""

from pathlib import Path
import unittest

from epub_tts_narrator import series_notes
from epub_tts_narrator.notes_flows import NotesModel
from epub_tts_narrator.web.flows import FlowSessions, Lanes
from epub_tts_narrator.web.notes_surface import NotesSurface
from test_book_voice_workflow import BookFixture


class _Hub:
    def publish(self, kind, data):
        pass


class _Audio:
    @staticmethod
    def url(path):
        return str(path)


class _Surfaces:
    def drop(self, surface_id):
        pass


class NotesSurfaceTests(unittest.TestCase):
    def setUp(self):
        case = BookFixture()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.first, self.second, self.third, _ = (Path(book["directory"]) for book in case.lineage())
        self.surface = NotesSurface("notes-1", "job-1", NotesModel(self.second), title="Journey 2")
        self.surface.lanes = Lanes()
        self.addCleanup(self.surface.lanes.shutdown)
        self.sessions = FlowSessions(_Hub(), _Audio(), _Surfaces())

    def answer(self, response, value):
        ask = response["ask"]
        if ask["kind"] in {"choice", "multi"}:
            ids = {option["label"].split(":")[0]: option["id"] for option in ask["options"]}
            by_label = {option["label"]: option["id"] for option in ask["options"]}
            value = ([ids[item] for item in value] if isinstance(value, list)
                     else by_label.get(value, ids.get(value)))
        return self.sessions.answer(response["flow_id"], ask["ask_id"], value)

    def test_adding_a_note_then_offers_to_check_again(self):
        response = self.sessions.start(self.surface, "add", None, self.surface.version())
        self.assertEqual(response["ask"]["kind"], "text")
        response = self.answer(response, "System text is read by the ship's AI.")
        response = self.answer(response, ["speakers"])
        response = self.answer(response, "This book and later books")
        result = response["result"]
        self.assertEqual(result["kind"], "run")
        self.assertTrue(result["ok"])
        self.assertEqual(result["then"], "check_after")
        self.assertEqual([note["text"] for note in series_notes.in_effect(self.third)],
                         ["System text is read by the ship's AI."])
        snapshot = self.surface.snapshot()
        self.assertEqual(len(snapshot["notes"]), 1)
        note_id = snapshot["notes"][0]["note_id"]
        # The follow-up asks; cancelling it (No) is remembered, so the next change does not ask again.
        follow = self.sessions.start(self.surface, "check_after", {"note": note_id}, None)
        self.assertEqual(follow["ask"]["kind"], "confirm")
        self.sessions.cancel(follow["flow_id"])
        self.assertTrue(self.surface.model.declined)
        detail = self.surface.note(note_id)
        self.assertIn("Topics: speakers", detail["text"])
        self.assertEqual(next(flow["label"] for flow in detail["flows"] if flow["id"] == "retire"), "Remove")

    def test_a_refused_change_says_why_and_saves_nothing(self):
        response = self.sessions.start(self.surface, "edit", {"note": None}, self.surface.version())
        self.assertEqual(response["result"]["kind"], "refused")
        self.assertEqual(response["result"]["notice"], "No note is highlighted; a adds one")
        response = self.sessions.start(self.surface, "add", None, self.surface.version())
        bad = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "x" * 1001)
        self.assertTrue(bad["ask"]["error"])
        self.assertEqual(series_notes.in_effect(self.second), [])

    def test_moving_old_notes_needs_a_model(self):
        response = self.sessions.start(self.surface, "move_old", None, self.surface.version())
        self.assertEqual(response["result"]["kind"], "refused")


if __name__ == "__main__":
    unittest.main()
