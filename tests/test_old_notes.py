"""Notes saved before series notes: offered once, sorted into notes the person keeps, and accent plans
reading the voices notes once a book's guidance is moved."""

from copy import deepcopy
import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from epub_tts_narrator import notes_from_instructions, old_notes, series_notes
from epub_tts_narrator.renderer import accent_assignment
from test_book_voice_workflow import BookFixture
from test_renderer_accent_review import PlannerCase, split
from test_series_notes_checks import Replies, settings

GUIDANCE = "Earth characters get real accents. Follow the patterns from previous books."
SORTED_GUIDANCE = {"r": [["Earth characters get real accents.", ["cast"], "series", "how the series works"],
                         ["Follow the patterns from previous books.", ["voices"], "run", "asks for an action"]]}


class AccentPlansReadVoicesNotesTests(PlannerCase):
    def test_without_old_guidance_the_voices_notes_guide_the_plan_and_typed_instructions_are_not_saved(self):
        series_notes.add(self.directory, "The harbor towns sound Irish.", ["voices"], "series")
        series_notes.add(self.directory, "Mara is Jon's sister.", ["cast"], "series")
        planner = self.planner(split(("the harbor", "Irish"), ("inland", "Welsh")),
                               split(("the harbor", "Irish"), ("inland", "Scottish")))
        self.assertFalse(planner.legacy)
        planner.propose()
        self.assertEqual(self.replies.calls[0][1]["notes"], "The harbor towns sound Irish.")
        planner.revise("Inland folk sound Scottish")
        self.assertIn("The harbor towns sound Irish.", self.replies.calls[1][1]["notes"])
        planner.save()
        self.assertFalse((self.directory / accent_assignment.GUIDANCE_FILENAME).exists())
        with self.assertRaisesRegex(ValueError, "voices series notes"):
            planner.guidance()
        self.assertEqual(accent_assignment.guidance(self.bundle, self.config), "The harbor towns sound Irish.")

    def test_old_guidance_is_used_until_it_is_moved_then_the_notes_alone(self):
        accent_assignment.save_guidance(self.bundle, GUIDANCE)
        series_notes.add(self.directory, "The harbor towns sound Irish.", ["voices"], "series")
        self.assertEqual(accent_assignment.guidance(self.bundle, self.config),
                         "The harbor towns sound Irish.\n" + GUIDANCE)
        self.assertTrue(self.planner().legacy)
        series_notes.record_old_answer(self.directory, "accents", GUIDANCE, "declined")
        self.assertTrue(self.planner().legacy, "declined: the old guidance stays in use")
        series_notes.record_old_answer(self.directory, "accents", GUIDANCE, "moved")
        planner = self.planner()
        self.assertFalse(planner.legacy)
        self.assertEqual(accent_assignment.guidance(self.bundle, self.config), "The harbor towns sound Irish.")
        self.assertEqual((self.directory / accent_assignment.GUIDANCE_FILENAME).read_text(encoding="utf-8").count(
            "Earth characters"), 1, "the old file is left untouched")

    def test_accents_instructions_are_kept_as_notes_once_plans_read_notes(self):
        from types import SimpleNamespace
        instructions = "The harbor towns sound Irish. Redo the plan."
        pieces = {"r": [["The harbor towns sound Irish.", ["voices"], "series", "a rule"],
                        ["Redo the plan.", ["voices"], "run", "an action"]]}
        args = SimpleNamespace(apply=True, instructions=instructions, save_notes=None)
        with patch("epub_tts_narrator.config.load_config", return_value=settings()), \
                patch.object(notes_from_instructions, "_requests", return_value=Replies(pieces)):
            self.assertEqual(accent_assignment._settle_instructions(self.bundle, self.config, args, None),
                             instructions, "without a terminal or --save-notes: this run only, as before")
            args.save_notes = "series"
            self.assertIsNone(accent_assignment._settle_instructions(self.bundle, self.config, args, None))
            self.assertEqual([note["text"] for note in series_notes.in_effect(self.directory)],
                             ["The harbor towns sound Irish.", "Redo the plan."])
            # A book still using old guidance joins the instructions to it, as before.
            accent_assignment.save_guidance(self.bundle, GUIDANCE)
            self.assertEqual(accent_assignment._settle_instructions(self.bundle, self.config, args, None),
                             instructions)


class MovingOldNotesTests(BookFixture):
    def setUp(self):
        super().setUp()
        self.first, self.second, self.third, self.sibling = (
            Path(book["directory"]) for book in self.lineage())
        accent_assignment.save_guidance({"directory": self.second}, GUIDANCE)

    def move(self, answers, *, response=SORTED_GUIDANCE, offer=True, directory=None):
        said, asked = [], list(answers)

        def answer(prompt):
            said.append(prompt)
            if not asked:
                raise EOFError
            return asked.pop(0)
        with patch.object(notes_from_instructions, "_requests", return_value=Replies(response)):
            if offer:
                result = old_notes.offer(directory or self.third, settings(), None, lambda message: None,
                                         input_fn=answer, output=said.append)
            else:
                result = old_notes.move(old_notes.pending(directory or self.third, include_declined=True),
                                        settings(), None, lambda message: None, input_fn=answer, output=said.append)
        return result, said

    def test_the_nearest_books_guidance_is_offered_and_moved_into_that_books_notes(self):
        self.assertEqual([(item["kind"], item["title"]) for item in old_notes.pending(self.third)],
                         [("accents", "Journey 2")])
        self.assertEqual(old_notes.pending(self.first), [], "an earlier book does not read a later one's")
        moved, said = self.move(["y", "", "l"])
        self.assertTrue(moved)
        self.assertIn("accent guidance saved with Journey 2", said[0])
        self.assertEqual([(note["text"], note["topics"], note["book"]["title"])
                          for note in series_notes.in_effect(self.third)],
                         [("Earth characters get real accents.", ["cast", "voices"], "Journey 2")])
        self.assertEqual(series_notes.old_answer(self.second, "accents", GUIDANCE), "moved")
        self.assertEqual(old_notes.pending(self.third, include_declined=True), [])
        self.assertEqual(accent_assignment.read_guidance_file(self.second), GUIDANCE, "the old file stays")

    def test_a_no_is_remembered_and_the_notes_screen_offers_it_again(self):
        moved, said = self.move(["n"])
        self.assertFalse(moved)
        self.assertEqual(series_notes.old_answer(self.second, "accents", GUIDANCE), "declined")
        self.assertEqual(old_notes.pending(self.third), [], "not offered again by analyze or accents")
        moved, _ = self.move([], offer=True)
        self.assertFalse(moved)
        self.assertEqual(len(old_notes.pending(self.third, include_declined=True)), 1)
        moved, _ = self.move(["s", "b"], offer=False)
        self.assertEqual([note["scope"] for note in series_notes.in_effect(self.second)], ["series", "book"])
        # Changed guidance is a new text to offer.
        accent_assignment.save_guidance({"directory": self.second}, GUIDANCE + " Fae sound Welsh.")
        self.assertEqual(len(old_notes.pending(self.third)), 1)

    def test_no_answer_moves_nothing_more_and_asks_again_later(self):
        moved, said = self.move(["y", "s"])
        self.assertFalse(moved)
        self.assertEqual(series_notes.in_effect(self.second), [])
        self.assertIsNone(series_notes.old_answer(self.second, "accents", GUIDANCE))

    def test_narrator_notes_and_the_configurations_notes_are_listed(self):
        self.assertEqual(old_notes.narrator_notes(self.third), "")
        saved = patch.object(old_notes, "narrator_notes", return_value="Avalon reads the system messages.")
        config = settings()
        config["analysis"]["cast_review_notes"] = "Keep the twins apart."
        output = io.StringIO()
        with saved, contextlib.redirect_stdout(output):
            self.assertEqual([item["kind"] for item in old_notes.pending(self.third)], ["accents", "narrator"])
            series_notes.print_notes(self.third, config=config)
        lines = output.getvalue().splitlines()
        self.assertIn("notes given to analyze --instructions saved with Journey 3", lines[1])
        self.assertEqual(lines[2], "From your configuration, every series (cast_review_notes): Keep the twins apart.")


if __name__ == "__main__":
    unittest.main()
