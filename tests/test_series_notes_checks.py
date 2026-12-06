"""Series notes reach the checks: kept from --instructions, routed by topic, and checked again when asked."""

from copy import deepcopy
import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from epub_tts_narrator import notes_from_instructions, series_notes
from epub_tts_narrator.config import DEFAULTS
from epub_tts_narrator.series_notes_prompts import KNOWLEDGE, noted, with_notes
from test_attribution_verification_cli import AttributionCLIHarness
from test_book_voice_workflow import BookFixture


def settings():
    config = {"analysis": deepcopy(DEFAULTS["analysis"]), "provider": deepcopy(DEFAULTS["provider"])}
    config["provider"].update(model="test-model", api_key="test-key")
    return config


class Replies:
    """Requests answered by ``response``; the validator decides, as with the real cache."""

    def __init__(self, response):
        self.response, self.calls = response, []

    def run(self, system, payload, validate):
        self.calls.append(payload)
        return validate(deepcopy(self.response))


INSTRUCTIONS = ("Message labels and system text are read by Avalon. Riva appears only in the prologue. "
                "Fix the accent-less voices.")
SORTED = {"r": [["Message labels and system text are read by Avalon.", ["speakers", "narration"], "series",
                 "how the series works"],
                ["Riva appears only in the prologue.", ["cast"], "book", "names a prologue"],
                ["Fix the accent-less voices.", ["voices"], "run", "asks for an action"]]}


class NotesInEffectForChecksTests(BookFixture):
    def setUp(self):
        super().setUp()
        self.first, self.second, self.third, self.sibling = (
            Path(book["directory"]) for book in self.lineage())

    def test_each_check_receives_the_notes_of_its_topics_and_this_runs_pieces(self):
        series_notes.add(self.first, "Horde all hiss.", ["voices"], "series")
        series_notes.add(self.first, "System text is read by the ship's AI.", ["speakers", "narration"], "series")
        series_notes.add(self.second, "Little lights are Stell's sister.", ["cast"], "book")
        self.assertEqual(series_notes.step_notes(self.second, "attribution"), "System text is read by the ship's AI.")
        self.assertEqual(series_notes.step_notes(self.second, "narrators"), "System text is read by the ship's AI.")
        self.assertEqual(series_notes.step_notes(self.second, "cast"), "Little lights are Stell's sister.")
        self.assertEqual(series_notes.step_notes(self.third, "cast"), "", "a book-only note stays in its book")
        self.assertEqual(series_notes.step_notes(self.second, "directions"), "")
        run = [("Redo chapter 3's speakers.", ["speakers"]), ("Check everything.", None)]
        self.assertEqual(series_notes.step_notes(self.second, "attribution", run=run),
                         "System text is read by the ship's AI.\nRedo chapter 3's speakers.\nCheck everything.")
        self.assertEqual(series_notes.step_notes(self.second, "directions", run=run), "Check everything.")

    def test_a_paragraph_check_made_under_other_notes_is_asked_about_in_this_book_and_later_ones(self):
        self.assertEqual(series_notes.impact(self.second), [])
        series_notes.record_checked(self.second, ["attribution", "directions"])
        series_notes.add(self.second, "The twins take turns, Beltira first.", ["speakers"], "series")
        found = series_notes.impact(self.second)
        self.assertEqual([(identity["title"], steps) for identity, steps in found],
                         [("Journey 2", ["attribution"]), ("Journey 3", ["attribution"])])
        self.assertEqual(series_notes.impact(self.sibling), [], "a sibling book does not have the note")
        said = []
        self.assertFalse(series_notes.ask_impact(self.second, input_fn=lambda prompt: "", output=said.append))
        self.assertIn("Journey 2: every paragraph's speakers; Journey 3: every paragraph's speakers", said[0])
        self.assertTrue(series_notes.ask_impact(self.second, input_fn=lambda prompt: "y", output=said.append))
        self.assertEqual(series_notes.impact(self.second), [], "asked for: not offered again")
        self.assertEqual(series_notes.take_due(self.third), ["attribution"])
        self.assertEqual(series_notes.take_due(self.third), [], "handed to the run once")
        self.assertEqual(series_notes.stale(self.third), ["attribution"], "still made under other notes until run")
        series_notes.record_checked(self.third, ["attribution"])
        self.assertEqual(series_notes.stale(self.third), [])

    def test_a_check_without_notes_sends_exactly_what_it_sent_before(self):
        payload = {"mode": "name_review_nominate", "v": "1", "cast": "c1|Wes"}
        self.assertEqual(with_notes("SYSTEM", payload, ""), ("SYSTEM", payload))
        self.assertEqual(with_notes("SYSTEM", payload, None), ("SYSTEM", payload))
        system, noted_payload = with_notes("SYSTEM", payload, "Horde all hiss.")
        self.assertEqual((system, noted_payload["series_notes"]), ("SYSTEM" + KNOWLEDGE, "Horde all hiss."))
        self.assertNotIn("series_notes", payload)
        run = Mock(return_value="answer")
        self.assertIs(noted(run, "  "), run)
        noted(run, "Horde all hiss.")("SYSTEM", payload, len)
        self.assertEqual(run.call_args.args[1]["series_notes"], "Horde all hiss.")


class InstructionsAsNotesTests(BookFixture):
    def setUp(self):
        super().setUp()
        self.first, self.second, self.third, _ = (Path(book["directory"]) for book in self.lineage())

    def settle(self, answers, *, response=SORTED, save=None, interactive=True, instructions=INSTRUCTIONS):
        replies = Replies(response)
        said, asked = [], list(answers)

        def answer(prompt):
            said.append(prompt)
            if not asked:
                raise EOFError
            return asked.pop(0)
        with patch.object(notes_from_instructions, "_requests", return_value=replies):
            run = notes_from_instructions.settle(self.second, instructions, settings(), None, lambda message: None,
                                                 save=save, interactive=interactive, input_fn=answer,
                                                 output=said.append, this_run=True)
        return run, said, replies

    def texts(self, directory):
        return [(note["text"], note["scope"], note["topics"]) for note in series_notes.in_effect(directory)]

    def test_the_sorted_pieces_are_kept_as_the_person_decides_and_the_rest_used_for_this_run(self):
        series_notes.record_checked(self.second, ["attribution"])
        run, said, replies = self.settle(["", "r", "", "y"])
        self.assertEqual(self.texts(self.second),
                         [("Message labels and system text are read by Avalon.", "series", ["narration", "speakers"])])
        self.assertEqual(self.texts(self.third), self.texts(self.second))
        self.assertEqual(run, [("Riva appears only in the prologue.", ["cast"]),
                               ("Fix the accent-less voices.", ["voices"])])
        self.assertIn("Suggested: keep for this book only (names a prologue)", "\n".join(said))
        self.assertIn("this run for this book", said[-1], "checks made before are offered again")
        self.assertEqual(series_notes.take_due(self.second), ["attribution"])
        self.assertEqual(replies.calls[0]["instructions"], INSTRUCTIONS)

    def test_topics_and_words_can_be_changed_and_a_piece_dropped(self):
        run, said, _ = self.settle(["t", "speakers", "e", "System text is read by Avalon.", "s", "d", "d"])
        self.assertEqual(self.texts(self.second), [("System text is read by Avalon.", "series", ["speakers"])])
        self.assertEqual(run, [])

    def test_no_answer_uses_the_rest_for_this_run_only(self):
        run, said, _ = self.settle(["b"])
        self.assertEqual(self.texts(self.second),
                         [("Message labels and system text are read by Avalon.", "book", ["narration", "speakers"])])
        self.assertEqual([text for text, _ in run], ["Riva appears only in the prologue.", "Fix the accent-less voices."])
        self.assertIn("No answer: the rest of your instructions are used for this run only.", said)

    def test_without_a_terminal_nothing_is_kept_unless_save_notes_says_so(self):
        run, said, replies = self.settle([], interactive=False)
        self.assertEqual((run, replies.calls, self.texts(self.second)), ([(INSTRUCTIONS, None)], [], []))
        run, said, _ = self.settle([], interactive=False, save="series")
        self.assertEqual(run, [])
        self.assertEqual([scope for _, scope, _ in self.texts(self.third)], ["series", "series", "series"])
        # The same instructions again: the pieces already kept are used, never kept twice.
        run, said, _ = self.settle([], interactive=False, save="series")
        self.assertEqual(len(self.texts(self.second)), 3)
        self.assertEqual(sum("Already a note here" in line for line in said), 3)

    def test_the_pieces_must_be_the_persons_own_words_covering_every_instruction(self):
        rewritten = {"r": [["Avalon reads system text.", ["speakers"], "series", "x"]]}
        missing = {"r": SORTED["r"][:2]}
        for response in (rewritten, missing, {"r": [[INSTRUCTIONS, ["mood"], "series", "x"]]}):
            with self.subTest(response=response), self.assertRaises(ValueError):
                notes_from_instructions.suggest(Replies(response), INSTRUCTIONS)
        run, said, _ = self.settle(["s", "n"], response=rewritten)
        self.assertIn("could not be sorted", said[0])
        self.assertEqual(self.texts(self.second), [(INSTRUCTIONS, "series", list(series_notes.TOPICS))],
                         "offered whole, with every topic, and kept as the person said")


class NotesInTheRerunTests(AttributionCLIHarness):
    """``analyze BOOK``: every check gets its topics' notes; asked-for checks run again over every paragraph."""

    STEPS = {"cast": "epub_tts_narrator.cast_review.review_cast",
             "names": "epub_tts_narrator.name_review.review_names",
             "character-splits": "epub_tts_narrator.character_split.review_splits",
             "genders": "epub_tts_narrator.gender_review.review_genders",
             "narrators": "epub_tts_narrator.narrator_review.review_narrators",
             "group-tags": "epub_tts_narrator.group_check.review_group_tags",
             "joint-lines": "epub_tts_narrator.joint_lines.review_joint_lines",
             "attribution": "epub_tts_narrator.attribution_recheck.recheck_attributions",
             "known-speakers": "epub_tts_narrator.known_speakers.review_known_speakers",
             "voice-changes": "epub_tts_narrator.voice_changes.review_voice_changes",
             "refresh": "epub_tts_narrator.direction_refresh_command.refresh_outdated_directions",
             "directions": "epub_tts_narrator.direction_review.review_book_directions"}

    def rerun(self, *arguments):
        from epub_tts_narrator.cli import main
        config = deepcopy(DEFAULTS)
        config["provider"].update(model="test-model", api_key="test-key")
        mocks = {step: Mock(return_value=False) for step in self.STEPS}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("epub_tts_narrator.cli.load_config", return_value=config))
            for step, target in self.STEPS.items():
                stack.enter_context(patch(target, mocks[step]))
            stack.enter_context(patch("epub_tts_narrator.group_proposals.review_groups", return_value=False))
            stack.enter_context(patch.object(notes_from_instructions, "_requests", return_value=Replies(SORTED)))
            output = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            main(["analyze", str(self.book), *arguments])
        return mocks, output.getvalue()

    @staticmethod
    def given(mock, name="notes"):
        return mock.call_args.kwargs.get(name) if mock.called else "not run"

    def test_every_check_gets_the_notes_of_its_topics(self):
        self.make_book(risk=False)
        series_notes.add(self.book, "Horde all hiss.", ["voices"], "series")
        series_notes.add(self.book, "The twins take turns.", ["speakers"], "series")
        series_notes.add(self.book, "Wes Malcolm is Chris's father.", ["cast"], "series")
        series_notes.add(self.book, "Avalon reads the logs.", ["narration"], "series")
        series_notes.add(self.book, "Avalon sounds calm.", ["delivery"], "series")
        mocks, _ = self.rerun()
        cast, speakers = "Wes Malcolm is Chris's father.", "The twins take turns."
        self.assertEqual(self.given(mocks["cast"], "instructions"), cast)
        self.assertEqual(self.given(mocks["character-splits"], "instructions"), cast)
        for step in ("names", "genders", "group-tags"):
            self.assertEqual(self.given(mocks[step]), cast, step)
        self.assertEqual(self.given(mocks["narrators"], "instructions"), "Avalon reads the logs.")
        for step in ("joint-lines", "attribution", "known-speakers"):
            self.assertEqual(self.given(mocks[step]), speakers, step)
        self.assertFalse(mocks["attribution"].call_args.kwargs["new_notes_recheck"],
                         "kept notes alone check only paragraphs not yet checked")
        for step in ("refresh", "directions"):
            self.assertEqual(self.given(mocks[step]), "Avalon sounds calm.", step)
        self.assertEqual(self.given(mocks["voice-changes"]), "Horde all hiss.", "how characters sound")

    def test_instructions_for_this_run_only_reach_every_check_and_check_every_paragraph_once(self):
        self.make_book(risk=False)
        mocks, _ = self.rerun("--instructions", "The third voice is not the eaterling.")
        for step in ("names", "genders", "joint-lines", "attribution", "voice-changes", "directions"):
            self.assertEqual(self.given(mocks[step]), "The third voice is not the eaterling.", step)
        self.assertTrue(mocks["attribution"].call_args.kwargs["new_notes_recheck"])
        self.assertEqual(series_notes.in_effect(self.book), [], "nothing kept without a terminal or --save-notes")

    def test_save_notes_keeps_the_sorted_pieces_and_says_which_checks_used_other_notes(self):
        self.make_book(risk=False)
        series_notes.record_checked(self.book, ["attribution"])
        mocks, output = self.rerun("--instructions", INSTRUCTIONS, "--save-notes", "book")
        self.assertEqual([note["scope"] for note in series_notes.in_effect(self.book)], ["book", "book", "book"])
        self.assertEqual(self.given(mocks["attribution"]), "Message labels and system text are read by Avalon.")
        self.assertFalse(mocks["attribution"].call_args.kwargs["new_notes_recheck"])
        self.assertIn("Checks made before these notes: A Short Walk: every paragraph's speakers", output)

    def test_checks_asked_for_again_run_over_every_paragraph_under_the_notes(self):
        self.make_book(risk=False)
        series_notes.add(self.book, "The twins take turns.", ["speakers"], "series")
        self.assertEqual(series_notes.stale(self.book), ["attribution"])
        series_notes.mark_due(self.book, ["attribution"])
        mocks, output = self.rerun()
        self.assertIn("Checking again under your series notes, as you asked: every paragraph's speakers", output)
        self.assertIsNotNone(self.given(mocks["attribution"], "recheck_cache"))
        self.assertIsNone(self.given(mocks["directions"], "recheck_cache"), "only the steps asked for")
        self.assertIsNone(self.given(mocks["cast"], "recheck_cache"))
        self.assertEqual(series_notes.stale(self.book), [], "recorded as checked under the notes")
        mocks, _ = self.rerun()
        self.assertIsNone(self.given(mocks["attribution"], "recheck_cache"), "an ordinary rerun again")


if __name__ == "__main__":
    unittest.main()
