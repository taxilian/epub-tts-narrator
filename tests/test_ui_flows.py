"""Flows (``ui_flows``): questions, endings, the line driver, and the review's flows over a real book (offline)."""

from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator import ui_flows
from epub_tts_narrator.review_flows import FLOWS
from epub_tts_narrator.ui_flows import Choice, Confirm, Done, Multi, Refused, Run, Text, begin, line_flow
from tests.test_review_tui import publish_book


def answers(*typed):
    queue = list(typed)

    def input_fn(_prompt=""):
        if not queue:
            raise EOFError
        return queue.pop(0)
    return input_fn


class WordsForActionsTests(unittest.TestCase):
    def test_a_front_end_with_buttons_names_them_and_the_terminal_its_keys(self):
        flows = ui_flows.registry(ui_flows.FlowSpec("go", "Go on with it", lambda: None, keys="g,G", button="Go"),
                                  ui_flows.FlowSpec("stay", "Stay", lambda: None, keys="s"))
        self.assertEqual(ui_flows.act("g", "a screen"), "g")
        self.addCleanup(ui_flows.name_actions, {}, "a screen")
        ui_flows.name_actions(ui_flows.button_names(flows, {"q": "“Close”"}), "a screen")
        self.assertEqual([ui_flows.act(key, "a screen") for key in "gGsqx"], ["“Go”", "“Go”", "“Stay”", "“Close”", "x"])
        self.assertEqual(ui_flows.act("g", "another screen"), "g")


class QuestionTests(unittest.TestCase):
    def test_a_choice_takes_only_one_of_its_own_enabled_options(self):
        ask = Choice("Pick", [("a", "A"), ui_flows.Option("b", "B", disabled=True)])
        self.assertEqual(ask.check("a"), "a")
        for wrong in ("b", "c", None):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                ask.check(wrong)

    def test_several_choices_need_their_minimum_and_come_back_in_the_asked_order(self):
        ask = Multi("Pick", [("a", "A"), ("b", "B"), ("c", "C")], minimum=2, order="options", too_few="Two at least")
        self.assertEqual(ask.check(["c", "a"]), ["a", "c"])
        with self.assertRaisesRegex(ValueError, "Two at least"):
            ask.check(["a"])
        with self.assertRaises(ValueError):
            ask.check(["a", "a"])

    def test_text_counts_its_limit_on_the_words_and_runs_its_own_check(self):
        def no_x(text):
            if "x" in text:
                raise ValueError("No x")
        ask = Text("Type", limit=4, validate=no_x, single_line=True)
        self.assertEqual(ask.check("ab\nc"), "ab c")
        self.assertEqual(ask.check("  abcd  "), "  abcd  ")
        with self.assertRaisesRegex(ValueError, "At most 4"):
            ask.check("abcde")
        with self.assertRaisesRegex(ValueError, "No x"):
            ask.check("x")

    def test_a_confirmation_is_only_a_yes(self):
        with self.assertRaises(ValueError):
            Confirm("Sure?").check(False)


class FlowTests(unittest.TestCase):
    def test_a_refused_answer_keeps_the_same_question_and_nothing_runs(self):
        ran = []

        def flow():
            value = yield Choice("Pick", [(1, "one")])
            return Run(lambda: ran.append(value))
        running, ask = begin(flow)
        with self.assertRaises(ValueError):
            running.answer(2)
        self.assertIs(running.ask, ask)
        ending = running.answer(1)
        self.assertIsInstance(ending, Run)
        self.assertEqual(ran, [], "a driver runs the work, never the flow")
        ending.work()
        self.assertEqual(ran, [1])

    def test_cancelling_ends_the_flow_without_its_work(self):
        def flow():
            yield Confirm("Sure?")
            return Run(lambda: self.fail("ran"))
        running, _ = begin(flow)
        self.assertIsInstance(running.cancel(), ui_flows.Cancelled)

    def test_a_plain_function_may_end_at_once(self):
        running, ending = begin(lambda: Refused("No"))
        self.assertEqual(ending.reason, "No")
        self.assertIsNone(running.ask)

    def test_the_line_driver_asks_again_after_a_wrong_answer_and_runs_the_work(self):
        ran, said = [], []

        def flow():
            text = yield Text("Name?", limit=3)
            return Run(lambda: ran.append(text))
        ending = line_flow(flow, input_fn=answers("toolong", "ok"), print_fn=said.append)
        self.assertIsInstance(ending, Run)
        self.assertEqual(ran, ["ok"])
        self.assertIn("At most 3 characters", said)

    def test_end_of_input_cancels(self):
        def flow():
            yield Choice("Pick", [(1, "one")])
            return Done()
        self.assertIsInstance(line_flow(flow, input_fn=answers(), print_fn=lambda *_: None), ui_flows.Cancelled)

    def test_two_flows_may_not_share_an_id(self):
        spec = ui_flows.FlowSpec("same", "Same", lambda: Done())
        with self.assertRaises(ValueError):
            ui_flows.registry(spec, spec)


class ReviewFlowTests(unittest.TestCase):
    """The review's actions as every front end runs them, here through the line driver."""

    def setUp(self):
        from epub_tts_narrator.review_tui import open_review
        self.temporary = tempfile.TemporaryDirectory()
        self.book, _ = publish_book(Path(self.temporary.name), two_chapters=True)
        self.app = open_review(self.book, player=object())
        self.app.chapter_index = 0

    def tearDown(self):
        self.temporary.cleanup()

    def focus(self, segment_id):
        self.app.info_segment_id = segment_id

    def run_flow(self, flow_id, *typed):
        return line_flow(FLOWS[flow_id].flow, self.app, input_fn=answers(*typed), print_fn=lambda *_: None)

    def test_a_direction_is_staged_until_save_and_its_limit_is_the_review_uis(self):
        from epub_tts_narrator.attribution_edits import DIRECTION_LIMIT
        self.focus("s2")
        ending = self.run_flow("direction", "x" * (DIRECTION_LIMIT + 1), "warmly")
        self.assertIsInstance(ending, Run)
        self.assertEqual(self.app.unsaved_count(), 1)
        self.assertEqual(self.app.direction(), "warmly")
        self.assertIsInstance(self.run_flow("save"), Run)
        self.assertEqual(self.app.unsaved_count(), 0)
        from epub_tts_narrator.review_tui import open_review
        again = open_review(self.book, player=object())
        again.info_segment_id = "s2"
        again.chapter_index = 0
        self.assertEqual(again.direction(), "warmly")

    def test_discard_asks_first_and_says_how_many(self):
        self.focus("s2")
        self.run_flow("direction", "warmly")
        self.assertIsInstance(self.run_flow("discard", "n"), ui_flows.Cancelled)
        self.assertEqual(self.app.unsaved_count(), 1)
        self.run_flow("discard", "y")
        self.assertEqual(self.app.unsaved_count(), 0)
        self.assertIn("1 unsaved edit(s) discarded", self.app.notice)

    def test_nothing_to_play_is_refused_in_the_reviews_own_words(self):
        self.focus("s2")
        ending = self.run_flow("play")
        self.assertIsInstance(ending, Refused)
        self.assertTrue(ending.reason)

    def test_every_menu_action_has_words_and_the_terminal_keys(self):
        for spec in FLOWS.values():
            with self.subTest(flow=spec.id):
                self.assertTrue(spec.label and spec.help)
        self.assertEqual(FLOWS["speaker"].keys, "e,f2")
        self.assertEqual(FLOWS["save"].scope, "book")


if __name__ == "__main__":
    unittest.main()
