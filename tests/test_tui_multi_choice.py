"""The shared list dialogs: one filter box (/, Up/Down, Space marks unless typing) and marking with a minimum."""

import unittest

from textual.app import App

from epub_tts_narrator.tui_widgets import ChoiceScreen, MultiChoiceScreen


class MultiChoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_space_marks_with_no_filter_typed_and_types_inside_one(self):
        results = []

        class Host(App):
            def on_mount(self):
                self.push_screen(MultiChoiceScreen("Who?", [("a", "Ann Lee"), ("b", "Bo")]),
                                 results.append)

        app = Host()
        async with app.run_test() as pilot:
            screen = app.screen
            self.assertIs(screen.focused, screen.query_one("#choice-filter"))
            await pilot.press("space")  # nothing typed yet: Space marks the highlighted one
            self.assertEqual(screen.marked, ["a"])
            await pilot.press(*"ann", "space", "l")
            self.assertEqual(screen.query_one("#choice-filter").value, "ann l")
            self.assertEqual(screen.marked, ["a"])
            await pilot.press("ctrl+a", "ctrl+k", "down", "down", "space", "enter")  # into the list, to Bo
            await pilot.pause()
        self.assertEqual(results, [["a", "b"]])

    async def answers(self, screen, *keys):
        results = []

        class Host(App):
            def on_mount(self):
                self.push_screen(screen, results.append)

        app = Host()
        async with app.run_test() as pilot:
            await pilot.press(*keys)
            await pilot.pause()
            return results, app

    async def test_slash_starts_a_filter_and_arrows_move_within_the_list_while_typing(self):
        screen = ChoiceScreen("Who?", [("a", "Ann Lee"), ("b", "Bo"), ("c", "Bea")])
        results, _ = await self.answers(screen, "slash", "b", "down", "down", "down", "up", "enter")
        # "/" is the filter key, not typed ("/b" would match nothing); Down stops at the last match, Up goes back.
        self.assertEqual(results, ["b"])

    async def test_a_minimum_needs_that_many_marks_and_can_keep_the_options_order(self):
        options = [("a", "Ann Lee"), ("b", "Bo"), ("c", "Bea")]
        screen = MultiChoiceScreen("Who?", options, minimum=2, too_few="Mark two.")
        results, _ = await self.answers(screen, "down", "space", "enter")
        self.assertEqual(results, [], "one mark is too few: nothing is chosen")
        screen = MultiChoiceScreen("Who?", options, minimum=2, order="options")
        results, _ = await self.answers(screen, "down", "down", "space", "up", "up", "space", "enter")
        self.assertEqual(results, [["a", "c"]])
        screen = MultiChoiceScreen("Who?", options, minimum=2)
        results, _ = await self.answers(screen, "down", "down", "space", "up", "up", "space", "enter")
        self.assertEqual(results, [["c", "a"]], "by default in the order marked")


if __name__ == "__main__":
    unittest.main()
