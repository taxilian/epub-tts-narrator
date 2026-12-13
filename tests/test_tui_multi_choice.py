"""The shared multi-choice dialog: Space marks unless a filter is being typed."""

import unittest

from textual.app import App

from epub_tts_narrator.tui_widgets import MultiChoiceScreen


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


if __name__ == "__main__":
    unittest.main()
