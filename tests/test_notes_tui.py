"""The series notes screen: adding, changing an earlier book's note here or where it was written, retiring."""

import asyncio
from pathlib import Path
import unittest

from textual.widgets import DataTable, TextArea

from epub_tts_narrator import series_notes
from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen, MultiChoiceScreen, TextEditScreen
from test_book_voice_workflow import BookFixture


class NotesAppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        case = BookFixture()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.first, self.second, self.third, _ = (Path(book["directory"]) for book in case.lineage())

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    def app(self, directory):
        from epub_tts_narrator.notes_tui import NotesApp
        return NotesApp(directory)

    async def type_text(self, app, pilot, text):
        self.assertIsInstance(app.screen, TextEditScreen)
        app.screen.query_one("#editor", TextArea).text = text
        await pilot.press("ctrl+s")
        await pilot.pause()

    async def choose(self, app, pilot, kind, value):
        self.assertIsInstance(app.screen, kind)
        app.screen.dismiss(value)
        await pilot.pause()

    def texts(self, directory):
        return [note["text"] for note in series_notes.in_effect(directory)]

    async def test_a_note_is_added_narrowed_and_removed_from_the_screen(self):
        app = self.app(self.second)
        async with app.run_test(size=(160, 40)) as pilot:
            self.assertIn("No series notes", str(app.query_one("#detail").render()))
            await pilot.press("a")
            await pilot.pause()
            await self.type_text(app, pilot, "System text is read by the ship's AI.")
            await self.choose(app, pilot, MultiChoiceScreen, ["speakers"])
            await self.choose(app, pilot, ChoiceScreen, "series")
            self.assertEqual(self.texts(self.third), ["System text is read by the ship's AI."])
            # A speakers note is new to the speaker checks of this book and the later one: asked once.
            self.assertIsInstance(app.screen, ConfirmScreen)
            self.assertIn("Journey 2: every paragraph's speakers; Journey 3", str(app.screen.message))
            await pilot.press("n")
            await pilot.pause()
            self.assertEqual(app.query_one("#notes", DataTable).row_count, 1)
            self.assertIn("Topics: speakers", str(app.query_one("#detail").render()))
            await pilot.press("n")
            await pilot.pause()
            await self.type_text(app, pilot, "The monitoring system is not the AI.")
            await self.choose(app, pilot, MultiChoiceScreen, ["speakers"])
            await self.choose(app, pilot, ChoiceScreen, "book")
            self.assertEqual(self.texts(self.second), ["System text is read by the ship's AI.",
                                                       "The monitoring system is not the AI."])
            self.assertEqual(self.texts(self.third), ["System text is read by the ship's AI."])
            # Removing this book's own note (the new one stays highlighted) asks first.
            self.assertIn("Narrows: System text", str(app.query_one("#detail").render()))
            await pilot.press("r")
            await pilot.pause()
            self.assertIsInstance(app.screen, ConfirmScreen)
            await pilot.press("y")
            await pilot.pause()
            self.assertEqual(self.texts(self.second), ["System text is read by the ship's AI."])

    async def test_an_earlier_books_note_is_changed_from_here_or_where_it_was_written_and_retired(self):
        note_id = series_notes.add(self.first, "Fae sound Irish.", ["voices"], "series")
        app = self.app(self.third)
        async with app.run_test(size=(160, 40)) as pilot:
            self.assertIn("Written in: Journey 1", str(app.query_one("#detail").render()))
            # Corrected where it was written: every book from there on.
            await pilot.press("e")
            await pilot.pause()
            await self.choose(app, pilot, ChoiceScreen, "origin")
            await self.type_text(app, pilot, "Fae sound Dublin Irish.")
            self.assertEqual(self.texts(self.second), ["Fae sound Dublin Irish."])
            # Changed from this book on: the earlier books keep theirs.
            await pilot.press("e")
            await pilot.pause()
            await self.choose(app, pilot, ChoiceScreen, "here")
            await self.type_text(app, pilot, "Fae here sound Welsh.")
            self.assertEqual(self.texts(self.third), ["Fae here sound Welsh."])
            self.assertEqual(self.texts(self.second), ["Fae sound Dublin Irish."])
            table = app.query_one("#notes", DataTable)
            self.assertEqual(table.row_count, 2)  # the retired one is listed, to restore
            retired_row = next(index for index, note in enumerate(app.notes) if note["id"] == note_id)
            table.move_cursor(row=retired_row)
            await pilot.pause()
            self.assertIn("Retired in this book", str(app.query_one("#detail").render()))
            await pilot.press("r")
            await pilot.pause()
            self.assertIsInstance(app.screen, ConfirmScreen)
            await pilot.press("y")
            await pilot.pause()
            self.assertEqual(self.texts(self.third), ["Fae sound Dublin Irish.", "Fae here sound Welsh."])
            # Retiring an earlier book's note asks why (optional).
            table.move_cursor(row=0)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()
            self.assertIsInstance(app.screen, TextEditScreen)
            app.screen.dismiss("Later books change this.")
            await pilot.pause()
            self.assertEqual(self.texts(self.third), ["Fae here sound Welsh."])
            self.assertEqual(series_notes.read(series_notes.book(self.third))["retired"],
                             [{"note": note_id, "reason": "Later books change this."}])

    async def test_c_asks_the_next_analyze_of_each_book_to_check_again_under_the_notes(self):
        series_notes.add(self.first, "The twins take turns.", ["speakers"], "series")
        series_notes.record_checked(self.third, ["attribution"])
        app = self.app(self.second)
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.press("c")
            await pilot.pause()
            self.assertIsInstance(app.screen, ConfirmScreen)
            self.assertIn("Journey 2: every paragraph's speakers", str(app.screen.message))
            self.assertNotIn("Journey 3", str(app.screen.message), "Journey 3 was checked under these notes")
            await pilot.press("y")
            await pilot.pause()
            due = {path.name: series_notes.read_checks(series_notes.book(path))["due"]
                   for path in (self.second, self.third)}
            self.assertEqual(due, {self.second.name: ["attribution"], self.third.name: []})
            await pilot.press("c")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, ConfirmScreen, "nothing is left to ask about")

    async def test_m_sorts_old_accent_guidance_into_notes_in_dialogs(self):
        from unittest.mock import patch
        from epub_tts_narrator import notes_from_instructions
        from epub_tts_narrator.notes_tui import NotesApp
        from epub_tts_narrator.renderer import accent_assignment
        from epub_tts_narrator.tui_widgets import PromptScreen
        from test_old_notes import GUIDANCE, SORTED_GUIDANCE
        from test_series_notes_checks import Replies, settings
        accent_assignment.save_guidance({"directory": self.second}, GUIDANCE)
        app = NotesApp(self.third, config=settings(), client_factory=lambda provider: None)
        with patch.object(notes_from_instructions, "_requests", return_value=Replies(SORTED_GUIDANCE)):
            async with app.run_test(size=(160, 40)) as pilot:
                await pilot.press("m")
                for answer in ("s", "l"):
                    for _ in range(50):
                        if isinstance(app.screen, PromptScreen):
                            break
                        await pilot.pause(0.02)
                    self.assertIsInstance(app.screen, PromptScreen)
                    await pilot.press(answer)
                    await pilot.pause()
                for _ in range(50):
                    if not app.moving:
                        break
                    await pilot.pause(0.02)
                await pilot.pause()
                self.assertEqual(self.texts(self.third), ["Earth characters get real accents."])
                self.assertEqual(app.query_one("#notes", DataTable).row_count, 1)

    async def test_quitting_while_m_asks_a_question_waits_offers_quit_now_and_never_hangs(self):
        from epub_tts_narrator import notes_from_instructions
        from epub_tts_narrator.notes_tui import NotesApp
        from epub_tts_narrator.renderer import accent_assignment
        from epub_tts_narrator.tui_widgets import PromptScreen, QuitWaitScreen
        from unittest.mock import patch
        from test_old_notes import GUIDANCE, SORTED_GUIDANCE
        from test_series_notes_checks import Replies, settings
        accent_assignment.save_guidance({"directory": self.second}, GUIDANCE)
        app = NotesApp(self.third, config=settings(), client_factory=lambda provider: None)
        exits = []
        app.exit_process = exits.append
        with patch.object(notes_from_instructions, "_requests", return_value=Replies(SORTED_GUIDANCE)):
            async with app.run_test(size=(160, 40)) as pilot:
                await pilot.press("m")
                for _ in range(100):
                    if isinstance(app.screen, PromptScreen):
                        break
                    await pilot.pause(0.02)
                self.assertIsInstance(app.screen, PromptScreen)
                await pilot.press("ctrl+q")  # m still waits for an answer: quitting waits too, and says why
                await pilot.pause()
                self.assertIsInstance(app.screen, QuitWaitScreen)
                self.assertTrue(app.is_running)
                await pilot.press("Q")  # Quit now
                for _ in range(100):
                    if not app.is_running:
                        break
                    await pilot.pause(0.02)
            self.assertEqual(app.forced_exit, 130)
        for _ in range(100):  # the question's worker ends once the screen is gone (no hang at exit)
            if not app.moving:
                break
            await asyncio.sleep(0.02)
        self.assertFalse(app.moving)


if __name__ == "__main__":
    unittest.main()
