"""A person's series notes: scope, inheritance down the book chain, retiring, narrowing, limits."""

import json
from pathlib import Path
import unittest

from epub_tts_narrator import series_notes
from test_book_voice_workflow import BookFixture


class SeriesNotesTests(BookFixture):
    def setUp(self):
        super().setUp()
        self.first, self.second, self.third, self.sibling = (
            Path(book["directory"]) for book in self.lineage())

    def texts(self, directory, **kwargs):
        return [note["text"] for note in series_notes.in_effect(directory, **kwargs)]

    def test_a_series_note_reaches_every_later_book_and_a_book_note_stays_in_its_book(self):
        series_notes.add(self.first, "System labels are read by the ship's AI.", ["speakers"], "series")
        series_notes.add(self.first, "Riva appears only in the prologue.", ["cast"], "book")
        self.assertEqual(self.texts(self.first), ["System labels are read by the ship's AI.",
                                                  "Riva appears only in the prologue."])
        for later in (self.second, self.third, self.sibling):
            with self.subTest(book=later.name):
                self.assertEqual(self.texts(later), ["System labels are read by the ship's AI."])
        note = series_notes.in_effect(self.third)[0]
        self.assertEqual((note["book"]["title"], note["own"]), ("Journey 1", False))

    def test_retiring_stops_a_note_from_that_book_on_and_restoring_brings_it_back(self):
        note_id = series_notes.add(self.first, "Little lights are Stell's sister.", ["cast"], "series")
        series_notes.retire(self.second, note_id, "Later little lights are other people.")
        self.assertEqual(self.texts(self.second), [])
        self.assertEqual(self.texts(self.third), [])
        self.assertEqual(self.texts(self.first), ["Little lights are Stell's sister."])
        self.assertEqual(self.texts(self.sibling), ["Little lights are Stell's sister."])
        retired = series_notes.in_effect(self.second, retired_here=True)
        self.assertEqual(retired[0]["retired"], "Later little lights are other people.")
        self.assertEqual(series_notes.in_effect(self.third, retired_here=True), [])  # retired in book 2, not here
        with self.assertRaisesRegex(ValueError, "remove it instead"):
            series_notes.retire(self.first, note_id)
        series_notes.restore(self.second, note_id)
        self.assertEqual(self.texts(self.third), ["Little lights are Stell's sister."])

    def test_a_narrowing_note_is_listed_right_after_the_note_it_narrows(self):
        broad = series_notes.add(self.first, "System text is read by the ship's AI.", ["speakers"], "series")
        series_notes.add(self.first, "Horde all hiss.", ["voices"], "series")
        series_notes.add(self.second, "The monitoring system's messages are not the AI.", ["speakers"], "series",
                         narrows=broad)
        self.assertEqual(self.texts(self.third), ["System text is read by the ship's AI.",
                                                  "The monitoring system's messages are not the AI.",
                                                  "Horde all hiss."])
        with self.assertRaisesRegex(ValueError, "in effect"):
            series_notes.add(self.first, "Narrows a later note.", ["speakers"], "series", narrows="note_missing")

    def test_a_note_is_corrected_where_it_was_written_or_replaced_from_a_later_book_on(self):
        note_id = series_notes.add(self.first, "Fae sound Irish.", ["voices"], "series")
        series_notes.edit(self.third, note_id, text="Fae sound Dublin Irish.")
        self.assertEqual(self.texts(self.second), ["Fae sound Dublin Irish."])
        self.assertEqual(series_notes.read(series_notes.book(self.third))["notes"], [])
        new_id = series_notes.replace_from_here(self.third, note_id, "Fae here sound Welsh.", ["voices"], "book")
        self.assertEqual(self.texts(self.third), ["Fae here sound Welsh."])
        self.assertEqual(self.texts(self.second), ["Fae sound Dublin Irish."])
        series_notes.edit(self.third, new_id, scope="series", topics=["voices", "cast"])
        note = series_notes.in_effect(self.third)[0]
        self.assertEqual((note["scope"], note["topics"], note["own"]), ("series", ["cast", "voices"], True))
        series_notes.remove(self.third, new_id)
        self.assertEqual(self.texts(self.third), [])

    def test_a_new_book_reads_with_the_series_notes_it_inherits(self):
        series_notes.add(self.first, "Horde all hiss.", ["voices"], "series")
        series_notes.add(self.second, "Riva appears only in the prologue.", ["cast"], "book")
        series_notes.add(self.second, "The twins take turns.", ["speakers", "cast"], "series")
        self.assertEqual(series_notes.for_read(self.second),
                         [("Horde all hiss.", ["voices"]), ("Riva appears only in the prologue.", ["cast"]),
                          ("The twins take turns.", ["speakers", "cast"])])
        self.assertEqual(series_notes.for_read(self.second, new_book=True),
                         [("Horde all hiss.", ["voices"]), ("The twins take turns.", ["speakers", "cast"])])

    def test_notes_are_never_cut_a_full_topic_is_refused_and_nothing_is_written(self):
        with self.assertRaisesRegex(ValueError, "never cut"):
            series_notes.add(self.first, "x" * (series_notes.MAX_NOTE + 1), ["cast"], "series")
        for text, topics, scope in (("  ", ["cast"], "series"), ("Fine.", [], "series"),
                                    ("Fine.", ["mood"], "series"), ("Fine.", ["cast"], "forever")):
            with self.subTest(text=text, topics=topics, scope=scope), self.assertRaises(ValueError):
                series_notes.add(self.first, text, topics, scope)
        for number in range(4):
            series_notes.add(self.first, f"{number} " + "y" * 950, ["cast"], "series")
        path = self.first / series_notes.FILENAME
        saved = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "cast notes in effect here would be"):
            series_notes.add(self.first, "z" * 300, ["cast"], "series")
        self.assertEqual(path.read_bytes(), saved)
        series_notes.add(self.first, "z" * 300, ["voices"], "series")  # another topic has room

    def test_a_notes_file_of_another_book_is_refused(self):
        series_notes.add(self.first, "A note.", ["cast"], "series")
        (self.second / series_notes.FILENAME).write_bytes((self.first / series_notes.FILENAME).read_bytes())
        with self.assertRaisesRegex(ValueError, "another book"):
            series_notes.in_effect(self.second)
        lines = []
        series_notes.announce(self.second, lines.append)  # a command goes on, saying why
        self.assertIn("could not be read", lines[0])

    def test_the_opening_line_counts_the_notes_by_book(self):
        lines = []
        series_notes.announce(self.third, lines.append)
        self.assertEqual(lines, [])
        series_notes.add(self.first, "One.", ["cast"], "series")
        series_notes.add(self.first, "Two.", ["voices"], "series")
        series_notes.add(self.second, "Three.", ["narration"], "series")
        series_notes.add(self.third, "Four.", ["delivery"], "book")
        series_notes.record_checked(self.third, ["directions"])
        series_notes.announce(self.third, lines.append)
        self.assertEqual(lines, ["Series notes in effect: 4 (Journey 1: 2, Journey 2: 1, Journey 3: 1); "
                                 "epub-tts-narrator notes book-03 lists and edits them."])
        lines.clear()
        series_notes.announce_new_book(self.third, lines.append)
        self.assertIn("inherits: 3 (from Journey 1, Journey 2)", lines[0])
        saved = json.loads((self.first / series_notes.FILENAME).read_text())
        self.assertEqual(saved["book_id"], "book-1")

    def test_the_notes_command_prints_the_notes_in_effect_without_a_terminal(self):
        import contextlib
        import io
        from epub_tts_narrator.cli import main
        first = series_notes.add(self.first, "Horde all hiss.", ["voices"], "series")
        series_notes.add(self.second, "Wes's monitor is not the AI.", ["speakers", "narration"], "book")
        series_notes.retire(self.second, first, "Not in this book.")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["notes", str(self.second), "--plain"]), 0)
        self.assertEqual(output.getvalue().splitlines(), [
            "Series notes for Journey 2:",
            "1. [Journey 1; retired here; voices]",
            "   Horde all hiss.",
            "2. [this book; this book only; narration, speakers]",
            "   Wes's monitor is not the AI."])


if __name__ == "__main__":
    unittest.main()
