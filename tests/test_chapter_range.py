"""A book made from some chapters of an EPUB: --first-chapter / --last-chapter."""

from __future__ import annotations

import unittest

from epub_tts_narrator import chapter_range


def source(*titles):
    chapters, blocks = [], []
    for number, title in enumerate(titles, 1):
        identifier = f"ch{number:04d}"
        block = f"b{number:06d}"
        chapters.append({"id": identifier, "title": title, "source_href": f"OEBPS/file{number:04d}.xhtml",
                         "block_ids": [block]})
        blocks.append({"id": block, "chapter_id": identifier, "text": f"Text of {title}.",
                       "source": {"href": f"OEBPS/file{number:04d}.xhtml", "element_id": None, "tag": "p"}})
    return {"book": {"id": "x", "title": "Omnibus", "authors": [], "language": "en"}, "chapters": chapters,
            "blocks": blocks, "exclusions": [], "warnings": [], "extraction_policy": "p"}


class ChapterRangeTests(unittest.TestCase):
    def test_first_last_or_both_keep_only_those_chapters_with_the_epubs_ids(self):
        whole = source("Prologue", "Book Two: Chapter 1", "Chapter 2", "Afterword")
        cases = {("Book two: chapter  1", None): ["ch0002", "ch0003", "ch0004"],
                 (None, "Chapter 2"): ["ch0001", "ch0002", "ch0003"],
                 ("Chapter 2", "chapter 2"): ["ch0003"]}
        for (first, last), kept in cases.items():
            with self.subTest(first=first, last=last):
                result = chapter_range.select(whole, first, last)
                self.assertEqual([chapter["id"] for chapter in result["chapters"]], kept)
                self.assertEqual([block["chapter_id"] for block in result["blocks"]], kept)
                # The chapters' own titles are saved, not the typed spelling.
                saved = result["chapter_range"]
                self.assertEqual((saved["first"] is None, saved["last"] is None), (first is None, last is None))
                self.assertTrue(all(title in {"Book Two: Chapter 1", "Chapter 2"} for title in saved.values() if title))
                errors = []
                chapter_range.validate(result, lambda path, message: errors.append(path))
                self.assertEqual(errors, [])
        before_and_after = chapter_range.select(whole, "Chapter 2", "Chapter 2")["exclusions"]
        self.assertEqual([entry["reason"] for entry in before_and_after],
                         [chapter_range.BEFORE_REASON] * 2 + [chapter_range.AFTER_REASON])
        self.assertIs(chapter_range.select(whole), whole)
        self.assertNotIn("chapter_range", whole)

    def test_a_title_that_names_no_chapter_or_several_or_the_wrong_order_is_refused(self):
        whole = source("Interlude", "Chapter One", "Interlude", "Chapter Two")
        with self.assertRaisesRegex(ValueError, "no chapter of this EPUB is titled 'Chapter Thre'.*'Chapter One'"):
            chapter_range.select(whole, "Chapter Thre")
        with self.assertRaisesRegex(ValueError, "2 chapters of this EPUB are titled 'Interlude' \\(chapters 1, 3\\)"):
            chapter_range.select(whole, last="Interlude")
        with self.assertRaisesRegex(ValueError, "comes after --last-chapter"):
            chapter_range.select(whole, "Chapter Two", "Chapter One")

    def test_an_update_keeps_the_saved_range_unless_an_option_replaces_one_end(self):
        saved = {"first": "Chapter One", "last": None}
        grown = source("Prologue", "Chapter One", "Chapter Two", "Chapter Three")
        self.assertEqual([c["title"] for c in chapter_range.for_book(grown, saved)["chapters"]],
                         ["Chapter One", "Chapter Two", "Chapter Three"])
        self.assertEqual([c["title"] for c in chapter_range.for_book(grown, saved, last="Chapter Two")["chapters"]],
                         ["Chapter One", "Chapter Two"])
        self.assertIs(chapter_range.for_book(grown, None), grown)

    def test_a_malformed_saved_range_is_reported(self):
        for value in ({"first": None, "last": None}, {"first": ""}, ["One"], {"first": "One", "last": 3}):
            with self.subTest(value=value):
                errors = []
                chapter_range.validate({**source("One"), "chapter_range": value},
                                       lambda path, message: errors.append(path))
                self.assertEqual(errors, ["source.chapter_range"])


class ChoosingChaptersTests(unittest.TestCase):
    """The option given bare, or a title no chapter has, opens the EPUB's chapter list."""

    def setUp(self):
        self.whole = source("Prologue", "Interlude", "Book Two: Arrival", "Interlude", "Book Two: The End")
        self.asked = []

    def answering(self, *answers):
        answers = list(answers)

        def choose(view):
            self.asked.append(view)
            return answers.pop(0)
        return choose

    def test_a_bare_option_offers_every_chapter_and_the_last_from_the_first_on(self):
        result = chapter_range.select(self.whole, chapter_range.ASK, chapter_range.ASK, choose=self.answering(2, 2))
        first, last = self.asked
        self.assertEqual([row["label"] for row in first["options"]],
                         ["1. Prologue", "2. Interlude", "3. Book Two: Arrival", "4. Interlude", "5. Book Two: The End"])
        self.assertEqual([row["label"] for row in last["options"]],
                         ["3. Book Two: Arrival", "4. Interlude", "5. Book Two: The End"])
        self.assertEqual(result["chapter_range"], {"first": "Book Two: Arrival", "last": "Book Two: The End"})
        # A title two chapters share cannot be saved as a range's end, so it cannot be chosen.
        self.assertEqual([row["disabled"] for row in first["options"]], [False, True, False, True, False])
        self.assertIn("another chapter has this title", first["options"][1]["detail"])
        self.assertEqual(first["options"][0]["detail"], "1 paragraph")
        self.assertIn("--first-chapter", first["title"])

    def test_a_title_no_chapter_has_opens_the_list_filtered_by_it(self):
        result = chapter_range.select(self.whole, "book two arival", choose=self.answering(2))
        self.assertEqual(self.asked[0]["filter"], "book two arival")
        self.assertEqual(result["chapter_range"]["first"], "Book Two: Arrival")
        # A title that matches is used without asking.
        self.asked.clear()
        chapter_range.select(self.whole, "book two: the end", choose=self.answering())
        self.assertEqual(self.asked, [])

    def test_no_choice_stops_and_nobody_to_ask_keeps_the_typed_titles_rule(self):
        with self.assertRaisesRegex(ValueError, "--first-chapter: no chapter chosen"):
            chapter_range.select(self.whole, chapter_range.ASK, choose=self.answering(None))
        nobody = self.answering(chapter_range.NOBODY, chapter_range.NOBODY)
        with self.assertRaisesRegex(ValueError, "--last-chapter needs a chapter title here"):
            chapter_range.select(self.whole, last=chapter_range.ASK, choose=nobody)
        with self.assertRaisesRegex(ValueError, "no chapter of this EPUB is titled 'Book Too'"):
            chapter_range.select(self.whole, "Book Too", choose=nobody)
        with self.assertRaisesRegex(ValueError, "2 chapters of this EPUB are titled 'Interlude'"):
            chapter_range.select(self.whole, "Interlude", choose=self.answering())

    def test_the_front_end_answers_by_index_and_a_terminal_by_number_or_words(self):
        import contextlib
        import io
        from unittest.mock import patch
        from epub_tts_narrator.question_channel import question_host
        asked = []
        with question_host(lambda question: asked.append(question) or "4"):
            result = chapter_range.select(self.whole, chapter_range.ASK)
        self.assertEqual((asked[0].kind, result["chapter_range"]["first"]), ("choice", "Book Two: The End"))

        view = chapter_range.chapter_view(self.whole["chapters"], "--first-chapter")
        printed = io.StringIO()
        with patch("sys.stdin", io.StringIO("book two\n2\n3\n")), contextlib.redirect_stderr(printed):
            self.assertEqual(chapter_range._ask_on_line(view), 2)
        shown = printed.getvalue()
        self.assertIn("matching 'book two'", shown)
        self.assertIn("Chapter 2 cannot be chosen here.", shown)
        with patch("sys.stdin", io.StringIO("\n")), contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(chapter_range._ask_on_line(view))
        with patch("sys.stdin", io.StringIO("")):
            self.assertIs(chapter_range.ask_choice(view), chapter_range.NOBODY)


class ChapterListScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_full_screen_list_opens_filtered_and_skips_what_cannot_be_chosen(self):
        from textual.app import App
        from epub_tts_narrator.question_channel import Question
        from epub_tts_narrator.tui_questions import screen_for
        whole = source("Interlude", "Book Two: Arrival", "Interlude", "Book Two: The End")
        view = chapter_range.chapter_view(whole["chapters"], "--first-chapter", "interlude book")
        chosen = []

        class Host(App):
            def on_mount(self):
                self.push_screen(screen_for(Question("choice", view)), chosen.append)

        app = Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            self.assertEqual(app.screen.query_one("#choice-filter").value, "interlude book")
            await pilot.press("ctrl+a", "ctrl+k", *"two", "down", "enter")
            await pilot.pause()
        self.assertEqual(chosen, [3])
        app = Host()
        view["filter"] = "interlude"
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")  # Every matching chapter shares its title: nothing to choose.
            await pilot.pause()
            self.assertEqual(chosen, [3])


if __name__ == "__main__":
    unittest.main()
