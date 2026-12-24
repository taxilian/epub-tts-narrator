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


if __name__ == "__main__":
    unittest.main()
