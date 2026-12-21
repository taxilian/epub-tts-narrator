"""Narration stretches: saved compactly, read in windows, joined in order, and read again where the text disagrees."""

import unittest
from unittest.mock import patch

from epub_tts_narrator import narration_spans
from epub_tts_narrator.narration_spans import (apply_found, owners_from_spans, recheck, spans_from_owners,
                                               text_hash, unchecked_runs, windows)


def book(texts, chapters=None):
    chapters = chapters or ["ch1"] * len(texts)
    blocks = [{"id": f"b{index}", "text": text, "chapter_id": chapter, "source": {"tag": "p"}}
              for index, (text, chapter) in enumerate(zip(texts, chapters), 1)]
    return {"source": {"blocks": blocks, "chapters": [
                {"id": chapter, "title": chapter, "block_ids": [b["id"] for b in blocks if b["chapter_id"] == chapter]}
                for chapter in dict.fromkeys(chapters)]},
            "cast": {"characters": [{"id": "wes", "name": "Wes Malcolm", "aliases": [], "description": "the hero"},
                                    {"id": "chris", "name": "Chris Rhodes", "aliases": [], "description": "the son"}]}}


class Answers:
    """Answers each window with ``rows(window_numbers, payload)``; records every request."""

    def __init__(self, rows):
        self.rows, self.payloads = rows, []

    def run(self, system, payload, validate):
        self.payloads.append(payload)
        numbers = [int(line.partition("|")[0]) for line in payload["text"].splitlines()]
        return validate({"r": self.rows(numbers, payload)})


class SpanTests(unittest.TestCase):
    def test_only_an_i_we_or_you_makes_a_character_the_teller(self):
        from epub_tts_narrator.narration_spans import OUTSIDE, by_the_rules
        document = book(["Pul", "He frowns at the thought.", "“I won't,” he says.", "Chapter 2",
                         "We walked on.", "System: Wes Malcolm gains a level.", "He sighs."],
                        ["ch1", "ch1", "ch1", "ch2", "ch2", "ch3", "ch4"])
        blocks = document["source"]["blocks"]
        blocks[3]["source"]["tag"] = "h1"
        owners = {"b1": "chris", "b2": "chris", "b3": "chris", "b4": "wes", "b5": "wes", "b6": "wes", "b7": None}
        views = {"b6": OUTSIDE}
        ruled, ruled_views, moved = by_the_rules(blocks, owners, views, skip={"b4"})
        # A label above third person, and an "I" only inside quoted speech, make no teller: the book's
        # narrator reads it, following that character.
        self.assertEqual([ruled[block_id] for block_id in ("b1", "b2", "b3")], [None] * 3)
        self.assertEqual([ruled_views[block_id] for block_id in ("b1", "b2", "b3")], ["chris"] * 3)
        self.assertEqual(moved, [("b1", "chris")])
        # "We" (any case) keeps its teller; words from outside the story keep their reader; the narrator's stay.
        self.assertEqual((ruled["b4"], ruled["b5"], ruled["b6"], ruled["b7"]), ("wes", "wes", "wes", None))
        self.assertEqual(ruled_views["b6"], OUTSIDE)

    def test_spans_hold_one_teller_per_paragraph_compactly_and_unchanged_text_is_not_read_again(self):
        document = book(["a", "b", "c", "d"])
        blocks = document["source"]["blocks"]
        owners = {"b1": "wes", "b2": "wes", "b3": "chris", "b4": None}
        spans = spans_from_owners(blocks, owners, {"b3": [{"block_id": "b3", "quote": "c"}]})
        self.assertEqual([(span["start"], span["narrator"]) for span in spans],
                         [("b1", "wes"), ("b3", "chris"), ("b4", None)])
        self.assertEqual(owners_from_spans(blocks, spans), owners)
        checked = {block["id"]: text_hash(block["text"]) for block in blocks}
        self.assertEqual(unchecked_runs(blocks, checked), [])
        blocks[2]["text"] = "changed"
        self.assertEqual(unchecked_runs(blocks, checked), [(2, 3)])

    def test_unsure_keeps_the_teller_before_across_window_joins(self):
        document = book(["x" * 30] * 6)
        blocks = document["source"]["blocks"]
        self.assertEqual(windows(blocks, 0, 6, size=70), [(0, 2), (2, 4), (4, 6)])
        found = {0: ("wes", []), 2: ("?", []), 4: ("chris", []), 5: ("?", [])}
        owners, _, _ = apply_found(blocks, {}, found, {}, [(0, 6)], {})
        self.assertEqual([owners[block["id"]] for block in blocks], ["wes"] * 4 + ["chris"] * 2)

    def test_a_clues_chapter_is_read_again_until_the_teller_matches_the_saved_text_after_it(self):
        texts = ["Chris's Perspective", "I walked.", "I hated Wes Malcolm.", "More of me.", "Wes again: I woke.", "I ran."]
        document = book(texts, ["ch1", "ch1", "ch1", "ch1", "ch2", "ch2"])
        blocks = document["source"]["blocks"]
        owners = {block["id"]: "wes" for block in blocks}
        rows = lambda numbers, payload: ([[numbers[0], "c2", numbers[0], "Chris's Perspective"]] if numbers[0] == 1
                                         else [[numbers[0], "?"]])
        answers = Answers(rows)
        with patch.object(narration_spans, "WINDOW_CHARS", 45):
            owners, evidence, _, changed = recheck(document, answers, owners, {}, {}, [(1, "chris", "label")])
        self.assertEqual([owners[block["id"]] for block in blocks], ["chris"] * 6,
                         "a teller still different at a window's end goes on into the next")
        self.assertEqual(evidence["b1"], [{"block_id": "b1", "quote": "Chris's Perspective"}])
        self.assertTrue(all(payload["clue"].startswith("label; it may be told by Chris Rhodes")
                            for payload in answers.payloads))

        owners = {block["id"]: "wes" for block in blocks}
        rows = lambda numbers, payload: ([[1, "c2", 1, "Chris's Perspective"]] if numbers[0] == 1
                                         else [[5, "c1", 5, "Wes again"]] if 5 in numbers else [[numbers[0], "?"]])
        with patch.object(narration_spans, "WINDOW_CHARS", 45):
            owners, _, _, _ = recheck(document, Answers(rows), owners, {}, {}, [(1, "chris", "label")])
        self.assertEqual([owners[block["id"]] for block in blocks], ["chris"] * 4 + ["wes"] * 2)


if __name__ == "__main__":
    unittest.main()


class StyleTests(unittest.TestCase):
    """One narrator for all third person, or a narrator voice per viewpoint (``narration_style``)."""

    def style(self, stretches):
        """``stretches``: [(teller, view, length)], one paragraph each."""
        blocks, owners, views = [], {}, {}
        for index, (teller, view, length) in enumerate(stretches):
            block_id = f"b{index}"
            blocks.append({"id": block_id, "text": "x" * length})
            owners[block_id], views[block_id] = teller, view
        return narration_spans.narration_style(blocks, owners, views)

    def test_two_viewpoints_of_near_equal_billing_each_get_a_narrator_voice_minor_ones_too(self):
        style = self.style([(None, "mara", 500), (None, "tom", 420), (None, "guard", 40), (None, None, 30)])
        self.assertEqual(style["mode"], "viewpoints")
        self.assertEqual(style["viewpoints"], ["mara", "tom", "guard"])
        self.assertAlmostEqual(sum(style["shares"].values()), 1.0)

    def test_one_viewpoint_with_more_than_three_times_any_others_share_keeps_one_narrator(self):
        style = self.style([(None, "mara", 700), (None, "tom", 200), (None, "guard", 100)])
        self.assertEqual((style["mode"], style["reason"]), ("single", "one main viewpoint"))
        # A third of the largest share is enough to be a main viewpoint.
        self.assertEqual(self.style([(None, "mara", 600), (None, "tom", 200)])["mode"], "viewpoints")

    def test_the_books_own_narrator_takes_part_so_small_side_threads_keep_one_narrator(self):
        style = self.style([(None, None, 900), (None, "pul", 60), (None, "rezlar", 30)])
        self.assertEqual((style["mode"], style["reason"]), ("single", "no main viewpoint"))

    def test_any_first_person_telling_in_the_story_keeps_one_narrator_for_all_third_person(self):
        style = self.style([("thedeim", None, 100), (None, "pul", 500), (None, "rezlar", 450)])
        self.assertEqual((style["mode"], style["reason"]), ("single", "first person"))
        # An "I" outside the story (an author's note, a letter) is no first-person viewpoint.
        style = self.style([("author", narration_spans.OUTSIDE, 100), (None, "pul", 500), (None, "rezlar", 450)])
        self.assertEqual(style["mode"], "viewpoints")

    def test_reads_name_the_character_a_third_person_stretch_follows_and_an_i_outside_the_story(self):
        document = book(["Wes ran.", "Chris sat.", "I wrote this note."])
        blocks = document["source"]["blocks"]
        numbers = {block["id"]: index for index, block in enumerate(blocks, 1)}
        answers = Answers(lambda numbers, payload: [[1, "-", "c1"], [2, "-", "c2"], [3, "c1", 3, "I wrote", "o"]])
        found = narration_spans.read_window(document, answers, blocks, (0, 3), numbers)
        self.assertEqual([(index, teller, view) for index, teller, _, view in found],
                         [(0, None, "wes"), (1, None, "chris"), (2, "wes", narration_spans.OUTSIDE)])
        views = {}
        owners, _, _ = apply_found(blocks, {}, {index: (teller, evidence, view) for index, teller, evidence, view in found},
                                   {}, [(0, 3)], {}, views)
        spans = spans_from_owners(blocks, owners, views=views)
        self.assertEqual([(span["narrator"], span.get("view")) for span in spans],
                         [(None, "wes"), (None, "chris"), ("wes", narration_spans.OUTSIDE)])
        self.assertEqual(narration_spans.views_from_spans(blocks, spans), views)
