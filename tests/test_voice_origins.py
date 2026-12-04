"""Every voice records where it came from, and the cast screen and review-ui say so (``voice_origins``)."""

from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import unittest

from epub_tts_narrator import voice_origins
from epub_tts_narrator.book_update import rebind_citations
from epub_tts_narrator.character_merge import carried_voice
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.renderer.cast_tui_model import detail_sections
from epub_tts_narrator.voice_prompt_refresh import _record_context
from cast_tui_fixtures import cast_rows
from test_contracts import valid_document


def with_origin(document, voice_id="v1", **origin):
    document = deepcopy(document)
    voice = next(item for item in document["cast"]["voices"] if item["id"] == voice_id)
    voice["origin"] = {"kind": "casting", "evidence": [{"block_id": "b1", "quote": "“Hello.”"}], **origin}
    return document


class RecordTests(unittest.TestCase):
    def test_a_quote_is_an_exact_piece_of_its_paragraph_cut_at_a_word(self):
        text = "  " + " ".join(f"word{number}" for number in range(60))
        found = voice_origins.citation(text, "b9")
        self.assertTrue(text.find(found["quote"]) == 2 and len(found["quote"]) <= voice_origins.QUOTE_LIMIT)
        self.assertFalse(found["quote"].endswith(" ") or found["quote"].startswith(" "))
        self.assertTrue(found["quote"].split()[-1].startswith("word"), "cut between words")
        self.assertEqual(voice_origins.citation("Say “Hi.” now", "b1", 4, 9), {"block_id": "b1", "quote": "“Hi.”"})
        self.assertIsNone(voice_origins.citation("   ", "b1"))

    def test_the_contract_checks_kind_quotes_and_fields(self):
        self.assertEqual(validate_document(with_origin(valid_document(), reason="New character Mara.")), [])
        self.assertEqual(validate_document(with_origin(valid_document(), evidence=[])), [],
                         "a passage later edited out of the book leaves none")
        errors = validate_document(with_origin(valid_document(), kind="guess"))
        self.assertTrue(any("cast.voices[1].origin.kind" in error for error in errors), errors)
        errors = validate_document(with_origin(valid_document(), evidence=[{"block_id": "b1", "quote": "Goodbye"}]))
        self.assertTrue(any("origin.evidence[0].quote" in error for error in errors), errors)
        errors = validate_document(with_origin(valid_document(), note="x"))
        self.assertTrue(any("cast.voices[1].origin" in error for error in errors), errors)

    def test_a_fresh_analysis_fills_only_its_own_voices_without_one(self):
        document = valid_document()
        document["cast"]["voices"][0]["series_origin"] = {"kind": "series_casting_reuse"}
        filled = voice_origins.fill(document, "narrator_read")
        voices = {voice["id"]: voice for voice in filled["cast"]["voices"]}
        self.assertNotIn("origin", voices["vn"], "an earlier book's voice cites none of this book")
        self.assertEqual(voices["v1"]["origin"], {"kind": "narrator_read", "reason": "New character Mara.",
                                                  "evidence": [{"block_id": "b1", "quote": "“Hello.”"}]})
        self.assertEqual(validate_document(filled), [])
        # Casting cites the quotation it found the character by; a recorded origin is kept.
        self.assertEqual(voice_origins.fill(document, "casting")["cast"]["voices"][1]["origin"]["evidence"],
                         [{"block_id": "b1", "quote": "Mara"}])
        kept = with_origin(document, kind="person")
        self.assertEqual(voice_origins.fill(kept, "narrator_read"), kept)

    def test_another_books_copy_and_a_design_request_carry_no_origin(self):
        voice = with_origin(valid_document())["cast"]["voices"][1]
        self.assertNotIn("origin", carried_voice(voice, series_id="s", source_fingerprint="f"))
        self.assertNotIn("origin", carried_voice(dict(voice, series_origin={}), series_id="s", source_fingerprint="f"))
        self.assertNotIn("origin", _record_context(voice, {}))

    def test_a_book_update_moves_its_citation_with_the_paragraph(self):
        document = with_origin(valid_document())
        comparison = {"removed_blocks": ["b1"], "block_map": {"b1": ["b7"]},
                      "source": {"blocks": [{"id": "b7", "text": "Mara said, “Hello.”"}]}}
        moved = rebind_citations(document["cast"], comparison)
        self.assertEqual(moved["voices"][1]["origin"]["evidence"], [{"block_id": "b7", "quote": "“Hello.”"}])
        comparison["source"]["blocks"][0]["text"] = "Mara left."
        self.assertEqual(rebind_citations(document["cast"], comparison)["voices"][1]["origin"]["evidence"], [])


class DescribeTests(unittest.TestCase):
    def test_a_recorded_origin_names_the_chapter_paragraph_and_quote(self):
        document = with_origin(valid_document(), reason="New character Mara.")
        document["source"]["blocks"][1]["text"] = "Later: “Hello.”"
        document["segments"][2]["text"], document["segments"][2]["end"] = "Later: “Hello.”", 15
        document["cast"]["voices"][1]["origin"]["evidence"] = [{"block_id": "b2", "quote": "“Hello.”"}]
        self.assertEqual(voice_origins.describe(document, "v1"),
                         "Chapter 1 “Chapter One”, paragraph 2: ““Hello.”” (casting found this character here)"
                         " — New character Mara.")
        document["cast"]["voices"][1]["origin"]["evidence"] = []
        self.assertEqual(voice_origins.describe(document, "v1"),
                         "No passage (it has since left the book): casting found this character here"
                         " — New character Mara.")

    def test_an_older_book_shows_the_first_line_and_an_earlier_books_voice_says_so(self):
        document = valid_document()
        self.assertEqual(voice_origins.describe(document, "v1"),
                         "Not recorded (made before origins were kept); "
                         "Chapter 1 “Chapter One”, paragraph 1: ““Hello.”” (its first line)")
        document["cast"]["voices"][1]["series_origin"] = {"kind": "series_casting_reuse"}
        self.assertEqual(voice_origins.describe(document, "v1", earlier_book="Book One"),
                         "An earlier book of the series (Book One): its voice, carried into this book")
        self.assertEqual(voice_origins.describe(document, "missing"), "")

    def test_a_long_quote_is_shortened_for_the_screen(self):
        document = with_origin(valid_document())
        long = "word " * 60
        document["source"]["blocks"][1]["text"] = long
        document["segments"][2]["text"], document["segments"][2]["end"] = long, len(long)
        document["cast"]["voices"][1]["origin"]["evidence"] = [{"block_id": "b2", "quote": long.strip()}]
        text = voice_origins.describe(document, "v1")
        self.assertIn("…”", text)
        self.assertLess(len(text), 200)


class CastDetailsTests(unittest.TestCase):
    def test_the_details_show_where_the_voice_came_from(self):
        rows = cast_rows()
        row = dict(rows[0], origin="Chapter 7 “The Gate”, paragraph 4: “Halt!” (the narrator read found this "
                                   "character speaking here)")
        sections = {title: (value, key) for title, value, key in detail_sections(row, rows, "accepted", "")}
        self.assertEqual(sections["Created from"], (row["origin"], ""))
        self.assertNotIn("Created from", {title for title, _, _ in detail_sections(rows[0], rows, "accepted", "")})

    def test_the_casting_session_describes_each_row_from_its_bundle(self):
        from epub_tts_narrator.renderer.book_context import resolve_book_config
        from epub_tts_narrator.renderer.bundle import load_bundle
        from epub_tts_narrator.renderer.casting import CastingSession
        from epub_tts_narrator.renderer.config import DEFAULTS
        from audition_fixtures import prepare_bundle
        from test_renderer_accent_assignment import EXAMPLE
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name) / "book"
        shutil.copytree(EXAMPLE, directory)
        bundle = prepare_bundle(load_bundle(directory))
        character = bundle["cast"]["characters"][0]
        first = next(row for chapter in bundle["chapters"] for row in chapter["rows"]
                     if row.get("voice_id") == character["voice_id"])
        bundle["cast"]["voices"] = [dict(voice, origin={"kind": "split", "reason": "Split off.", "evidence": [
            {"block_id": first["block_id"], "quote": first["text"].strip()}]})
            if voice["id"] == character["voice_id"] else voice for voice in bundle["cast"]["voices"]]
        session = CastingSession(bundle, resolve_book_config(bundle, deepcopy(DEFAULTS)), notify=lambda _: None)
        self.addCleanup(session.close)
        rows = {row["voice_id"]: row for row in session.rows()}
        number = next(index for index, chapter in enumerate(bundle["chapters"], 1)
                      if any(row["id"] == first["id"] for row in chapter["rows"]))
        self.assertTrue(rows[character["voice_id"]]["origin"].startswith(f"Chapter {number} “"))
        self.assertIn("(a check found this character's lines under another entry", rows[character["voice_id"]]["origin"])
        self.assertTrue(all(row["origin"] for row in rows.values()), "every row says something")


class ReviewUiTests(unittest.TestCase):
    def test_a_passages_details_say_where_its_voice_came_from(self):
        from epub_tts_narrator.review_tui import ReviewApp
        from tests.test_review_tui import RevisionStub, publish_book
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory, document = publish_book(Path(temporary.name))
        app = ReviewApp(directory, document, revise_directories=RevisionStub(directory),
                        related_directories=lambda directories: [directory])
        spoken = next(row for row in app.document["segments"] if row["kind"] == "dialogue" and row.get("voice_id"))
        app.info_segment_id = spoken["id"]
        lines = [text for _, text in app.detail_rows()]
        self.assertIn("Voice 1 created from: " + app.voice_origin(spoken["voice_id"]), lines)
        self.assertTrue(app.voice_origin(spoken["voice_id"]).startswith("Not recorded"), "an older book")


if __name__ == "__main__":
    unittest.main()
