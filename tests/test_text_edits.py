"""A person's corrections of a passage's words (review-ui ``x``): the edit rules and every rerun keeping them."""

import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.analysis_directory import _completed_directory, fresh_registry, publish_directory
from epub_tts_narrator.analysis_revision import revise_directories
from epub_tts_narrator.book_update import compare_sources, merge_update, reread_comparison
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.inline_performance import project_segments
from epub_tts_narrator.performance_plan import text_sha256, validate_performance
from epub_tts_narrator.series import link_analysis
from epub_tts_narrator.spoken_text import build_spoken, validate_normalization
from epub_tts_narrator.text_edits import BASIS, book_words, carry, corrected, edit_spoken_text, person_edits, restore
from test_attribution_verification import AuditClient
from test_attribution_verification_cli import AttributionCLIHarness
from test_contracts import valid_document


def spoken(segment):
    return build_spoken(segment)[0]


def corrected_document(document, segment_id, text):
    """``document`` with a person's correction of one passage's words."""
    result = deepcopy(document)
    index = next(position for position, row in enumerate(result["segments"]) if row["id"] == segment_id)
    result["segments"][index] = edit_spoken_text(result["segments"][index], text)
    return result


class EditRuleTests(unittest.TestCase):
    def setUp(self):
        self.document = valid_document()
        self.narration = self.document["segments"][0]  # "Mara said softly, "
        self.short = self.document["segments"][2]      # "They left."

    def test_a_typo_fix_replaces_the_word_and_keeps_the_book_text(self):
        result = edit_spoken_text(self.short, "They lft.")
        self.assertEqual(result["text"], "They left.")
        self.assertEqual(spoken(result), "They lft.")
        self.assertEqual(person_edits(result), [{"start": 5, "end": 9, "original": "left", "replacement": "lft",
                                                 "direction": "", "reason": person_edits(result)[0]["reason"],
                                                 "basis": BASIS}])
        self.assertTrue(corrected(result))
        self.assertEqual(book_words(result), "They left.")
        self.assertEqual(self.short["text"], "They left.", "the input passage is not changed")

    def test_a_deleted_or_inserted_word_is_widened_to_its_neighbour_so_no_edit_drops_all_its_words(self):
        doubled = edit_spoken_text(self.short, "They left the the house.")
        cleaned = edit_spoken_text(doubled, "They left the house.")
        self.assertEqual(spoken(cleaned), "They left the house.")
        removed = edit_spoken_text(self.narration, "Mara softly, ")
        self.assertEqual([(edit["original"], edit["replacement"]) for edit in person_edits(removed)],
                         [("Mara said", "Mara")])
        punctuation = edit_spoken_text(self.narration, "Mara said softly ")
        self.assertEqual([(edit["original"], edit["replacement"]) for edit in person_edits(punctuation)],
                         [("softly,", "softly")])
        for edit in person_edits(removed) + person_edits(punctuation):
            self.assertTrue(any(character.isalnum() for character in edit["original"]))
            self.assertTrue(any(character.isalnum() for character in edit["replacement"]))

    def test_the_outer_spaces_stay_and_a_typed_line_break_is_a_space(self):
        result = edit_spoken_text(self.narration, "  Mara said\nsoftly,  ")
        self.assertEqual(spoken(result), "Mara said softly, ")
        self.assertFalse(corrected(result), "the same words are no correction")
        self.assertEqual(spoken(edit_spoken_text(self.narration, "Mara\nsaid quietly,")), "Mara said quietly, ")

    def test_text_without_words_or_with_control_syntax_is_refused(self):
        for text, message in (("…", "without words"), ("They [left].", "brackets"), ("They <left>.", "brackets")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                edit_spoken_text(self.short, text)

    def test_empty_text_or_the_book_words_typed_back_restore_the_book(self):
        result = edit_spoken_text(self.short, "They lft.")
        for text in ("", "   ", "They left."):
            with self.subTest(text=text):
                restored = edit_spoken_text(result, text)
                self.assertFalse(corrected(restored))
                self.assertNotIn("speech_normalization", restored)
                self.assertNotIn("spoken_text", restored)
        self.assertEqual(restore(result), edit_spoken_text(result, ""))

    def test_a_correction_over_a_spelling_edit_rewrites_it_whole_and_keeps_its_direction(self):
        row = deepcopy(self.short)
        row["speech_normalization"] = {"version": 1, "edits": [
            {"start": 0, "end": 4, "original": "They", "replacement": "Theeey", "direction": "drawn out",
             "reason": "Stretched in the book."}]}
        row["spoken_text"] = "Theeey left."
        result = edit_spoken_text(row, "Theeey lfet.")
        self.assertEqual([edit.get("basis") for edit in result["speech_normalization"]["edits"]], [None, BASIS])
        merged = edit_spoken_text(row, "Theey left.")
        self.assertEqual(merged["speech_normalization"]["edits"],
                         [{"start": 0, "end": 4, "original": "They", "replacement": "Theey",
                           "direction": "drawn out", "reason": person_edits(merged)[0]["reason"], "basis": BASIS}])
        self.assertEqual(book_words(result), "Theeey left.", "the book's words keep the model's respelling")

    def test_controls_outside_the_changed_words_keep_their_place(self):
        row = deepcopy(self.short)
        row["performance_controls"] = validate_performance(
            {"version": 1, "text_sha256": text_sha256("They left."),
             "controls": [{"kind": "pause", "offset": 4, "duration_ms": 300},
                          {"kind": "delivery", "start": 5, "end": 9, "text": "left", "tag": "emphasis"}]},
            "They left.")
        result = edit_spoken_text(row, "They had left.")
        controls = result["performance_controls"]
        self.assertEqual(controls["text_sha256"], text_sha256("They had left."))
        # "had" joins the word before it ("They" -> "They had"): the pause after "They" now follows that
        # edit, and the emphasis outside it stays on "left".
        self.assertEqual(sorted((control["kind"], control.get("offset"), control.get("text"))
                                for control in controls["controls"]),
                         [("delivery", None, "left"), ("pause", 8, None)])
        fixed = edit_spoken_text(row, "They lft.")
        self.assertEqual([(control["kind"], control.get("text")) for control in fixed["performance_controls"]["controls"]],
                         [("pause", None), ("delivery", "lft")], "the emphasis stays on the corrected word")

    def test_only_a_persons_edit_may_omit_its_direction(self):
        row = edit_spoken_text(self.short, "They lft.")
        validate_normalization(row)
        edit = row["speech_normalization"]["edits"][0]
        for change, message in (({"basis": "model"}, "basis"), ({"basis": None}, "basis")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                validate_normalization(dict(row, speech_normalization={"version": 1, "edits": [dict(edit, **change)]}))
        without = {key: value for key, value in edit.items() if key != "basis"}
        with self.assertRaisesRegex(ValueError, "direction"):
            validate_normalization(dict(row, speech_normalization={"version": 1, "edits": [without]}))
        document = valid_document()
        document["segments"][2] = row
        self.assertEqual(validate_document(document), [])


class CarryTests(unittest.TestCase):
    def setUp(self):
        self.saved = corrected_document(valid_document(), "s3", "They lft.")

    def test_a_rebuild_that_lost_a_correction_gets_it_back_and_a_present_one_is_left_alone(self):
        rebuilt = valid_document()
        result, report = carry(self.saved, rebuilt)
        self.assertEqual(spoken(result["segments"][2]), "They lft.")
        self.assertEqual(report, {"restored": 1, "lost": []})
        self.assertEqual(rebuilt, valid_document(), "the input is not changed")
        again, report = carry(self.saved, result)
        self.assertEqual((again, report), (result, {"restored": 0, "lost": []}))

    def test_a_newer_correction_of_the_same_words_stands(self):
        newer = corrected_document(valid_document(), "s3", "They leftt.")
        result, report = carry(self.saved, newer)
        self.assertEqual(spoken(result["segments"][2]), "They leftt.")
        self.assertEqual(report["restored"], 0)

    def test_a_re_slicing_projection_keeps_a_persons_edit_and_its_basis(self):
        original = [row for row in self.saved["segments"] if row["block_id"] == "b2"]
        pieces = [dict(deepcopy(original[0]), id="b2:0:5", end=5, text="They "),
                  dict(deepcopy(original[0]), id="b2:5:10", start=5, text="left.")]
        for piece in pieces:
            piece.pop("speech_normalization")
            piece.pop("spoken_text")
        projected = project_segments(original, pieces)
        self.assertEqual(spoken(projected[1]), "lft.")
        self.assertEqual(person_edits(projected[1])[0]["basis"], BASIS)

    def test_a_correction_follows_its_words_into_an_edited_or_divided_paragraph_and_is_reported_when_gone(self):
        def update(text):
            new_source = deepcopy(self.saved["source"])
            new_source["blocks"][1]["text"] = text
            return compare_sources(self.saved["source"], new_source)

        comparison = update("Later, they left.")
        block = comparison["block_map"]["b2"][0]
        moved = {"b2": block}
        delta = deepcopy(self.saved)
        delta["source"] = comparison["source"]
        delta["segments"] = [dict(deepcopy(valid_document()["segments"][2]), id=f"{block}:0:17", block_id=block,
                                  text="Later, they left.", end=17)]
        merged = merge_update(self.saved, delta, comparison)
        row = next(row for row in merged["segments"] if row["block_id"] == moved["b2"])
        self.assertEqual(spoken(row), "Later, they lft.")
        self.assertEqual(merged["provenance"]["book_updates"][-1]["text_corrections"], {"restored": 1, "lost": []})
        self.assertEqual(validate_document(merged), [])

        _, report = carry(self.saved, dict(delta, segments=[dict(delta["segments"][0], text="They stayed.",
                                                                end=12)],
                                           source=update("They stayed.")["source"]),
                          block_map=update("They stayed.")["block_map"])
        self.assertEqual(report, {"restored": 0, "lost": ["b2"]})

        # The EPUB now divides the corrected paragraph: the correction goes with its piece.
        saved = corrected_document(valid_document(), "s1", "Mara sayd softly, ")
        divided = deepcopy(valid_document())
        first, second = "Mara said softly,", "“Hello.”"
        divided["source"]["blocks"][0:1] = [dict(deepcopy(divided["source"]["blocks"][0]), id=piece, text=text)
                                            for piece, text in (("n1", first), ("n2", second))]
        divided["segments"][0:2] = [dict(deepcopy(divided["segments"][0]), id="n1:0:17", block_id="n1", end=17,
                                         text=first),
                                    dict(deepcopy(divided["segments"][1]), id="n2:0:8", block_id="n2", start=0,
                                         end=8, text=second)]
        result, report = carry(saved, divided, split_blocks={"b1": ["n1", "n2"]})
        self.assertEqual((spoken(result["segments"][0]), report), ("Mara sayd softly,", {"restored": 1, "lost": []}))

    def test_a_correction_finds_its_piece_when_a_page_number_before_a_heading_was_left_out(self):
        from epub_tts_narrator.text_edits import _locate
        old = "Tal gave him a pushh. 121 CHAPTER FIVE"
        new = {"n1": "Tal gave him a pushh.", "n2": "CHAPTER FIVE"}
        located = _locate("b1", 15, 20, "pushh", {"b1": old}, new, {}, {"b1": ["n1", "n2"]})
        self.assertEqual(located, ("n1", 15, 20))
        self.assertEqual(_locate("b1", 26, 33, "CHAPTER", {"b1": old}, new, {}, {"b1": ["n1", "n2"]}), ("n2", 0, 7))
        # The page number itself is gone, so a correction of it has nowhere to go.
        self.assertIsNone(_locate("b1", 22, 25, "121", {"b1": old}, new, {}, {"b1": ["n1", "n2"]}))


class PublicationKeepsCorrectionsTests(unittest.TestCase):
    """Every rerun publishes through ``revise_directories``: a rebuild never undoes a correction."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.book = Path(temporary.name).resolve() / "book"
        registry = fresh_registry(self.book)
        document = corrected_document(link_analysis(valid_document(), registry), "s3", "They lft.")
        publish_directory(document, registry, self.book, export_bundle)

    def test_a_revision_that_rebuilt_the_passage_keeps_the_correction_and_says_so(self):
        saved, _, _ = _completed_directory(self.book)
        rebuilt = deepcopy(saved)
        rebuilt["segments"][2] = restore(rebuilt["segments"][2])
        rebuilt["segments"][2]["delivery"] = {"direction": "quietly", "evidence": []}
        said = []
        revise_directories({self.book: rebuilt}, scope="attribution", progress=said.append)
        published, _, _ = _completed_directory(self.book)
        self.assertEqual(spoken(published["segments"][2]), "They lft.")
        self.assertEqual(published["segments"][2]["delivery"]["direction"], "quietly")
        self.assertIn("Kept 1 text correction(s) you made in review-ui.", said)

    def test_a_persons_own_revision_may_restore_the_book_words(self):
        saved, _, _ = _completed_directory(self.book)
        restored = deepcopy(saved)
        restored["segments"][2] = restore(restored["segments"][2])
        revise_directories({self.book: restored}, scope="attribution", progress=lambda line: None, person_text=True)
        published, _, _ = _completed_directory(self.book)
        self.assertEqual(spoken(published["segments"][2]), "They left.")

    def test_only_the_corrected_passage_gets_a_new_chunk_identity(self):
        from copy import deepcopy as copy
        from epub_tts_narrator.renderer.book_context import resolve_book_config
        from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
        from epub_tts_narrator.renderer.config import DEFAULTS

        def chunk_ids():
            bundle = load_bundle(self.book)
            settings = resolve_book_config(bundle, copy(DEFAULTS))
            return {chunk["segment"]["id"]: chunk["chunk_id"]
                    for chapter in make_plan(bundle, settings)["chapters"] for chunk in chapter["chunks"]}

        before = chunk_ids()
        saved, _, _ = _completed_directory(self.book)
        changed = corrected_document(saved, "s1", "Mara sayd softly, ")
        revise_directories({self.book: changed}, scope="attribution", progress=lambda line: None, person_text=True)
        after = chunk_ids()
        self.assertEqual(set(before), set(after))
        self.assertEqual([segment for segment in before if before[segment] != after[segment]], ["s1"])


class BackToMara(AuditClient):
    """Gives Tom's lines back to Mara: a second check that changes the paragraphs again."""

    def complete(self, system, payload):
        response = super().complete(system, payload)
        for correction in response.get("corrections", []):
            for piece in correction["segments"]:
                if piece["role_id"] == "tom":
                    piece["role_id"] = "mara"
        return response


class RerunKeepsCorrectionsTests(AttributionCLIHarness):
    """The checks that rebuild passages: verify-attribution, the rerun's attribution check, recheck,
    direction review, refresh-directions and split re-reads."""

    def correct(self, document):
        document["segments"][:] = corrected_document(document, "b2:0:10", "They had left.")["segments"]

    def passage(self, block_id="b2"):
        document, _, _ = _completed_directory(self.book)
        rows = [row for row in document["segments"] if row["block_id"] == block_id]
        return "".join(spoken(row) for row in rows), rows

    def test_verify_attribution_apply_keeps_the_correction_of_a_resplit_paragraph(self):
        from test_attribution_verification_cli import AttributionVerificationCLITests
        self.make_book(prepare=self.correct)
        code, output, errors, _ = AttributionVerificationCLITests.invoke(self, "--apply")
        self.assertEqual(code, 0, errors)
        text, rows = self.passage()
        self.assertEqual(text, "They had left.")
        self.assertEqual([row["role_id"] for row in rows], ["tom"], "the speaker correction was applied")

    def test_the_rerun_attribution_check_and_a_recheck_keep_the_correction(self):
        from epub_tts_narrator.attribution_recheck import recheck_attributions
        from test_attribution_recheck import config
        self.make_book(risk=False, prepare=self.correct)
        quiet = contextlib.ExitStack()
        with quiet:
            quiet.enter_context(contextlib.redirect_stdout(io.StringIO()))
            quiet.enter_context(contextlib.redirect_stderr(io.StringIO()))
            self.assertTrue(recheck_attributions(self.book, config(), lambda settings: AuditClient(),
                                                 lambda message: None))
            self.assertEqual(self.passage()[0], "They had left.")
            fresh = Path(tempfile.mkdtemp())
            self.addCleanup(__import__("shutil").rmtree, fresh, True)
            self.assertTrue(recheck_attributions(self.book, config(), lambda settings: BackToMara(),
                                                 lambda message: None, recheck_cache=fresh))
        text, rows = self.passage()
        self.assertEqual((text, [row["role_id"] for row in rows]), ("They had left.", ["mara"]))

    def test_the_direction_review_keeps_the_correction(self):
        from test_direction_review import DirectionReviewTests, Reviewer

        def prepare(document):
            DirectionReviewTests.directed(self, document)
            self.correct(document)
        self.make_book(risk=False, prepare=prepare)
        published, output = DirectionReviewTests.review(self, Reviewer({"left": "calm"}))
        self.assertTrue(published, output)
        text, rows = self.passage()
        self.assertEqual((text, rows[0]["delivery"]["direction"]), ("They had left.", "calm"))

    def test_refresh_directions_apply_keeps_the_correction(self):
        from epub_tts_narrator.cli import main
        from test_direction_refresh import DirectorClient
        from unittest.mock import patch
        from epub_tts_narrator.config import DEFAULTS
        self.make_book(risk=False, prepare=self.correct)
        settings = {"analysis": deepcopy(DEFAULTS["analysis"]),
                    "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        with (patch("epub_tts_narrator.cli.load_config", return_value=settings),
              patch("epub_tts_narrator.cli.OpenAICompatibleClient", return_value=DirectorClient()),
              patch("sys.stdin", io.StringIO("")),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors):
            code = main(["refresh-directions", str(self.book), "--apply"])
        self.assertEqual(code, 0, errors.getvalue())
        self.assertEqual(self.passage()[0], "They had left.")

    def test_a_model_spelling_proposal_never_replaces_a_persons_correction(self):
        from epub_tts_narrator.attribution_performance import review_inline_performance
        document = corrected_document(valid_document(), "s3", "They had left.")
        document["segments"][2]["inline_proposals"] = {"edits": [
            {"original": "They", "replacement": "Theey", "reason": "Stretched.", "direction": "drawn out",
             "left": "", "right": " left."}], "controls": []}
        reviewed = review_inline_performance(document, requests=None)
        self.assertEqual(spoken(reviewed["segments"][2]), "They had left.")
        self.assertEqual(reviewed["provenance"]["inline_performance"]["counts"], {"person_text": 1})

    def test_a_split_reread_keeps_the_correction(self):
        saved = corrected_document(valid_document(), "s1", "Mara sayd softly, ")
        comparison = reread_comparison(saved["source"], {"b1": "quote split"})
        delta = deepcopy(valid_document())
        delta["segments"] = [deepcopy(row) for row in delta["segments"] if row["block_id"] == "b1"]
        merged = merge_update(saved, delta, comparison)
        self.assertEqual(spoken(merged["segments"][0]), "Mara sayd softly, ")
        self.assertEqual(validate_document(merged), [])


if __name__ == "__main__":
    unittest.main()
