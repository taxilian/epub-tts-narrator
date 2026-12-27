"""Rerunning analyze fixes a voice description whose gender the book or a person's notes contradicts."""

from copy import deepcopy
import contextlib
import io
import json
from threading import Lock
import unittest
from unittest.mock import patch

from epub_tts_narrator import cast_review, gender_review
from epub_tts_narrator.config import DEFAULTS
from epub_tts_narrator.tui_support import screen_host
from shared_fixtures import ScreenHost
from test_attribution_verification_cli import AttributionCLIHarness
from test_cast_review import Store


class GenderClient:
    """Answers each item for a character named in ``shown`` with that gender and an exact quote."""

    def __init__(self, shown, *, cite=None):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.shown, self.calls, self.lock = shown, [], Lock()
        self.cite = cite  # (item, payload) -> (N, paragraph text) to quote instead of the item's first

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        assert payload["mode"] == "gender_review", payload["mode"]
        answers = []
        for item in payload["items"]:
            name = item["who"].split("|")[0]
            if name in self.shown:
                number, text = (self.cite(item, payload) if self.cite
                                else item["text"].splitlines()[0].split("|", 1))
                answers.append([item["id"], self.shown[name], int(number), text[:12]])
            else:
                answers.append([item["id"], "?"])
        return {"r": answers}


def male_mara(document):
    voice = next(voice for voice in document["cast"]["voices"] if voice["id"] == "v1")
    voice["description"] = "Male, warm and low, sounds about forty."


class GenderReviewTests(AttributionCLIHarness):
    def review(self, client, *, voiced=(), notes=None, interactive=False, answer=""):
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        analysis = self.analysis()
        voice_of = {row["name"]: row["voice_id"] for row in analysis["cast"]["characters"]}
        notes = {voice_of[name]: record for name, record in (notes or {}).items()}
        output = io.StringIO()
        with (patch.object(cast_review, "_renderer_context",
                           return_value={"notes": notes, "store": Store({voice_of[name] for name in voiced})}),
              patch("sys.stdin", io.StringIO(answer)),
              contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO())):
            changed = gender_review.review_genders(self.book, config, None, lambda settings: client,
                                                   lambda message: None, interactive=interactive)
        return changed, output.getvalue()

    def analysis(self):
        return json.loads((self.book / "analysis.json").read_text(encoding="utf-8"))

    def description(self, name):
        analysis = self.analysis()
        voice_id = next(row["voice_id"] for row in analysis["cast"]["characters"] if row["name"] == name)
        return next(voice["description"] for voice in analysis["cast"]["voices"] if voice["id"] == voice_id)

    def test_a_wrong_gender_is_fixed_when_the_character_has_no_voice_yet(self):
        self.make_book(risk=False, prepare=male_mara)
        changed, output = self.review(GenderClient({"Mara": "Female"}))
        self.assertTrue(changed, output)
        self.assertEqual(self.description("Mara"), "Female, warm and low, sounds about forty.")
        self.assertIn("the book says", output)

    def test_an_existing_voice_is_only_reported_without_a_terminal(self):
        self.make_book(risk=False, prepare=male_mara)
        manifest = (self.book / "manifest.json").read_bytes()
        changed, output = self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"})
        self.assertFalse(changed)
        self.assertIn("recast it", output)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)

    def test_a_person_may_fix_the_description_of_an_existing_voice(self):
        self.make_book(risk=False, prepare=male_mara)
        changed, output = self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"}, interactive=True,
                                      answer="f\n")
        self.assertTrue(changed, output)
        self.assertIn("  OLD description: Male, warm and low, sounds about forty.\n"
                      "  NEW description: Female, warm and low, sounds about forty.\n", output)
        self.assertTrue(self.description("Mara").startswith("Female"))

    def test_in_the_run_shell_the_question_shows_the_description_before_and_after(self):
        self.make_book(risk=False, prepare=male_mara)
        host = ScreenHost("f")
        with screen_host(host):
            changed, output = self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"}, interactive=True)
        self.assertTrue(changed, output)
        self.assertNotIn("[F] use the new description", output)
        self.assertEqual(self.description("Mara"), "Female, warm and low, sounds about forty.")
        [screen] = host.screens
        self.assertEqual(type(screen).__name__, "GenderScreen")
        view = screen.view
        self.assertEqual((view["name"], view["current"], view["wanted"]), ("Mara", "Male", "Female"))
        self.assertEqual((view["description"], view["fixed"]),
                         ("Male, warm and low, sounds about forty.", "Female, warm and low, sounds about forty."))
        self.assertTrue(view["why"].startswith("The book says: “"))

    def test_leaving_it_on_the_run_shells_screen_changes_nothing(self):
        self.make_book(risk=False, prepare=male_mara)
        manifest = (self.book / "manifest.json").read_bytes()
        with screen_host(ScreenHost("l")):
            changed, _ = self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"}, interactive=True)
        self.assertFalse(changed)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)

    def test_leaving_it_is_remembered_so_a_later_rerun_does_not_ask_again(self):
        self.make_book(risk=False, prepare=male_mara)
        with screen_host(ScreenHost("l")):
            self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"}, interactive=True)
        gender_review._ANSWERS.clear()  # a later analyze BOOK is a new process
        host = ScreenHost("f")
        with screen_host(host):
            changed, _ = self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"}, interactive=True)
        self.assertFalse(changed)
        self.assertEqual(host.screens, [], "the person's answer stands")

    def test_a_fix_refused_while_the_book_is_in_use_is_saved_on_retry_without_asking_again(self):
        from epub_tts_narrator.analysis_revision import BookBusy, revise_directories
        from epub_tts_narrator.busy_retry import run_when_free
        self.make_book(risk=False, prepare=male_mara)
        host, calls = ScreenHost("f"), []

        def busy_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise BookBusy("Rendering is active")
            return revise_directories(*args, **kwargs)
        with (screen_host(host), patch("epub_tts_narrator.analysis_revision.revise_directories", busy_once)):
            changed = run_when_free(lambda: self.review(GenderClient({"Mara": "Female"}), voiced={"Mara"},
                                                        interactive=True)[0],
                                    "each character's gender", ask=lambda prompt: "r", output=lambda message: None,
                                    is_interactive=lambda: True)
        self.assertTrue(changed)
        self.assertEqual(len(calls), 2, "saved on the retry")
        self.assertEqual(len(host.screens), 1, "the person was asked once")
        self.assertTrue(self.description("Mara").startswith("Female"))

    def test_a_persons_notes_win_over_the_text(self):
        self.make_book(risk=False, prepare=male_mara)
        changed, output = self.review(GenderClient({"Mara": "Male"}), notes={"Mara": {"gender": "woman"}})
        self.assertTrue(changed, output)
        self.assertTrue(self.description("Mara").startswith("Female"))
        self.assertIn("your notes say so", output)

    def test_an_agreeing_cast_changes_nothing(self):
        self.make_book(risk=False, prepare=male_mara)
        manifest = (self.book / "manifest.json").read_bytes()
        changed, output = self.review(GenderClient({"Mara": "Male"}))
        self.assertFalse(changed)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)


if __name__ == "__main__":
    unittest.main()



class OneAnswer:
    """Stands in for ``CachedRequests``: validates one fixed response, as a model's would be."""

    def __init__(self, answers):
        self.answers = answers

    def run(self, system, payload, validate):
        return validate({"r": self.answers})


class QuoteSourceTests(unittest.TestCase):
    """A request shows several characters' paragraphs; an answer is evidence only from its own item's."""

    def setUp(self):
        # Xera's line is in a paragraph that names only Xantha, so the request lists it under Xantha.
        blocks = [("b1", "Xera stood beside her mother."),
                  ("b2", "Xantha watched the girl at her side. \u201cThese are friends,\u201d she said."),
                  ("b3", "Xera smiled."),
                  ("b4", "Xera brushed her hair back.")]
        self.document = {
            "source": {"blocks": [{"id": block_id, "chapter_id": "c1", "text": text} for block_id, text in blocks]},
            "cast": {"voices": [{"id": "v1", "description": "Female, regal."}, {"id": "v2", "description": "Male, quick."}],
                     "characters": [{"id": "c_xantha", "name": "Xantha", "voice_id": "v1"},
                                    {"id": "c_xera", "name": "Xera", "voice_id": "v2"}]}}
        self.rows = self.document["cast"]["characters"]

    def check(self, answer):
        return gender_review.check_genders(self.document, OneAnswer([["g1", "?"], answer]), self.rows)

    def test_a_quote_from_a_paragraph_listed_under_another_character_is_unsure(self):
        # Not asked again (a repair would fail on alternating items), but no evidence about Xera either:
        # the answer never depends on which characters share a request.
        self.assertEqual(self.check(["g2", "Female", 2, "she said"]), {})

    def test_a_quote_from_the_items_own_paragraph_is_kept(self):
        self.assertEqual(self.check(["g2", "Female", 4, "brushed her hair"]), {"c_xera": ("Female", "brushed her hair")})

    def test_a_wrong_paragraph_number_still_finds_the_items_own_quote(self):
        self.assertEqual(self.check(["g2", "Female", 9, "brushed her hair"]), {"c_xera": ("Female", "brushed her hair")})

    def test_a_quote_the_request_never_showed_is_refused(self):
        with self.assertRaisesRegex(ValueError, "exact text from a paragraph shown in this item"):
            self.check(["g2", "Female", 1, "she laughed"])
