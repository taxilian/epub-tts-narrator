"""Rules every analyzer check shares, so the fresh read and the rerun checks give one book the same answer."""

from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator import cast_review, gender_review, speech_cues
from epub_tts_narrator.batching import batches, request_chars
from epub_tts_narrator.names import entries_overlap, mentions, name_pattern, names_in, personal_name
from epub_tts_narrator.narrator_ledger import new_ledger
from epub_tts_narrator.narrator_read import Meter, check_duplicates, duplicate_candidates, gendered_description
from epub_tts_narrator.pipeline import CachedRequests
from epub_tts_narrator.quote_evidence import ELSEWHERE, verify_item_quote, verify_quote
from epub_tts_narrator.voice_gender import voice_gender


def blocks(*texts):
    return [{"id": f"b{index}", "chapter_id": "c1", "text": text} for index, text in enumerate(texts, 1)]


class QuoteEvidenceTests(unittest.TestCase):
    """One rule for "an exact quote from paragraph N" (finding: a dozen copies, three rules)."""

    def setUp(self):
        self.shown = {1: {"id": "b1", "text": "Mara laughed. “You came back,” she said to Wes, smiling."},
                      2: {"id": "b2", "text": "Wes nodded and always kept his hat on."}}

    def test_an_exact_quote_is_found_in_the_paragraph_named_first(self):
        self.assertEqual(verify_quote("Wes nodded", self.shown, prefer=2),
                         {"number": 2, "block_id": "b2", "quote": "Wes nodded"})

    def test_a_wrong_paragraph_number_finds_the_quote_in_the_items_other_paragraph(self):
        self.assertEqual(verify_quote("Wes nodded", self.shown, prefer=1)["number"], 2)
        self.assertEqual(verify_quote("Wes nodded", self.shown, prefer="7")["number"], 2)

    def test_an_elided_or_wrapped_quote_keeps_its_longest_verbatim_piece(self):
        self.assertEqual(verify_quote("Mara laughed... she said to Wes, smiling", self.shown)["quote"],
                         "she said to Wes, smiling")
        self.assertEqual(verify_quote("“Wes nodded”", self.shown)["quote"], "Wes nodded")

    def test_a_quote_that_is_not_the_books_text_is_none(self):
        self.assertIsNone(verify_quote("Mara wept bitterly", self.shown))
        self.assertIsNone(verify_quote("", self.shown))
        self.assertIsNone(verify_quote(None, self.shown))

    def test_a_name_must_be_a_whole_word_written_as_the_book_writes_it(self):
        self.assertIsNotNone(verify_quote("Wes nodded", self.shown, must_name=["Wes"]))
        self.assertIsNone(verify_quote("always kept his hat on", self.shown, must_name=["Al"]))
        self.assertIsNone(verify_quote("Wes nodded", self.shown, must_name=["wes"]))
        self.assertIsNotNone(verify_quote("Wes nodded", self.shown, must_name=["wes"], case=False))

    def test_a_quote_must_say_more_than_the_names_when_asked(self):
        self.assertIsNone(verify_quote("Wes", self.shown, beyond_names=["Wes Hale"]))
        self.assertIsNotNone(verify_quote("Wes nodded", self.shown, beyond_names=["Wes Hale"]))

    def test_a_quote_shown_only_for_another_item_is_no_evidence_for_this_one(self):
        own = {1: self.shown[1]}
        self.assertEqual(verify_item_quote("Wes nodded", own, self.shown), ELSEWHERE)
        self.assertIsNone(verify_item_quote("Mara wept", own, self.shown))
        self.assertEqual(verify_item_quote("Mara laughed", own, self.shown)["block_id"], "b1")


class NameTests(unittest.TestCase):
    """One name matcher (finding: eight regexes, case-insensitive in some)."""

    def test_a_name_is_matched_as_the_book_writes_it(self):
        self.assertTrue(names_in("Will came in.", ["Will"]))
        self.assertFalse(names_in("I will come.", ["Will"]))
        self.assertFalse(names_in("They hope so.", ["Hope"]))
        self.assertTrue(names_in("they hope so", ["Hope"], case=False))

    def test_a_name_ending_in_punctuation_is_still_a_whole_word(self):
        self.assertTrue(names_in("Ask Dr. Venn.", ["Dr."]))
        self.assertFalse(names_in("Ask Dr.Venn.", ["Dr."]))

    def test_a_name_inside_another_word_or_after_its_apostrophe_is_not_that_name(self):
        self.assertFalse(names_in("Alma waved.", ["Al"]))
        self.assertFalse(names_in("O'Neil waved.", ["Neil"]))
        self.assertTrue(names_in("'Neil, wait!' she called.", ["Neil"]))
        self.assertTrue(names_in("Neil's hat.", ["Neil"]))

    def test_mentions_and_the_longest_name_first(self):
        text = blocks("Mara Venn sat.", "mara sat.", "Venn stood.")
        self.assertEqual([block["id"] for block in mentions(text, ["Mara", "Venn"])], ["b1", "b3"])
        self.assertEqual(name_pattern(["Mara", "Mara Venn"]).search("Mara Venn sat.").group(), "Mara Venn")
        self.assertIsNone(name_pattern(["", "  "]))

    def test_a_personal_name_is_never_a_form_of_address_or_a_description(self):
        self.assertTrue(personal_name("Taur Urgas"))
        for name in ("My Lord", "your Grace", "The Stag Lord", "the captain", "One Eye"):
            with self.subTest(name):
                self.assertFalse(personal_name(name))
        self.assertFalse(personal_name("Army", {"army"}))


class SamePersonTests(unittest.TestCase):
    """The fresh read and the rerun ask whether two entries are one person alike."""

    def ledger(self, *names):
        ledger = new_ledger([])
        for name, *aliases in names:
            ledger["characters"].append({"id": str(ledger["next"]), "name": name, "aliases": list(aliases), "sex": "?",
                                         "note": "", "first": None, "voice": [], "series": None,
                                         "series_evidence": [], "seen": True, "merged": [], "changes": []})
            ledger["next"] += 1
        return ledger

    def test_the_read_nominates_the_pairs_the_rerun_does(self):
        for names, paired in (((("Mara",), ("Mara Venn",)), True),
                              ((("Silk",), ("Silk's servant",)), False),
                              ((("General Varana", "Your Grace"), ("Archduchess", "your Grace")), False),
                              ((("Cherek",), ("Cherek sleigh driver",)), False)):
            with self.subTest(names):
                ledger = self.ledger(*names)
                document = {"cast": {"characters": [{"id": row["id"], "name": row["name"], "aliases": row["aliases"]}
                                                    for row in ledger["characters"]]}}
                self.assertEqual(bool(duplicate_candidates(ledger)), paired)
                self.assertEqual(bool(cast_review.overlap_pairs(document, set())), paired)
                self.assertEqual(entries_overlap(*ledger["characters"]), paired)

    def test_the_reads_yes_needs_an_exact_quote_from_the_pairs_own_paragraphs(self):
        source = {"blocks": blocks("Mara sat down.", "Mara Venn, called Mara by all, stood up."),
                  "book": {"title": "T"}}
        ledger = self.ledger(("Mara",), ("Mara Venn",))

        class Answer:
            identity = {"model": "fixture", "base_url": "http://offline.invalid/v1"}

            def __init__(self, answer):
                self.answer, self.calls = answer, []

            def complete(self, system, payload):
                self.calls.append((system, payload))
                return {"r": [[item["id"], *self.answer] for item in payload["items"]]}

        from epub_tts_narrator.rerun_review_prompts import SAME_PERSON_CHECK
        for answer, merged in ((["y", 2, "called Mara by all"], True), (["y"], None), (["y", 2, "Mara is Venn"], None),
                               (["p"], False), (["n"], False)):
            with self.subTest(answer), tempfile.TemporaryDirectory() as cache:
                client = Answer(answer)
                requests = CachedRequests(client, Path(cache), repair_attempts=0)
                if merged is None:
                    with self.assertRaisesRegex(ValueError, "exact quote"):
                        check_duplicates(source, requests, Meter(client), ledger, {}, [])
                    continue
                checked, _, _, outcomes = check_duplicates(source, requests, Meter(client), ledger, {}, [])
                self.assertEqual(client.calls[0][0], SAME_PERSON_CHECK, "the rerun's question")
                self.assertEqual(len(checked["characters"]) == 1, merged)


class GenderTests(unittest.TestCase):
    """One reading of a voice description's gender (finding: five parsers)."""

    def test_every_check_reads_a_gender_said_later_in_the_description(self):
        description = "A weathered woman's voice, low and slow."
        self.assertEqual(voice_gender(description), "Female")
        self.assertEqual(gender_review.given_gender(description), "Female")
        document = {"cast": {"voices": [{"id": "v1", "description": description}]}}
        self.assertEqual(cast_review._sex(document, {"voice_id": "v1"}), "Female")
        self.assertEqual(speech_cues._sex(description), "f")
        self.assertEqual(voice_gender("Male, deep; his wife's voice is not his."), "Male")
        self.assertEqual(voice_gender("Androgynous, cool."), "Androgynous")
        self.assertEqual(voice_gender("Deep and slow."), "")

    def test_the_read_leads_every_description_with_its_gender(self):
        self.assertEqual(gendered_description("A weathered woman's voice.", "m"), "Female, a weathered woman's voice.")
        self.assertEqual(gendered_description("Deep and slow.", "m"), "Male, deep and slow.")
        self.assertIsNone(gendered_description("Deep and slow.", "?"))


class BatchTests(unittest.TestCase):
    """Requests keep to the configured size (finding: count-only batching)."""

    def test_batches_keep_to_count_and_characters(self):
        items = [{"id": str(index), "text": "x" * 10} for index in range(5)]
        self.assertEqual([len(batch) for batch in batches(items, count=2)], [2, 2, 1])
        self.assertEqual([len(batch) for batch in batches(items, count=25, chars=70)], [2, 2, 1])  # 34 characters each
        self.assertEqual([len(batch) for batch in batches([{"text": "x" * 500}], count=25, chars=60)], [1])
        self.assertEqual([len(batch) for batch in batches(items, split=lambda previous, item: item["id"] == "3")],
                         [3, 2])

    def test_a_check_splits_its_items_under_a_small_configured_limit(self):
        text = " ".join(["Mara spoke softly to her sister."] * 40)
        document = {"source": {"blocks": [{"id": f"b{index}", "chapter_id": "c1", "text": f"{text} {index}"}
                                          for index in range(1, 7)]},
                    "cast": {"voices": [{"id": f"v{index}", "description": "Male, quick."} for index in range(1, 7)],
                             "characters": [{"id": f"c{index}", "name": "Mara", "aliases": [], "voice_id": f"v{index}"}
                                            for index in range(1, 7)]}}

        class Requests:
            def __init__(self, limit):
                self.max_request_chars, self.payloads = limit, []

            def run(self, system, payload, validate):
                self.payloads.append(payload)
                return validate({"r": [[item["id"], "?"] for item in payload["items"]]})
        roomy, small = Requests(200000), Requests(30000)
        gender_review.check_genders(document, roomy, document["cast"]["characters"])
        gender_review.check_genders(document, small, document["cast"]["characters"])
        self.assertEqual(len(roomy.payloads), 1)
        self.assertGreater(len(small.payloads), 1)
        room = request_chars(small)
        self.assertLess(room, 30000)


class StoredDigestTests(unittest.TestCase):
    """Shared digest helpers keep every stored value, so saved books are not checked again."""

    def test_each_record_keeps_its_stored_format(self):
        import hashlib
        from epub_tts_narrator import attribution_recheck, narration_spans, series_notes, split_check
        from epub_tts_narrator.attribution_verification import _role_ids as verification_ids
        text = "Mara spoke. “Wait.”"
        full = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.assertEqual(split_check.text_hash(text), full)
        self.assertEqual(narration_spans.text_hash(text), full[:16])
        self.assertEqual(attribution_recheck.notes_digest("  notes "), hashlib.sha256(b"notes").hexdigest())
        self.assertEqual(series_notes.digest("  notes "), attribution_recheck.notes_digest("notes"))
        self.assertIsNone(attribution_recheck.notes_digest("  "))
        together = {"simultaneous_speakers": [{"role_id": "b", "voice_id": "v"}, {"role_id": "a", "voice_id": "w"}]}
        self.assertEqual(attribution_recheck._role_ids(together), ["a", "b"])
        self.assertEqual(attribution_recheck._role_ids({"role_id": None}), [None])
        self.assertEqual(verification_ids(together), ("b", "a"))
        self.assertEqual(verification_ids({"role_id": None}), ())


class CheckRegistryTests(unittest.TestCase):
    def test_every_recheck_step_and_note_route_names_a_check(self):
        from epub_tts_narrator import recheck, series_notes
        for step in recheck.STEPS:
            self.assertIn(recheck.CHECK_OF.get(step, step), recheck.CHECKS)
            self.assertEqual(recheck.NAMES[step], recheck.CHECKS[recheck.CHECK_OF.get(step, step)])
        self.assertIs(series_notes.STEP_TOPICS, recheck.TOPICS)
        own_commands = {"verify-attribution", "refresh-directions"}
        for step in recheck.TOPICS:
            self.assertTrue(step in own_commands or recheck.CHECK_OF.get(step, step) in recheck.CHECKS, step)
        self.assertEqual(list(recheck.STEPS), [step for step in recheck.STEPS
                                               if recheck.CHECK_OF.get(step, step) in recheck.CHECKS])
        order = list(recheck.CHECKS)
        positions = [order.index(recheck.CHECK_OF.get(step, step)) for step in recheck.STEPS]
        self.assertEqual(positions, sorted(positions), "a recheck runs its steps in the rerun's order")


class LineQuestionTests(unittest.TestCase):
    def test_every_rerun_question_takes_its_letters_and_ends_on_its_default(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from epub_tts_narrator.rerun_questions import ask_line, decide
        out = io.StringIO()
        with patch("sys.stdin", io.StringIO("x\nKeep\n")), redirect_stdout(out):
            self.assertEqual(ask_line("? ", "mkl"), "k")
        self.assertIn("Please enter M, K or L.", out.getvalue())
        with patch("sys.stdin", io.StringIO("")), redirect_stdout(io.StringIO()):
            self.assertEqual(ask_line("? ", "pk", default="k"), "k")
        shown = []
        with patch("epub_tts_narrator.tui_support.active_screen_host", return_value=None), \
                patch("sys.stdin", io.StringIO("f\n")), redirect_stdout(io.StringIO()):
            self.assertEqual(decide("GenderScreen", {}, "? ", "fl", show=lambda: shown.append(1)), "f")
        self.assertEqual(shown, [1])
        with patch("epub_tts_narrator.tui_support.active_screen_host", return_value=lambda make: "z"):
            self.assertEqual(decide("GenderScreen", {}, "? ", "fl"), "l", "an answer it does not take is left for later")


class NarrationRulesTests(unittest.TestCase):
    """One rule text for who reads the narration, in the fresh read and in the rerun's narrator check."""

    def test_the_fresh_read_and_the_narrator_check_carry_the_same_narration_rules(self):
        from epub_tts_narrator.narrator_prompts import PREP
        from epub_tts_narrator.rerun_review_prompts import NARRATION_SPANS
        from epub_tts_narrator.voice_rules import NARRATION_RULES
        self.assertIn(NARRATION_RULES, PREP)
        self.assertIn(NARRATION_RULES, NARRATION_SPANS)

    def test_every_request_that_can_give_narration_a_reader_carries_the_narration_rules(self):
        from epub_tts_narrator import (attribution_compact_prompts, attribution_review_prompts, casting_prompts,
                                       identity_prompts, narrator_prompts, prompts, rerun_review_prompts,
                                       speaker_completion_prompts)
        from epub_tts_narrator.voice_rules import NARRATION_RULES
        for name, prompt in (("prep", narrator_prompts.PREP), ("markup", narrator_prompts.MARKUP),
                             ("verify", narrator_prompts.VERIFY), ("narrator check", rerun_review_prompts.NARRATION_SPANS),
                             ("scan", attribution_review_prompts.SCAN), ("vote", attribution_review_prompts.VOTE),
                             ("scan with notes", attribution_review_prompts.SCAN_WITH_NOTES),
                             ("vote with notes", attribution_review_prompts.VOTE_WITH_NOTES),
                             ("completion", speaker_completion_prompts.SYSTEM),
                             ("consensus", prompts.ATTRIBUTE), ("compact", attribution_compact_prompts.ATTRIBUTE_COMPACT),
                             ("discovery", casting_prompts.DISCOVERY_SYSTEM), ("coverage", casting_prompts.COVERAGE_SYSTEM),
                             ("identity split", identity_prompts.PREPARE_SPLIT)):
            with self.subTest(name):
                self.assertIn(NARRATION_RULES, prompt)
        # A request that only reads narration is told once, in the shared words, that its reader is decided.
        from epub_tts_narrator.voice_rules import READER_DECIDED
        for prompt in (attribution_review_prompts.SCAN, attribution_review_prompts.VOTE,
                       speaker_completion_prompts.SYSTEM):
            self.assertIn(READER_DECIDED, prompt)
        # Every request that divides a paragraph into segments shares one statement of how.
        from epub_tts_narrator.voice_rules import SEGMENT_RULES
        for prompt in (attribution_review_prompts.SCAN, attribution_review_prompts.VOTE,
                       speaker_completion_prompts.SYSTEM, prompts.ATTRIBUTE):
            self.assertIn(SEGMENT_RULES, prompt)
            self.assertEqual(prompt.count("simultaneous_role_ids\":[\"existing dialogue role ID"), 0)

    def test_the_main_narration_is_a_characters_only_when_no_narration_is_the_books_narrators(self):
        from epub_tts_narrator.narration_spans import main_teller
        rows = [{"id": "b1", "text": "I walked in."}, {"id": "b2", "text": "* * *"}, {"id": "b3", "text": "I sat."},
                {"id": "b4", "text": "Meanwhile the city slept."}]
        owners = {"b1": "mara", "b2": None, "b3": "tom", "b4": "mara"}
        self.assertEqual(main_teller(rows, owners), "mara", "a scene break tells nothing")
        self.assertIsNone(main_teller(rows, {**owners, "b4": None}))
        self.assertEqual(main_teller(rows, {**owners, "b4": None}, skip={"b4"}), "mara",
                         "a heading or an ignored chapter does not count")


class SpeakerRulesTests(unittest.TestCase):
    """One rule text for who speaks each line, in every request that decides or checks it."""

    def test_every_speaker_request_carries_the_same_speaker_rules(self):
        from epub_tts_narrator import (attribution_compact_prompts, attribution_review_prompts, narrator_prompts,
                                       prompts, rerun_review_prompts, speaker_completion_prompts,
                                       speaker_suggestion_prompts)
        from epub_tts_narrator.voice_rules import SPEAKER_RULES
        for name, prompt in (("markup", narrator_prompts.MARKUP), ("verify", narrator_prompts.VERIFY),
                             ("tie-break", narrator_prompts.VERIFY_TIEBREAK),
                             ("scan", attribution_review_prompts.SCAN), ("vote", attribution_review_prompts.VOTE),
                             ("scan with notes", attribution_review_prompts.SCAN_WITH_NOTES),
                             ("vote with notes", attribution_review_prompts.VOTE_WITH_NOTES),
                             ("completion", speaker_completion_prompts.SYSTEM),
                             ("consensus", prompts.ATTRIBUTE), ("compact", attribution_compact_prompts.ATTRIBUTE_COMPACT),
                             ("joint lines", rerun_review_prompts.JOINT_CHECK),
                             ("groups", rerun_review_prompts.GROUP_CHECK),
                             ("known speakers", rerun_review_prompts.KNOWN_SPEAKER_CHECK),
                             ("speaker suggestions", speaker_suggestion_prompts.SUGGEST)):
            with self.subTest(name):
                self.assertIn(SPEAKER_RULES, prompt)


if __name__ == "__main__":
    unittest.main()
