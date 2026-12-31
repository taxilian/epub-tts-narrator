"""HamBook imports: hambook-print's parsed Markdown becomes spoken passages, each read by its kind's reader.

The parser is a stand-in: it answers with the token trees each test's Markdown is given, in the shape
hambook-print's own parser writes them.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

import shared_fixtures  # noqa: F401  (keeps tests off the shared local server)
from epub_tts_narrator import hambook
from epub_tts_narrator.cli import main
from epub_tts_narrator.config import load_config
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.hambook_text import Section, read_questions, read_section


def text(content):
    return {"type": "*ast.Text", "content": content}


def node(kind, *children, **more):
    return {"type": f"*ast.{kind}", "children": [text(child) if isinstance(child, str) else child for child in children],
            **more}


def paragraph(*children):
    return node("Paragraph", *children)


def heading(content, level=1):
    return node("Heading", content, level=level)


def items(*contents, ordered=False):
    return node("List", *(node("ListItem", content if isinstance(content, dict) else node("TextBlock", content))
                          for content in contents), attributes={"ordered": ordered})


def picture(alt, css=""):
    return {"type": "*ast.Image", "attributes": {"alt": alt, "class": css, "destination": "images/yagi.png"}}


def shortcode(name, *children, **parameters):
    return {"type": "hugo.Shortcode", "children": list(children),
            "attributes": {"name": name, **{f"param.{key}": value for key, value in parameters.items()}}}


def table(header, *rows):
    def row(kind, cells):
        return node(kind, *(cell if isinstance(cell, dict) and cell["type"] == "*ast.TableCell" else node("TableCell", cell)
                            for cell in cells))
    return node("Table", row("TableHeader", header), *(row("TableRow", cells) for cells in rows))


def said(*tokens, markdown=""):
    section = read_section(list(tokens), markdown, lambda source: [paragraph(source)])
    return [(passage["class"], passage["text"]) for passage in section.passages]


LONG_USE = "Contacts across the country by day and around the world when the band is open in the evening, for anyone"


class HambookTextTests(unittest.TestCase):
    def test_each_kind_of_passage_is_known_for_what_it_is(self):
        self.assertEqual(said(
            heading("Ohm's Law"), paragraph("Voltage pushes current."),
            node("Blockquote", paragraph(node("Emphasis", "Key Information:", level=2), " E equals I times R.")),
            node("Blockquote", paragraph("Hams like acronyms.")),
            paragraph("$$E = I \\times R$$"), paragraph(picture("Diagram of a circuit"))),
            [("heading", "Ohm's Law."), ("text", "Voltage pushes current."),
             ("key_information", "Key Information: E equals I times R."), ("note", "Hams like acronyms."),
             ("equation", "E equals I times R."), ("image", "Image: Diagram of a circuit.")])

    def test_everything_in_a_key_information_box_keeps_the_boxs_reader(self):
        kinds = {kind for kind, _ in said(node("Blockquote", paragraph("Key Information:"), items("One thing.", "Another.")))}
        self.assertEqual(kinds, {"key_information"})

    def test_a_break_between_two_lines_is_a_space_and_a_split_word_is_not(self):
        self.assertEqual(said(paragraph("Set R", "x now", "and listen."), markdown="Set Rx now\nand listen."),
                         [("text", "Set Rx now and listen.")])

    def test_formulas_inside_a_sentence_are_said_in_words_with_their_unit(self):
        self.assertEqual(said(paragraph("Use $X_L = 2\\pi fL$, so $R = 50$ Ω.")),
                         [("text", "Use X sub L equals 2 pi f L, so R equals 50 ohms.")])

    def test_prices_are_not_taken_for_formulas(self):
        self.assertEqual(said(paragraph("It costs $35 now and $15 later.")), [("text", "It costs $35 now and $15 later.")])

    def test_an_unknown_formula_command_is_reported_not_read_as_code(self):
        section = read_section([paragraph("So $\\frobnicate{x}$ holds.")], "", None)
        self.assertNotIn("frobnicate", section.passages[0]["text"])
        self.assertIn("frobnicate", section.warnings[0])

    def test_lists(self):
        self.assertEqual(said(items("Resistors", "Capacitors", "Inductors")),
                         [("list", "Resistors, Capacitors, and Inductors.")])
        self.assertEqual(said(items("Turn it on.", "Listen.", ordered=True)), [("list", "1: Turn it on. And 2: Listen.")])
        self.assertEqual(said(items("Turn it on.", "Listen.")), [("list", "Turn it on. And Listen.")])
        long = "word " * 25 + "end."
        self.assertEqual(said(items(long, "Short.")), [("list", long), ("list", "And Short.")])

    def test_numbering_skips_an_item_only_the_page_shows(self):
        hidden = shortcode("web-only", paragraph("Click here."))
        self.assertEqual(said(items("First step.", hidden, "Second step.", ordered=True)),
                         [("list", "1: First step. And 2: Second step.")])

    def test_a_table_says_every_value_after_its_columns_name(self):
        self.assertEqual(said(table(["Band", "Frequency", "Offset"], ["2 meters", "144–148 MHz", "±600 kHz"],
                                    ["70 cm", "420–450 MHz", "±5 MHz"], ["", "", ""])),
                         [("table", "Band: 2 meters, Frequency: 144 to 148 megahertz, Offset: plus or minus 600 kilohertz. "
                           "Band: 70 centimeters, Frequency: 420 to 450 megahertz, Offset: plus or minus 5 megahertz.")])

    def test_letters_that_differ_only_in_case_are_told_apart(self):
        self.assertEqual(said(table(["Prefix", "Symbol"], ["milli", "m"], ["mega", "M"], ["giga", "G"])),
                         [("table", "Prefix: milli, Symbol: m. Prefix: mega, Symbol: capital M. Prefix: giga, Symbol: G.")])

    def test_bare_numbers_take_the_unit_the_paragraph_before_the_table_states(self):
        rows = table(["Band", "CW", "Power", "Notes"], ["80 m", "3.525–3.600; 3.800–4.000", "100 W", "2 segments"])
        self.assertEqual(said(paragraph("The privileges, in MHz."), rows)[1][1],
                         "Band: 80 meters, CW: 3.525 to 3.600, and 3.800 to 4.000 megahertz, Power: 100 watts, "
                         "Notes: 2 segments.")
        self.assertIn("3.600; 3.800 to 4.000, Power", said(paragraph("Some privileges."), rows)[1][1])

    def test_a_list_set_in_two_columns_is_read_down_not_across(self):
        lines = [line for _, line in said(table(["Letter", "Phonetic"] * 2, ["A", "Alpha", "C", "Charlie"], ["B", "Bravo", "D", "Delta"]))]
        self.assertEqual(lines, ["Letter: A, Phonetic: Alpha. Letter: B, Phonetic: Bravo. "
                                 "Letter: C, Phonetic: Charlie. Letter: D, Phonetic: Delta."])

    def test_a_table_of_codes_is_read_digit_by_digit(self):
        lines = [line for _, line in said(table(["Decimal", "Binary"], ["1", "001"], ["4", "100"]))]
        self.assertEqual(lines[0], "Decimal: 1, Binary: 0 0 1. Decimal: 4, Binary: 1 0 0.")

    def test_a_row_of_pictures_is_read_as_pictures(self):
        cell = node("TableCell", picture("round, with a center pin"))
        self.assertEqual(said(table(["BNC"], [cell])), [("image", "BNC: Image: round, with a center pin.")])

    def test_decoration_is_silent_and_a_picture_without_words_is_reported(self):
        section = read_section([paragraph(picture("A flourish", "hide-audio")), paragraph(picture(""))], "", None)
        self.assertEqual(section.passages, [])
        self.assertEqual(len(section.warnings), 1)

    def test_shortcodes_for_the_page_are_left_out_and_those_for_listeners_are_read(self):
        self.assertEqual(said(paragraph("Hear", shortcode("link", text("T1A01")), " this."),
                              shortcode("audiobook-only", text("Just for you.")), shortcode("web-only", text("Click."))),
                         [("text", "Hear this."), ("text", "Just for you.")])

    def test_questions_are_read_with_the_words_written_for_listeners(self):
        section = Section("", None)
        read_questions(section, ["T5A05", "T9Z99", "T5A11"], {
            "T5A05": {"text": "What is 5 V?", "questionReadAs": "What is five volts?", "answerReadAs": {"B": "a voltage"},
                      "answers": [{"letter": "A", "text": "no"}, {"letter": "B", "text": "5 V", "correct": True}]},
            "T5A11": {"text": "Which?", "allCorrect": True,
                      "answers": [{"letter": "A", "text": "AC"}, {"letter": "B", "text": "DC"},
                                  {"letter": "D", "text": "All these choices are correct", "correct": True}]}})
        self.assertEqual([(row["class"], row["text"]) for row in section.passages], [
            ("question_intro", "Here are the related exam questions with their correct answers:"),
            ("question", "Question T 5 A 0 5: What is five volts?"), ("answer", "Answer: a voltage."),
            ("question", "Question T 5 A 1 1: Which?"),
            ("answer", "Answer: All these choices are correct. AC. DC. So on the exam you will choose All these choices are correct.")])
        self.assertIn("T9Z99", section.warnings[0])


    def test_hambook_prints_special_cases_are_said_here_too_but_words_keep_their_spelling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.json"
            path.write_text(json.dumps({"cases": [
                {"pattern": r"\bVHF\s*\/\s*UHF\b", "flags": "gi", "replacement": "VHF and UHF"},
                {"pattern": r"\band\s*\/\s*or\b", "replacement": "and or"},
                {"pattern": r"([0-9]+)V([AD]C)\b", "replacement": "$1 volts $2"},
                {"pattern": r"\bARRL\b", "replacement": "A-R-R-L"}, {"pattern": r"\bradio\b", "replacement": "raydio"},
                {"pattern": r"\b((broken", "replacement": "x"}]}))
            wording = hambook.Wording(path)
        section = read_section([paragraph("VHF/UHF radio and/or the ARRL (arrl.org) on 12VDC.")], "", None, wording=wording)
        self.assertEqual(section.passages[0]["text"], "VHF and UHF radio and or the A R R L (arrl.org) on 12 volts DC.")
        self.assertEqual(wording.respelled, ["radio"])
        self.assertEqual(hambook.Wording(Path(folder) / "missing.json")("VHF/UHF"), "VHF/UHF")


OLD_READERS = {kind: {"key_information": "Ray", "note": "Ray", "image": "Ben", "question": "Ben", "question_intro": "Ben",
                      "answer": "Ben"}.get(kind, "Richard") for kind in hambook.CLASSES}


class HambookImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared, self.book = self.root / "aud-test", self.root / "test.audiobook"
        self.prepared.mkdir()
        (self.root / "config.toml").write_text("")
        # Finds the tokens of a section by its first line.
        self.parser = self.root / "parser"
        self.parser.write_text(f"#!{sys.executable}\nimport json, sys\n"
                               "answers = json.load(open(__file__ + '.json'))\n"
                               "text = open(sys.argv[1]).read()\n"
                               "json.dump(answers[text.split('\\n')[0]], open(sys.argv[2], 'w'))\n")
        os.chmod(self.parser, os.stat(self.parser).st_mode | stat.S_IXUSR)
        self.write([paragraph("Radio is fun."), node("Blockquote", paragraph("Key Information: Listen first.")),
                    table(["Band", "Use"], ["2 meters", "Local"], ["20 meters", LONG_USE])], date="2027-01-01")

    def write(self, *sections, **details):
        """The prepared folder as ``npm run tts:prep`` would write it for these sections."""
        (self.prepared / "cover.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 40)
        (self.prepared / "book.json").write_text(json.dumps({
            "title": "Test HamBook", "author": "HamStudy.org, A Writer", "language": "en-US", "coverImage": "cover.png",
            "sections": [{"title": f"Section {number}", "filename": f"{number}.md"} for number in range(1, len(sections) + 1)],
            **details}))
        (self.prepared / "questions.json").write_text(json.dumps({"questions": {
            "T1A01": {"text": "Who?", "answers": [{"letter": "A", "text": "You", "correct": True}]}}}))
        answers = {}
        for number, tokens in enumerate(sections, 1):
            (self.prepared / f"{number}.md").write_text(f"section {number}\n")
            answers[f"section {number}"] = {"frontmatter": {"questions": ["T1A01"]},
                                            "tokens": [heading(f"Section {number}"), *tokens]}
        Path(f"{self.parser}.json").write_text(json.dumps(answers))

    def run_import(self, *options, status=0):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            result = main(["import-hambook", str(self.prepared), "-o", str(self.book), "--parser", str(self.parser),
                           "--config", str(self.root / "config.toml"), *options])
        self.assertEqual(result, status, errors.getvalue())
        return output.getvalue() + errors.getvalue()

    def document(self):
        return json.loads((self.book / "analysis.json").read_text())

    def readers(self):
        """``{text: reader's name}`` of the saved book."""
        document = self.document()
        names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
        roles = {role["id"]: names[role["character_id"]] for role in document["cast"]["roles"]}
        return {segment["text"]: roles[segment["role_id"]] for segment in document["segments"]}

    def test_a_new_book_is_complete_and_each_kind_has_its_reader(self):
        self.run_import()
        document = self.document()
        self.assertEqual(validate_document(document), [])
        self.assertTrue(json.loads((self.book / "manifest.json").read_text())["readiness"]["ready"])
        readers = self.readers()
        self.assertEqual(readers["Radio is fun."], "Narrator")
        self.assertEqual(readers["Key Information: Listen first."], "Key Information")
        self.assertEqual(readers["Band: 2 meters, Use: Local."], "Tables")
        self.assertEqual(readers["Answer: You."], "Answers")
        self.assertEqual(readers["Section 1."], "Chapter Titles")
        self.assertEqual({row["name"] for row in document["cast"]["characters"]},   # none for what the book does not have
                         {"Narrator", "Chapter Titles", "Tables", "Key Information", "Questions", "Question Introductions",
                          "Answers"})
        self.assertEqual(next(role["voice_id"] for role in document["cast"]["roles"] if role["id"] == hambook.MAIN_ROLE),
                         next(row["voice_id"] for row in document["cast"]["characters"] if row["name"] == "Narrator"))
        self.assertEqual(document["source"]["book"]["authors"], ["HamStudy.org", "A Writer"])
        self.assertEqual(sorted(path.name for path in self.prepared.iterdir()),
                         ["1.md", "book.json", "cover.png", "questions.json"])

    def test_the_audiobook_gets_the_books_cover_and_details(self):
        from epub_tts_narrator.renderer.book_artwork import read_publication_metadata
        from epub_tts_narrator.renderer.assembly import extract_cover
        self.run_import()
        details = read_publication_metadata(self.book / hambook.PUBLICATION, self.document()["source"]["book"]["id"])
        self.assertEqual(details["title"], "Test HamBook")
        cover = extract_cover(self.book / hambook.PUBLICATION, self.root / "artwork", self.document()["source"]["book"]["id"])
        self.assertEqual(cover.read_bytes(), (self.prepared / "cover.png").read_bytes())

    def test_importing_again_changes_nothing(self):
        self.run_import()
        before = (self.book / "manifest.json").read_bytes()
        self.write([paragraph("Radio is fun."), node("Blockquote", paragraph("Key Information: Listen first.")),
                    table(["Band", "Use"], ["2 meters", "Local"], ["20 meters", LONG_USE])], date="2027-01-02")
        self.assertIn("Nothing changed", self.run_import())
        self.assertEqual((self.book / "manifest.json").read_bytes(), before)

    def test_an_import_stopped_before_its_cover_was_kept_is_finished_by_the_next(self):
        self.run_import()
        (self.book / hambook.PUBLICATION).unlink()
        (self.book / "source-epub.json").unlink()
        self.run_import()
        self.assertTrue((self.book / hambook.PUBLICATION).is_file())
        self.assertTrue((self.book / "source-epub.json").is_file())

    def test_changed_text_keeps_every_other_passage_and_a_new_section_is_added(self):
        self.run_import()
        before = {row["text"]: row["id"] for row in self.document()["segments"]}
        self.write([paragraph("Radio is great fun."), node("Blockquote", paragraph("Key Information: Listen first.")),
                    table(["Band", "Use"], ["2 meters", "Local"], ["20 meters", LONG_USE])], [paragraph("A new section.")])
        self.run_import()
        after = {row["text"]: row["id"] for row in self.document()["segments"]}
        self.assertNotIn("Radio is fun.", after)
        self.assertEqual(self.readers()["Radio is great fun."], "Narrator")
        self.assertEqual(self.readers()["A new section."], "Narrator")
        self.assertEqual(after["Key Information: Listen first."], before["Key Information: Listen first."])
        self.assertEqual(len(self.document()["source"]["chapters"]), 2)

    def test_a_removed_section_is_refused_with_what_to_do_and_the_book_stays(self):
        self.write([paragraph("The first section.")], [paragraph("The second section.")])
        self.run_import()
        before = (self.book / "manifest.json").read_bytes()
        self.write([paragraph("The first section.")])
        errors = self.run_import(status=1)
        self.assertIn("Section 2", errors)
        self.assertIn("import-voices", errors)
        self.assertNotIn("EPUB", errors)
        self.assertEqual((self.book / "manifest.json").read_bytes(), before)

    def test_a_renamed_reader_stays_the_reader(self):
        from epub_tts_narrator.renderer.bundle import load_bundle
        from epub_tts_narrator.renderer.character_rename_command import apply_rename, plan_rename
        self.run_import()
        apply_rename(plan_rename(load_bundle(self.book), "Key Information", "Raymond"), progress=lambda message: None)
        self.write([paragraph("Radio is fun."), node("Blockquote", paragraph("Key Information: Listen twice."))])
        self.assertIn("Raymond: key information boxes (1)", self.run_import())
        self.assertEqual(self.readers()["Key Information: Listen twice."], "Raymond")

    def test_a_kind_of_passage_the_book_did_not_have_joins_the_cast_with_it(self):
        self.run_import()
        before = {row["name"]: row["voice_id"] for row in self.document()["cast"]["characters"]}
        self.write([paragraph("Radio is fun."), heading("Inside", 3), node("Blockquote", paragraph("Key Information: Listen first.")),
                    table(["Band", "Use"], ["2 meters", "Local"], ["20 meters", LONG_USE])])
        self.run_import()
        self.assertEqual(self.readers()["Inside."], "Headings")
        self.assertEqual(self.readers()["Section 1."], "Chapter Titles")
        after = {row["name"]: row["voice_id"] for row in self.document()["cast"]["characters"]}
        self.assertEqual({name: after[name] for name in before}, before)
        self.assertEqual(set(after) - set(before), {"Headings"})

    def test_a_direction_chosen_for_one_kind_changes_only_that_kind_and_is_kept(self):
        self.run_import()
        before = self.document()
        self.run_import("--direction", "table=slow and even")
        for old, new in zip(before["segments"], self.document()["segments"]):
            if self.readers()[new["text"]] == "Tables":
                self.assertEqual(new["delivery"]["direction"], "slow and even")
            else:
                self.assertEqual(old, new)
        self.assertIn("Nothing changed", self.run_import())

    def test_a_book_imported_with_named_readers_gets_the_jobs_and_keeps_its_voices(self):
        with mock.patch.dict(hambook.JOBS, OLD_READERS), mock.patch.object(hambook, "VERSION", 1):
            self.run_import()
        old = {row["name"]: row["voice_id"] for row in self.document()["cast"]["characters"]}
        self.assertEqual(set(old), {"Richard", "Ray", "Ben"})
        self.write([paragraph("Radio is great fun."), node("Blockquote", paragraph("Key Information: Listen first.")),
                    table(["Band", "Use"], ["2 meters", "Local"], ["20 meters", LONG_USE])])
        self.assertIn("Richard is now Narrator", self.run_import())
        new = {row["name"]: row["voice_id"] for row in self.document()["cast"]["characters"]}
        self.assertEqual([new["Narrator"], new["Key Information"], new["Questions"]], [old["Richard"], old["Ray"], old["Ben"]])
        self.assertFalse(set(old) & set(new))
        readers = self.readers()
        self.assertEqual([readers["Radio is great fun."], readers["Section 1."], readers["Answer: You."]],
                         ["Narrator", "Chapter Titles", "Answers"])
        self.assertEqual(validate_document(self.document()), [])
        self.assertIn("Nothing changed", self.run_import())

    def test_a_passage_a_person_changed_keeps_its_reader(self):
        from epub_tts_narrator.analysis_revision import publish, read_for_revision
        with mock.patch.dict(hambook.JOBS, OLD_READERS), mock.patch.object(hambook, "VERSION", 1):
            self.run_import()
        document, _, receipt = read_for_revision(self.book)
        ben = next(role for role in document["cast"]["roles"] if role["id"] == "reader_ben")
        chosen = next(row for row in document["segments"] if row["text"] == "Band: 2 meters, Use: Local.")
        chosen.update(role_id=ben["id"], voice_id=ben["voice_id"])
        chosen["attribution"].update(basis="user", reason="Chosen by a person.")
        with contextlib.redirect_stdout(io.StringIO()):
            publish({self.book: document}, "attribution", receipt)
        self.run_import()
        self.assertEqual(self.readers()["Band: 2 meters, Use: Local."], "Questions")
        self.assertEqual({name for words, name in self.readers().items() if LONG_USE in words}, {"Tables"})

    def test_model_checks_of_a_novel_refuse_this_book_and_say_what_to_run(self):
        self.run_import()
        for command in ("analyze", "verify-attribution", "refresh-directions", "resolve-speakers"):
            with self.subTest(command), contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(main([command, str(self.book), "--config", str(self.root / "config.toml")]), 1)
                self.assertIn("import-hambook", errors.getvalue())

    def test_what_cannot_be_imported_is_said_plainly_and_nothing_is_written(self):
        cases = [("aud-BOOK", lambda: (self.prepared / "book.json").unlink(), ()),
                 ("English", lambda: self.write([paragraph("Hola.")], language="es"), ()),
                 ("outside", lambda: self.write([paragraph("x")], sections=[{"title": "x", "filename": "../config.toml"}]), ()),
                 ("no kind of passage", lambda: self.write([paragraph("x")]), ("--direction", "tables=slow"))]
        for words, prepare, options in cases:
            with self.subTest(words):
                self.write([paragraph("x")])
                prepare()
                self.assertIn(words, self.run_import(*options, status=1))
                self.assertFalse((self.book / "manifest.json").exists())

    def test_a_parser_that_fails_or_is_missing_is_reported(self):
        self.parser.write_text(f"#!{sys.executable}\nraise SystemExit(3)\n")
        self.assertIn("status 3", self.run_import(status=1))
        with self.assertRaisesRegex(hambook.HambookError, "tts:prep:go"):
            hambook.find_parser(self.prepared)

    def test_the_parser_beside_the_prepared_book_is_found(self):
        path = self.root / "md-to-speech" / "md-to-json" / "parser"
        path.parent.mkdir(parents=True)
        path.write_text("")
        self.assertEqual(hambook.find_parser(self.prepared), path.resolve())

    def test_configuration_mistakes_are_named(self):
        path = self.root / "config.toml"
        for text_, words in (('[hambook.descriptions]\ntables = "Low."\n', "no kind of passage"), ("[hambook]\nparser = 3\n", "parser"),
                             ('[hambook.directions]\ntext = "[loud]"\n', "brackets")):
            with self.subTest(words):
                path.write_text(text_)
                with self.assertRaisesRegex(ValueError, words):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
