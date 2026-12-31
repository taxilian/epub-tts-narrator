"""Serially published books: rerunning analyze with more chapters updates the book."""

import contextlib
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from xml.sax.saxutils import escape

from epub_tts_narrator import cast_review
from epub_tts_narrator.book_update import compare_sources, unheard_duplicates
from epub_tts_narrator.cli import main, read_json, source_from
from epub_tts_narrator.narrator_read import narrated_analyze
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.renderer.bundle import chunk_identity_fingerprint, load_bundle
from epub_tts_narrator.series import validate_registry
from shared_fixtures import make_serial_epub, snapshot, skip_rerun_reviews
from narrator_fixtures import FakeClient

REVIEW_CAST = cast_review.review_cast   # the tests' setup replaces it
CHAPTER_ONE = ("One", ["Mara, the lighthouse keeper, said softly, “Hello.”", "They left."])
CHAPTER_TWO = ("Two", ["Mara said, “The lamp is lit.”"])
CHAPTER_THREE = ("Three", ["Tobin the ferryman called out, “Wait for me.”",
                           "Mara, the lighthouse keeper, answered, “Hurry.”"])
# A later download of the same chapter with one typo corrected in place.
CORRECTED_THREE = ("Three", ["Tobin the ferryman called out, “Wait for me, please.”",
                             "Mara, the lighthouse keeper, answered, “Hurry.”"])
LONG_ONE = ("One", ["Mara, the lighthouse keeper, said softly, “Hello.”", "They left.", "The night was cold.",
                    "Waves broke on the rocks.", "Mara said, “Bring the oil.”", "Morning came.",
                    "The tide turned.", "Boats came home."])
# Source context, beyond the shared name, that links a returning character.
CONTEXT = {"Mara": "Mara, the lighthouse keeper", "Tobin": "Tobin the ferryman"}


def with_auxiliary_chapter(epub):
    """Rewrite a serial fixture with one non-linear spine chapter appended.

    The chapter belongs to the book only under extraction.include_auxiliary,
    which is exactly the saved policy content acceptance must mirror.
    """
    with zipfile.ZipFile(epub) as archive:
        entries = [(info.filename, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(epub, "w") as archive:
        for name, data in entries:
            if name == "content.opf":
                text = data.decode("utf-8")
                text = text.replace(
                    "</manifest>",
                    '<item id="aux" href="auxiliary.xhtml" media-type="application/xhtml+xml"/></manifest>')
                text = text.replace("</spine>", '<itemref idref="aux" linear="no"/></spine>')
                data = text.encode("utf-8")
            archive.writestr(name, data)
        archive.writestr(
            "auxiliary.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Notes</title></head>'
            "<body><h1>Notes</h1><p>The keeper's log recorded the night.</p></body></html>")
    return epub


def with_navigation_titles(epub, titles):
    """Add NCX labels without changing any XHTML heading or paragraph."""
    with zipfile.ZipFile(epub) as archive:
        entries = [(info.filename, archive.read(info.filename)) for info in archive.infolist()]
    points = "".join(
        f'<navPoint id="n{number}"><navLabel><text>{escape(title)}</text></navLabel>'
        f'<content src="chapter-{number:03d}.xhtml"/></navPoint>'
        for number, title in enumerate(titles, 1))
    with zipfile.ZipFile(epub, "w") as archive:
        for name, data in entries:
            if name == "content.opf":
                text = data.decode("utf-8").replace(
                    "</manifest>", '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/></manifest>')
                data = text.replace("<spine>", '<spine toc="ncx">').encode("utf-8")
            archive.writestr(name, data)
        archive.writestr("toc.ncx", '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>'
                         + points + "</navMap></ncx>")
    return epub


def rename_chapter_resource(epub, old_name, new_name):
    """Move one XHTML resource while preserving its extracted text and markup."""
    with zipfile.ZipFile(epub) as archive:
        entries = [(info.filename, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(epub, "w") as archive:
        for name, data in entries:
            if name in {"content.opf", "toc.ncx"}:
                data = data.replace(old_name.encode("utf-8"), new_name.encode("utf-8"))
            archive.writestr(new_name if name == old_name else name, data)
    return epub


def make_packed_epub(path, identifier, chapters, *, anchors, line_breaks):
    """One spine file holding every chapter, as some conversions pack them.

    With ``anchors`` the table of contents links each chapter's heading by
    ``<a name>``; with ``line_breaks`` a chapter's paragraphs are one element
    separated by line breaks and indents. Without either, the file reads as
    the earlier extractor read such an EPUB: one chapter whose paragraphs are
    joined into one.
    """
    body, points = [], []
    for number, (heading, paragraphs) in enumerate(chapters, 1):
        body.append(f'<h2><a name="toc{number}"/>{heading}</h2>')
        if line_breaks:
            body.append("<div>" + "".join(f"\u00a0\u00a0\u00a0{paragraph}<br/>" for paragraph in paragraphs) + "</div>")
        else:
            body.append("<div>" + " ".join(paragraphs) + "</div>")
        points.append(f'<navPoint id="n{number}"><navLabel><text>{escape(heading)}</text></navLabel>'
                      f'<content src="book.xhtml{f"#toc{number}" if anchors else ""}"/></navPoint>')
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr("content.opf", '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>The Serial</dc:title>'
                         f'<dc:identifier id="id">{identifier}</dc:identifier><dc:language>en</dc:language></metadata><manifest>'
                         '<item id="book" href="book.xhtml" media-type="application/xhtml+xml"/><item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
                         '</manifest><spine toc="ncx"><itemref idref="book"/></spine></package>')
        archive.writestr("book.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>The Serial</title></head><body>'
                         + "".join(body) + "</body></html>")
        archive.writestr("toc.ncx", '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>' + "".join(points[:1] if not anchors else points)
                         + "</navMap></ncx>")
    return path


def publication_snapshot(directory):
    """Book payload, excluding revision journals and retained lock ownership."""
    return {name: data for name, data in snapshot(directory).items()
            if not name.startswith((".analysis-revisions", ".analysis-update.lock"))
            and not name.endswith(".lease")}


class SerialClient(FakeClient):
    """Casts Tobin and Mara; a returning one is the earlier one where the text describes them again."""

    NAMES = {"Tobin": "m", "Mara": "f"}
    context = CONTEXT

    def __init__(self, model, base_url, *, misread=None, **kwargs):
        super().__init__()
        self.model, self.base_url = model, base_url
        self.identity = {"model": model, "base_url": base_url}
        # Text whose quotation this client says is not speech.
        self.misread = misread
        self.same_person, self.returning = "y", True

    def speaker(self, paragraph, ids):
        if self.misread is not None and self.misread in paragraph:
            return "-"
        return super().speaker(paragraph, ids)

    def answer_narrator_verify(self, payload):
        rows = super().answer_narrator_verify(payload)["r"]
        return {"r": [[number, "-" if self.misread is not None and self.misread in item["text"] else who]
                      for (number, who), item in zip(rows, payload["items"])]}

    def answer_narrator_series_check(self, payload):
        if self.returning:
            return super().answer_narrator_series_check(payload)
        return {"r": [[item["id"], "n"] for item in payload["items"]]}

    def answer_direction_refresh(self, payload):
        return {"q": [[span, ""] for span in re.findall(r"‹(q\d+)", payload["text"])]}

    def answer_cast_review_nominate(self, payload):
        return {"r": []}

    def answer_cast_review_same_person(self, payload):
        rows = []
        for item in payload["items"]:
            number, text = item["text"].splitlines()[0].split("|", 1)
            rows.append([item["id"], "y", int(number), text[:12]] if self.same_person == "y"
                        else [item["id"], self.same_person])
        return {"r": rows}

    def answer_narrator_prep(self, payload):
        """Quotes how Mara sounds, so the cast cites a paragraph of the book."""
        answer = super().answer_narrator_prep(payload)
        lines = [line.partition("|") for line in payload["text"].splitlines()]
        answer["voice"] = [["Mara", int(number), "Mara, the lighthouse keeper, said softly"] for number, _, text in lines
                           if "Mara, the lighthouse keeper, said softly" in text][:1]
        return answer


class BookUpdateTests(unittest.TestCase):
    def setUp(self):
        skip_rerun_reviews(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "epub-tts-narrator.toml"
        self.config.write_text(
            '[provider]\nmodel = "fixture-model"\nbase_url = "http://offline.invalid/v1"\n'
            '[analysis]\n'
            'repair_attempts = 0\nattribution_workers = 1\n', encoding="utf-8")
        self.clients = []
        self.book = self.root / "serial"
        self.misread = None

    def client(self, *args, **kwargs):
        client = SerialClient(*args, misread=self.misread, **kwargs)
        self.clients.append(client)
        return client

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        previous = Path.cwd()
        os.chdir(self.root)
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), \
                 patch("epub_tts_narrator.cli.OpenAICompatibleClient", side_effect=self.client):
                try:
                    # The default ./epub-tts-narrator.toml is this test's config.
                    status = main([str(arg) for arg in args])
                except SystemExit as error:
                    status = error.code
        finally:
            os.chdir(previous)
        return status, stdout.getvalue(), stderr.getvalue()

    def epub(self, name, chapters, identifier):
        return make_serial_epub(self.root / f"{name}.epub", "The Serial", identifier, chapters)

    def analyze(self, epub):
        return self.run_cli("analyze", epub, "-o", self.book)

    def seed(self):
        first = self.epub("serial-v1", [CHAPTER_ONE, CHAPTER_TWO], "download-1")
        status, stdout, stderr = self.analyze(first)
        self.assertEqual(status, 0, stderr)
        return first

    def seed_series(self):
        earlier = (self.root / "book-one").resolve()
        status, _, stderr = self.run_cli(
            "analyze",
            self.epub("book-one", [CHAPTER_ONE, CHAPTER_THREE], "book-one"), "-o", earlier)
        self.assertEqual(status, 0, stderr)
        morning = ("Four", ["Mara, the lighthouse keeper, said, “Morning.”"])
        status, _, stderr = self.run_cli(
            "analyze", self.epub("serial-v1", [morning], "serial-1"), "-o", self.book,
            "--continue-from", earlier)
        self.assertEqual(status, 0, stderr)
        return earlier

    def prepare_title_sidecars(self, book):
        from epub_tts_narrator import audition_scripts, name_pronunciations, pronunciations, scoped_pronunciations
        from epub_tts_narrator.config import DEFAULTS
        from epub_tts_narrator.performance_planning import prepare_performance
        from epub_tts_narrator.pipeline import write_json
        from test_performance_planning import FakeClient as PerformanceClient

        document = read_json(book / "analysis.json")
        source_fingerprint = fingerprint(document["source"])
        block = next(block for block in document["source"]["blocks"] if "Mara" in block["text"])
        registry = pronunciations._empty(document["source"])
        registry["entries"].append({
            "id": pronunciations.word_id("Mara"), "word": "Mara", "status": "confirmed", "kind": "name",
            "reason": "Chosen by the listener.", "evidence": [{"block_id": block["id"], "quote": "Mara"}],
            "pronunciation": {"alphabet": "respelling", "value": "MAH-rah"}})
        write_json(book / pronunciations.FILENAME, registry)
        write_json(book / scoped_pronunciations.FILENAME,
                   scoped_pronunciations.local(book, source=document["source"]))
        write_json(book / audition_scripts.FILENAME, {
            "version": audition_scripts.VERSION, "source_fingerprint": source_fingerprint,
            "cast_fingerprint": fingerprint(document["cast"]), "scripts": {},
            "samples": {"fixture": "keep samples"}, "pending": {"fixture": {"error": "keep pending"}}})
        config = deepcopy(DEFAULTS)
        config["analysis"].update(attribution_workers=1, repair_attempts=0)
        plan = prepare_performance(load_bundle(book), config, book / "performance-plan.json",
                                   client=PerformanceClient(), notify=lambda _: None)
        write_json(book / name_pronunciations.FILENAME, name_pronunciations.load_local(book))
        for name in ("heard-variants.json", "voice-aliases.json", "voice-traits.json"):
            (book / name).write_text(json.dumps({"fixture": f"keep {name}"}) + "\n", encoding="utf-8")
        (book / "voices").mkdir(exist_ok=True)
        (book / "voices" / "mara-reference.wav").write_bytes(b"fixture reference remains")
        (book / "render-work").mkdir(exist_ok=True)
        (book / "render-work" / "history.json").write_text('{"fixture": "keep history"}\n', encoding="utf-8")
        bound_names = ["audition-scripts.json", "pronunciations.json", "scoped-pronunciations.json",
                       "performance-plan.json"]
        preserved_names = ["name-pronunciations.json", "heard-variants.json", "voice-aliases.json",
                           "voice-traits.json", "voices/mara-reference.wav", "render-work/history.json"]
        preserved = {name: (book / name).read_bytes() for name in preserved_names}
        preserved.update({str(path.relative_to(book)): path.read_bytes() for path in book.rglob("*")
                          if path.is_file() and ({".analysis-cache", "performance-plan.json.work"} & set(path.parts))})
        return {"plan": plan,
                "bound_bytes": {name: (book / name).read_bytes() for name in bound_names},
                "preserved_bytes": preserved}

    def model_payloads(self):
        return [json.dumps(payload) for client in self.clients for _, payload in client.calls]

    def test_appended_chapter_updates_the_book_and_reports_its_new_character(self):
        first = self.seed()
        before = snapshot(self.book)
        original = read_json(self.book / "analysis.json")
        calls_before = len(self.model_payloads())
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")

        status, stdout, stderr = self.analyze(updated)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("Added 1 chapter", stdout)
        self.assertIn("New character: Tobin", stdout)
        self.assertIn("Returning: Mara", stdout)
        bundle = load_bundle(self.book)
        document = read_json(self.book / "analysis.json")
        self.assertEqual(len(bundle["chapters"]), 3)
        # The saved book identity, earlier chapters and existing cast are untouched.
        self.assertEqual(document["source"]["book"], original["source"]["book"])
        self.assertEqual(document["source"]["blocks"][:len(original["source"]["blocks"])],
                         original["source"]["blocks"])
        self.assertEqual(document["segments"][:len(original["segments"])], original["segments"])
        for name in ("scripts/chapter-0001.jsonl", "scripts/chapter-0002.jsonl"):
            self.assertEqual((self.book / name).read_bytes(), before[name])
        for key in ("characters", "roles", "voices"):
            self.assertEqual(document["cast"][key][:len(original["cast"][key])], original["cast"][key])
        names = [character["name"] for character in document["cast"]["characters"]]
        self.assertEqual(names, ["Mara", "Tobin"])
        tobin = document["cast"]["characters"][1]
        tobin_rows = [row for row in document["segments"] if row["voice_id"] == tobin["voice_id"]]
        self.assertEqual([row["text"] for row in tobin_rows], ["“Wait for me.”"])
        mara_role = next(role["id"] for role in original["cast"]["roles"] if role["kind"] == "dialogue")
        self.assertIn("“Hurry.”", [row["text"] for row in document["segments"] if row["role_id"] == mara_role])
        # Only the new chapter was sent to the model.
        sent = self.model_payloads()[calls_before:]
        self.assertTrue(sent)
        self.assertFalse(any("The lamp is lit" in payload for payload in sent))
        self.assertTrue(any("Wait for me" in payload for payload in sent))
        # Update provenance, render identity and series snapshot.
        update = document["provenance"]["book_updates"][-1]
        self.assertEqual(update["strategy"], "narrator")
        self.assertEqual(update["previous_source_fingerprint"], fingerprint(original["source"]))
        self.assertEqual([chapter["title"] for chapter in update["added_chapters"]], ["Three"])
        self.assertEqual(update["new_characters"], [tobin["id"]])
        self.assertEqual(update["epub_sha256"], hashlib.sha256(updated.read_bytes()).hexdigest())
        self.assertEqual(chunk_identity_fingerprint(bundle["manifest"]), fingerprint(original["source"]))
        registry = validate_registry(read_json(self.book / "series-cast.json"))
        self.assertEqual(len(registry["books"]), 1)
        self.assertEqual(registry["books"][-1]["source_fingerprint"], fingerprint(document["source"]))
        self.assertFalse((self.book / ".analysis-update").exists())
        self.assertTrue(list((self.book / ".analysis-revisions").glob("*/revision.json")))
        # Rerunning with the same EPUB is a resume of the updated book.
        status, stdout, _ = self.analyze(updated)
        self.assertEqual(status, 0)
        self.assertIn("Saved analysis is complete", stdout)
        self.assertIsNotNone(first)

    def test_a_chapter_inserted_between_saved_chapters_is_analyzed_alone(self):
        self.seed()
        original = read_json(self.book / "analysis.json")
        calls_before = len(self.model_payloads())
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_THREE, CHAPTER_TWO], "download-2")

        status, stdout, stderr = self.analyze(updated)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("Added 1 chapter: Three (chapter 2)", stdout)
        document = read_json(self.book / "analysis.json")
        self.assertEqual([(chapter["id"], chapter["title"]) for chapter in document["source"]["chapters"]],
                         [("ch0001", "One"), ("ch0003", "Three"), ("ch0002", "Two")])
        # Saved chapters keep their paragraphs, segments and speakers.
        kept = {row["id"]: row for row in document["segments"]}
        for row in original["segments"]:
            self.assertEqual(kept[row["id"]], row)
        self.assertEqual(len(load_bundle(self.book)["chapters"]), 3)
        sent = self.model_payloads()[calls_before:]
        self.assertTrue(any("Wait for me" in payload for payload in sent))
        self.assertFalse(any("The lamp is lit" in payload for payload in sent))
        self.assertEqual([chapter["title"] for chapter in document["provenance"]["book_updates"][-1]["added_chapters"]],
                         ["Three"])

    def test_a_book_imported_before_packed_chapters_were_split_is_divided_without_the_model(self):
        chapters = [CHAPTER_ONE, ("Two", ["Mara said, “The lamp is lit.”", "Night fell."])]
        old = make_packed_epub(self.root / "packed-v1.epub", "packed", chapters, anchors=False, line_breaks=False)
        status, _, stderr = self.analyze(old)
        self.assertEqual(status, 0, stderr)
        original = read_json(self.book / "analysis.json")
        self.assertEqual(len(original["source"]["chapters"]), 1)
        hello = next(row for row in original["segments"] if row["text"] == "“Hello.”")
        calls_before = len(self.model_payloads())
        new = make_packed_epub(self.root / "packed-v2.epub", "packed", chapters, anchors=True, line_breaks=True)

        status, stdout, stderr = self.analyze(new)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("1 chapter(s) split off, 2 paragraph(s) split into several", stdout)
        self.assertEqual(self.model_payloads()[calls_before:], [])
        document = read_json(self.book / "analysis.json")
        texts = {block["id"]: block["text"] for block in document["source"]["blocks"]}
        self.assertEqual([(chapter["id"], chapter["title"], [texts[i] for i in chapter["block_ids"]])
                          for chapter in document["source"]["chapters"]], [
            ("ch0001", "One", ["One", "Mara, the lighthouse keeper, said softly, “Hello.”", "They left."]),
            ("ch0002", "Two", ["Two", "Mara said, “The lamp is lit.”", "Night fell."]),
        ])
        moved = next(row for row in document["segments"] if row["text"] == "“Hello.”")
        self.assertEqual((moved["role_id"], moved["voice_id"], moved["delivery"]),
                         (hello["role_id"], hello["voice_id"], hello["delivery"]))
        # Same cast; only its quotations now cite the paragraphs they were split into.
        for key in ("characters", "roles", "voices"):
            self.assertEqual([row["id"] for row in document["cast"][key]], [row["id"] for row in original["cast"][key]])
        quotes = [(entry["block_id"], entry["quote"]) for entry in document["cast"]["characters"][0]["evidence"]]
        self.assertTrue(quotes and all(quote in texts[block] for block, quote in quotes))
        self.assertTrue(document["source"]["extraction_policy"].endswith(
            "toc-anchor-chapters=split; line-break-paragraphs=indent"))
        self.assertEqual(len(load_bundle(self.book)["chapters"]), 2)

    def test_a_book_imported_before_run_in_headings_were_split_is_divided_without_the_model(self):
        """One file with plain heading paragraphs, two run into a paragraph (one after a page number)."""
        paragraphs = ["CHAPTER ONE", "Mara, the lighthouse keeper, said softly, “Hello.”", "They left. 7 CHAPTER TWO",
                      "Mara said, “The lamp is lit.”", "CHAPTER THREE", "Night fell.",
                      "CHAPTER FOUR Mara said, “Bring the oil.”", "Morning came.", "CHAPTER FIVE", "The end."]
        epub = self.root / "run-in.epub"
        with zipfile.ZipFile(epub, "w") as archive:
            archive.writestr("mimetype", "application/epub+zip")
            archive.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
            archive.writestr("content.opf", '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>The Serial</dc:title>'
                             '<dc:identifier id="id">run-in</dc:identifier><dc:language>en</dc:language></metadata><manifest>'
                             '<item id="book" href="book.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="book"/></spine></package>')
            archive.writestr("book.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>The Serial</title></head><body>'
                             + "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs) + "</body></html>")
        # As the extractor read it before run-in headings were set apart.
        with patch("epub_tts_narrator.epub._split_run_in_headings", lambda rows: (rows, False)):
            status, _, stderr = self.analyze(epub)
        self.assertEqual(status, 0, stderr)
        original = read_json(self.book / "analysis.json")
        self.assertEqual([chapter["title"] for chapter in original["source"]["chapters"]],
                         ["CHAPTER ONE", "CHAPTER THREE", "CHAPTER FIVE"])
        oil = next(row for row in original["segments"] if row["text"] == "“Bring the oil.”")
        calls_before = len(self.model_payloads())

        status, stdout, stderr = self.analyze(epub)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertEqual(self.model_payloads()[calls_before:], [])
        document = read_json(self.book / "analysis.json")
        texts = {block["id"]: block["text"] for block in document["source"]["blocks"]}
        self.assertEqual([(chapter["title"], [texts[i] for i in chapter["block_ids"]])
                          for chapter in document["source"]["chapters"]], [
            ("CHAPTER ONE", ["CHAPTER ONE", "Mara, the lighthouse keeper, said softly, “Hello.”", "They left."]),
            ("CHAPTER TWO", ["CHAPTER TWO", "Mara said, “The lamp is lit.”"]),
            ("CHAPTER THREE", ["CHAPTER THREE", "Night fell."]),
            ("CHAPTER FOUR", ["CHAPTER FOUR", "Mara said, “Bring the oil.”", "Morning came."]),
            ("CHAPTER FIVE", ["CHAPTER FIVE", "The end."]),
        ])
        # The page number is not read; every other word keeps its segment and speaker.
        self.assertFalse(any("7" in row["text"] for row in document["segments"]))
        self.assertEqual(" ".join(row["text"] for row in document["segments"]).split(),
                         " ".join(texts[i] for chapter in document["source"]["chapters"]
                                  for i in chapter["block_ids"]).split())
        moved = next(row for row in document["segments"] if row["text"] == "“Bring the oil.”")
        self.assertEqual((moved["role_id"], moved["voice_id"], moved["delivery"]),
                         (oil["role_id"], oil["voice_id"], oil["delivery"]))
        self.assertTrue(document["source"]["extraction_policy"].endswith("; run-in-heading-paragraphs=split"))
        self.assertEqual(len(load_bundle(self.book)["chapters"]), 5)

    def test_a_book_later_books_continue_from_can_have_its_paragraphs_split(self):
        earlier = (self.root / "book-one").resolve()
        joined = ("One", ["Mara, the lighthouse keeper, said softly, “Hello.” They left."])
        status, _, stderr = self.run_cli("analyze",
                                         self.epub("book-one", [joined, CHAPTER_THREE], "book-one"), "-o", earlier)
        self.assertEqual(status, 0, stderr)
        morning = ("Four", ["Mara, the lighthouse keeper, said, “Morning.”"])
        status, _, stderr = self.run_cli("analyze", self.epub("serial-v1", [morning], "serial-1"), "-o", self.book,
                                         "--continue-from", earlier)
        self.assertEqual(status, 0, stderr)
        calls_before = len(self.model_payloads())
        split = ("One", ["\u00a0\u00a0\u00a0Mara, the lighthouse keeper, said softly, “Hello.”<br/>\u00a0\u00a0\u00a0They left."])

        status, stdout, stderr = self.run_cli("analyze", self.epub("book-one-v2", [split, CHAPTER_THREE], "book-one"),
                                              "-o", earlier)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertEqual(self.model_payloads()[calls_before:], [])
        document = read_json(earlier / "analysis.json")
        self.assertIn("They left.", [block["text"] for block in document["source"]["blocks"]])
        history = validate_registry(read_json(self.book / "series-cast.json"))["books"][0]
        self.assertEqual(history["source_fingerprint"], fingerprint(document["source"]))

    def test_reordered_chapters_are_refused_with_their_location_and_book_unchanged(self):
        self.seed()
        before = snapshot(self.book)
        calls = len(self.model_payloads())
        changed = self.epub("serial-reordered", [CHAPTER_TWO, CHAPTER_ONE, CHAPTER_THREE], "download-3")
        status, stdout, stderr = self.analyze(changed)
        self.assertEqual(status, 1)
        self.assertIn("Chapter 1 ('One')", stderr)
        self.assertIn("removed or reordered", stderr)
        self.assertEqual(snapshot(self.book), before)
        self.assertEqual(len(self.model_payloads()), calls)

    def seed_long(self):
        self.seed_epub = self.epub("serial-v1", [LONG_ONE, CHAPTER_TWO], "download-1")
        status, _, stderr = self.analyze(self.seed_epub)
        self.assertEqual(status, 0, stderr)
        return read_json(self.book / "analysis.json")

    def test_edited_paragraph_is_analyzed_with_its_neighbours_and_everything_else_is_kept(self):
        original = self.seed_long()
        before_ids = self.plan_chunk_ids()
        calls = len(self.model_payloads())
        paragraphs = list(LONG_ONE[1])
        paragraphs[4] = "Mara said, “Bring the lamp oil.”"
        paragraphs.insert(6, "Gulls cried overhead.")
        edited = self.epub("serial-v2", [("One", paragraphs), CHAPTER_TWO, CHAPTER_THREE], "download-2")

        status, stdout, stderr = self.analyze(edited)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("Edited chapter 1 (One): 1 edited, 1 inserted paragraph(s)", stdout)
        self.assertIn("Added 1 chapter: Three", stdout)
        self.assertIn("New character: Tobin", stdout)
        sent = self.model_payloads()[calls:]
        # The edit is read with two unchanged paragraphs on each side; the rest
        # of the chapter and unchanged chapters are never sent again.
        self.assertTrue(any("Bring the lamp oil" in payload for payload in sent))
        self.assertTrue(any("Waves broke on the rocks." in payload for payload in sent))
        self.assertFalse(any("They left." in payload for payload in sent))
        self.assertFalse(any("The lamp is lit" in payload for payload in sent))
        document = read_json(self.book / "analysis.json")
        old_blocks = {block["text"]: block for block in original["source"]["blocks"]}
        new_blocks = {block["text"]: block for block in document["source"]["blocks"]}
        old_rows = {row["block_id"]: row for row in original["segments"]}
        for text, block in old_blocks.items():
            if text == LONG_ONE[1][4]:
                self.assertNotIn(text, new_blocks)
                continue
            # Unchanged paragraphs keep their IDs and their saved segments.
            self.assertEqual(new_blocks[text]["id"], block["id"])
            self.assertEqual([row for row in document["segments"] if row["block_id"] == block["id"]],
                             [row for row in original["segments"] if row["block_id"] == block["id"]])
        highest = max(int(block["id"][1:]) for block in original["source"]["blocks"])
        fresh = [new_blocks[paragraphs[4]]["id"], new_blocks["Gulls cried overhead."]["id"]]
        self.assertTrue(all(int(identifier[1:]) > highest for identifier in fresh))
        self.assertNotIn(fresh[0], old_rows)
        mara_role = next(role["id"] for role in original["cast"]["roles"] if role["kind"] == "dialogue")
        self.assertIn("“Bring the lamp oil.”",
                      [row["text"] for row in document["segments"] if row["role_id"] == mara_role])
        update = document["provenance"]["book_updates"][-1]
        self.assertEqual(update["edited_chapters"], [{"id": "ch0001", "title": "One", "number": 1,
            "edited_paragraphs": 1, "inserted_paragraphs": 1, "removed_paragraphs": 0}])
        # Every unchanged line keeps its render identity, so its audio is reused.
        after_ids = self.plan_chunk_ids()
        self.assertTrue(set(before_ids[1]) <= set(after_ids[1]))
        edited_rows = [row for row in original["segments"]
                       if row["block_id"] == old_blocks[LONG_ONE[1][4]]["id"]]
        self.assertEqual(len(set(before_ids[0]) - set(after_ids[0])), len(edited_rows))

    def test_neighbour_read_differently_keeps_its_saved_speakers_and_is_flagged_for_review(self):
        original = self.seed_long()
        neighbour = next(block["id"] for block in original["source"]["blocks"] if block["text"] == LONG_ONE[1][4])
        saved_rows = [row for row in original["segments"] if row["block_id"] == neighbour]
        self.misread = "Bring the oil"
        paragraphs = list(LONG_ONE[1])
        paragraphs[6] = "The tide turned slowly."

        status, stdout, stderr = self.analyze(self.epub("serial-v2", [("One", paragraphs), CHAPTER_TWO], "download-2"))

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("1 unchanged paragraph(s) next to an edit now read differently", stdout)
        document = read_json(self.book / "analysis.json")
        self.assertEqual([row for row in document["segments"] if row["block_id"] == neighbour], saved_rows)
        issue = next(issue for issue in document["issues"] if issue["kind"] == "update_context_attribution")
        self.assertEqual(issue["target"], saved_rows[0]["id"])
        self.assertFalse(issue["resolved"])
        self.assertEqual(document["provenance"]["book_updates"][-1]["context_reviews"], [neighbour])

    def test_a_person_s_choice_for_an_unassigned_line_in_an_unchanged_chapter_is_published(self):
        # The update asks for every unassigned line in the book, also in chapters it does not change.
        from epub_tts_narrator.analysis_revision import revise_directories
        from epub_tts_narrator.speaker_decisions import prompt_speaker_decisions
        self.seed()
        saved = read_json(self.book / "analysis.json")
        hello = next(row for row in saved["segments"] if row["kind"] == "dialogue" and "Hello" in row["text"])
        role, voice = hello["role_id"], hello["voice_id"]
        unassigned = deepcopy(saved)
        row = next(row for row in unassigned["segments"] if row["id"] == hello["id"])
        row.update(role_id=None, voice_id=None, attribution={
            "basis": "unresolved", "reason": "The read could not settle the speaker.", "evidence": [],
            "candidates": [role], "review_required": True})
        revise_directories({self.book: unassigned}, directories=[self.book], scope="attribution",
                           progress=lambda message: None)

        def choose(view):
            return {"action": "assign", "roles": [role]}

        def decide(document, **kwargs):
            return prompt_speaker_decisions(document, **{**kwargs, "chooser": choose})

        changed_two = ("Two", ["Mara said, “The lamp is lit.”", "Night fell."])
        with patch("epub_tts_narrator.speaker_decisions.prompt_speaker_decisions", side_effect=decide):
            status, stdout, stderr = self.analyze(self.epub("serial-v2", [CHAPTER_ONE, changed_two], "download-2"))

        self.assertEqual(status, 0, stderr + stdout)
        document = read_json(self.book / "analysis.json")
        row = next(row for row in document["segments"] if row["id"] == hello["id"])
        self.assertEqual((row["role_id"], row["voice_id"], row["attribution"]["basis"]), (role, voice, "user"))

    def test_an_unassigned_letter_in_an_unchanged_chapter_given_to_the_narrator_is_published(self):
        # Choosing the narrator for a written note turns it into narration, as every speaker choice does;
        # the update's unchanged-chapter check accepts that change instead of refusing the whole update.
        from epub_tts_narrator.analysis_revision import revise_directories
        from epub_tts_narrator.speaker_decisions import prompt_speaker_decisions
        self.seed()
        saved = read_json(self.book / "analysis.json")
        hello = next(row for row in saved["segments"] if row["kind"] == "dialogue" and "Hello" in row["text"])
        narrator = next(role for role in saved["cast"]["roles"] if role["kind"] == "narration")
        unassigned = deepcopy(saved)
        row = next(row for row in unassigned["segments"] if row["id"] == hello["id"])
        row.update(kind="letter", role_id=None, voice_id=None, attribution={
            "basis": "unresolved", "reason": "A note whose writer the text leaves unknown.", "evidence": [],
            "candidates": [], "review_required": True})
        revise_directories({self.book: unassigned}, directories=[self.book], scope="attribution",
                           progress=lambda message: None)

        def decide(document, **kwargs):
            return prompt_speaker_decisions(document, **{**kwargs, "chooser": lambda view: {
                "action": "assign", "roles": [narrator["id"]]}})

        changed_two = ("Two", ["Mara said, “The lamp is lit.”", "Night fell."])
        with patch("epub_tts_narrator.speaker_decisions.prompt_speaker_decisions", side_effect=decide):
            status, stdout, stderr = self.analyze(self.epub("serial-v2", [CHAPTER_ONE, changed_two], "download-2"))

        self.assertEqual(status, 0, stderr + stdout)
        document = read_json(self.book / "analysis.json")
        row = next(row for row in document["segments"] if row["id"] == hello["id"])
        self.assertEqual((row["kind"], row["role_id"], row["attribution"]["basis"]),
                         ("narration", narrator["id"], "user"))

    def test_a_check_blocked_by_a_book_in_use_waits_and_the_rerun_goes_on(self):
        from epub_tts_narrator.analysis_revision import BookBusy
        self.seed()
        calls = []

        def busy_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise BookBusy("Rendering is active; finish it before revising analysis: later book (lock)")
            return False
        with patch("epub_tts_narrator.cast_review.review_cast", side_effect=busy_once), \
                patch("epub_tts_narrator.busy_retry.interactive", return_value=True), \
                patch("epub_tts_narrator.busy_retry.WAIT_SECONDS", 0), \
                patch("builtins.input", side_effect=lambda prompt: "w"), \
                patch("epub_tts_narrator.recheck.ask", return_value=False):
            status, stdout, stderr = self.run_cli("analyze", self.book)
        self.assertEqual(status, 0, stderr + stdout)
        self.assertEqual(len(calls), 2)
        self.assertIn("a book this needs is in use, so nothing was saved yet", stdout + stderr)
        self.assertIn("Waiting until the book is free", stdout + stderr)

    def test_a_skipped_check_is_named_and_left_for_a_later_rerun(self):
        from epub_tts_narrator.analysis_revision import BookBusy
        self.seed()
        with patch("epub_tts_narrator.gender_review.review_genders",
                   side_effect=BookBusy("Rendering is active; finish it before revising analysis: book (lock)")), \
                patch("epub_tts_narrator.busy_retry.interactive", return_value=True), \
                patch("builtins.input", side_effect=lambda prompt: "s"), \
                patch("epub_tts_narrator.recheck.ask", return_value=False):
            status, stdout, stderr = self.run_cli("analyze", self.book)
        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("skipped while a book was in use: each character's gender", stdout + stderr)

    def test_removed_paragraph_needs_no_model_and_moves_pronunciation_evidence(self):
        from epub_tts_narrator import pronunciations
        from epub_tts_narrator.pipeline import write_json
        original = self.seed_long()
        removed_block = next(block["id"] for block in original["source"]["blocks"] if block["text"] == LONG_ONE[1][4])
        record = pronunciations._empty(original["source"])
        for word, block_id in (("Mara", removed_block), ("oil", removed_block)):
            record["entries"].append({"id": pronunciations.word_id(word), "word": word, "status": "confirmed",
                                      "kind": "other", "reason": "Chosen by the listener.",
                                      "evidence": [{"block_id": block_id, "quote": word}],
                                      "pronunciation": {"alphabet": "respelling", "value": word + "a"}})
        write_json(self.book / pronunciations.FILENAME, record)
        clients = len(self.clients)
        paragraphs = [paragraph for index, paragraph in enumerate(LONG_ONE[1]) if index != 4]

        status, stdout, stderr = self.analyze(self.epub("serial-v2", [("One", paragraphs), CHAPTER_TWO], "download-2"))

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("Edited chapter 1 (One): 1 removed paragraph(s)", stdout)
        self.assertIn("no model is needed", stderr + stdout)
        self.assertEqual(len(self.clients), clients)
        document = read_json(self.book / "analysis.json")
        self.assertNotIn(removed_block, [row["block_id"] for row in document["segments"]])
        entries = {entry["word"]: entry for entry in pronunciations._load_local(self.book)["entries"]}
        # "Mara" still occurs, so her choice cites another paragraph; "oil" left the book.
        self.assertEqual(list(entries), ["Mara"])
        cited = entries["Mara"]["evidence"][0]["block_id"]
        self.assertIn("Mara", next(block["text"] for block in document["source"]["blocks"] if block["id"] == cited))

    def test_new_download_without_new_chapters_changes_nothing(self):
        self.seed()
        before = snapshot(self.book)
        again = self.epub("serial-again", [CHAPTER_ONE, CHAPTER_TWO], "download-4")
        status, stdout, stderr = self.analyze(again)
        self.assertEqual(status, 0, stderr)
        self.assertIn("No new or edited chapters", stdout)
        self.assertEqual(snapshot(self.book), before)

    def test_title_only_download_republishes_metadata_without_model_work_and_rerun_is_a_no_op(self):
        from epub_tts_narrator.source_epub import source_epub_hint
        self.seed()
        original = read_json(self.book / "analysis.json")
        before_chunks = self.plan_chunk_ids()
        before_scripts = {path.name: path.read_bytes() for path in (self.book / "scripts").glob("*.jsonl")}
        titled = with_navigation_titles(
            self.epub("serial-titles", [CHAPTER_ONE, CHAPTER_TWO], "download-2"),
            ["Chapter One", "Chapter Two"])

        with (patch.object(self, "client", side_effect=AssertionError("title update created a model client")),
              patch("epub_tts_narrator.audition_scripts.prepare_document_samples",
                    side_effect=AssertionError("title update prepared auditions")),
              patch("epub_tts_narrator.speaker_decisions.prompt_speaker_decisions",
                    side_effect=AssertionError("title update prompted for speakers"))):
            status, stdout, stderr = self.analyze(titled)

        self.assertEqual(status, 0, stderr + stdout)
        document = read_json(self.book / "analysis.json")
        expected_source = deepcopy(original["source"])
        for chapter, title in zip(expected_source["chapters"], ["Chapter One", "Chapter Two"]):
            chapter["title"] = title
        self.assertEqual(document["source"], expected_source)
        for key in ("cast", "segments", "issues"):
            self.assertEqual(document[key], original[key])
        self.assertEqual(document["provenance"]["series"], original["provenance"]["series"])
        expected_samples = deepcopy(original["provenance"]["voice_samples"])
        expected_samples["source_fingerprint"] = fingerprint(expected_source)
        self.assertEqual(document["provenance"]["voice_samples"], expected_samples)
        expected_chunk_source = original["provenance"].get(
            "chunk_identity_source_fingerprint", fingerprint(original["source"]))
        self.assertEqual(document["provenance"]["chunk_identity_source_fingerprint"], expected_chunk_source)
        self.assertEqual(chunk_identity_fingerprint(load_bundle(self.book)["manifest"]), expected_chunk_source)
        self.assertEqual(self.plan_chunk_ids(), before_chunks)
        self.assertEqual({path.name: path.read_bytes() for path in (self.book / "scripts").glob("*.jsonl")},
                         before_scripts)
        update = document["provenance"]["book_updates"][-1]
        self.assertEqual(update["retitled_chapters"], [
            {"id": "ch0001", "number": 1, "previous_title": "One", "title": "Chapter One"},
            {"id": "ch0002", "number": 2, "previous_title": "Two", "title": "Chapter Two"}])
        self.assertEqual((update["added_chapters"], update["edited_chapters"]), ([], []))
        self.assertIsNone(update["delta_source_fingerprint"])
        self.assertIsNone(update["analysis"])
        self.assertEqual(update["epub_sha256"], hashlib.sha256(titled.read_bytes()).hexdigest())
        self.assertEqual(source_epub_hint(self.book, document["source"]["book"]["id"]), titled.resolve())
        self.assertFalse((self.book / ".analysis-pending").exists())
        self.assertFalse((self.book / ".analysis-update").exists())
        after_first = snapshot(self.book)

        with (patch.object(self, "client", side_effect=AssertionError("no-op created a model client")),
              patch("epub_tts_narrator.audition_scripts.prepare_document_samples",
                    side_effect=AssertionError("no-op prepared auditions")),
              patch("epub_tts_narrator.speaker_decisions.prompt_speaker_decisions",
                    side_effect=AssertionError("no-op prompted for speakers"))):
            status, stdout, stderr = self.analyze(titled)
        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("Saved analysis is complete", stdout)
        self.assertEqual(snapshot(self.book), after_first)

    def test_title_and_text_changes_still_use_the_ordinary_analysis_pipeline(self):
        self.seed()
        calls = len(self.model_payloads())
        changed_two = ("Two", ["Mara said, “The lamp is lit tonight.”"])
        titled = with_navigation_titles(
            self.epub("serial-title-and-text", [CHAPTER_ONE, changed_two], "download-2"),
            ["Chapter One", "Two"])

        status, _, stderr = self.analyze(titled)

        self.assertEqual(status, 0, stderr)
        self.assertGreater(len(self.model_payloads()), calls)
        document = read_json(self.book / "analysis.json")
        update = document["provenance"]["book_updates"][-1]
        self.assertEqual([row["id"] for row in update["edited_chapters"]], ["ch0002"])
        self.assertEqual(update["retitled_chapters"], [
            {"id": "ch0001", "number": 1, "previous_title": "One", "title": "Chapter One"}])
        self.assertEqual([chapter["title"] for chapter in document["source"]["chapters"]],
                         ["Chapter One", "Two"])
        self.assertTrue(any("lit tonight" in payload for payload in self.model_payloads()[calls:]))

    def test_title_update_refuses_changed_resource_layout_or_an_invalid_sidecar_without_changes(self):
        for sidecar_case in (False, True):
            with self.subTest(sidecar_case=sidecar_case):
                self.book = self.root / f"serial-unsafe-book-{sidecar_case}"
                self.seed()
                if sidecar_case:
                    (self.book / "performance-plan.json").write_text('{"format": "unrecognized"}\n',
                                                                      encoding="utf-8")
                before = snapshot(self.book)
                titled = with_navigation_titles(
                    self.epub(f"serial-unsafe-{sidecar_case}", [CHAPTER_ONE, CHAPTER_TWO], "download-2"),
                    ["Chapter One", "Chapter Two"])
                if not sidecar_case:
                    titled = rename_chapter_resource(titled, "chapter-001.xhtml", "renamed/chapter-001.xhtml")
                with patch.object(self, "client", side_effect=AssertionError("unsafe update created a client")):
                    status, _, stderr = self.analyze(titled)
                self.assertEqual(status, 1)
                self.assertIn("Performance plan" if sidecar_case else "title-only", stderr)
                self.assertEqual(snapshot(self.book), before)

    def test_title_update_rebinds_sidecars_and_descendant_links_without_touching_descendant_content(self):
        from epub_tts_narrator import audition_scripts, pronunciations, scoped_pronunciations
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.performance_planning import load_prepared_performance
        earlier = self.seed_series()
        fixtures = self.prepare_title_sidecars(earlier)
        child_before = {name: (self.book / name).read_bytes() for name in
                        ["analysis.json", "source.json", "cast.json", "review.json", "scripts/chapter-0001.jsonl"]}
        original = read_json(earlier / "analysis.json")
        titled = with_navigation_titles(
            self.epub("book-one-titles", [CHAPTER_ONE, CHAPTER_THREE], "book-one-2"),
            ["Chapter One", "Chapter Three"])

        with patch.object(self, "client", side_effect=AssertionError("title update created a model client")):
            status, stdout, stderr = self.run_cli("analyze", titled, "-o", earlier)

        self.assertEqual(status, 0, stderr + stdout)
        self.assertIn("Original analysis files and revision journal", stdout)
        document = read_json(earlier / "analysis.json")
        new_source = fingerprint(document["source"])
        self.assertEqual([chapter["title"] for chapter in document["source"]["chapters"]],
                         ["Chapter One", "Chapter Three"])
        for name, data in child_before.items():
            self.assertEqual((self.book / name).read_bytes(), data, name)
        _completed_directory(earlier)
        _completed_directory(self.book)
        for name, data in fixtures["preserved_bytes"].items():
            self.assertEqual((earlier / name).read_bytes(), data, name)
        for name, module in (("pronunciations.json", pronunciations),
                             ("scoped-pronunciations.json", scoped_pronunciations),
                             ("audition-scripts.json", audition_scripts)):
            expected = json.loads(fixtures["bound_bytes"][name])
            expected["source_fingerprint"] = new_source
            self.assertEqual(read_json(earlier / name), expected)
        self.assertEqual(pronunciations._load_local(earlier)["source_fingerprint"], new_source)
        self.assertEqual(scoped_pronunciations.local(earlier)["source_fingerprint"], new_source)
        expected_plan = deepcopy(fixtures["plan"])
        expected_plan["source_fingerprint"] = new_source
        provenance_without_inputs = {key: deepcopy(value) for key, value in
                                     expected_plan["provenance"].items() if key != "inputs_sha256"}
        expected_plan["provenance"]["inputs_sha256"] = fingerprint({
            "source": new_source, "chapters": expected_plan["chapters"], **provenance_without_inputs})
        self.assertEqual(read_json(earlier / "performance-plan.json"), expected_plan)
        self.assertEqual(load_prepared_performance(load_bundle(earlier), earlier / "performance-plan.json"),
                         expected_plan)
        transactions = list((earlier / ".analysis-revisions").glob("*/revision.json"))
        self.assertEqual(len(transactions), 1)
        backup = transactions[0].parent / "book-0001" / "before"
        for name, data in fixtures["bound_bytes"].items():
            self.assertEqual((backup / name).read_bytes(), data, name)

    def test_title_update_rolls_back_selected_book_descendant_and_sidecars_together(self):
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.analysis_revision import _install
        earlier = self.seed_series()
        self.prepare_title_sidecars(earlier)
        before_parent, before_child = publication_snapshot(earlier), publication_snapshot(self.book)
        titled = with_navigation_titles(
            self.epub("book-one-rollback", [CHAPTER_ONE, CHAPTER_THREE], "book-one-2"),
            ["Chapter One", "Chapter Three"])
        failed = False

        def fail_once_at_descendant_registry(source, destination):
            nonlocal failed
            if not failed and Path(destination) == (self.book / "series-cast.json").resolve():
                failed = True
                raise OSError("fixture interrupted title publication")
            return _install(source, destination)

        with (patch("epub_tts_narrator.analysis_revision._install", side_effect=fail_once_at_descendant_registry),
              patch.object(self, "client", side_effect=AssertionError("rollback created a model client"))):
            status, _, stderr = self.run_cli("analyze", titled, "-o", earlier)

        self.assertEqual(status, 1)
        self.assertIn("fixture interrupted title publication", stderr)
        self.assertTrue(failed)
        self.assertEqual(publication_snapshot(earlier), before_parent)
        self.assertEqual(publication_snapshot(self.book), before_child)
        _completed_directory(earlier)
        _completed_directory(self.book)
        journal = json.loads(next((earlier / ".analysis-revisions").glob("*/revision.json")).read_text())
        self.assertEqual(journal["status"], "rolled_back")

    def test_interrupted_publication_resumes_without_repeating_model_work(self):
        self.seed()
        before = {name: data for name, data in snapshot(self.book).items()
                  if not name.startswith((".analysis-update", ".analysis-revisions", ".analysis-cache"))
                  and not name.endswith(".lease")}
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        with patch("epub_tts_narrator.book_update._install", side_effect=OSError("disk interrupted")):
            status, _, stderr = self.analyze(updated)
        self.assertEqual(status, 1)
        self.assertIn("disk interrupted", stderr)
        # Lease files are coordination artifacts that are kept, never deleted.
        self.assertEqual({name: data for name, data in snapshot(self.book).items()
                          if not name.startswith((".analysis-update", ".analysis-revisions", ".analysis-cache"))
                          and not name.endswith(".lease")}, before)
        self.assertTrue((self.book / ".analysis-update").is_dir())
        calls = len(self.model_payloads())
        status, stdout, stderr = self.analyze(updated)
        self.assertEqual(status, 0, stderr)
        self.assertIn("New character: Tobin", stdout)
        self.assertEqual(len(self.model_payloads()), calls)
        self.assertEqual(len(load_bundle(self.book)["chapters"]), 3)

    def plan_chunk_ids(self):
        from epub_tts_narrator.renderer.bundle import make_plan
        from epub_tts_narrator.renderer.config import DEFAULTS
        bundle = load_bundle(self.book)
        plan = make_plan(bundle, deepcopy(DEFAULTS))
        return [[chunk["chunk_id"] for chunk in chapter["chunks"]] for chapter in plan["chapters"]]

    def test_earlier_chapters_keep_their_exact_render_identity(self):
        self.seed()
        before = self.plan_chunk_ids()
        status, _, stderr = self.analyze(self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2"))
        self.assertEqual(status, 0, stderr)
        after = self.plan_chunk_ids()
        self.assertEqual(len(after), 3)
        self.assertEqual(after[:2], before)

    def test_source_bound_sidecars_are_rebound_to_the_updated_source(self):
        from epub_tts_narrator import audition_scripts, pronunciations, scoped_pronunciations
        from epub_tts_narrator.pipeline import write_json
        self.seed()
        document = read_json(self.book / "analysis.json")
        write_json(self.book / pronunciations.FILENAME, pronunciations._empty(document["source"]))
        write_json(self.book / scoped_pronunciations.FILENAME,
                   scoped_pronunciations.local(self.book, source=document["source"]))
        write_json(self.book / audition_scripts.FILENAME, {
            "version": audition_scripts.VERSION, "source_fingerprint": fingerprint(document["source"]),
            "cast_fingerprint": fingerprint(document["cast"]), "scripts": {}})
        status, _, stderr = self.analyze(self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2"))
        self.assertEqual(status, 0, stderr)
        updated = read_json(self.book / "analysis.json")
        self.assertEqual(pronunciations._load_local(self.book)["source_fingerprint"], fingerprint(updated["source"]))
        self.assertEqual(scoped_pronunciations.local(self.book)["source_fingerprint"], fingerprint(updated["source"]))
        sidecar = read_json(self.book / audition_scripts.FILENAME)
        self.assertEqual((sidecar["source_fingerprint"], sidecar["cast_fingerprint"]),
                         (fingerprint(updated["source"]), fingerprint(updated["cast"])))

    def test_updated_epub_is_accepted_for_cover_and_metadata(self):
        from epub_tts_narrator.renderer.book_metadata import accepted_source_epubs, source_epub_digest
        from epub_tts_narrator.source_epub import source_epub_hint
        first = self.seed()
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        self.assertEqual(self.analyze(updated)[0], 0)
        bundle = load_bundle(self.book)
        digest = hashlib.sha256(updated.read_bytes()).hexdigest()
        self.assertEqual(accepted_source_epubs(bundle), {bundle["source"]["book"]["id"], digest})
        self.assertEqual(source_epub_digest(bundle, updated), digest)
        self.assertEqual(source_epub_digest(bundle, first), bundle["source"]["book"]["id"])
        unrelated = self.epub("unrelated", [CHAPTER_THREE], "other")
        self.assertEqual(source_epub_digest(bundle, unrelated), bundle["source"]["book"]["id"])
        self.assertEqual(source_epub_hint(self.book, bundle["source"]["book"]["id"]), updated.resolve())

    def test_repacked_or_corrected_update_epub_still_supplies_cover_and_metadata(self):
        from epub_tts_narrator.renderer.book_metadata import publication_assets, source_epub_digest
        from epub_tts_narrator.renderer.config import DEFAULTS
        from shared_fixtures import repack_epub
        self.seed_long()
        updated = self.epub("serial-v2", [LONG_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        self.assertEqual(self.analyze(updated)[0], 0)
        bundle = load_bundle(self.book)
        book_id = bundle["source"]["book"]["id"]
        updated_digest = hashlib.sha256(updated.read_bytes()).hexdigest()

        # A rebuilt edition of the updated download: different archive bytes,
        # identical extracted book.
        repacked = repack_epub(updated, self.root / "serial-v2-repacked.epub")
        repacked_digest = hashlib.sha256(repacked.read_bytes()).hexdigest()
        self.assertNotEqual(repacked_digest, updated_digest)
        self.assertEqual(source_epub_digest(bundle, repacked), repacked_digest)

        # A typo-corrected revision at the remembered location is the same book:
        # one edited paragraph inside an otherwise unchanged chapter.
        paragraphs = list(LONG_ONE[1])
        paragraphs[4] = "Mara said, “Bring the lamp oil.”"
        corrected = self.epub("serial-v2-corrected",
                              [("One", paragraphs), CHAPTER_TWO, CHAPTER_THREE], "download-2")
        corrected_digest = hashlib.sha256(corrected.read_bytes()).hexdigest()
        self.assertNotIn(corrected_digest, {book_id, updated_digest})
        self.assertEqual(source_epub_digest(bundle, corrected), corrected_digest)

        # Publication uses the revision's metadata under the saved book identity.
        config = deepcopy(DEFAULTS)
        config["render"].update(epub=str(corrected), require_cover=False)
        notes = []
        book, cover, artwork = publication_assets(bundle, config, self.root / "artwork",
                                                  notify=notes.append)
        self.assertIsNone(cover)
        self.assertIsNone(artwork)
        self.assertEqual(book["id"], book_id)
        self.assertTrue(any("newer revision" in note for note in notes))

        # A genuinely different book, and a reordered download, still fail closed.
        unrelated = self.epub("unrelated", [CHAPTER_THREE], "other")
        self.assertEqual(source_epub_digest(bundle, unrelated), book_id)
        reordered = self.epub("reordered", [CHAPTER_TWO, LONG_ONE, CHAPTER_THREE], "download-2")
        self.assertEqual(source_epub_digest(bundle, reordered), book_id)

    def test_auxiliary_spine_book_accepts_repacked_and_corrected_cover_sources(self):
        from epub_tts_narrator.renderer.book_metadata import source_epub_digest
        from shared_fixtures import repack_epub
        # Analyzed with extraction.include_auxiliary = true: the saved book
        # keeps its non-linear spine chapter, so only an extraction with the
        # same policy can match it.
        self.config.write_text(self.config.read_text(encoding="utf-8")
                               + "[extraction]\ninclude_auxiliary = true\n", encoding="utf-8")
        analyzed = with_auxiliary_chapter(self.epub("auxiliary-v1", [CHAPTER_ONE, CHAPTER_TWO], "download-1"))
        status, _, stderr = self.analyze(analyzed)
        self.assertEqual(status, 0, stderr)
        bundle = load_bundle(self.book)
        saved = bundle["source"]
        book_id = saved["book"]["id"]
        self.assertIn("auxiliary-spine=include", saved["extraction_policy"])
        self.assertEqual([chapter["title"] for chapter in saved["chapters"]], ["One", "Two", "Notes"])

        repacked = repack_epub(analyzed, self.root / "auxiliary-v1-repacked.epub")
        self.assertEqual(source_epub_digest(bundle, repacked),
                         hashlib.sha256(repacked.read_bytes()).hexdigest())
        corrected = with_auxiliary_chapter(
            self.epub("auxiliary-v2", [CHAPTER_ONE, ("Two", ["Mara said, “The lamp is lit tonight.”"])],
                      "download-2"))
        self.assertEqual(source_epub_digest(bundle, corrected),
                         hashlib.sha256(corrected.read_bytes()).hexdigest())

        # An unsupported saved policy stays fail-closed, and another book is refused.
        unknown = deepcopy(bundle)
        unknown["source"]["extraction_policy"] = saved["extraction_policy"].replace(
            "auxiliary-spine=include", "auxiliary-spine=auto")
        self.assertEqual(source_epub_digest(unknown, repacked), book_id)
        unrelated = with_auxiliary_chapter(self.epub("auxiliary-other", [CHAPTER_THREE], "other"))
        self.assertEqual(source_epub_digest(bundle, unrelated), book_id)

    def test_corrected_revision_of_the_updated_epub_supplies_cover_and_metadata(self):
        from epub_tts_narrator.renderer.book_metadata import (
            accepted_source_epubs, check_publication_source, publication_assets, source_epub_digest)
        from epub_tts_narrator.source_epub import remember_source_epub, source_epub_hint
        from shared_fixtures import renderer_config
        self.seed()
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        self.assertEqual(self.analyze(updated)[0], 0)
        bundle = load_bundle(self.book)
        fingerprint_before = fingerprint(bundle["source"])
        corrected = self.epub("serial-v3", [CHAPTER_ONE, CHAPTER_TWO, CORRECTED_THREE], "download-2")
        digest = hashlib.sha256(corrected.read_bytes()).hexdigest()
        self.assertNotIn(digest, accepted_source_epubs(bundle))
        # The revision was never analyzed, but it extracts to the same book.
        self.assertEqual(source_epub_digest(bundle, corrected), digest)
        config = renderer_config(epub=str(corrected))
        messages = []
        book, cover, artwork = publication_assets(bundle, config, self.root / "artwork",
                                                  notify=messages.append)
        self.assertIsNone(cover)
        self.assertIsNone(artwork)
        self.assertEqual(book["id"], bundle["source"]["book"]["id"])
        self.assertTrue(any("newer revision" in message for message in messages))
        check_publication_source(bundle, config)
        self.assertEqual(fingerprint(load_bundle(self.book)["source"]), fingerprint_before)
        remember_source_epub(self.book, corrected, bundle["source"]["book"]["id"],
                             saved_source=bundle["source"])
        self.assertEqual(source_epub_hint(self.book, bundle["source"]["book"]["id"]), corrected.resolve())

    def test_repacked_identical_epub_is_accepted_by_content_for_fresh_and_updated_books(self):
        from epub_tts_narrator.renderer.book_metadata import source_epub_digest
        self.seed()
        bundle = load_bundle(self.book)
        repacked = self.epub("serial-v1-repacked", [CHAPTER_ONE, CHAPTER_TWO], "download-1-repacked")
        self.assertNotEqual(hashlib.sha256(repacked.read_bytes()).hexdigest(),
                            bundle["source"]["book"]["id"])
        self.assertEqual(source_epub_digest(bundle, repacked),
                         hashlib.sha256(repacked.read_bytes()).hexdigest())
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        self.assertEqual(self.analyze(updated)[0], 0)
        bundle = load_bundle(self.book)
        repacked = self.epub("serial-v2-repacked", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE],
                             "download-2-repacked")
        self.assertEqual(source_epub_digest(bundle, repacked),
                         hashlib.sha256(repacked.read_bytes()).hexdigest())

    def test_unrelated_and_rewritten_epubs_still_stop_publication(self):
        from epub_tts_narrator.renderer.book_metadata import check_publication_source, source_epub_digest
        from epub_tts_narrator.source_epub import remember_source_epub
        from shared_fixtures import renderer_config
        self.seed()
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        self.assertEqual(self.analyze(updated)[0], 0)
        bundle = load_bundle(self.book)
        book_id = bundle["source"]["book"]["id"]
        unrelated = self.epub("unrelated", [CHAPTER_THREE], "other")
        rewritten = self.epub("rewritten", [("One", ["Completely different words appear here."]),
                                            ("Two", ["Nothing in common with the saved text."])], "other-2")
        for stranger in (unrelated, rewritten):
            self.assertEqual(source_epub_digest(bundle, stranger), book_id)
            with self.assertRaisesRegex(ValueError, "does not match"):
                check_publication_source(bundle, renderer_config(epub=str(stranger)))
            with self.assertRaisesRegex(ValueError, "does not match"):
                remember_source_epub(self.book, stranger, book_id, saved_source=bundle["source"])

    def test_character_from_an_earlier_book_returns_with_that_books_voice(self):
        earlier = self.root / "book-one"
        status, _, stderr = self.run_cli("analyze", self.epub("book-one", [CHAPTER_ONE, CHAPTER_THREE], "book-one"),
                                         "-o", earlier)
        self.assertEqual(status, 0, stderr)
        morning = ("Four", ["Mara, the lighthouse keeper, said, “Morning.”"])
        status, _, stderr = self.run_cli("analyze", self.epub("serial-v1", [morning], "serial-1"),
                                         "-o", self.book, "--continue-from", earlier)
        self.assertEqual(status, 0, stderr)
        tobin = next(character for character in read_json(earlier / "analysis.json")["cast"]["characters"]
                     if character["name"] == "Tobin")
        self.assertNotIn("Tobin", [character["name"] for character in
                                   read_json(self.book / "analysis.json")["cast"]["characters"]])
        updated = self.epub("serial-v2", [morning, ("Five", ["Tobin the ferryman called out, “Back again.”"])],
                            "serial-2")

        status, stdout, stderr = self.analyze(updated)

        self.assertEqual(status, 0, stderr)
        self.assertIn("Returning from an earlier book: Tobin", stdout)
        self.assertNotIn("need casting", stdout)
        document = read_json(self.book / "analysis.json")
        returned = next(character for character in document["cast"]["characters"] if character["name"] == "Tobin")
        self.assertEqual((returned["id"], returned["voice_id"]), (tobin["id"], tobin["voice_id"]))
        self.assertEqual(document["provenance"]["book_updates"][-1]["returning_series_characters"], [tobin["id"]])
        # The continuation link to the earlier book still validates.
        from epub_tts_narrator.analysis_directory import continuation_directories
        self.assertEqual(continuation_directories(self.book), [earlier.resolve()])
        # The earlier book cannot grow in place: a later book continues from it.
        before = snapshot(earlier)
        status, _, stderr = self.run_cli(
            "analyze", self.epub("book-one-v2", [CHAPTER_ONE, CHAPTER_THREE, ("Six", ["They rowed home."])],
                                 "book-one-2"), "-o", earlier)
        self.assertEqual(status, 1)
        self.assertIn("continues from this one", stderr)
        self.assertEqual(snapshot(earlier), before)

    def test_source_typo_updates_parent_and_rebinds_descendant_without_reanalysis(self):
        earlier = self.root / "book-one"
        status, _, stderr = self.run_cli("analyze", self.epub("book-one", [CHAPTER_ONE, CHAPTER_THREE], "book-one"),
                                         "-o", earlier)
        self.assertEqual(status, 0, stderr)
        status, _, stderr = self.run_cli(
            "analyze", self.epub("serial-typo-source", [("Four", ["Mara said, “Morning.”"])], "serial-typo-1"),
            "-o", self.book, "--continue-from", earlier)
        self.assertEqual(status, 0, stderr)
        script_names = [f"scripts/{path.name}" for path in (self.book / "scripts").glob("*.jsonl")]
        before = {name: (self.book / name).read_bytes() for name in ["analysis.json", *script_names]}
        fixed = self.epub("book-one-fixed", [
            ("One", [CHAPTER_ONE[1][0], "They leIt."]), CHAPTER_THREE], "book-one-2")
        status, stdout, stderr = self.run_cli("analyze", fixed, "-o", earlier)
        self.assertEqual(status, 0, stderr)
        self.assertIn("Original analysis files and revision journal", stdout)
        for name, data in before.items():
            self.assertEqual((self.book / name).read_bytes(), data)
        from epub_tts_narrator.analysis_directory import _completed_directory, continuation_directories
        _completed_directory(earlier)
        _completed_directory(self.book)
        self.assertEqual(continuation_directories(self.book), [earlier.resolve()])

    def test_a_continued_book_may_gain_a_speaker_and_its_later_book_follows(self):
        from epub_tts_narrator.analysis_directory import _completed_directory, continuation_directories
        from epub_tts_narrator.analysis_revision import revise_directories
        earlier = self.root / "book-one"
        status, _, stderr = self.run_cli("analyze",
                                         self.epub("book-one", [CHAPTER_ONE, CHAPTER_THREE], "book-one"), "-o", earlier)
        self.assertEqual(status, 0, stderr)
        status, _, stderr = self.run_cli(
            "analyze", self.epub("serial-gain", [("Four", ["Mara said, “Morning.”"])], "serial-gain-1"),
            "-o", self.book, "--continue-from", earlier)
        self.assertEqual(status, 0, stderr)
        document = read_json(earlier / "analysis.json")
        cast = document["cast"]
        character = next(row for row in cast["characters"] if row["voice_id"] in
                         {role["voice_id"] for role in cast["roles"] if role["kind"] == "dialogue"})
        role = next(row for row in cast["roles"] if row["voice_id"] == character["voice_id"])
        voice = next(row for row in cast["voices"] if row["id"] == character["voice_id"])
        candidate = deepcopy(document)
        added = candidate["cast"]
        added["characters"].append(dict(deepcopy(character), id="char_newcomer", name="Newcomer",
                                        aliases=[], voice_id="voice_newcomer"))
        added["voices"].append(dict(deepcopy(voice), id="voice_newcomer"))
        added["roles"].append(dict(deepcopy(role), id="role_newcomer", character_id="char_newcomer",
                                   voice_id="voice_newcomer"))
        line = next(row for row in candidate["segments"] if row.get("role_id") == role["id"])
        line.update(role_id="role_newcomer", voice_id="voice_newcomer")

        def hashes():
            return {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
                    for path in (earlier.resolve(), self.book.resolve())}
        changed = deepcopy(candidate)
        changed["cast"]["characters"][0]["name"] += " renamed"
        with self.assertRaisesRegex(ValueError, "only add cast records"):
            revise_directories({earlier: changed}, directories=[earlier, self.book],
                               expected_manifest_hashes=hashes(), scope="source-edit", progress=lambda _: None)
        revise_directories({earlier: candidate}, directories=[earlier, self.book],
                           expected_manifest_hashes=hashes(), scope="source-edit", progress=lambda _: None)
        self.assertIn("Newcomer", [row["name"] for row in read_json(earlier / "analysis.json")["cast"]["characters"]])
        history = read_json(self.book / "series-cast.json")["books"][0]
        self.assertIn("char_newcomer", [row["id"] for row in history["cast"]["characters"]])
        _completed_directory(earlier)
        _completed_directory(self.book)
        self.assertEqual(continuation_directories(self.book), [earlier.resolve()])

    def test_plan_estimates_only_the_appended_chapters(self):
        self.seed()
        calls = len(self.model_payloads())
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        status, stdout, stderr = self.run_cli("plan", updated, "-o", self.book)
        self.assertEqual(status, 0, stderr)
        planned = json.loads(stdout)
        self.assertEqual(planned["book_update"]["unchanged_chapters"], 2)
        self.assertEqual([row["title"] for row in planned["book_update"]["added_chapters"]], ["Three"])
        self.assertEqual(len(self.model_payloads()), calls)
        status, stdout, _ = self.run_cli("plan", self.epub("serial-same", [CHAPTER_ONE, CHAPTER_TWO], "same"),
                                         "-o", self.book)
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(stdout)["book_update"]["added_chapters"], [])

    def test_a_fresh_book_whose_epub_a_library_rewrites_while_it_is_read_still_saves(self):
        """Calibre embedding metadata into the EPUB mid-analysis changes its bytes, not its book."""
        from shared_fixtures import repack_epub
        from epub_tts_narrator.source_epub import source_epub_hint
        epub = self.epub("rewritten", [CHAPTER_ONE, CHAPTER_TWO], "rewritten")
        book = (self.root / "rewritten-book").resolve()

        def read_then_rewrite(path, include_auxiliary=False):
            source = source_from(path, include_auxiliary)
            repacked = repack_epub(path, self.root / "repacked.epub")
            os.replace(repacked, path)
            return source

        with patch("epub_tts_narrator.cli.source_from", side_effect=read_then_rewrite):
            status, stdout, stderr = self.run_cli("analyze", epub, "-o", book,
                                                  "--first-chapter", "Two")
        self.assertEqual(status, 0, stderr + stdout)
        document = read_json(book / "analysis.json")
        self.assertNotEqual(hashlib.sha256(epub.read_bytes()).hexdigest(), document["source"]["book"]["id"])
        self.assertEqual(source_epub_hint(book, document["source"]["book"]["id"]), epub.resolve())

    def test_two_books_made_from_one_growing_epub_by_first_and_last_chapter(self):
        """An omnibus: book one is chapters One-Two, book two starts at Three and keeps growing."""
        omnibus = self.epub("omnibus-v1", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "omnibus")
        one = (self.root / "book-one").resolve()
        # A bare option, or a title no chapter has, is chosen from the EPUB's chapters.
        from epub_tts_narrator.question_channel import question_host
        asked = []
        with question_host(lambda question: asked.append(question.view) or "1"):
            status, _, stderr = self.run_cli("extract", omnibus, "-o", self.root / "chosen.json",
                                             "--first-chapter", "--last-chapter", "Thre")
        self.assertEqual(status, 0, stderr)
        chosen = json.loads((self.root / "chosen.json").read_text(encoding="utf-8"))["source"]
        self.assertEqual([chapter["title"] for chapter in chosen["chapters"]], ["Two", "Three"])
        self.assertEqual([view["filter"] for view in asked], ["", "Thre"])
        self.assertEqual([row["label"] for row in asked[1]["options"]], ["2. Two", "3. Three"])
        # plan lists the titles a range can name.
        status, stdout, stderr = self.run_cli("plan", omnibus, "-o", self.root / "unplanned")
        self.assertEqual((status, json.loads(stdout)["chapters"]), (0, ["One", "Two", "Three"]), stderr)
        status, _, stderr = self.run_cli("analyze", omnibus, "-o", one,
                                         "--first-chapter", "one", "--last-chapter", "Two")
        self.assertEqual(status, 0, stderr)
        first = read_json(one / "analysis.json")
        self.assertEqual([chapter["title"] for chapter in first["source"]["chapters"]], ["One", "Two"])
        self.assertEqual(first["source"]["chapter_range"], {"first": "One", "last": "Two"})
        status, _, stderr = self.run_cli("analyze", omnibus, "-o", self.book,
                                         "--first-chapter", "Three", "--continue-from", one)
        self.assertEqual(status, 0, stderr)
        second = read_json(self.book / "analysis.json")
        self.assertEqual([chapter["title"] for chapter in second["source"]["chapters"]], ["Three"])
        self.assertEqual(second["source"]["chapter_range"], {"first": "Three", "last": None})
        # The whole EPUB's IDs: chapter Three is the omnibus's third chapter in both readings.
        self.assertEqual(second["source"]["chapters"][0]["id"], "ch0003")
        self.assertEqual(len(load_bundle(self.book)["chapters"]), 1)
        # The returning character keeps book one's voice.
        mara = [character["voice_id"] for document in (first, second)
                for character in document["cast"]["characters"] if character["name"] == "Mara"]
        self.assertEqual(len(set(mara)), 1, mara)

        # A later download: chapter One taken down from the site, chapter Four added.
        four = ("Four", ["Mara, the lighthouse keeper, said, “Morning.”"])
        grown = self.epub("omnibus-v2", [CHAPTER_TWO, CHAPTER_THREE, four], "omnibus")
        calls = len(self.model_payloads())
        status, stdout, stderr = self.run_cli("plan", grown, "-o", self.book)
        self.assertEqual(status, 0, stderr)
        self.assertEqual([row["title"] for row in json.loads(stdout)["book_update"]["added_chapters"]], ["Four"])
        status, stdout, stderr = self.analyze(grown)

        self.assertEqual(status, 0, stderr + stdout)
        updated = read_json(self.book / "analysis.json")
        self.assertEqual([chapter["title"] for chapter in updated["source"]["chapters"]], ["Three", "Four"])
        self.assertEqual(updated["source"]["chapter_range"], {"first": "Three", "last": None})
        sent = json.dumps(self.model_payloads()[calls:], ensure_ascii=False)
        self.assertIn("Morning", sent)
        self.assertNotIn("The lamp is lit", sent)  # chapter Two, before the range, is never read
        # Book one is untouched; its last chapter is still Two.
        self.assertEqual(read_json(one / "analysis.json"), first)

    def test_update_is_refused_while_the_book_is_rendering(self):
        self.seed()
        from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
        self.addCleanup(acquire_directory_lock(self.book / ".audio-render.lock").rmdir)
        before = snapshot(self.book)
        calls = len(self.model_payloads())
        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        status, _, stderr = self.analyze(updated)
        self.assertEqual(status, 1)
        self.assertIn("Rendering is active", stderr)
        self.assertEqual(snapshot(self.book), before)
        # Refused before any book text is sent to the model.
        self.assertEqual(len(self.model_payloads()), calls)

    def seed_consensus(self):
        """A book as the removed consensus analysis left it: a returning character cast a second time, never heard."""
        def consensus(*args, **kwargs):
            document = narrated_analyze(*args, **kwargs)
            document["provenance"] = {key: value for key, value in document["provenance"].items()
                                      if key not in ("strategy", "narrator_read")}
            document["provenance"]["identity_consensus"] = {"cases": []}
            cast = document["cast"]
            mara = cast["characters"][0]
            voice = next(row for row in cast["voices"] if row["id"] == mara["voice_id"])
            role = next(row for row in cast["roles"] if row["character_id"] == mara["id"])
            cast["voices"].append(dict(deepcopy(voice), id="voice_again"))
            cast["characters"].append(dict(deepcopy(mara), id="mara_again", voice_id="voice_again"))
            cast["roles"].append(dict(deepcopy(role), id="role_again", character_id="mara_again", voice_id="voice_again"))
            return document

        with patch("epub_tts_narrator.narrator_read.narrated_analyze", side_effect=consensus):
            self.seed()
        document = read_json(self.book / "analysis.json")
        self.assertEqual([row["name"] for row in document["cast"]["characters"]], ["Mara", "Mara"])
        return document

    def update_with_reviews(self, **answers):
        """Adds chapter three with the cast review running; the client answers as ``answers`` say."""
        make = self.client

        def client(*args, **kwargs):
            made = make(*args, **kwargs)
            for name, value in answers.items():
                setattr(made, name, value)
            return made

        updated = self.epub("serial-v2", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE], "download-2")
        before = len(self.clients)
        with patch("epub_tts_narrator.cast_review.review_cast", REVIEW_CAST), patch.object(self, "client", client):
            status, stdout, stderr = self.analyze(updated)
        self.assertEqual(status, 0, stderr + stdout)
        calls = [payload for made in self.clients[before:] for _, payload in made.calls]
        return read_json(self.book / "analysis.json"), calls

    def speaker_of(self, document, text):
        row = next(row for row in document["segments"] if row["text"] == text)
        return next(role["character_id"] for role in document["cast"]["roles"] if role["id"] == row["role_id"])

    def test_a_consensus_book_updates_with_the_narrator_read_after_its_duplicates_are_merged(self):
        original = self.seed_consensus()
        mara, again = (row["id"] for row in original["cast"]["characters"])
        self.assertEqual(set(unheard_duplicates(self.book)), {again})

        document, calls = self.update_with_reviews()

        self.assertEqual([row["name"] for row in document["cast"]["characters"]], ["Mara", "Tobin"])
        self.assertEqual(self.speaker_of(document, "“Hurry.”"), mara)
        self.assertEqual(document["provenance"]["book_updates"][-1]["strategy"], "narrator")
        modes = [payload["mode"] for payload in calls]
        self.assertLess(modes.index("cast_review_same_person"), modes.index("narrator_prep"))

    def test_a_duplicate_the_review_could_not_settle_is_not_offered_to_the_read(self):
        original = self.seed_consensus()
        mara, again = (row["id"] for row in original["cast"]["characters"])

        document, calls = self.update_with_reviews(same_person="?")

        self.assertEqual([row["name"] for row in document["cast"]["characters"]], ["Mara", "Mara", "Tobin"])
        self.assertEqual(self.speaker_of(document, "“Hurry.”"), mara)
        # One question about one earlier Mara, not a choice between two of the same name.
        items = [item for payload in calls if payload["mode"] == "narrator_series_check" for item in payload["items"]]
        self.assertEqual(len(items), 1)

    def test_a_duplicate_the_new_chapters_added_is_merged_after_the_update(self):
        self.seed()
        original = read_json(self.book / "analysis.json")
        mara = original["cast"]["characters"][0]["id"]

        document, calls = self.update_with_reviews(returning=False)

        self.assertEqual(sorted(row["name"] for row in document["cast"]["characters"]), ["Mara", "Tobin"])
        self.assertEqual(self.speaker_of(document, "“Hurry.”"), mara)
        self.assertEqual(self.speaker_of(document, "“Hello.”"), mara)
        self.assertGreater(len([payload for payload in calls if payload["mode"] == "cast_review_same_person"]), 0)

    def test_same_named_characters_a_person_kept_apart_are_both_offered(self):
        original = self.seed_consensus()
        mara, again = (row["id"] for row in original["cast"]["characters"])
        cast_review.keep_apart(self.book, mara, again, ["Mara", "Mara"])
        self.assertFalse(unheard_duplicates(self.book))



class SourceComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def source(self, name, chapters):
        return source_from(make_serial_epub(self.root / f"{name}.epub", "The Serial", name, chapters))

    def test_appended_chapters_are_identified_after_an_unchanged_prefix(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        current = self.source("two", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE])
        comparison = compare_sources(saved, current)
        self.assertEqual([chapter["title"] for chapter in comparison["appended_chapters"]], ["Three"])
        self.assertEqual(comparison["unchanged_chapters"], 2)

    def test_title_changes_are_reported_separately_from_paragraph_edits(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        epub = with_navigation_titles(
            make_serial_epub(self.root / "two.epub", "The Serial", "two", [CHAPTER_ONE, CHAPTER_TWO]),
            ["Chapter One", "Two"])
        current = source_from(epub)
        comparison = compare_sources(saved, current)
        self.assertEqual(comparison["retitled_chapters"], [
            {"id": "ch0001", "number": 1, "previous_title": "One", "title": "Chapter One"}])
        self.assertEqual((comparison["appended_chapters"], comparison["edited_chapters"]), ([], []))
        self.assertEqual(comparison["changed_blocks"], [])

    def test_extraction_layout_rules_alone_do_not_refuse_an_update(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        current = deepcopy(saved)
        current["extraction_policy"] += ("; toc-anchor-chapters=split; line-break-paragraphs=indent"
                                         "; heading-paragraph-chapters=split")
        comparison = compare_sources(saved, current)
        self.assertEqual(comparison["source"]["blocks"], saved["blocks"])
        current["extraction_policy"] += "; footnotes=drop"
        with self.assertRaisesRegex(ValueError, "different extraction settings"):
            compare_sources(saved, current)

    def test_a_new_conversion_with_authors_notes_and_other_heading_levels_changes_nothing(self):
        """The same chapters converted again: h3 headings instead of h1, and Royal Road author's notes."""
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        epub = make_serial_epub(self.root / "reconverted.epub", "The Serial", "two", [CHAPTER_ONE, CHAPTER_TWO])
        note = ('<div class="portlet solid author-note-portlet"><div class="portlet-title">A note from the author'
                '</div><div class="portlet-body author-note"><p>Thank you for reading!</p></div></div>')
        with zipfile.ZipFile(epub) as archive:
            entries = {name: archive.read(name).decode() for name in archive.namelist()}
        with zipfile.ZipFile(epub, "w") as archive:
            for name, data in entries.items():
                if name.startswith("chapter-"):
                    data = (data.replace("<h1>", "<h3>").replace("</h1>", "</h3>" + note)
                            .replace("</body>", note + "</body>"))
                archive.writestr(name, data)
        current = source_from(epub)
        self.assertEqual([block["source"]["tag"] for block in current["blocks"]][:1], ["h3"])

        comparison = compare_sources(saved, current)

        self.assertEqual((comparison["unchanged_chapters"], comparison["edited_chapters"],
                          comparison["appended_chapters"], comparison["changed_blocks"]), (2, [], [], []))
        self.assertEqual([block["id"] for block in comparison["source"]["blocks"]],
                         [block["id"] for block in saved["blocks"]])
        self.assertTrue(comparison["source"]["extraction_policy"].endswith("; author-notes=omit"))
        # A paragraph that becomes a heading is still a change.
        current["blocks"][1]["source"]["tag"] = "h3"
        self.assertEqual(len(compare_sources(saved, current)["changed_blocks"]), 1)

    def test_removed_inserted_or_reordered_chapters_are_refused(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        cases = {
            "removed": ([CHAPTER_ONE], "Chapter 2 \\('Two'\\) is missing"),
            "removed in the middle": ([CHAPTER_ONE, CHAPTER_THREE], "Chapter 2 \\('Two'\\) has no paragraph in common"),
            "reordered": ([CHAPTER_TWO, CHAPTER_ONE, CHAPTER_THREE], "Chapter 1 \\('One'\\) now appears at another position"),
        }
        for label, (chapters, message) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, message + ".*removed or reordered"):
                    compare_sources(saved, self.source(label.replace(" ", "-"), chapters))

    def test_inserted_chapters_take_new_ids_between_saved_ones(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        comparison = compare_sources(saved, self.source("inserted", [CHAPTER_THREE, CHAPTER_ONE, CORRECTED_THREE, CHAPTER_TWO]))
        self.assertEqual([chapter["id"] for chapter in comparison["source"]["chapters"]],
                         ["ch0003", "ch0001", "ch0004", "ch0002"])
        self.assertEqual([chapter["title"] for chapter in comparison["appended_chapters"]], ["Three", "Three"])
        self.assertEqual((comparison["edited_chapters"], comparison["split_chapters"]), ([], []))
        old = {block["text"]: block["id"] for block in saved["blocks"]}
        for block in comparison["source"]["blocks"]:
            if block["chapter_id"] in {"ch0001", "ch0002"}:
                self.assertEqual(block["id"], old[block["text"]])

    def test_edits_inside_saved_chapters_keep_every_unchanged_paragraph_id(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        cases = {
            "rewritten": ([CHAPTER_ONE, ("Two", ["Mara said, “The lamp is out.”"])], (1, 0, 0)),
            "paragraph added": ([CHAPTER_ONE, ("Two", [*CHAPTER_TWO[1], "Night fell."])], (0, 1, 0)),
            "paragraph removed": ([("One", CHAPTER_ONE[1][:1]), CHAPTER_TWO], (0, 0, 1)),
        }
        for label, (chapters, counts) in cases.items():
            with self.subTest(label):
                comparison = compare_sources(saved, self.source(label.replace(" ", "-"), chapters))
                (edit,) = comparison["edited_chapters"]
                self.assertEqual((edit["edited_paragraphs"], edit["inserted_paragraphs"],
                                  edit["removed_paragraphs"]), counts)
                old = {block["text"]: block["id"] for block in saved["blocks"]}
                for block in comparison["source"]["blocks"]:
                    if block["text"] in old:
                        self.assertEqual(block["id"], old[block["text"]])
                    else:
                        self.assertIn(block["id"], comparison["changed_blocks"])
                self.assertEqual(comparison["source"]["book"], saved["book"])
                self.assertEqual([chapter["id"] for chapter in comparison["source"]["chapters"]],
                                 [chapter["id"] for chapter in saved["chapters"]])

    def test_a_paragraph_moved_to_another_epub_file_is_not_an_edit(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        current = deepcopy(saved)
        for block in current["blocks"]:
            block["source"]["href"] = "renamed/" + block["source"]["href"]
        self.assertEqual(compare_sources(saved, current)["edited_chapters"], [])

    def test_changed_extraction_policy_is_refused(self):
        saved = self.source("one", [CHAPTER_ONE, CHAPTER_TWO])
        current = deepcopy(self.source("two", [CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE]))
        current["extraction_policy"] += "; different"
        with self.assertRaisesRegex(ValueError, "extraction"):
            compare_sources(saved, current)


if __name__ == "__main__":
    unittest.main()
