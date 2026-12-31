"""Import a HamStudy HamBook, prepared for audio by ``hambook-print``, as a book this project can narrate.

``npm run tts:prep:BOOK`` in hambook-print writes a folder (``aud-BOOK``): ``book.json``, one Markdown
file per section and ``questions.json``. ``import_book`` reads it through hambook-print's own
``md-to-json/parser``, so tables, lists, boxes, pictures and formulas are known for what they are, and
saves an ordinary book directory: cast, review-ui, pronounce and render work on it as on any other.

No model is asked anything. What a passage is (its *class*) decides who reads it: each has a cast
member named for the job (``JOBS``), and which of them share a voice is chosen in cast. Importing into the same directory again updates the book: unchanged
passages keep their audio, and everything a person changed in it stays.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from .hambook_text import read_questions, read_section

VERSION = 2                           # 1: readers with names, chosen at import
KEY = "hambook"                       # its section in ``provenance`` and in the TOML file
POLICY = "hambook-markdown-v1"
MAIN_ROLE = "narrator_main"
PUBLICATION = "publication-details.epub"   # the cover and details the finished audiobook carries

# Each class with the one whose direction it takes when it has none of its own.
CLASSES = {
    "text": None, "chapter_title": "heading", "heading": "text", "list": "text", "table": "text", "equation": "text",
    "caption": "text", "key_information": None, "note": "key_information", "image": None,
    "question": None, "question_intro": "question", "answer": "question",
}
# The cast member who reads each class. One voice for several of them is a choice made in cast (share).
JOBS = {
    "text": "Narrator", "chapter_title": "Chapter Titles", "heading": "Headings", "list": "Lists", "table": "Tables",
    "equation": "Formulas", "caption": "Captions", "key_information": "Key Information", "note": "Side Notes",
    "image": "Pictures", "question": "Questions", "question_intro": "Question Introductions", "answer": "Answers",
}
CLASS_WORDS = {
    "text": "ordinary paragraphs", "chapter_title": "chapter titles", "heading": "headings inside chapters",
    "list": "lists", "table": "tables", "equation": "formulas on their own line", "caption": "captions",
    "key_information": "key information boxes", "note": "other boxes", "image": "picture descriptions",
    "question": "exam questions", "question_intro": "the line before the exam questions", "answer": "exam answers",
}
# A book imported before jobs (record version 1) had readers with names. Each becomes the job it mostly did.
_FIRST_JOBS = ("text", "key_information", "question", *CLASSES)
_TAGS = {"text": "p", "list": "li", "table": "tr", "equation": "math", "caption": "figcaption",
         "key_information": "key-information", "note": "blockquote", "image": "figure", "question": "question",
         "question_intro": "question-intro", "answer": "answer"}
_CLASS_OF_TAG = {tag: kind for kind, tag in _TAGS.items()}
DESCRIPTION = ("An adult American narrator of a technical study book: clear, natural and friendly, at an unhurried "
               "teaching pace.")
DIRECTION_LIMIT = 240


class HambookError(ValueError):
    pass


# Settings -----------------------------------------------------------------------------------------

def validate_settings(settings):
    """The ``[hambook]`` table: ``parser``, ``directions`` and ``descriptions``."""
    unknown = set(settings) - {"parser", "directions", "descriptions"}
    if unknown:
        raise ValueError("Configuration hambook accepts only parser, directions and descriptions.")
    result = {"parser": settings.get("parser"), "directions": {}, "descriptions": {}}
    if result["parser"] is not None and (not isinstance(result["parser"], str) or not result["parser"].strip()):
        raise ValueError("Configuration hambook.parser must be the path of hambook-print's md-to-json parser.")
    for table, check in (("directions", check_direction), ("descriptions", _description)):
        values = settings.get(table, {})
        if not isinstance(values, dict):
            raise ValueError(f"Configuration hambook.{table} must be a table.")
        result[table] = {kind: check(kind, value) for kind, value in values.items()}
    return result


def _check_class(kind):
    if kind not in CLASSES:
        raise ValueError(f"There is no kind of passage called {str(kind)[:40]!r}; use one of: {', '.join(CLASSES)}")


def check_direction(kind, direction):
    _check_class(kind)
    if not isinstance(direction, str) or len(direction.strip()) > DIRECTION_LIMIT or re.search(r"[\[\]<>\n]", direction):
        raise ValueError(f"The direction for {kind} must be one line of at most {DIRECTION_LIMIT} characters, "
                         "without brackets")
    return direction.strip()


def _description(kind, value):
    _check_class(kind)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"The description of the voice for {kind} must be a nonempty string")
    return value.strip()


def pairs(values):
    """``KIND=WORDS`` options as a table."""
    result = {}
    for value in values or []:
        kind, separator, rest = value.partition("=")
        if not separator:
            raise ValueError(f"Write it as KIND=WORDS, for example answer=confident, not {value[:60]!r}")
        result[kind.strip()] = check_direction(kind.strip(), rest)
    return result


def direction_of(kind, directions):
    """A class without a direction of its own takes its parent's, except the plain text's."""
    while kind not in directions and CLASSES[kind] not in (None, "text"):
        kind = CLASSES[kind]
    return directions.get(kind, "")


# Reading the prepared folder ----------------------------------------------------------------------

def find_parser(directory, configured=None):
    """hambook-print's Markdown parser: the one named, else the one beside the prepared book."""
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path.resolve()
        raise HambookError(f"The Markdown parser is not at {path}")
    directory = Path(directory).resolve()
    for parent in (directory, *directory.parents[:3]):
        path = parent / "md-to-speech" / "md-to-json" / "parser"
        if path.is_file():
            return path
    raise HambookError("hambook-print's Markdown parser was not found beside this book. Build it there with "
                       "\"npm run tts:prep:go\", or name it with --parser PATH (or parser = \"PATH\" under [hambook] "
                       "in the configuration file)")


class Parser:
    def __init__(self, path):
        self.path = Path(path)

    def __call__(self, markdown):
        """``(frontmatter, tokens)`` of one Markdown text; nothing is written beside the book's own files."""
        with tempfile.TemporaryDirectory(prefix="hambook-") as temporary:
            source, target = Path(temporary) / "section.md", Path(temporary) / "section.json"
            source.write_text(markdown, encoding="utf-8")
            try:
                done = subprocess.run([str(self.path), str(source), str(target)], capture_output=True, text=True,
                                      timeout=120, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.TimeoutExpired) as error:
                raise HambookError(f"The Markdown parser could not run ({type(error).__name__}): {self.path}") from error
            if done.returncode or not target.is_file():
                raise HambookError(f"The Markdown parser stopped with status {done.returncode}")
            parsed = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise HambookError("The Markdown parser wrote something this import does not know")
        return parsed.get("frontmatter") or {}, parsed.get("tokens") or []


class Wording:
    """hambook-print's own special cases (``md-to-speech/config/tts-special-cases.json``), so both say the same words.

    Its patterns are JavaScript's. A case that only spells a word by its sound ("raydio") is not applied: here that
    is a choice made in ``audiobook-render pronounce``, and a script must keep the word a listener should hear.
    ``respelled`` collects those words.
    """

    def __init__(self, path=None):
        self.cases, self.respelled = [], []
        if path is None or not Path(path).is_file():
            return
        listed = _read_json(Path(path), "hambook-print's list of special cases")
        for case in listed.get("cases") or []:
            pattern, replacement = case.get("pattern"), case.get("replacement")
            flags = case.get("flags") or "gi"
            if not pattern or not replacement or "\\" in replacement:
                continue
            try:
                compiled = re.compile(pattern, re.ASCII | (re.I if "i" in flags else 0))
            except re.error:
                continue   # hambook-print skips it too
            self.cases.append((compiled, re.sub(r"\$(\d)", r"\\g<\1>", replacement), 0 if "g" in flags else 1))

    def __call__(self, text):
        for pattern, replacement, count in self.cases:
            text = pattern.sub(lambda match: self._say(match, match.expand(replacement)), text, count=count)
        return text

    def _say(self, match, words):
        written, around = match[0], (match.string[:match.start()][-1:], match.string[match.end():][:2])
        if around[0] in {".", "/", "@"} or re.match(r"[.@]\w", around[1]):
            return written   # part of an address
        letters = re.sub(r"[\W_]", "", words)
        if re.fullmatch(r"[\w\s—–-]+", written) and letters.lower() == re.sub(r"[\W_]", "", written).lower():
            parts = words.split("-")
            return " ".join(letters) if len(parts) > 2 and all(len(part) <= 2 for part in parts) else written
        if re.fullmatch(r"[A-Za-z]+", written) and not re.search(r"\s", words):
            if written.lower() not in self.respelled:
                self.respelled.append(written.lower())
            return written
        return words


def special_cases(parser):
    """Where hambook-print keeps its special cases, from where its parser is."""
    return Path(parser).parent.parent / "config" / "tts-special-cases.json"


def _read_json(path, what):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HambookError(f"{path.parent} has no {path.name}: it is not a book prepared for audio. In hambook-print, "
                           "run \"npm run tts:prep:BOOK\" and import the aud-BOOK folder it makes") from None
    except (UnicodeError, ValueError) as error:
        raise HambookError(f"{what} cannot be read as JSON: {path}") from error
    if not isinstance(value, dict):
        raise HambookError(f"{what} must be a JSON object: {path}")
    return value


def _inside(directory, name, what):
    """A file the book names, only from inside its own folder."""
    if not isinstance(name, str) or not name.strip():
        raise HambookError(f"{what} needs a file name")
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise HambookError(f"{what} names a file outside the book's folder: {name}")
    if not path.is_file():
        raise HambookError(f"{what} names a file that is not there: {name}")
    return path


def _strings(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def read_prepared(directory, parse, *, wording=None, progress=lambda message: None):
    """``(details, sections)``: what ``book.json`` says of the book, and each section's passages."""
    directory = Path(directory)
    book = _read_json(directory / "book.json", "The book's description")
    language = _strings(book.get("language")) or "en-US"
    if not language.lower().startswith("en"):
        raise HambookError(f"This book is in {language}; numbers, units and formulas can only be said in English so far")
    if not _strings(book.get("title")):
        raise HambookError("book.json gives the book no title")
    listed = book.get("sections")
    if not isinstance(listed, list) or not listed:
        raise HambookError("book.json lists no sections")
    questions = {}
    if (directory / "questions.json").is_file():
        questions = _read_json(directory / "questions.json", "The question pool").get("questions") or {}
    sections, dropped = [], {}
    for number, entry in enumerate(listed, 1):
        where = f"Section {number} of book.json"
        if not isinstance(entry, dict):
            raise HambookError(f"{where} must be an object with a title and a filename")
        path = _inside(directory, entry.get("filename"), where)
        markdown = path.read_text(encoding="utf-8")
        front, tokens = parse(markdown)
        title = _strings(entry.get("title")) or _strings(front.get("title")) or f"Section {number}"
        section = read_section(tokens, markdown, lambda text: parse(text)[1], title=title, wording=wording)
        asked = front.get("questions") or []
        if section.passages or asked:
            read_questions(section, [item for item in asked if isinstance(item, str)], questions)
        for name, count in section.dropped.items():
            dropped[name] = dropped.get(name, 0) + count
        sections.append({"title": title, "href": entry["filename"], "passages": section.passages,
                         "warnings": list(dict.fromkeys(section.warnings))})
        progress(f"Read {number} of {len(listed)}: {title}")
    cover = None
    if _strings(book.get("coverImage")):
        path = _inside(directory, book["coverImage"], "coverImage in book.json")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            cover = path
    details = {"title": _strings(book["title"]), "language": language, "cover": cover, "dropped": dropped,
               "authors": [name for name in map(_strings, re.split(r"[,;]", _strings(book.get("author")))) if name],
               **{key: _strings(str(book[key])) for key in ("date", "publisher", "comment", "genre")
                  if isinstance(book.get(key), (str, int)) and _strings(str(book[key]))}}
    return details, sections


# The cover and details ----------------------------------------------------------------------------

def _xml(text):
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def publication_epub(details):
    """A one-page EPUB holding the book's details and cover, always the same bytes for the same book.

    The audiobook's artwork and tags come from the EPUB a book was made from. A HamBook has none, so the
    import makes this small one; its text is only the title.
    """
    title = _xml(details["title"])
    meta = [f"<dc:identifier id=\"id\">urn:hambook:{hashlib.sha256(details['title'].encode()).hexdigest()[:32]}</dc:identifier>",
            f"<dc:title>{title}</dc:title>", f"<dc:language>{_xml(details['language'])}</dc:language>"]
    meta += [f"<dc:creator>{_xml(name)}</dc:creator>" for name in details["authors"]]
    for key, element in (("date", "date"), ("publisher", "publisher"), ("comment", "description"), ("genre", "subject")):
        if details.get(key):
            meta.append(f"<dc:{element}>{_xml(details[key])}</dc:{element}>")
    manifest = ['<item id="page" href="page.xhtml" media-type="application/xhtml+xml"/>']
    files = []
    if details["cover"] is not None:
        kind = "png" if details["cover"].suffix.lower() == ".png" else "jpeg"
        name = "cover.png" if kind == "png" else "cover.jpg"
        meta.append('<meta name="cover" content="cover"/>')
        manifest.append(f'<item id="cover" href="{name}" media-type="image/{kind}" properties="cover-image"/>')
        files.append((name, details["cover"].read_bytes()))
    package = ('<?xml version="1.0" encoding="utf-8"?>\n<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
               'unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">' + "".join(meta)
               + "</metadata><manifest>" + "".join(manifest) + '</manifest><spine><itemref idref="page"/></spine></package>\n')
    page = (f'<?xml version="1.0" encoding="utf-8"?>\n<html xmlns="http://www.w3.org/1999/xhtml"><head><title>{title}</title>'
            f"</head><body><p>{title}</p></body></html>\n")
    container = ('<?xml version="1.0"?>\n<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                 '<rootfiles><rootfile full-path="package.opf" media-type="application/oebps-package+xml"/></rootfiles>'
                 "</container>\n")
    entries = [("mimetype", b"application/epub+zip"), ("META-INF/container.xml", container.encode()),
               ("package.opf", package.encode()), ("page.xhtml", page.encode()), *files]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_STORED) as archive:
        for name, data in entries:
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data)
    return stream.getvalue()


def _undated(epub):
    with zipfile.ZipFile(io.BytesIO(epub)) as archive:
        return {name: re.sub(rb"<dc:date>.*?</dc:date>", b"", archive.read(name)) for name in archive.namelist()}


def save_publication(directory, epub, book_id):
    """Keep the cover and details in the book's own folder; run again after any import that was stopped."""
    from .source_epub import remember_source_epub
    path = Path(directory) / PUBLICATION
    if not path.is_file() or path.read_bytes() != epub:
        partial = path.with_name(f".{PUBLICATION}.partial")
        partial.write_bytes(epub)
        partial.replace(path)
    remember_source_epub(directory, path, book_id, epub_sha256=hashlib.sha256(epub).hexdigest())


# The book -----------------------------------------------------------------------------------------

def classes_of(source):
    """``{block ID: class}``. A heading that opens its chapter is the chapter's title."""
    opening = {chapter["block_ids"][0] for chapter in source["chapters"] if chapter["block_ids"]}
    result = {}
    for block in source["blocks"]:
        tag = block["source"]["tag"]
        heading = "chapter_title" if block["id"] in opening else "heading"
        result[block["id"]] = heading if re.fullmatch(r"h[1-6]", tag) else _CLASS_OF_TAG.get(tag)
    return result


def _reader(readers, kind):
    """The name a book's record gives for ``kind``; a book from before chapter titles were a job had none for them."""
    return readers.get(kind) or readers[CLASSES[kind]]


def make_source(details, sections, book_id):
    chapters, blocks, exclusions, warnings = [], [], [], []
    for section in sections:
        warnings += [f"{section['title']}: {warning}" for warning in section["warnings"]]
        if not section["passages"]:
            exclusions.append({"source_href": section["href"], "reason": "nothing in it is read aloud"})
            continue
        chapter = {"id": f"ch{len(chapters) + 1:04d}", "title": section["title"], "source_href": section["href"],
                   "block_ids": []}
        for passage in section["passages"]:
            block = {"id": f"b{len(blocks) + 1:06d}", "chapter_id": chapter["id"], "text": passage["text"],
                     "source": {"href": section["href"], "element_id": None,
                                "tag": (passage.get("tag") or "h2") if passage["class"] == "heading"
                                else _TAGS[passage["class"]]}}
            if passage.get("pause"):
                block["break_before"] = "blank_paragraph"
            chapter["block_ids"].append(block["id"])
            blocks.append(block)
        chapters.append(chapter)
    if not blocks:
        raise HambookError("Nothing in this book is read aloud")
    exclusions += [{"source_href": f"shortcode {name}", "reason": f"left out of the audiobook, {count} time(s)"}
                   for name, count in sorted(details["dropped"].items())]
    return {"book": {"id": book_id, "title": details["title"], "authors": details["authors"],
                     "language": details["language"]},
            "chapters": chapters, "blocks": blocks, "exclusions": exclusions, "warnings": warnings,
            "extraction_policy": POLICY}


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") or hashlib.sha256(name.encode()).hexdigest()[:8]


def _same(left, right):
    return left.casefold() == right.casefold()


def reader_role(cast, name):
    """The narration role of the reader called ``name``, also under a name a person gave them since."""
    for character in cast["characters"]:
        if any(_same(name, known) for known in [character["name"], *character.get("aliases", [])]):
            roles = [role for role in cast["roles"] if role["kind"] == "narration"
                     and role["character_id"] == character["id"]]
            own = [role for role in roles if role["voice_id"] == character["voice_id"]]
            return next(iter(own or roles), None)
    return None


def readers_in(document):
    """``{name: role}`` of the readers a saved book was imported with, also of one renamed or merged since:
    whoever reads most of the passages given to that name."""
    names, kinds = document["provenance"][KEY]["readers"], classes_of(document["source"])
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    heard = {}
    for segment in document["segments"]:
        if segment["attribution"]["basis"] != "user":
            heard.setdefault(_reader(names, kinds[segment["block_id"]]), Counter())[segment["role_id"]] += 1
    found = {name: reader_role(document["cast"], name) or (roles[heard[name].most_common(1)[0][0]] if name in heard else None)
             for name in set(names.values())}
    return {name: role for name, role in found.items() if role}


def with_readers(cast, kinds, descriptions, known=()):
    """``cast`` with a character, voice and narration role for each job in ``kinds`` that nobody does yet."""
    cast = deepcopy(cast)
    used = {row["id"] for rows in cast.values() for row in rows}
    for kind in CLASSES:
        name = JOBS[kind]
        if kind not in kinds or name in known or reader_role(cast, name):
            continue
        slug, number = _slug(name), 2
        while {slug, f"voice_{slug}", f"reader_{slug}"} & used:
            slug, number = f"{_slug(name)}_{number}", number + 1
        main = not any(role["id"] == MAIN_ROLE for role in cast["roles"])
        role_id = MAIN_ROLE if main else f"reader_{slug}"
        used |= {slug, f"voice_{slug}", role_id}
        does = f"Reads this book's {CLASS_WORDS[kind].removeprefix('the ')} aloud."
        cast["characters"].append({"id": slug, "name": name, "aliases": [], "evidence": [], "voice_id": f"voice_{slug}",
                                   "description": does})
        cast["voices"].append({"id": f"voice_{slug}", "description": descriptions.get(kind, DESCRIPTION), "traits": []})
        cast["roles"].append({"id": role_id, "kind": "narration", "character_id": slug, "voice_id": f"voice_{slug}",
                              "description": does})
    return cast


def make_segment(block, kind, cast, directions, *, name=None, known=None):
    name = name or JOBS[kind]
    role = (known or {}).get(name) or reader_role(cast, name)
    return {"id": f"{block['id']}:0:{len(block['text'])}", "block_id": block["id"], "start": 0, "end": len(block["text"]),
            "text": block["text"], "kind": "heading" if kind in {"chapter_title", "heading"} else "narration",
            "role_id": role["id"], "voice_id": role["voice_id"],
            "delivery": {"direction": direction_of(kind, directions), "evidence": []},
            "attribution": {"basis": "explicit", "reason": f"The import gives {CLASS_WORDS[kind]} to {name}.",
                            "evidence": [], "candidates": [], "review_required": False}}


def _kinds(source):
    """The jobs a book has; its narrator also reads the opening and the credits."""
    return {"text", *classes_of(source).values()}


def _record(settings):
    return {"version": VERSION, "readers": dict(JOBS),
            "directions": {kind: direction for kind in CLASSES
                           if (direction := direction_of(kind, settings["directions"]))}}


def make_document(source, settings):
    from .pipeline import fingerprint
    kinds = classes_of(source)
    cast = with_readers({"characters": [], "roles": [], "voices": []}, _kinds(source), settings["descriptions"])
    return {"format": "epub-audiobook-analysis", "version": 1, "source": source, "cast": cast,
            "segments": [make_segment(block, kinds[block["id"]], cast, settings["directions"])
                         for block in source["blocks"]], "issues": [],
            "provenance": {"method": "Imported from a prepared HamBook; no model requests.",
                           "source_fingerprint": fingerprint(source), KEY: _record(settings)}}


def is_hambook(document):
    """Also of a bundle manifest: whether this book was made by this import."""
    return isinstance((document.get("provenance") or {}).get(KEY), dict)


def refuse_analysis(directory, command):
    """Stop a model check of a novel's cast and speakers from rereading a study book."""
    path = Path(directory) / "analysis.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(document, dict) and is_hambook(document):
        raise HambookError(f"This is an imported HamBook: what each passage is decides who reads it, so {command} has "
                           "nothing to work out. To take in changes to the book or its readers, run "
                           "epub-tts-narrator import-hambook PREPARED_FOLDER -o BOOK; one passage is changed in review-ui")


# Importing ----------------------------------------------------------------------------------------

def merged_settings(configured, saved, directions):
    """What is chosen now over the configuration file, over what the book was last imported with.

    A choice for a class also reaches the classes that follow it, unless they are named as well."""
    values = dict((saved or {}).get("directions", {}))
    for layer in (configured.get("directions", {}), directions):
        for kind in layer:
            for other, parent in CLASSES.items():
                if parent == kind and other not in layer:
                    values.pop(other, None)
        values.update(layer)
    return {"parser": configured.get("parser"), "descriptions": configured.get("descriptions", {}), "directions": values}


def import_book(prepared, output, *, configured=None, directions=None, parser=None,
                progress=lambda message: None, log=print):
    """Import ``prepared`` into ``output``, or update the HamBook already there. Returns the document."""
    configured = configured or validate_settings({})
    prepared, output = Path(prepared).expanduser(), Path(output).expanduser()
    if prepared.is_file() and prepared.name == "book.json":
        prepared = prepared.parent
    if not prepared.is_dir():
        raise HambookError(f"There is no prepared book folder at {prepared}")
    from .analysis_directory import settle_publication, validate_output
    from .analysis_progress import is_unfinished_directory
    saved = None
    if output.is_dir() and (settle_publication(output) or not is_unfinished_directory(output)):
        from .analysis_revision import read_for_revision
        saved = read_for_revision(output)
        output = output.resolve()
        if not is_hambook(saved[0]):
            raise HambookError(f"{output} is a book this import did not make; choose another output directory")
    else:
        output = validate_output(output, allow_pending=True)
    settings = merged_settings(configured, saved[0]["provenance"][KEY] if saved else None, directions or {})
    parse = Parser(find_parser(prepared, parser or settings["parser"]))
    wording = Wording(special_cases(parse.path))
    details, sections = read_prepared(prepared, parse, wording=wording, progress=progress)
    epub = publication_epub(details)
    kept = output / PUBLICATION
    if saved and details.get("date") and kept.is_file() and _undated(kept.read_bytes()) == _undated(epub):
        epub = kept.read_bytes()   # hambook-print dates a book by the day it was prepared; that alone is no change
    checksum = hashlib.sha256(epub).hexdigest()
    if saved is None:
        document = _create(make_source(details, sections, checksum), settings, output)
        save_publication(output, epub, checksum)
        log(f"Imported {details['title']}: {len(document['source']['chapters'])} chapters, "
            f"{len(document['source']['blocks'])} passages.")
    else:
        document = _update(output, saved, make_source(details, sections, saved[0]["source"]["book"]["id"]),
                           settings, checksum, log=log)
        save_publication(output, epub, document["source"]["book"]["id"])
    counts = Counter(classes_of(document["source"]).values())
    called = {name: role["character_id"] for name, role in readers_in(document).items()}
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    for kind in CLASSES:
        if counts[kind]:
            log(f"  {names.get(called.get(JOBS[kind]), JOBS[kind])}: {CLASS_WORDS[kind]} ({counts[kind]})")
    log("Each of them needs a voice in cast; there, d lets one use another's voice.")
    for warning in document["source"]["warnings"]:
        log(f"Warning: {warning}")
    if wording.respelled:
        log(f"hambook-print respells {', '.join(sorted(wording.respelled))} by sound. They keep their spelling here; "
            f"if a voice says one wrong, run: audiobook-render pronounce {output} WORD")
    return document


def _create(source, settings, output):
    from .analysis_directory import fresh_registry, publish_directory
    from .audition_scripts import prepare_document_samples
    from .cli import export_bundle
    from .contracts import readiness, validate_document
    from .series import link_analysis
    registry = fresh_registry(output)
    document = make_document(source, settings)
    errors = validate_document(document)
    if errors:
        raise HambookError("The imported book is not valid: " + "; ".join(errors[:5]))
    document = link_analysis(document, registry)
    document = prepare_document_samples(document, None, allow_incomplete=True)
    document["readiness"] = readiness(document)
    publish_directory(document, registry, output, export_bundle)
    return document


def _update(directory, saved, source, settings, epub_sha256, *, log):
    """Take a newer text and other readers into the saved book, each in its own save."""
    from .analysis_revision import publish, read_for_revision, related_directories
    from .book_update import _REFUSAL, compare_sources, latest_epub_sha256, merge_update, publish_update
    from .pipeline import fingerprint
    original, _, receipt = saved
    before = original["provenance"][KEY]
    try:
        comparison = compare_sources(original["source"], source, preserve_citations_from=original["cast"])
    except ValueError as error:
        if not str(error).endswith(_REFUSAL):
            raise
        raise HambookError(str(error).removesuffix(_REFUSAL).replace("the new EPUB", "this version of the book")
                           + "A saved book can be updated with new sections and changed text, but not with sections "
                             "removed or moved. Import this version into another directory, then bring the voices along "
                             "with audiobook-render import-voices NEW_BOOK --from OLD_BOOK; the saved book was not "
                             "changed") from None
    if before["version"] == 1:
        if _name_the_jobs(directory, original, log):
            original, _, receipt = read_for_revision(directory)
    changed = set(comparison["changed_blocks"])
    known, kinds = readers_in(original), classes_of(comparison["source"])
    old_epub = latest_epub_sha256(original) or original["source"]["book"]["id"]
    if comparison["source"] != original["source"] or old_epub != epub_sha256:
        fresh = [block for block in comparison["source"]["blocks"] if block["id"] in changed]
        named = {kind: _reader(before["readers"], kind) for kind in CLASSES}
        cast = with_readers(original["cast"], {kinds[block["id"]] for block in fresh
                                               if named[kinds[block["id"]]] == JOBS[kinds[block["id"]]]},
                            settings["descriptions"], known)
        delta = {"source": comparison["source"], "cast": cast, "issues": [],
                 "segments": [make_segment(block, kinds[block["id"]], cast, before["directions"],
                                               name=named[kinds[block["id"]]], known=known) for block in fresh],
                 "provenance": {"method": "Imported from a prepared HamBook; no model requests.",
                                "source_fingerprint": fingerprint(comparison["source"])}} if fresh else None
        document = merge_update(original, delta, comparison, epub_sha256=epub_sha256)
        related = related_directories([directory])
        if related == [Path(directory).resolve()]:
            publish_update(directory, document, expected_manifest_sha256=next(iter(receipt.values())), progress=log)
        else:
            publish({directory: document}, "source-edit", receipt, progress=log, directories=related)
        added = len(comparison["appended_chapters"])
        log(f"Updated the book: {len(changed)} new or changed passages, {len(comparison['removed_blocks'])} removed"
            + (f", {added} new chapters" if added else "") + "; every other passage keeps its audio.")
        original, _, receipt = read_for_revision(directory)
    document = _with_settings(original, before, settings)
    if document == original:
        if original is saved[0]:
            log("Nothing changed: the book is already up to date.")
        return original
    publish({directory: document}, "source-edit", receipt, progress=log)
    log("Changed who reads what, or how; only those passages are recorded again.")
    return read_for_revision(directory)[0]


def _name_the_jobs(directory, document, log):
    """Call the readers of a book imported before jobs by the job each mostly did, so their voices stay with it.

    True when something was renamed."""
    from .renderer.bundle import load_bundle
    from .renderer.character_rename_command import apply_rename, plan_rename
    readers, known, done = document["provenance"][KEY]["readers"], readers_in(document), []
    names = {row["id"]: row["name"] for row in document["cast"]["characters"]}
    for name in dict.fromkeys(readers.values()):
        character = known[name]["character_id"] if name in known else None
        job = JOBS[next(kind for kind in _FIRST_JOBS if readers.get(kind) == name)]
        if character not in names or reader_role(document["cast"], job):
            continue
        apply_rename(plan_rename(load_bundle(directory), character, job, basis="analysis"), progress=lambda message: None)
        done.append(f"{names[character]} is now {job}")
    if done:
        log("; ".join(done) + ". They keep their voices.")
    return bool(done)


def _with_settings(document, before, settings):
    """``document`` with the readers and directions chosen now, leaving every passage a person changed alone."""
    record = _record(settings)
    if record == {**before, "version": VERSION}:
        return document
    result = deepcopy(document)
    known = readers_in(document)
    result["cast"] = cast = with_readers(document["cast"], _kinds(document["source"]), settings["descriptions"], known)
    kinds = classes_of(document["source"])
    for segment in result["segments"]:
        kind = kinds[segment["block_id"]]
        old, new = _reader(before["readers"], kind), JOBS[kind]
        role = known.get(old)
        chosen = segment["attribution"]["basis"] == "user" or "simultaneous_speakers" in segment
        if not _same(old, new) and not chosen and role and segment["role_id"] == role["id"]:
            role = known.get(new) or reader_role(cast, new)
            segment.update(role_id=role["id"], voice_id=role["voice_id"])
            segment["attribution"]["reason"] = f"The import gives {CLASS_WORDS[kind]} to {new}."
        delivery = segment["delivery"]
        if (delivery.get("basis") != "user" and delivery["direction"] == before["directions"].get(kind, "")):
            delivery["direction"] = record["directions"].get(kind, "")
    result["provenance"][KEY] = record
    return result


__all__ = ["CLASSES", "JOBS", "HambookError", "import_book", "is_hambook", "refuse_analysis", "validate_settings"]
