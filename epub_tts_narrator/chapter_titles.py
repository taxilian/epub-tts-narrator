"""Chapter titles as the audiobook names them, chosen over the EPUB's.

A conversion tool often gives every file of a book the book's own title (a
Calibre split: "Brace For the Wolves (Challenger's Call Book 2)" for every
chapter) or a file name ("index_split_003"), while each chapter opens with its
real heading ("Chapter 1: Leaving Scent"). ``analyze BOOK`` finds chapters
whose title does not tell them apart (``unhelpful``) and names them by the
heading line they open with (``review_chapter_titles``: the model points at
the line, which must be one of the chapter's own opening paragraphs); a person
renames any chapter in ``review-ui`` (``t``).

A choice is kept in ``provenance.chapter_titles``, never written into
``source.chapters``: the source fingerprint binds chunk IDs, series history,
journals and source-bound sidecars, and none of those change when a chapter is
renamed. Each choice is keyed by the first paragraph (block ID) of the display
chapter it names (``chapter_partitions.script_partitions``, which lays the
choices over the titles), so a resource holding several story chapters can name
each. The renderer reads titles from the bundle's chapter scripts, so the next
``render`` or ``assemble`` retags the verified chapter audio; nothing is
rendered again. Publication goes through ``analysis_revision.revise_directories``
scope ``chapter-titles`` (``validate_chapter_titles_revision``).

A person's title is final; the analysis's may be redone, and never replaces one
a person chose.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import re
import sys
import unicodedata

VERSION = 1
BASES = ("user", "analysis")
MAX_TITLE_CHARS = 200
HEADING_CANDIDATES = 3  # opening paragraphs a heading may be in
_STEM = re.compile(r"(?:[a-z]+[_\-.]?)*\d+(?:[_\-.]\d+)*", re.IGNORECASE)
_EMPTY = {"", "unknown", "untitled", "start", "cover", "chapter", "text"}


def fold(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def check_title(title):
    if not isinstance(title, str):
        raise ValueError("A chapter title must be text")
    title = " ".join(unicodedata.normalize("NFC", title).split())
    if not title:
        raise ValueError("A chapter title must not be empty")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(f"A chapter title must be at most {MAX_TITLE_CHARS} characters")
    if any(unicodedata.category(char) == "Cc" for char in title):
        raise ValueError("A chapter title must not contain control characters")
    return title


def validate_record(record):
    if (not isinstance(record, dict) or set(record) != {"version", "chapters"} or record["version"] != VERSION
            or not isinstance(record["chapters"], dict)):
        raise ValueError("provenance.chapter_titles must be {version: 1, chapters: {block_id: entry}}")
    for key, entry in record["chapters"].items():
        if (not isinstance(key, str) or not isinstance(entry, dict)
                or not {"value", "basis"} <= set(entry) <= {"value", "basis", "evidence"}
                or entry["basis"] not in BASES):
            raise ValueError("provenance.chapter_titles entries must be {value, basis: user|analysis, evidence?}")
        if check_title(entry["value"]) != entry["value"]:
            raise ValueError("provenance.chapter_titles values must be clean, nonempty titles")
        if "evidence" in entry and not (isinstance(entry["evidence"], str) and entry["evidence"].strip()):
            raise ValueError("provenance.chapter_titles evidence must be the heading line it was read from")


def chosen(provenance):
    """``{block_id: {"value", "basis", "evidence"?}}`` of the saved choices, or ``{}``."""
    record = provenance.get("chapter_titles") if isinstance(provenance, dict) else None
    if record is None:
        return {}
    validate_record(record)
    return record["chapters"]


def with_titles(document, changes, *, basis="user", evidence=None):
    """``document`` with ``changes`` (``{block_id: title}``; ``None`` clears a choice) recorded.

    The analysis never replaces a person's title. A person's title equal to the
    one the book would otherwise show clears their choice.
    """
    if basis not in BASES:
        raise ValueError("basis must be user or analysis")
    from .chapter_partitions import script_partitions
    candidate = deepcopy(document)
    record = deepcopy(document["provenance"].get("chapter_titles")) or {"version": VERSION, "chapters": {}}
    validate_record(record)
    plain = {part["block_ids"][0]: part["title"] for part in script_partitions(_without_choices(document))
             if part["block_ids"]}
    for key, title in changes.items():
        if key not in plain:
            raise ValueError(f"{key} does not start a chapter of this book")
        current = record["chapters"].get(key)
        if basis == "analysis" and current is not None and current["basis"] == "user":
            continue
        if title is None:
            record["chapters"].pop(key, None)
            continue
        title = check_title(title)
        if basis == "user" and title == plain[key]:
            record["chapters"].pop(key, None)
            continue
        entry = {"value": title, "basis": basis}
        if basis == "analysis" and (evidence or {}).get(key):
            entry["evidence"] = evidence[key]
        record["chapters"][key] = entry
    if record["chapters"]:
        candidate["provenance"]["chapter_titles"] = record
    else:
        candidate["provenance"].pop("chapter_titles", None)
    return candidate


def _without_choices(document):
    return {**document, "provenance": {key: value for key, value in document.get("provenance", {}).items()
                                       if key != "chapter_titles"}}


def validate_chapter_titles_revision(document, candidate):
    """A ``chapter-titles`` revision changes nothing but ``provenance.chapter_titles``, naming chapters that exist."""
    before = {key: value for key, value in document.items() if key != "provenance"}
    after = {key: value for key, value in candidate.items() if key != "provenance"}
    rest = {key: value for key, value in document["provenance"].items() if key != "chapter_titles"}
    if before != after or rest != {key: value for key, value in candidate["provenance"].items()
                                   if key != "chapter_titles"}:
        raise ValueError("A chapter title change may change only provenance.chapter_titles")
    from .chapter_partitions import script_partitions
    starts = {part["block_ids"][0] for part in script_partitions(_without_choices(candidate)) if part["block_ids"]}
    added = set(chosen(candidate["provenance"])) - set(chosen(document["provenance"]))
    if added - starts:
        raise ValueError("A chapter title must name a chapter of this book by its first paragraph")


def save_titles(directory, changes, *, basis="user", evidence=None, document=None, expected_manifest_hashes=None,
                progress=print, revise=None):
    """Publish chapter title choices for the book in ``directory``; returns the revision result (None: no change)."""
    from .analysis_directory import _completed_directory
    from .analysis_revision import related_directories, revise_directories
    directory = Path(directory).resolve()
    paths = related_directories([directory])
    if document is None:
        document = _completed_directory(directory)[0]
    if expected_manifest_hashes is None:
        expected_manifest_hashes = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
                                    for path in paths}
    candidate = with_titles(document, changes, basis=basis, evidence=evidence)
    if candidate == document:
        return None
    return (revise or revise_directories)(
        {directory: candidate}, directories=paths, expected_manifest_hashes=expected_manifest_hashes,
        scope="chapter-titles", progress=progress)


# The analysis's check -----------------------------------------------------------------------------------------


def unhelpful(document):
    """The display chapters whose title does not tell them apart, with their opening paragraphs.

    ``[{"key": first block ID, "title", "paragraphs": [(block_id, text)]}]``: a
    title shared with another chapter, the book's own title (with or without a
    series note after it), a numbered file name ("index_split_003"), or a placeholder. Chapters a person
    named, and chapters with no text, are left out.
    """
    from .book_details import document_book
    from .chapter_partitions import script_partitions
    parts = [part for part in script_partitions(document) if part["block_ids"]]
    choices = chosen(document.get("provenance"))
    blocks = {block["id"]: block for block in document["source"]["blocks"]}
    counts = {}
    for part in parts:
        counts[fold(part["title"])] = counts.get(fold(part["title"]), 0) + 1
    book = fold(document_book(document).get("title") or "")
    found = []
    for part in parts:
        key = part["block_ids"][0]
        if (choices.get(key) or {}).get("basis") == "user":
            continue
        title = fold(part["title"])
        plain = title in _EMPTY or _STEM.fullmatch(title) is not None
        if not (plain or counts[title] > 1 or (book and (title == book or title.startswith(book + " (")
                                                          or title.startswith(book + ":")))):
            continue
        paragraphs = [(block_id, " ".join(blocks[block_id]["text"].split())) for block_id in part["block_ids"]
                      if blocks[block_id]["text"].strip()][:HEADING_CANDIDATES]
        if paragraphs:
            found.append({"key": key, "title": part["title"], "paragraphs": paragraphs})
    return found


def heading_title(lines):
    """The title a heading printed on one or two lines reads as ("Prologue:" → "Prologue")."""
    lines = [line.strip() for line in lines]
    if len(lines) == 2:
        first = lines[0].rstrip()
        text = f"{first} {lines[1]}" if first.endswith((":", "—", "-", "–")) else f"{first}: {lines[1]}"
    else:
        text = lines[0]
    return check_title(text.rstrip(" :;,—–-") or text)


def find_headings(items, run):
    """``{key: (title, heading lines)}`` for the chapters whose opening paragraphs include their heading."""
    from .narrator_read import _unwrap
    from .rerun_review_prompts import CHAPTER_TITLE_CHECK, CHAPTER_TITLE_VERSION
    if not items:
        return {}
    numbered = {item["key"]: {number: text for number, (_, text) in enumerate(item["paragraphs"], 1)}
                for item in items}
    payload = {"mode": "chapter_titles", "v": CHAPTER_TITLE_VERSION,
               "chapters": [{"id": item["key"], "title": item["title"],
                             "text": "\n".join(f"{number}|{text}" for number, text in numbered[item["key"]].items())}
                            for item in items]}

    def validate(response):
        answers = _unwrap(response.get("r")) if isinstance(response, dict) else None
        if not isinstance(answers, list):
            raise ValueError('response must be {"r":[[id,N],[id,N,N+1],[id,"-"]]}')
        found = {}
        for answer in answers:
            if not (isinstance(answer, list) and answer and answer[0] in numbered):
                raise ValueError("each answer must start with a chapter id shown here")
            key, rest = answer[0], answer[1:]
            if rest == ["-"]:
                continue
            if not (1 <= len(rest) <= 2 and all(type(number) is int and number in numbered[key] for number in rest)
                    and (len(rest) == 1 or rest[1] == rest[0] + 1)):
                raise ValueError(f"{key}: give the heading's paragraph number N (or N and N+1 for a heading on two "
                                 "lines) from that chapter's paragraphs, or \"-\"")
            lines = [numbered[key][number] for number in rest]
            if any(len(line) > MAX_TITLE_CHARS for line in lines):
                raise ValueError(f"{key}: paragraph {rest[0]} is too long to be a heading")
            found[key] = (heading_title(lines), lines)
        return found
    return run(CHAPTER_TITLE_CHECK, payload, validate)


def review_chapter_titles(directory, config, client_factory, progress, *, recheck_cache=None):
    """``analyze BOOK``: name chapters whose title does not tell them apart by their heading line; True when saved."""
    from .analysis_directory import _completed_directory
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import related_directories
    from .pipeline import CachedRequests
    directory = Path(directory).resolve()
    receipt = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
               for path in related_directories([directory])}
    document = _completed_directory(directory)[0]
    items = unhelpful(document)
    if not items:
        return False
    if not config["provider"]["model"]:
        print(f"Chapter titles: {len(items)} chapter(s) have a title that does not tell them apart; set "
              "provider.model to name them by their headings, or rename them in review-ui (t).")
        return False
    settings = config["analysis"]
    client = client_factory(config["provider"])
    print(f"Chapter titles: {len(items)} chapter(s) are named “{items[0]['title']}”"
          + (" and the like" if len({fold(item['title']) for item in items}) > 1 else "")
          + f"; reading their opening paragraphs for their headings with {client.model} at {client.base_url}; "
            "those paragraphs will be sent to this endpoint.", file=sys.stderr)
    requests = CachedRequests(client, recheck_cache or analysis_cache_directory(directory, settings["cache_dir"]),
                              repair_attempts=settings["repair_attempts"],
                              max_request_chars=settings["max_request_chars"], progress=progress)
    from .provider import ProviderError
    try:
        found = find_headings(items, requests.run)
    except ValueError as error:
        print(f"Chapter titles: the model gave no usable answer ({error}).")
        return False
    except ProviderError as error:
        print(f"Chapter titles: the model could not be asked ({error}); rerunning analyze tries again.")
        return False
    changes = {key: title for key, (title, _) in found.items()
               if title != (chosen(document["provenance"]).get(key) or {}).get("value")}
    if not changes:
        print("Chapter titles: " + ("no chapter opens with a heading to name it by; review-ui renames them (t)."
                                    if not found else "every chapter already has its heading's name."))
        return False
    save_titles(directory, changes, basis="analysis", evidence={key: " / ".join(found[key][1]) for key in changes},
                document=document, expected_manifest_hashes=receipt, progress=print)
    titles = {item["key"]: item["title"] for item in items}
    for key, title in changes.items():
        print(f"Chapter titles: “{titles[key]}” → “{title}”")
    left = len(items) - len(found)
    print(f"Chapter titles: {len(changes)} chapter(s) renamed by their headings"
          + (f"; {left} without a heading keep their title" if left else "")
          + ". review-ui renames any chapter (t); the next render or assemble uses the names (nothing rerenders).")
    return True
