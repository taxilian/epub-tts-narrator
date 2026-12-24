"""The chapters of an EPUB a book is made from: a first and/or last chapter a person chose by title.

An EPUB can hold more than one book (an omnibus, or a web serial whose later
books keep being appended). ``analyze EPUB --first-chapter TITLE`` and/or
``--last-chapter TITLE`` make a book of only those chapters: everything before
the first and after the last is left out. The choice is saved with the book as
``source.chapter_range`` (the matched chapters' own titles), and every later
reading of an EPUB for that book (updates, ``plan``, the remembered-EPUB check)
applies it again, so an update reads only the book's own chapters while the
EPUB keeps growing or loses chapters outside them. Block and chapter IDs stay
those of the whole EPUB, so the same paragraph has the same ID in every book
made from it. Stdlib only.
"""

from __future__ import annotations

from copy import deepcopy
from difflib import get_close_matches
import json
from pathlib import Path

BEFORE_REASON = "chapter before the chosen first chapter"
AFTER_REASON = "chapter after the chosen last chapter"


def _key(title):
    return " ".join(str(title).split()).casefold()


def saved_range(source):
    """The range saved with a book's source, or None."""
    value = source.get("chapter_range") if isinstance(source, dict) else None
    return value if isinstance(value, dict) else None


def saved_range_of(directory):
    """The range a book directory was made with, read leniently (None when it has none or cannot be read)."""
    try:
        document = json.loads((Path(directory) / "analysis.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return saved_range(document.get("source")) if isinstance(document, dict) else None


def _position(chapters, title, option):
    wanted = _key(title)
    found = [index for index, chapter in enumerate(chapters) if _key(chapter["title"]) == wanted]
    if len(found) == 1:
        return found[0]
    if found:
        places = ", ".join(str(index + 1) for index in found)
        raise ValueError(f"{option}: {len(found)} chapters of this EPUB are titled {title!r} (chapters {places}); "
                         "a range must name a chapter only one chapter has")
    close = get_close_matches(title, [chapter["title"] for chapter in chapters], n=3, cutoff=0.6)
    hint = ("; closest titles: " + ", ".join(repr(name) for name in close)) if close else ""
    raise ValueError(f"{option}: no chapter of this EPUB is titled {title!r}{hint}. "
                     "`epub-tts-narrator plan EPUB` lists every chapter title under \"chapters\"")


def select(source, first=None, last=None):
    """``source`` with only the chapters from ``first`` to ``last`` (titles; either may be None).

    Neither given: ``source`` unchanged. Matching ignores case and spacing; the
    chosen chapters' own titles are saved. Left-out chapters' files are listed
    in ``exclusions``.
    """
    if first is None and last is None:
        return source
    chapters = source["chapters"]
    start = _position(chapters, first, "--first-chapter") if first is not None else 0
    end = _position(chapters, last, "--last-chapter") if last is not None else len(chapters) - 1
    if start > end:
        raise ValueError(f"--first-chapter {first!r} (chapter {start + 1}) comes after "
                         f"--last-chapter {last!r} (chapter {end + 1})")
    result = deepcopy(source)
    kept = result["chapters"][start:end + 1]
    keep_ids = {identifier for chapter in kept for identifier in chapter["block_ids"]}
    result["chapters"] = kept
    result["blocks"] = [block for block in result["blocks"] if block["id"] in keep_ids]
    for chapters_out, reason in ((source["chapters"][:start], BEFORE_REASON),
                                 (source["chapters"][end + 1:], AFTER_REASON)):
        for chapter in chapters_out:
            entry = {"href": chapter["source_href"], "reason": reason}
            if entry not in result["exclusions"]:
                result["exclusions"].append(entry)
    result["chapter_range"] = {"first": chapters[start]["title"] if first is not None else None,
                               "last": chapters[end]["title"] if last is not None else None}
    return result


def for_book(source, saved=None, first=None, last=None):
    """``source`` read for a book: the options given now, else the range the book was saved with.

    A given option replaces only its own end; the other end keeps the saved one.
    """
    saved = saved or {}
    return select(source, first if first is not None else saved.get("first"),
                  last if last is not None else saved.get("last"))


def validate(source, error):
    """Report a malformed ``source.chapter_range`` through ``error(path, message)``."""
    if "chapter_range" not in source:
        return
    value = source["chapter_range"]
    if (not isinstance(value, dict) or set(value) != {"first", "last"}
            or not all(item is None or (isinstance(item, str) and item.strip()) for item in value.values())
            or (value["first"] is None and value["last"] is None)):
        error("source.chapter_range", "must be {first, last}: chapter titles or null, at least one a title")
