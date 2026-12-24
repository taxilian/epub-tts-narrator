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

A person need not type a title exactly: the option given bare (``ASK``), or a
title no chapter has, opens a list of the EPUB's chapters to choose from
(``choose``), filtered by what was typed, on whatever front end answers the
command's questions (``question_channel`` kind ``choice``), else a line prompt
on a terminal. With nobody to answer, a title must match.
"""

from __future__ import annotations

from copy import deepcopy
from difflib import get_close_matches
import json
from pathlib import Path
import sys

# The option given without a title: choose the chapter from a list.
ASK = ""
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


END_WORDS = {"--first-chapter": ("The book's first chapter", "chapters before it are left out"),
             "--last-chapter": ("The book's last chapter", "chapters after it are left out")}


def chapter_view(chapters, option, typed="", start=0):
    """The ``choice`` question for ``option``: chapters ``start`` on, numbered as in the EPUB.

    A title another chapter also has cannot be chosen: the saved range names chapters by title.
    """
    counts = {}
    for chapter in chapters:
        counts[_key(chapter["title"])] = counts.get(_key(chapter["title"]), 0) + 1
    title, effect = END_WORDS[option]
    rows = []
    for number, chapter in enumerate(chapters[start:], start + 1):
        shared = counts[_key(chapter["title"])] > 1
        paragraphs = len(chapter["block_ids"])
        rows.append({"label": f"{number}. {chapter['title']}",
                     "detail": ("another chapter has this title, so it cannot be chosen" if shared else
                                f"{paragraphs} paragraph{'s' if paragraphs != 1 else ''}"),
                     "disabled": shared})
    return {"title": f"{title} ({option})", "help": f"Type to narrow the list; {effect}.",
            "filter": typed or "", "options": rows}


def _ask_on_line(view):
    """The chosen option's index from a numbered list on the terminal (stderr), or None."""
    from .tui_support import matches
    typed = view["filter"]
    while True:
        shown = [(index, row) for index, row in enumerate(view["options"]) if matches(typed, row["label"])]
        print(view["title"] + (f" — matching {typed!r}" if typed else ""), file=sys.stderr)
        for _, row in shown:
            print(f"  {row['label']}" + (f"  ({row['detail']})" if row["disabled"] else ""), file=sys.stderr)
        if not shown:
            print("  (no chapter title matches)", file=sys.stderr)
        print("Type a chapter number, words to narrow the list, or nothing to stop: ", end="", file=sys.stderr,
              flush=True)
        line = sys.stdin.readline()
        if not line or not line.strip():
            return None
        answer = line.strip()
        if answer.isdigit():
            number = answer + "."
            picked = [index for index, row in enumerate(view["options"])
                      if row["label"].startswith(number) and not row["disabled"]]
            if picked:
                return picked[0]
            print(f"Chapter {answer} cannot be chosen here.", file=sys.stderr)
            continue
        typed = answer


# ``ask_choice``'s answer when nobody can answer (no front end, no terminal).
NOBODY = object()


def ask_choice(view):
    """A ``choice`` question's answer (the option's index), or None when nobody answered.

    The front end answering the command's questions draws it; without one a
    terminal gets a line prompt; with neither, ``NOBODY`` (nobody can answer).
    """
    from .question_channel import active_host
    host = active_host()
    if host is not None:
        from .question_channel import Question
        answer = host(Question("choice", view))
        return None if answer is None else int(answer)
    if sys.stdin is not None and sys.stdin.isatty():
        return _ask_on_line(view)
    return NOBODY


def _choose(chapters, option, typed, start, choose):
    view = chapter_view(chapters, option, typed, start)
    answer = choose(view)
    if answer is NOBODY:
        return None
    if answer is None:
        raise ValueError(f"{option}: no chapter chosen")
    return start + answer


def _position(chapters, title, option, choose=ask_choice, start=0):
    if title == ASK:
        found = _choose(chapters, option, "", start, choose)
        if found is None:
            raise ValueError(f"{option} needs a chapter title here: nobody can choose from the list. "
                             "`epub-tts-narrator plan EPUB` lists every chapter title under \"chapters\"")
        return found
    wanted = _key(title)
    found = [index for index, chapter in enumerate(chapters) if _key(chapter["title"]) == wanted]
    if len(found) == 1:
        return found[0]
    if not found:
        chosen = _choose(chapters, option, title, start, choose)
        if chosen is not None:
            return chosen
    if found:
        places = ", ".join(str(index + 1) for index in found)
        raise ValueError(f"{option}: {len(found)} chapters of this EPUB are titled {title!r} (chapters {places}); "
                         "a range must name a chapter only one chapter has")
    close = get_close_matches(title, [chapter["title"] for chapter in chapters], n=3, cutoff=0.6)
    hint = ("; closest titles: " + ", ".join(repr(name) for name in close)) if close else ""
    raise ValueError(f"{option}: no chapter of this EPUB is titled {title!r}{hint}. "
                     "`epub-tts-narrator plan EPUB` lists every chapter title under \"chapters\"")


def select(source, first=None, last=None, choose=ask_choice):
    """``source`` with only the chapters from ``first`` to ``last`` (titles; either may be None).

    Neither given: ``source`` unchanged. Matching ignores case and spacing; the
    chosen chapters' own titles are saved. ``ASK``, or a title no chapter has,
    asks ``choose(view)`` (``ask_choice``) for the chapter; the last chapter is
    chosen from the first one on. Left-out chapters' files are listed in
    ``exclusions``.
    """
    if first is None and last is None:
        return source
    chapters = source["chapters"]
    start = _position(chapters, first, "--first-chapter", choose) if first is not None else 0
    end = (_position(chapters, last, "--last-chapter", choose, start) if last is not None
           else len(chapters) - 1)
    if start > end:
        raise ValueError(f"--first-chapter {chapters[start]['title']!r} (chapter {start + 1}) comes after "
                         f"--last-chapter {chapters[end]['title']!r} (chapter {end + 1})")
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


def for_book(source, saved=None, first=None, last=None, choose=ask_choice):
    """``source`` read for a book: the options given now, else the range the book was saved with.

    A given option replaces only its own end; the other end keeps the saved one.
    """
    saved = saved or {}
    return select(source, first if first is not None else saved.get("first"),
                  last if last is not None else saved.get("last"), choose)


def validate(source, error):
    """Report a malformed ``source.chapter_range`` through ``error(path, message)``."""
    if "chapter_range" not in source:
        return
    value = source["chapter_range"]
    if (not isinstance(value, dict) or set(value) != {"first", "last"}
            or not all(item is None or (isinstance(item, str) and item.strip()) for item in value.values())
            or (value["first"] is None and value["last"] is None)):
        error("source.chapter_range", "must be {first, last}: chapter titles or null, at least one a title")
