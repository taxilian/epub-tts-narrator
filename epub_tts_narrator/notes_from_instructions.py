"""``--instructions`` kept as series notes, or used for one run (``SERIES_NOTES.md`` §6).

On a terminal (or in the run shell, where the questions are dialogs), one
cached request sorts the instructions into separate pieces, each with its
topics and a suggested keep: for the series from this book on, for this book
only, or for this run only. The person decides each piece: keep it as
suggested or otherwise, change its topics or words, or drop it. Kept pieces
become notes (``series_notes.add``); after that, checks already made under
other notes are listed and the person is asked whether to check them again
(``series_notes.ask_impact``).

Without a terminal nothing is kept unless ``--save-notes series|book`` says
so, and then every piece is kept with that scope. Without it, and with no
answers, the instructions are used for this run only and reach every check,
as typed instructions always have.

The pieces are copied from the instructions word for word (the request is
refused otherwise), so a note is always the person's own words.
"""

from __future__ import annotations

import sys

from . import series_notes
from .series_notes_prompts import SUGGEST, SUGGEST_VERSION

KEEPS = {"series": "keep for the series from this book on", "book": "keep for this book only",
         "run": "use for this run only"}
QUESTION = ("[S] keep for the series from this book on / [B] keep for this book only / [R] use for this run only / "
            "[T] change topics / [E] edit the words / [D] drop it: ")


def _normal(text):
    return " ".join(text.split())


def suggest(requests, instructions, in_effect=()):
    """``[{"text", "topics", "scope", "reason"}]``: the instructions as separate pieces, in order."""
    normal = _normal(instructions)
    payload = {"mode": "series_notes_suggest", "v": SUGGEST_VERSION, "instructions": instructions,
               "topics": series_notes.TOPICS}
    if in_effect:
        payload["in_effect"] = list(in_effect)

    def validate(response):
        rows = response.get("r") if isinstance(response, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError("r must be a non-empty list of [text, [topic], keep, reason] rows")
        pieces, remainder = [], normal
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("each row must be [text, [topic], keep, reason]")
            text, topics, keep, reason = row
            if not isinstance(text, str) or not text.strip() or _normal(text) not in normal:
                raise ValueError("each text must be copied exactly from the instructions")
            if (not isinstance(topics, list) or not topics
                    or any(not isinstance(topic, str) or topic not in series_notes.TOPICS for topic in topics)):
                raise ValueError("topics must be one or more of: " + ", ".join(series_notes.TOPICS))
            if keep not in KEEPS:
                raise ValueError('keep must be "series", "book" or "run"')
            if not isinstance(reason, str):
                raise ValueError("reason must be a string")
            remainder = remainder.replace(_normal(text), " ", 1)
            pieces.append({"text": text.strip(), "topics": sorted(set(topics)), "scope": keep,
                           "reason": " ".join(reason.split())[:200]})
        if any(character.isalnum() for character in remainder):
            raise ValueError("the rows must cover every instruction: some words are in no row")
        return pieces
    return requests.run(SUGGEST, payload, validate)


def _requests(directory, config, client_factory, progress):
    from .analysis_progress import analysis_cache_directory
    from .pipeline import CachedRequests
    settings = config["analysis"]
    client = client_factory(config["provider"])
    progress(f"Sorting your notes with {client.model} at {client.base_url}; their text is sent to this endpoint.")
    return CachedRequests(client, analysis_cache_directory(directory, settings["cache_dir"]),
                          repair_attempts=settings["repair_attempts"],
                          max_request_chars=settings["max_request_chars"], progress=progress)


def _interactive():
    return bool(getattr(sys.stdin, "isatty", lambda: False)() and getattr(sys.stdout, "isatty", lambda: False)())


def _parse_topics(answer):
    topics = sorted({part.strip().casefold() for part in answer.replace(";", ",").split(",") if part.strip()})
    series_notes.check_topics(topics)
    return topics


# Moving notes saved before series notes: a piece is kept, or left out (the one-off requests among them).
OLD_KEEPS = {"series": "keep for the series from this book on", "book": "keep for this book only",
             "run": "leave it out"}
OLD_QUESTION = ("[S] keep for the series from this book on / [B] keep for this book only / [L] leave it out / "
                "[T] change topics / [E] edit the words: ")


def _decide(piece, number, count, input_fn, output, *, old=False):
    """The person's answer for one piece: the piece with its chosen scope ("series", "book", "run"), or None
    when it is dropped. ``old``: a note saved before series notes, kept or left out ("run"). Raises EOFError
    when input ends."""
    keeps = OLD_KEEPS if old else KEEPS
    output(f"Note {number} of {count}: {piece['text']}")
    output(f"  Topics: {', '.join(piece['topics'])}. Suggested: {keeps[piece['scope']]}"
           + (f" ({piece['reason']})" if piece["reason"] else "") + ". Enter takes the suggestion.")
    while True:
        answer = (input_fn(OLD_QUESTION if old else QUESTION) or "").strip().casefold()[:1]
        if answer in {"", "s", "b", "r" if not old else "l"}:
            return {**piece, "scope": {"s": "series", "b": "book", "r": "run", "l": "run"}.get(answer, piece["scope"])}
        if answer == "d" and not old:
            return None
        if answer == "t":
            try:
                piece = {**piece, "topics": _parse_topics(input_fn(
                    "Topics, separated by commas (" + ", ".join(series_notes.TOPICS) + "): ") or "")}
            except ValueError as error:
                output(str(error))
            output(f"  Topics: {', '.join(piece['topics'])}.")
        elif answer == "e":
            text = (input_fn("The note's words: ") or "").strip()
            try:
                series_notes.check_text(text)
            except ValueError as error:
                output(str(error))
                continue
            piece = {**piece, "text": text}
            output(f"  Now: {text}")


def keep_pieces(directory, chosen, in_effect, output, *, old=False):
    """Add the chosen pieces as notes; ``(run pieces, number kept)``. A piece already a note is not kept twice.
    A piece the notes refuse (too long, a full topic) is used for this run only (``old``: left out)."""
    run, kept, known = [], 0, {_normal(text) for text in in_effect}
    for piece in chosen:
        if piece["scope"] != "run" and _normal(piece["text"]) in known:
            output(f"Already a note here (it is used): {piece['text']}")
            continue
        if piece["scope"] == "run":
            run.append((piece["text"], piece["topics"]))
            continue
        try:
            series_notes.add(directory, piece["text"], piece["topics"], piece["scope"])
            kept += 1
            known.add(_normal(piece["text"]))
        except ValueError as error:
            output(f"Not kept ({error}); " + ("left out" if old else "used for this run only")
                   + f": {piece['text']}")
            run.append((piece["text"], piece["topics"]))
    return run, kept


def settle(directory, instructions, config, client_factory, progress, *, save=None, interactive=None,
           input_fn=None, output=print, this_run=False):
    """Keep the pieces of ``instructions`` the person wants as notes; the rest for this run only.

    Returns ``[(text, topics or None)]``: the pieces used for this run only (``None`` topics reach every
    check). ``save`` (``--save-notes``): "series" or "book" keeps every piece with that scope, without asking.
    ``this_run``: this command goes on to check the book, so checks asked for again start now.
    """
    instructions = (instructions or "").strip()
    if not instructions:
        return []
    interactive = _interactive() if interactive is None else interactive
    input_fn = input if input_fn is None else input_fn
    if save is None and not interactive:
        return [(instructions, None)]
    if not config["provider"]["model"]:
        if save is None:
            output("Your instructions are used for this run only: sorting them into notes needs provider.model "
                   "in epub-tts-narrator.toml.")
            return [(instructions, None)]
        raise ValueError("--save-notes sorts your instructions into notes with the model; set provider.model in "
                         "epub-tts-narrator.toml, or select a TOML file with --config")
    in_effect = [note["text"] for note in series_notes.in_effect(directory)]
    try:
        pieces = suggest(_requests(directory, config, client_factory, progress), instructions, in_effect)
    except ValueError as error:
        output(f"Your instructions could not be sorted into separate notes ({error}); they are offered whole.")
        pieces = [{"text": instructions, "topics": sorted(series_notes.TOPICS), "scope": "run", "reason": ""}]
    name = series_notes.book(directory)["directory"].name
    if save is not None:
        chosen = [{**piece, "scope": save} for piece in pieces]
    else:
        output(f"Your instructions, as {len(pieces)} note(s). A kept note is used by every later check of this "
               f"book (and, kept for the series, of later books); epub-tts-narrator notes {name} changes them.")
        chosen = []
        for number, piece in enumerate(pieces, 1):
            try:
                decided = _decide(piece, number, len(pieces), input_fn, output)
            except EOFError:
                output("No answer: the rest of your instructions are used for this run only.")
                chosen.extend({**rest, "scope": "run"} for rest in pieces[number - 1:])
                break
            if decided is not None:
                chosen.append(decided)
    run, kept = keep_pieces(directory, chosen, in_effect, output)
    if kept:
        output(f"Kept {kept} note(s); epub-tts-narrator notes {name} lists and changes them.")
        if interactive and save is None:
            series_notes.ask_impact(directory, input_fn=input_fn, output=output, this_run=this_run)
        else:
            found = series_notes.impact(directory)
            if found:
                output("Checks made before these notes: " + series_notes.describe_impact(found) + ". Only "
                       f"paragraphs not yet checked use them; c in epub-tts-narrator notes {name} checks again.")
    return run
