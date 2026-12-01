"""Notes saved before series notes existed, moved into them when a person says so (``SERIES_NOTES.md`` §8).

Two kinds are offered:

* ``accents``: the accent guidance (``voice-accent-guidance.json``) of the
  nearest book that has one, this book or an earlier one. Once moved, accent
  plans read the ``voices`` series notes instead
  (``renderer/accent_assignment.guidance_parts``); the old file is left
  untouched, so earlier books that read it keep it.
* ``narrator``: the notes this book's ``analyze --instructions`` saved for
  the narrator check (``provenance.narrator_review.notes``). The narrator
  check keeps its saved record either way.

Moving is never automatic: one cached request sorts the old text into
pieces in the person's exact words (``notes_from_instructions.suggest``),
and the person keeps each for the series or this book, or leaves it out
(one-off requests and repeats). The answer is remembered with the text's
digest in the notes file (``series_notes.record_old_answer``), so a "no"
is not asked again until the text changes; ``notes BOOK`` (``m``) offers it
any time. Notes in the TOML configuration apply to every series and are
only listed (``config_notes``).
"""

from __future__ import annotations

from pathlib import Path

from . import series_notes


def accent_guidance_book(directory):
    """``(book directory, guidance)`` of the nearest book with saved accent guidance, or ``(None, "")``."""
    from .analysis_directory import continuation_directories
    from .renderer.accent_assignment import read_guidance_file
    for path in [Path(directory).resolve(), *continuation_directories(directory)]:
        saved = read_guidance_file(path)
        if saved is not None:
            return path, saved
    return None, ""


def narrator_notes(directory):
    """The notes this book's narrator check saved from ``analyze --instructions``, or ""."""
    from .renderer.common import read_json, regular_file
    path = Path(directory).resolve() / "analysis.json"
    if not path.is_file():
        return ""
    document = read_json(regular_file(path))
    review = ((document.get("provenance") or {}).get("narrator_review") or {}) if isinstance(document, dict) else {}
    notes = review.get("notes") if isinstance(review, dict) else None
    return notes.strip() if isinstance(notes, str) else ""


def pending(directory, *, include_declined=False):
    """``[{"kind", "directory", "title", "text"}]``: old notes not yet moved (nor declined, unless asked)."""
    found = []
    candidates = [("accents", *accent_guidance_book(directory)),
                  ("narrator", Path(directory).resolve(), narrator_notes(directory))]
    for kind, owner, text in candidates:
        if owner is None or not text.strip():
            continue
        answer = series_notes.old_answer(owner, kind, text)
        if answer is None or (include_declined and answer == "declined"):
            found.append({"kind": kind, "directory": owner, "title": series_notes.book(owner)["title"],
                          "text": text})
    return found


def describe(items):
    return "; ".join(f"{series_notes.OLD_KINDS[item['kind']]} saved with {item['title']} "
                     f"({len(item['text'])} characters)" for item in items)


def config_notes(config):
    """``[(setting, text)]``: the review notes in the TOML configuration, which apply to every series."""
    settings = (config or {}).get("analysis") or {}
    found = [(name, settings.get(name)) for name in ("cast_review_notes", "attribution_review_notes")]
    found += [("cast_reconciliation_notes", text) for text in settings.get("cast_reconciliation_notes") or []]
    return [(name, text.strip()) for name, text in found if isinstance(text, str) and text.strip()]


def move(items, config, client_factory, progress, *, input_fn=input, output=print):
    """Sort each old text into pieces the person keeps or leaves out; True when every item was answered."""
    from .notes_from_instructions import _decide, _requests, keep_pieces, suggest
    for item in items:
        directory, kind, text = item["directory"], item["kind"], item["text"]
        in_effect = [note["text"] for note in series_notes.in_effect(directory)]
        output(f"Moving the {series_notes.OLD_KINDS[kind]} saved with {item['title']} into its series notes.")
        try:
            pieces = suggest(_requests(directory, config, client_factory, progress), text, in_effect)
        except ValueError as error:
            output(f"It could not be sorted into separate notes ({error}); it is offered whole.")
            pieces = [{"text": text.strip(), "topics": ["voices"] if kind == "accents" else
                       sorted(series_notes.TOPICS), "scope": "series", "reason": ""}]
        if kind == "accents":
            # Accent plans read the voices notes: every piece of the guidance concerns them.
            pieces = [{**piece, "topics": sorted({*piece["topics"], "voices"})} for piece in pieces]
        chosen = []
        try:
            for number, piece in enumerate(pieces, 1):
                chosen.append(_decide(piece, number, len(pieces), input_fn, output, old=True))
        except EOFError:
            output("No answer: nothing more was moved; it is offered again later.")
            return False
        left_out, kept = keep_pieces(directory, chosen, in_effect, output, old=True)
        series_notes.record_old_answer(directory, kind, text, "moved")
        output(f"Moved: {kept} note(s) kept, {len(left_out)} left out. The old file is kept as it was"
               + ("; accent plans from this book on read the voices notes." if kind == "accents" else "."))
    return True


def offer(directory, config, client_factory, progress, *, kinds=None, input_fn=input, output=print, this_run=False):
    """Offer once (on a terminal) to move old notes not yet answered; True when some were moved."""
    items = [item for item in pending(directory) if kinds is None or item["kind"] in kinds]
    if not items or not config["provider"]["model"]:
        return False
    output("Notes saved before series notes: " + describe(items) + ". As series notes every check uses them, "
           "and later books inherit those kept for the series; the old files stay as they are.")
    try:
        answer = input_fn("Sort them into series notes now (you decide each one)? [y/N]: ")
    except EOFError:
        return False
    if (answer or "").strip().casefold()[:1] != "y":
        for item in items:
            series_notes.record_old_answer(item["directory"], item["kind"], item["text"], "declined")
        output(f"Left as they are; epub-tts-narrator notes {Path(directory).name} (m) offers it again.")
        return False
    moved = move(items, config, client_factory, progress, input_fn=input_fn, output=output)
    series_notes.ask_impact(directory, input_fn=input_fn, output=output, this_run=this_run)
    return moved
