"""Who narrates each stretch of a book: narration attributed like speech, paragraph by paragraph, with evidence.

A book's narration is told by someone, by the rules every read of it shares
(``voice_rules.NARRATION_RULES``): an "I", often more than one (a hero with one
chapter told by the villain's son, alternating tellers), a "we", or the book's
narrator for all third-person narration (even a chapter that follows one
character closely), a document with no known writer or the book's framing. The fact belongs to stretches of text, not to the whole book or to a
section's opening.

* ``owners``: one reader per paragraph (a character ID, or None for the
  book's narrator), and ``views``: for a third-person paragraph the
  character it follows from the inside (limited point of view), for a
  teller's paragraph ``OUTSIDE`` when that "I" is outside the story told,
  else None. Saved compactly as
  ``spans`` (``{"start", "narrator", "view"?, "evidence", "basis"}``) with the hash of
  every paragraph they cover (``checked``), so a later rerun reads only
  changed text.
* ``read_runs``: the model reads runs of paragraphs in order, in windows of
  about 40,000 characters with the text just before each window for context
  (``rerun_review_prompts.NARRATION_SPANS``) and names where each teller starts, with an exact
  quote that shows who it is. "?" keeps the teller from before; windows are
  read in parallel and joined in book order.
* ``narration_style``: one narrator for all third person, or a narrator
  voice of its own per viewpoint, decided from ``owners`` and ``views``
  with no model.
* ``clues``: structural signs in the text that a saved teller is wrong, with
  no model: a label paragraph naming another character above first-person
  narration ("Chris's Perspective"; above third person it names whom the
  narrator follows), the "I" addressed by another character's name ("“Come on,
  Chris,” my father said to me"), or the narration naming its own teller as
  someone else ("I hated Wes Malcolm"). Each clue's chapter is read again from
  its start (``recheck``) until the teller found matches the saved one again.

Stdlib only; answers go through the book's request cache.
"""

from __future__ import annotations

import re

from .digests import text_digest
from .names import name_pattern, names_of
from .source_context import BEFORE_CHARS, before_blocks  # noqa: F401  (imported from here by callers)

WINDOW_CHARS = 40000
OUTSIDE = "~outside"   # a ``views`` value: the "I" of this stretch is outside the story told (an author's note, a letter)
SHARE_RATIO = 3        # a viewpoint carrying more than this many times another's share leaves that one minor
RECHECK_WINDOWS = 8   # windows a clue's re-read may run before it gives up following a wrong teller
UNSURE = "?"

_SPEECH = re.compile(r"“[^”]*”|\"[^\"]*\"")
_LABEL = re.compile(r"^\W*(?:(?:POV|Point of View|Perspective)\s*[:\-–—]\s*(?P<after>.+?)|(?P<name>.+?)(?:['’]s?)?\s+"
                     r"(?:Perspective|Point of View|POV))\W*$", re.IGNORECASE)
_TO_ME = re.compile(r"^[^“\"]{0,60}?\b(?:said|asked|told|called|shouted|whispered|snapped|replied|yelled|"
                    r"growled|muttered|sighed|added|answered)\b(?:\s+to)?\s+me\b", re.IGNORECASE)
_OWN_NAME = re.compile(r"\b(?:my name(?:'s| is| was)|I'm|I am|I was|call(?:ed)? me|me,)\s*$", re.IGNORECASE)


def text_hash(text):
    """A paragraph's text as ``provenance.narrator_review`` records it checked: ``text_digest``'s first 16."""
    return text_digest(text)[:16]


def names(character):
    """A character's names as narration writes them: name, aliases and a several-word name's first word."""
    found = names_of(character)
    words = character["name"].split()
    if len(words) > 1 and words[0][:1].isupper() and len(words[0]) >= 3:
        found.append(words[0])
    return [name for name in dict.fromkeys(found) if name.strip()]


def _name_pattern(character):
    return name_pattern(names(character))


_QUOTED = re.compile(r"(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w)){1,80}?'(?!\w)|‘(?:[^’\n]|(?<=\w)’(?=\w)){1,80}?’(?!\w)")
_SENTENCE = re.compile(r"[^.!?…]+[.!?…]*")
_FIRST_PERSON = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|ours)\b")


def _narration(text):
    """A paragraph's text outside quoted speech and quoted phrases ('Team Wes')."""
    return _QUOTED.sub(" ", _SPEECH.sub(" ", text))


def names_as_another(pattern, text):
    """True when a sentence of the narration both speaks as "I"/"we" and names this person (not in address).

    "I hated Wes Malcolm" or "we dragged Wes' body" is not told by Wes; a system
    message, record or heading naming them ("Challenger Wes Malcolm has…") has
    no "I", and "Wes Malcolm, my mind-screen said" addresses them.
    """
    for sentence in _SENTENCE.findall(_narration(text)):
        if not _FIRST_PERSON.search(sentence):
            continue
        for match in pattern.finditer(sentence):
            if re.match(r"\s*[,:]", sentence[match.end():]) or _OWN_NAME.search(sentence[:match.start()]):
                continue
            return True
    return False


# A teller speaks as "I", "we" or to "you": rule 1 of the narration rules.
_PERSONAL = re.compile(r"\b(?:I|(?i:me|my|mine|myself|we|us|our|ours|ourselves|you|your|yours|yourself|yourselves))\b")


def _told_text(block, narration):
    """The text of ``block`` that tells the story: its narration segments' text when ``narration`` has them, else
    its text outside quoted speech; quoted phrases left out either way."""
    pieces = narration.get(block["id"]) if narration else None
    text = " ".join(block["text"][start:end] for start, end in pieces) if pieces is not None else block["text"]
    return _narration(text)


def narration_pieces(segments):
    """``{block_id: [(start, end)]}``: where each paragraph's narration segments are (``by_the_rules``)."""
    found = {}
    for segment in segments or ():
        found.setdefault(segment["block_id"], [])
        if segment.get("kind") == "narration":
            found[segment["block_id"]].append((segment["start"], segment["end"]))
    return found


def by_the_rules(blocks, owners, views, skip=(), segments=None):
    """``(owners, views, moved)`` with rule 1 of ``voice_rules.NARRATION_RULES`` applied to every teller.

    Only an "I", a "we" or a "you" makes a character the narration's teller; third person is always
    the book's narrator's, even when it follows one character closely. So a stretch given to a
    character (consecutive paragraphs with the same teller and view) whose narration, outside quoted
    speech, nowhere speaks as "I" or "we" or to "you" is the book's narrator's, following that
    character (its view). Words from outside the story (view ``OUTSIDE``: a System, a record, an
    author's note) are left to their reader. Every answer about tellers (the fresh read's, a rerun's,
    saved spans) passes through this, so no reader of narration can break the rule. ``moved``: the
    block IDs where each moved stretch starts, with its character.

    With the book's ``segments`` only narration segments count: a character's first-person thoughts
    (rule 3: heard in their own voice), speech, letters and system text are not the narration, so an
    "I" in an italic thought never makes its thinker the teller of the third-person narration around it.
    """
    owners, views, moved = dict(owners), dict(views), []
    narration = narration_pieces(segments) if segments is not None else None
    stretch = []

    def settle():
        if not stretch:
            return
        teller, view = owners.get(stretch[0]["id"]), views.get(stretch[0]["id"])
        texts = [_told_text(block, narration) for block in stretch
                 if block["id"] not in skip and re.search(r"\w", block["text"])]
        if teller is None or view == OUTSIDE or not texts or any(_PERSONAL.search(text) for text in texts):
            return
        for block in stretch:
            owners[block["id"]], views[block["id"]] = None, teller
        moved.append((stretch[0]["id"], teller))
    for block in blocks:
        key = (owners.get(block["id"]), views.get(block["id"]))
        if stretch and key != (owners.get(stretch[0]["id"]), views.get(stretch[0]["id"])):
            settle()
            stretch = []
        stretch.append(block)
    settle()
    return owners, views, moved


# Saved spans <-> one teller per paragraph -----------------------------------------------

def owners_from_spans(blocks, spans, default=None, key="narrator"):
    """``{block_id: teller}`` from spans (each runs until the next one starts); ``key="view"`` gives ``views``."""
    starts = {span["start"]: span for span in spans}
    current, result = default, {}
    for block in blocks:
        if block["id"] in starts:
            current = starts[block["id"]].get(key)
        result[block["id"]] = current
    return result


def views_from_spans(blocks, spans):
    """``{block_id: view}`` from spans: the viewpoint a third-person stretch follows, ``OUTSIDE``, or None."""
    return owners_from_spans(blocks, spans, key="view")


def spans_from_owners(blocks, owners, evidence=None, basis=None, views=None):
    """The compact spans of ``owners`` and ``views``: one where either changes, with its evidence and basis."""
    evidence, basis, views = evidence or {}, basis or {}, views or {}
    spans, current = [], object()
    for block in blocks:
        teller = (owners.get(block["id"]), views.get(block["id"]))
        if teller != current:
            span = {"start": block["id"], "narrator": teller[0]}
            if teller[1] is not None:
                span["view"] = teller[1]
            span.update(evidence=list(evidence.get(block["id"], [])), basis=basis.get(block["id"], "analysis"))
            spans.append(span)
            current = teller
    return spans


def unchecked_runs(blocks, checked):
    """Index ranges ``[(first, last + 1)]`` of paragraphs whose text the saved tellers did not cover."""
    runs, start = [], None
    for index, block in enumerate(blocks):
        fresh = checked.get(block["id"]) == text_hash(block["text"])
        if not fresh and start is None:
            start = index
        elif fresh and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(blocks)))
    return runs


def windows(blocks, first, last, size=None):
    """``[(a, b)]`` index windows covering ``first``..``last`` of about ``size`` (``WINDOW_CHARS``) characters each."""
    size = WINDOW_CHARS if size is None else size
    result, start, total = [], first, 0
    for index in range(first, last):
        length = len(blocks[index]["text"])
        if index > start and total + length > size:
            result.append((start, index))
            start, total = index, 0
        total += length
    if start < last:
        result.append((start, last))
    return result


# Reading with the model -----------------------------------------------------------------

def cast_lines(document):
    """``(lines, ids)``: one ``id|name|aliases|description`` line per cast character, and short id -> character ID."""
    characters = document["cast"]["characters"]
    ids = {f"c{index}": row["id"] for index, row in enumerate(characters, 1)}
    lines = ["|".join([short, row["name"], ";".join(row.get("aliases", [])),
                       " ".join(str(row.get("description") or "").split())[:160]])
             for short, row in zip(ids, characters)]
    return lines, ids


def read_window(document, requests, blocks, window, numbers, *, notes="", clue=None, cast=None):
    """``[(block index, teller or UNSURE, evidence, view)]``: where each teller starts in one window."""
    from .narrator_read import _render_blocks, _unwrap
    from .quote_evidence import verify_quote
    from .rerun_review_prompts import NARRATION_SPANS, NARRATION_SPANS_VERSION
    lines, ids = cast if cast is not None else cast_lines(document)
    first, last = window
    shown = blocks[first:last]
    payload = {"mode": "narration_spans", "v": NARRATION_SPANS_VERSION,
               "notes": notes, "cast": lines, "before": "\n".join(block["text"] for block in before_blocks(blocks, first)),
               "text": _render_blocks(shown, numbers)}
    if clue:
        payload["clue"] = clue
    by_number = {numbers[block["id"]]: first + offset for offset, block in enumerate(shown)}
    quoted = {numbers[block["id"]]: block for block in shown}

    def validate(response):
        rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError('response must be {"r":[[N,who,M,quote,where]]} with at least one row')
        result, previous = [], None
        for row in rows:
            if not (isinstance(row, list) and len(row) >= 2 and type(row[0]) is int and row[0] in by_number):
                raise ValueError("each row must start with a paragraph number N from the text")
            if previous is not None and row[0] <= previous:
                raise ValueError("rows must be in paragraph order, one per change of teller")
            previous = row[0]
            who = row[1]
            if who == UNSURE:
                result.append((by_number[row[0]], UNSURE, [], None))
                continue
            if who == "-":
                follows = row[2] if len(row) > 2 else ""
                if follows not in ("", None) and follows not in ids:
                    raise ValueError(f'paragraph {row[0]}: give [N,"-",cast_id] with the id of the character the '
                                     'stretch follows, or [N,"-",""] when it follows no one')
                result.append((by_number[row[0]], None, [], ids.get(follows)))
                continue
            if who not in ids or len(row) < 4:
                raise ValueError(f'paragraph {row[0]}: give [N,cast_id,M,quote,where], [N,"-",cast_id or ""] or [N,"?"]')
            found = verify_quote(row[3], quoted, prefer=row[2])
            if found is None:
                raise ValueError(f"paragraph {row[0]}: the quote must be exact text from a paragraph of the text")
            outside = len(row) > 4 and row[4] == "o"
            result.append((by_number[row[0]], ids[who], [{"block_id": found["block_id"], "quote": found["quote"]}],
                           OUTSIDE if outside else None))
        return result
    return requests.run(NARRATION_SPANS, payload, validate)


def read_runs(document, requests, runs, *, notes="", workers=1):
    """``{block index: (teller or UNSURE, evidence, view)}`` for every window over ``runs`` (read in parallel)."""
    from .narrator_read import _numbers, _parallel
    blocks = document["source"]["blocks"]
    numbers = _numbers(document["source"])
    cast = cast_lines(document)
    jobs = [window for first, last in runs for window in windows(blocks, first, last)]
    found = {}
    for result in _parallel(lambda window: read_window(document, requests, blocks, window, numbers, notes=notes,
                                                       cast=cast), jobs, workers):
        for index, teller, evidence, view in result:
            found[index] = (teller, evidence, view)
    return found


def apply_found(blocks, owners, found, evidence, runs, basis, views=None):
    """``owners`` with the found starts applied inside ``runs``: each teller holds until the next start.

    ``views`` (a dict, updated in place) takes each start's view the same way."""
    owners, evidence, basis = dict(owners), dict(evidence), dict(basis)
    views = {} if views is None else views
    for first, last in runs:
        before = blocks[first - 1]["id"] if first else blocks[first]["id"]
        current, view = owners.get(before), views.get(before)
        for index in range(first, last):
            block_id = blocks[index]["id"]
            # A paragraph with no words (a scene break) tells nothing: the teller carries through it.
            if index in found and re.search(r"\w", blocks[index]["text"]):
                teller, quotes, *rest = found[index]
                if teller != UNSURE:
                    current, view = teller, (rest[0] if rest else None)
                    evidence[block_id] = quotes
                    basis[block_id] = "analysis"
            owners[block_id] = current
            views[block_id] = view
    return owners, evidence, basis


# Clues ----------------------------------------------------------------------------------

def clues(document, owners):
    """``[(block index, character ID the text points to or None, reason)]``: signs that a saved teller is wrong.

    At most one per chapter and teller; structural rules only, never a book's words.
    """
    blocks = document["source"]["blocks"]
    characters = [row for row in document["cast"]["characters"]]
    patterns = {row["id"]: _name_pattern(row) for row in characters}
    by_id = {row["id"]: row for row in characters}
    found, seen = [], set()

    def add(index, pointed, reason):
        key = (blocks[index]["chapter_id"], owners.get(blocks[index]["id"]))
        if key not in seen:
            seen.add(key)
            found.append((index, pointed, reason))
    for index, block in enumerate(blocks):
        text = block["text"].strip()
        teller = owners.get(block["id"])
        # A short paragraph labelling the next stretch with a character ("Chris's Perspective").
        label = _LABEL.match(text) if len(text) <= 60 and len(text.split()) <= 8 else None
        if label:
            name = (label.group("after") or label.group("name") or "").strip()
            pointed = next((row["id"] for row in characters if patterns[row["id"]].fullmatch(name)), None)
            following = next((other for other in blocks[index + 1:index + 4] if other["text"].strip()), None)
            # Above third-person narration a label names whom the book's narrator follows, not a teller.
            told = any(_FIRST_PERSON.search(_narration(other["text"])) for other in blocks[index + 1:index + 4])
            if pointed is not None and following is not None and told and owners.get(following["id"]) != pointed:
                add(blocks.index(following), pointed, f"the paragraph “{text}” names {by_id[pointed]['name']}")
            continue
        if teller is None or teller not in patterns:
            continue
        # The "I" addressed by another character's name: “Come on, Chris,” my father said to me.
        for match in _SPEECH.finditer(block["text"]):
            after = block["text"][match.end():]
            if not _TO_ME.match(after):
                continue
            for other in characters:
                if other["id"] == teller:
                    continue
                for name in names(other):
                    if re.search(r"(?:,\s*" + re.escape(name) + r"\b|\b" + re.escape(name) + r"\s*,)", match.group()):
                        said = match.group().strip("“”\"")[:60]
                        add(index, other["id"], f"“{said}” is said to the “I” as {other['name']}")
                        break
        # The narration naming its own teller as someone else ("I hated Wes Malcolm").
        if names_as_another(patterns[teller], block["text"]):
            add(index, None, f"the narration names {by_id[teller]['name']} as someone else")
    return found


def recheck(document, requests, owners, evidence, basis, found_clues, *, notes="", views=None):
    """Read each clue's chapter again from its start, following a changed teller until it matches the saved one."""
    from .narrator_read import _numbers
    blocks = document["source"]["blocks"]
    numbers = _numbers(document["source"])
    cast = cast_lines(document)
    chapter_start = {}
    for index, block in enumerate(blocks):
        chapter_start.setdefault(block["chapter_id"], index)
    by_id = {row["id"]: row for row in document["cast"]["characters"]}
    changed = 0
    for index, pointed, reason in found_clues:
        saved = dict(owners)
        start = chapter_start[blocks[index]["chapter_id"]]
        hint = reason + (f"; it may be told by {by_id[pointed]['name']}" if pointed in by_id else "")
        for _ in range(RECHECK_WINDOWS):
            window = windows(blocks, start, len(blocks))[0]
            result = read_window(document, requests, blocks, window, numbers, notes=notes, clue=hint, cast=cast)
            found = {position: (teller, quotes, view) for position, teller, quotes, view in result}
            owners, evidence, basis = apply_found(blocks, owners, found, evidence, [window], basis, views)
            end = window[1]
            # The teller found at the window's end agrees with the saved text after it: that text stands.
            if end >= len(blocks) or owners[blocks[end - 1]["id"]] == saved[blocks[end]["id"]]:
                break
            start = end
        changed += sum(owners[block["id"]] != saved[block["id"]] for block in blocks)
    return owners, evidence, basis, changed


def main_teller(blocks, owners, skip=()):
    """The character who reads the book's main narration, else None (the book's narrator).

    A character's only when every narration paragraph (other than ``skip``:
    headings, ignored chapters) is read by a character; then the one who reads
    the most. Narration the book's narrator reads (an omniscient interlude, a
    document with no known writer, a third-person story between an author's
    notes) needs a voice that belongs to no character, and the main narration
    (headings, credits) is that voice.
    """
    told = {}
    for block in blocks:
        if block["id"] not in skip and re.search(r"\w", block["text"]):
            teller = owners.get(block["id"])
            told[teller] = told.get(teller, 0) + len(block["text"])
    if not told or None in told:
        return None
    return max(told, key=told.get)


def narration_style(blocks, owners, views, skip=()):
    """``{"mode", "viewpoints", "shares", "reason"}``: who reads the book's third-person narration.

    A story with any part told by an "I" inside it (``owners`` names a teller whose view is not
    ``OUTSIDE``) has one narrator for all its third person: mode ``"single"``. Otherwise each
    stretch's share is its text's length (dialogue included; ``skip``: headings, ignored chapters);
    the book's narrator's own stretches (no viewpoint) take part too. Every viewpoint with at least
    a ``SHARE_RATIO``-th of the largest share is a main one, and two or more main viewpoints give
    each viewpoint, however small, a narrator voice of its own: mode ``"viewpoints"``, with
    ``viewpoints`` the characters by share. ``shares``: character (None for the book's narrator)
    -> fraction of the third-person text.
    """
    lengths, first_person = {}, False
    for block in blocks:
        if block["id"] in skip or not re.search(r"\w", block["text"]):
            continue
        teller, view = owners.get(block["id"]), views.get(block["id"])
        if teller is not None:
            first_person = first_person or view != OUTSIDE
            continue
        lengths[view] = lengths.get(view, 0) + len(block["text"])
    total = sum(lengths.values()) or 1
    shares = {key: value / total for key, value in sorted(lengths.items(), key=lambda item: -item[1])}
    if first_person:
        return {"mode": "single", "viewpoints": [], "shares": shares, "reason": "first person"}
    largest = max(lengths.values(), default=0)
    main = [key for key, value in lengths.items() if key is not None and value * SHARE_RATIO >= largest]
    if len(main) < 2:
        return {"mode": "single", "viewpoints": [], "shares": shares,
                "reason": "one main viewpoint" if main else "no main viewpoint"}
    return {"mode": "viewpoints", "viewpoints": [key for key in shares if key is not None], "shares": shares,
            "reason": "several main viewpoints"}
