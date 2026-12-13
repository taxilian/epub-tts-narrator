"""The book's text a model quotes as evidence: one rule for every check.

A check that asks the model to back an answer with "an exact quote from
paragraph N" verifies it with ``verify_quote``: the quote, or the quote with
the quotation marks models wrap it in, or its longest verbatim piece where a
model elided, joined or annotated it (``exact_quote``), found in paragraph N
first and otherwise in another paragraph shown for that same item. Never a
paragraph shown for another item of the batch, so an answer does not depend on
which items share a request. The result is always the book's own text, never a
repair. Each caller decides what a missing quote means: a "?" or a request to
answer again.
"""

import re

from .names import beyond_names as _beyond, names_in

MAX_QUOTE = 240

# Where models elide, join or comment on a quotation.
_QUOTE_BREAKS = re.compile(r'\s*(?:\.\.\.|…|—|–|"|“|”)\s*')
_QUOTE_MARKS = " \"'“”‘’"


def _candidates(quote, limit):
    """The quote, then without surrounding quotation marks, then its pieces of three or more words, longest
    first: every text a model's quote may stand for."""
    yield quote
    bare = quote.strip(_QUOTE_MARKS)
    if bare and bare != quote:
        yield bare
    pieces = [piece.strip(" ,;:") for piece in _QUOTE_BREAKS.split(quote)]
    pieces = [piece for piece in pieces if len(re.findall(r"\w+", piece)) >= 3]
    yield from sorted(dict.fromkeys(pieces), key=len, reverse=True)


def exact_quote(quote, text, limit=MAX_QUOTE, accept=None):
    """The model's quote when it is exact text of ``text``; otherwise its longest exact piece (None if none).

    A quote is split where models elide, join or annotate (ellipses, dashes, quotation marks); a piece of at
    least three words that occurs verbatim in ``text`` is kept. ``limit`` (None: any length) bounds the kept
    text; ``accept(text)`` must hold for it."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    quote = quote.strip()
    for candidate in _candidates(quote, limit):
        if (candidate and (limit is None or len(candidate) <= limit) and candidate in text
                and (accept is None or accept(candidate))):
            return candidate
    return None


def paragraph_number(value):
    """A paragraph number a model gave: an int, or digits written as text ("12")."""
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return None


def verify_quote(quote, shown, *, prefer=None, must_name=None, case=True, beyond_names=None, limit=None):
    """``{"number", "block_id", "quote"}``: where the model's ``quote`` is the book's text, or None.

    ``shown``: ``{paragraph number: block}`` (``{"id", "text"}``, or the text alone) shown for this one item.
    ``prefer``: the paragraph number the model cited, searched first. ``must_name``: names one of which the
    quote must use as a whole word (``case``: case-sensitive or not). ``beyond_names``: names the quote must
    say more than. ``limit``: the longest quote kept (None: any)."""
    if not isinstance(quote, str) or not quote.strip():
        return None

    def accept(text):
        return ((must_name is None or names_in(text, must_name, case=case))
                and (beyond_names is None or _beyond(text, beyond_names)))
    first = paragraph_number(prefer)
    order = ([first] if first in shown else []) + [number for number in shown if number != first]
    for number in order:
        block = shown[number]
        text = block if isinstance(block, str) else block["text"]
        found = exact_quote(quote, text, limit, accept)
        if found is not None:
            return {"number": number, "block_id": None if isinstance(block, str) else block["id"], "quote": found}
    return None


ELSEWHERE = "elsewhere"


def verify_item_quote(quote, own, request, *, prefer=None, **options):
    """``verify_quote`` over one item's own paragraphs (``own``) in a request showing several items.

    ``ELSEWHERE`` when the quote is only in a paragraph the request showed for another item: not evidence
    about this item, so the caller treats the answer as unsure rather than asking again (an answer never
    depends on which items share a request). None when the request never showed the quote."""
    found = verify_quote(quote, own, prefer=prefer, **options)
    if found is not None:
        return found
    others = {number: block for number, block in request.items() if number not in own}
    return ELSEWHERE if others and verify_quote(quote, others, prefer=prefer, **options) else None
