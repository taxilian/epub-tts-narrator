"""Splitting a check's items into requests, one rule for every check.

``batches`` cuts items, in order, into consecutive requests of at most
``count`` items and ``chars`` characters; ``request_chars`` is the room one
request has for items under the configured ``analysis.max_request_chars``
(``CachedRequests`` refuses a larger request), so a check never builds a
request the configuration forbids just because its items are long. A single
item larger than the room is a request of its own (and is refused loudly by
``CachedRequests``, never cut).
"""

import json

# Room kept for what is added to a request after its items: a person's notes
# (``series_notes_prompts.with_notes``), a validation repair's previous answer.
RESERVE = 12000
DEFAULT_MAX_REQUEST_CHARS = 200000


def item_chars(item):
    """The characters an item adds to a request: its JSON, without private ``_`` fields."""
    if isinstance(item, dict):
        item = {key: value for key, value in item.items() if not (isinstance(key, str) and key.startswith("_"))}
    return len(json.dumps(item, ensure_ascii=False)) + 1


def max_request_chars(requests):
    """The configured request limit of ``requests`` (a ``CachedRequests``, a wrapper of one, or a number)."""
    if isinstance(requests, int):
        return requests
    value = getattr(requests, "max_request_chars", None)
    if value is None:
        bound = getattr(requests, "__self__", None)     # a bound ``CachedRequests.run``
        value = getattr(bound, "max_request_chars", None)
    return value if isinstance(value, int) else DEFAULT_MAX_REQUEST_CHARS


def request_chars(requests, system="", payload=None, *, cap=None):
    """Characters one request has for its items: the configured limit, less ``system``, the payload's other
    fields and ``RESERVE``; at most ``cap`` when a check keeps its requests smaller."""
    room = max_request_chars(requests) - len(system) - (item_chars(payload) if payload else 0) - RESERVE
    room = max(room, 1)
    return room if cap is None else min(room, cap)


def batches(items, *, count=None, chars=None, size=item_chars, split=None):
    """``items`` in order as consecutive lists of at most ``count`` items whose ``size`` sums to at most ``chars``.

    ``split(previous, item)``: True where a new batch must start whatever the room (e.g. a new chapter)."""
    result, current, used = [], [], 0
    for item in items:
        cost = size(item)
        if current and ((count is not None and len(current) >= count)
                        or (chars is not None and used + cost > chars)
                        or (split is not None and split(current[-1], item))):
            result.append(current)
            current, used = [], 0
        current.append(item)
        used += cost
    if current:
        result.append(current)
    return result
