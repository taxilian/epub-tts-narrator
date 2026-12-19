"""Line fields a code rule takes from the text, which a person may change: one apply, one choice, one rerun step.

A line field such as ``voice_space`` (``line_spaces``) or ``overlap``
(``line_overlaps``) is given by a rule that reads the text (``found(document)``:
segment id -> the field's value). Every ``analyze BOOK`` puts each line's value
back to what the rule gives, except where a person chose (``basis: "user"``,
set in review-ui), which no rerun replaces. A person's choice is a value
(or ``none``, kept apart from the rule's), or ``None`` to give the line back
to the rule.
"""

from copy import deepcopy
from pathlib import Path


def chosen(segment, field):
    """True when a person chose the line's ``field``."""
    return (segment.get(field) or {}).get("basis") == "user"


def apply_rule(document, field, found):
    """``(revised, added, removed)``: every line's ``field`` as ``found`` gives it (None: nothing changed).

    A person's choice stays as it is.
    """
    revised, added, removed = deepcopy(document), 0, 0
    for segment in revised["segments"]:
        if chosen(segment, field):
            continue
        value = found.get(segment["id"])
        if segment.get(field) == value:
            continue
        if value is None:
            del segment[field]
            removed += 1
        else:
            added += field not in segment
            segment[field] = value
    if not added and not removed and revised["segments"] == document["segments"]:
        return None, 0, 0
    return revised, added, removed


def person_choice(document, segment_id, field, record, rule):
    """``document`` with a person's ``record`` for one line's ``field``; ``None`` gives the line back to ``rule``
    (``rule(document)`` -> segment id -> value). Only a spoken line takes one."""
    revised = deepcopy(document)
    segment = next(row for row in revised["segments"] if row["id"] == segment_id)
    if segment.get("kind") != "dialogue":
        raise ValueError("Only a spoken line takes this choice")
    segment.pop(field, None)
    if record is None:
        found = rule(revised).get(segment_id)
        if found is not None:
            segment[field] = found
    else:
        segment[field] = dict(record, basis="user", evidence=[])
    return revised


def review(directory, field, rule, label, what, progress=print):
    """``analyze BOOK``'s step for one rule: give every line the ``field`` the text gives it; True when saved.

    No model, no question; a person's choices are kept.
    """
    from .analysis_revision import publish, read_for_revision
    directory = Path(directory).resolve()
    document, _, receipt = read_for_revision(directory)
    revised, added, removed = apply_rule(document, field, rule(document))
    if revised is None:
        return False
    publish({directory: revised}, "attribution", receipt, progress=progress, label=label)
    changed = sum(1 for old, new in zip(document["segments"], revised["segments"]) if old.get(field) != new.get(field))
    progress(f"{what}: {added} added, {removed} removed, {changed - added - removed} changed.")
    return True
