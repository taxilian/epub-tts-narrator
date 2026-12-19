"""What a person chose for a line, kept through every rerun that rebuilds it.

A person changes a line's direction, overlap, space, group voices, murmur or
said-together mode in review-ui (``attribution_edits``, ``line_rules``). Each
such choice is marked as the person's: by the field's own ``basis: "user"``
where it has one, else (and for a removal, which leaves no field to mark) by
the field's name in the line's ``person_choices`` list. ``chosen`` is the one
test every rerun step uses before it changes a field.

A rerun that rebuilds a paragraph (the attribution recheck's corrections, a
split re-read) makes new lines without those choices. Every save of a book
(``analysis_revision._revise_directories``) puts them back on the line with
the same place in the same words (``carry``), except a person's own save, which
states their choices itself. A choice whose line no longer exists in that
shape is reported by paragraph ID, never silently dropped.
"""

from copy import deepcopy

FIELDS = ("delivery", "overlap", "voice_space", "ensemble", "murmur", "simultaneous_mode", "speaker",
          "performance_controls")
# "speaker" marks a line a person took its speaker away from: only a person gives it one again.
_SPEAKER_KEYS = ("role_id", "voice_id", "simultaneous_speakers", "attribution")
MARK = "person_choices"


def chosen(segment, field):
    """True when a person chose (or removed) the line's ``field``."""
    if field in segment.get(MARK, ()):
        return True
    value = segment.get(field)
    return isinstance(value, dict) and value.get("basis") == "user"


def speaker_chosen(segment):
    """True when a person chose who speaks the line, or that nobody does until they choose (``unassigned``)."""
    return segment.get("attribution", {}).get("basis") == "user" or unassigned(segment)


def unassigned(segment):
    """True when a person took the line's speaker away: no check gives it one; the speaker question asks them."""
    return "speaker" in segment.get(MARK, ()) and segment.get("attribution", {}).get("basis") != "user"


def mark(segment, field):
    """``segment`` (changed in place, and returned) with ``field`` recorded as the person's choice."""
    if field not in FIELDS:
        raise ValueError(f"Unknown line choice {field!r}")
    segment[MARK] = sorted(set(segment.get(MARK, ())) | {field})
    return segment


def unmark(segment, field):
    """``segment`` (changed in place, and returned) with ``field`` given back to the analysis."""
    left = [name for name in segment.get(MARK, ()) if name != field]
    if left:
        segment[MARK] = left
    else:
        segment.pop(MARK, None)
    return segment


def carry(before, after):
    """``after`` with ``before``'s line choices put back where a rebuild lost them: ``(document, report)``.

    ``report`` has ``restored`` (how many were put back) and ``lost`` (paragraph
    IDs whose chosen line is no longer there in the same words and place). A
    line that still has a person's choice of its own is left as it is.
    """
    old_texts = {block["id"]: block["text"] for block in before["source"]["blocks"]}
    new_texts = {block["id"]: block["text"] for block in after["source"]["blocks"]}
    report = {"restored": 0, "lost": []}
    people = [(row, [field for field in FIELDS if (unassigned(row) if field == "speaker" else chosen(row, field))])
              for row in before.get("segments", [])]
    people = [(row, fields) for row, fields in people if fields]
    if not people:
        return after, report
    result = deepcopy(after)
    places = {(row["block_id"], row["start"], row["end"]): row for row in result["segments"]}
    for old, fields in people:
        new = places.get((old["block_id"], old["start"], old["end"]))
        if (new is None or new.get("kind") != old.get("kind")
                or old_texts.get(old["block_id"]) != new_texts.get(old["block_id"])):
            report["lost"].append(old["block_id"])
            continue
        for field in fields:
            if field == "speaker":
                if unassigned(old) and not speaker_chosen(new):
                    for key in _SPEAKER_KEYS:
                        if key in old:
                            new[key] = deepcopy(old[key])
                        else:
                            new.pop(key, None)
                    mark(new, "speaker")
                    report["restored"] += 1
                continue
            if chosen(new, field) or not _still_fits(field, old, new):
                continue
            if field in old:
                new[field] = deepcopy(old[field])
            else:
                new.pop(field, None)
            if field == "performance_controls":
                # The same words are read aloud; a spoken text written only for controls goes with them.
                if "spoken_text" in old:
                    new["spoken_text"] = old["spoken_text"]
                else:
                    new.pop("spoken_text", None)
            if field in old.get(MARK, ()):
                mark(new, field)
            report["restored"] += 1
    return result, report


def _still_fits(field, old, new):
    """A group-voice choice belongs to the same group voice, a said-together mode to a line still said together."""
    if field == "ensemble":
        return new.get("voice_id") == old.get("voice_id")
    if field == "simultaneous_mode":
        return bool(new.get("simultaneous_speakers"))
    if field == "performance_controls":
        # Controls are bound to the words read aloud.
        from .spoken_text import build_spoken
        return build_spoken(new)[0] == build_spoken(old)[0]
    return True


def describe(report):
    """Log lines for a ``carry`` report: counts and paragraph IDs, never book text."""
    lines = []
    if report["restored"]:
        lines.append(f"Kept {report['restored']} choice(s) you made in review-ui on lines this change rebuilt.")
    if report["lost"]:
        shown = sorted(set(report["lost"]))
        lines.append(f"{len(shown)} paragraph(s) with choices you made in review-ui were rebuilt into different "
                     f"lines, so those choices were left out (paragraphs {', '.join(shown[:8])}"
                     f"{' and more' if len(shown) > 8 else ''}); check them in review-ui.")
    return lines
