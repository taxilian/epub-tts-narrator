"""Which rules a book's line directions were made with, and whether they are current.

``VERSION`` names how lines are directed today: the direction prompt, reading
the narration's cues for each line (``speech_cues``) and compiling them. Bump
it whenever that changes, so rerunning ``analyze BOOK`` refreshes books made
with the old rules (``direction_refresh_command.refresh_outdated_directions``).

A book's directions are current when a whole-book direction refresh recorded
this version (``provenance.direction_refreshes[].policy``) or its narrator
read did (``provenance.narrator_read.direction_policy``). They are outdated
when they come from anything else: these rules at an older version, or the
consensus analysis older books were made with (removed 2026-12-28).

A direction a person typed (``delivery.basis == "user"``, set by
``attribution_edits.edit_direction``) is theirs: refreshes keep it.
"""

# 2: a direction only for a feeling the scene shows; ordinary lines get none (DRAMA3_SAMPLING.md, 2026-12-20).
# 3: only an emotion or an audible physical state; never a manner, intent or attitude ("teasing", "wry", "emphatic").
VERSION = 3


def current(document):
    """Whether ``document``'s line directions were made with the current rules."""
    provenance = document.get("provenance") or {}
    for record in provenance.get("direction_refreshes") or []:
        if isinstance(record, dict) and record.get("policy") == VERSION and record.get("chapters") is None:
            return True
    narrator = provenance.get("narrator_read")
    return isinstance(narrator, dict) and narrator.get("direction_policy") == VERSION


def outdated(document):
    """Whether ``document``'s directions were made with older rules, whichever analysis made them."""
    return not current(document)


def typed(segment):
    """Whether a person typed this segment's direction."""
    delivery = segment.get("delivery")
    return isinstance(delivery, dict) and delivery.get("basis") == "user"
