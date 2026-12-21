"""Deciding verify-attribution's findings, for every front end (``ui_flows``; Textual-free).

``FindingsScreen`` (the terminal) and the web's findings surface both show
``finding_view`` (the story, as the speaker screen shows it) and
``finding_detail``, and act through ``FLOWS`` on an
``attribution_manual_review.FindingReview``. Nothing is published here: the
``save`` and ``quit`` flows end with ``Done(value="save"|"leave")`` for the
command, which publishes.
"""

from __future__ import annotations

from .ui_flows import Confirm, Done, FlowSpec, NewCharacter, Refused, Run, Speaker, registry, unsaved_choice

MARKS = {"undecided": "·", "accept": "✓", "leave": "✗", "edit": "✎", "new": "+"}
STATUS = {"undecided": "undecided", "accept": "accept the proposal", "leave": "leave as saved",
          "edit": "your edit", "new": "new character"}


def speakers_of(segment):
    """The role IDs a segment is read by (several when said together)."""
    if segment.get("simultaneous_speakers"):
        return [speaker["role_id"] for speaker in segment["simultaneous_speakers"]]
    return [segment["role_id"]] if segment.get("role_id") else []


def finding_view(review, index):
    """The speaker screen's view of a finding: the verifier's proposal and the saved speaker first."""
    from .speaker_decisions import review_view
    segment = review.originals[review.segment_id(index)]
    proposal = review.proposals[review.segment_id(index)]
    suggestions = []
    for source, reason in ((proposal, "Proposed by verification."), (segment, "As saved.")):
        for role_id in speakers_of(source):
            if role_id not in {row["role_id"] for row in suggestions}:
                suggestions.append({"role_id": role_id, "reason": reason})
    return review_view(review.document, segment, labels=review.labels, roles=review.roles, first=suggestions,
                       number=index + 1, total=len(review.found))


def changes(review):
    counts = review.counts()
    return counts["accept"] + counts["edit"] + counts["new"]


def heading(review, book=""):
    counts = review.counts()
    return (f"Attribution review{' · ' + book if book else ''} · {len(review.found)} finding(s) · "
            f"{counts['accept']} accepted · {counts['edit'] + counts['new']} edited · {counts['leave']} left · "
            f"{counts['undecided']} undecided")


def finding_detail(review, index):
    """What a finding's detail shows: who reads it now, what is proposed, the evidence and the decision."""
    finding = review.found[index]
    segment_id = review.segment_id(index)
    staged = review.staged(index)
    status = review.status(index)
    decision = review.decisions.get(segment_id, {})
    return {
        "number": index + 1, "total": len(review.found), "chapter": finding["chapter_id"],
        "segment_id": segment_id,
        "saved": speakers_of(review.originals[segment_id]),
        "review_only": bool(finding["review_only"]),
        "proposed": [] if finding["review_only"] else speakers_of(review.proposals[segment_id]),
        "evidence": [item["quote"] for item in finding["evidence"]],
        "status": status, "mark": MARKS[status], "status_words": STATUS[status],
        "will_save": speakers_of(staged) if status not in {"undecided", "new"} else [],
        "new": {"name": decision["name"], "description": decision["description"]} if status == "new" else None,
        "direction": staged["delivery"]["direction"] or "",
        "review_flag": bool(staged["attribution"]["review_required"]),
    }


def accept(review, index):
    return Run(lambda: review.accept(index))


def leave(review, index):
    return Run(lambda: review.leave(index))


def undo(review, index):
    return Run(lambda: review.undo(index))


def accept_rest(review, index):
    return Run(review.accept_undecided)


def review_flag(review, index):
    staged = review.staged(index)
    return Run(lambda: review.set_review(index, not staged["attribution"]["review_required"]))


def speaker(review, index):
    """Another speaker: an existing voice, several together, unresolved, or a new character."""
    from .speaker_decisions import offer_new_names, staged_answer
    view = offer_new_names(finding_view(review, index), review.new_names())
    answer = yield Speaker(view, ("together", "new", "unresolved"), title=f"Who speaks finding {index + 1}?")

    def apply():
        choice = staged_answer(answer)
        if choice is None:
            return
        if choice[0] == "new":
            review.new_character(index, choice[1], choice[2])
        else:
            review.set_speaker(index, choice[1] if choice[0] == "assign" else [])
    return Run(apply)


def new(review, index):
    """A character the cast lacks speaks this finding."""
    answer = yield NewCharacter()
    return Run(lambda: review.new_character(index, answer["name"], answer["description"]))


def direction(review, index):
    from .attribution_edits import direction_question
    text = yield direction_question(review.staged(index)["delivery"]["direction"], where=f"Finding {index + 1}",
                                    note="saved with the review (W)")
    return Run(lambda: review.set_direction(index, text))


def save(review, index):
    count = changes(review)
    if not count:
        return Refused("Nothing to save yet: accept or edit a finding first, or Q to quit.")
    counts = review.counts()
    message = (f"Save {count} change(s)? {counts['leave'] + counts['undecided']} finding(s) stay as saved."
               + (f" {len(review.new_names())} new character(s) join the cast." if counts["new"] else ""))
    yield Confirm(message, title="Save these decisions?", yes="Save")
    return Done(value="save")


def quit_review(review, index):
    count = changes(review)
    if not count:
        return Done(value="leave")
    choice = yield unsaved_choice(f"{count} decision(s) here are not saved; discarding them leaves the book as it is.")
    if choice == "stay":
        return Done()
    return Done(value="save" if choice == "save" else "leave")


FLOWS = registry(
    FlowSpec("accept", "Accept", accept, keys="a,enter", help="Take the verifier's proposal"),
    FlowSpec("leave", "Leave", leave, keys="l", help="Keep the finding as saved"),
    FlowSpec("speaker", "Speaker…", speaker, keys="s", help="Another speaker, several together, or unresolved"),
    FlowSpec("new", "New character…", new, keys="n", help="A character the cast lacks speaks it"),
    FlowSpec("direction", "Direction…", direction, keys="d", help="How the line is said"),
    FlowSpec("review_flag", "Review flag", review_flag, keys="v", help="Turn the review flag on or off"),
    FlowSpec("undo", "Undo", undo, keys="u", help="Back to undecided"),
    FlowSpec("accept_rest", "Accept the rest", accept_rest, keys="y", help="Accept every undecided finding"),
    FlowSpec("save", "Save", save, keys="w", scope="book", help="Save every decision and leave"),
    FlowSpec("quit", "Quit", quit_review, keys="q,escape", scope="book", help="Leave the review"),
)
# Decisions that move on to the next finding once made.
ADVANCE = frozenset({"accept", "leave"})
