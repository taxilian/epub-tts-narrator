"""Every action of the accent review, written once as a flow (``ui_flows``) over ``accent_review.AccentController``.

The full-screen review (``accent_tui.AccentScreen``, alone as ``accents BOOK`` or as the cast's
accent view) and the web page both run these. A flow is called as ``flow(controller, target)``:
``target`` is ``{"voice_id", "group"}`` (each may be None): the highlighted character (in the
members list) and the highlighted group (a key of ``accent_review.group_rows``). It asks first and
acts last; the words are the review's own.

A ``Run``'s work raises ``ValueError`` (or ``OSError`` when saving) with words to show when the
change was refused; the controller has logged them already. A work that saves the plan returns
``Done(value="saved")``. ``leave`` (leaving unsaved work) ends with ``Done(value="leave")`` when
nothing is unsaved, ``Done(value="discard")``, a ``Run`` saving it (``"saved"``), or ``Cancelled``
to stay.

Screens a flow opens (``Open(what, args)``):

``accent_picker`` (a, and m to a new group)
    args ``{"title", "current", "used", "own_origin"}`` (``used``: ``planner.used_by()``; rows from
    ``accent_review.accent_options``); answer: an ``accent_catalog.ACCENTS`` name, or ``{"own": text}``
    to type an accent of one's own starting from ``text`` (what was typed in the filter), or None.
"""

from __future__ import annotations

from epub_tts_narrator.ui_flows import (Cancelled, Choice, Confirm, Done, FlowSpec, Open, Refused, Run, Text, act,
                                        registry, unsaved_choice)

from . import accent_catalog as catalog
from .accent_review import KEPT, NOTES_GUIDANCE, UNASSIGNED, shown

NEW_GROUP = "new"     # the move menu's "A new group…"
NO_ACCENT = "none"    # the move menu's "No accent"

INSTRUCTION_EXAMPLES = ("e.g. \"the imperial court should sound Italian\", \"Marn is from the north, keep him with "
                        "his uncle\", \"no upper-class English\".")


def _typed_goes(planner):
    """What becomes of instructions typed for a plan."""
    return ("What you type is saved with the plan, for later books too." if planner.legacy
            else "What you type shapes this plan only.")


def assignment_limit():
    from .accent_assignment import MAX_NOTES
    return MAX_NOTES


def unsaved_summary(planner):
    """What leaving an unsaved plan loses."""
    return (f"The accent plan has unsaved changes: {planner.changed()} voice(s) change accent "
            "(their lines render again on the next render of this book).")


def _busy(controller):
    return "Wait for the model to finish" if controller.busy() else None


def _group_index(target):
    key = (target or {}).get("group")
    if key is None or key == UNASSIGNED:
        raise ValueError("Highlight a group first")
    if str(key).startswith(KEPT):
        raise ValueError("This accent was decided elsewhere; move a character (m) to change theirs")
    return int(key)


def _edit(controller, action, *args):
    """Work making one edit; the controller logs a refusal, and the work raises it to be shown."""
    def run():
        error = controller.edit(action, *args)
        if error:
            raise ValueError(error)
    return run


def _save(controller):
    def run():
        try:
            controller.save()
        except (ValueError, OSError) as error:
            controller.log(f"Could not save: {error}", "error")
            raise
        return Done(value="saved")
    return run


def _check_accent(planner):
    def check(text):
        from .accent_assignment import accent_cue
        accent_cue(catalog.canonical(text), planner.terms)
    return check


def _pick_accent(planner, title, current, *, own_origin=None):
    """The accent list first; its last row (or a filter matching nothing listed) types one instead."""
    picked = yield Open("accent_picker", {"title": title, "current": current, "used": planner.used_by(),
                                          "own_origin": own_origin}, title=title)
    if picked is None:
        return None
    if not isinstance(picked, dict):
        return picked
    return (yield Text(title, picked.get("own") or "", single_line=True, validate=_check_accent(planner),
                       help="An accent in one or two words, optionally after a strength word (light, broad, heavy). "
                            "Enter saves · Escape cancels"))


# Asking the model ---------------------------------------------------------------------------------


def instruct(controller, target=None):
    if (why := _busy(controller)):
        return Refused(why)
    planner = controller.planner
    existing = planner.existing()
    blank = ("Leave it blank to place characters without an accent and apply "
             + (existing if existing else "what the plan already says") + ". ")
    text = yield Text("What should change? (optional)", "", send="Ask the model",
                      help=f"{blank}{INSTRUCTION_EXAMPLES} {_typed_goes(planner)} The model revises the whole plan. "
                           "Ctrl+S sends · Escape cancels")
    if not text.strip() and not planner.groups:
        return Run(lambda: controller.propose())   # nothing to revise yet: a first plan
    return Run(lambda: controller.revise(text))


def first_plan(controller, target=None):
    """No saved plan yet: optional instructions, then the model's plan (Escape asks for nothing)."""
    planner = controller.planner
    existing = planner.existing()
    blank = (f"Leave it blank to use what you already have: {existing}. Type only what is new for this plan, "
             if existing else "Leave it blank to let the model decide from the book. Or type instructions, ")
    text = yield Text("Instructions for the accent plan (optional)", "", send="Ask for the plan",
                      help=f"{blank}{INSTRUCTION_EXAMPLES} {_typed_goes(planner)} "
                           "Ctrl+S asks for the plan · Escape cancels")
    return Run(lambda: controller.propose(text.strip() or None))


def propose(controller, target=None):
    if (why := _busy(controller)):
        return Refused(why)
    yield Confirm("Ask the model for a fresh plan? The current plan and your edits are replaced.")
    return (yield from first_plan(controller, target))


# Editing the plan by hand -------------------------------------------------------------------------


def _field(controller, target, field):
    if (why := _busy(controller)):
        return Refused(why)
    try:
        index = _group_index(target)
    except ValueError as error:
        return Refused(str(error))
    planner = controller.planner
    group = planner.groups[index]
    if field == "accent":
        text = yield from _pick_accent(planner, f"Accent for {group['origin']}", group["accent"],
                                       own_origin=group["origin"])
        if text is None:
            return Cancelled()
        return Run(_edit(controller, planner.set_accent, index, text))
    action = {"origin": planner.set_origin, "why": planner.set_why}[field]
    text = yield Text({"origin": "Origin", "why": "Why this accent fits"}[field], group[field] or "",
                      single_line=field != "why")
    return Run(_edit(controller, action, index, text))


def accent(controller, target=None):
    return (yield from _field(controller, target, "accent"))


def origin(controller, target=None):
    return (yield from _field(controller, target, "origin"))


def why(controller, target=None):
    return (yield from _field(controller, target, "why"))


def move(controller, target=None):
    if (why_not := _busy(controller)):
        return Refused(why_not)
    planner = controller.planner
    voice_id = (target or {}).get("voice_id")
    if voice_id is None:
        voice_id = yield Choice("Move which character?", [(v, planner.label(v)) for v in planner.entries])
    options = [(index, f"{shown(group['accent'])} — {group['origin']}") for index, group in enumerate(planner.groups)]
    options += [(NEW_GROUP, "A new group…"), (NO_ACCENT, "No accent")]
    destination = yield Choice(f"Move {planner.label(voice_id)} to", options)
    if destination == NO_ACCENT:
        return Run(_edit(controller, planner.move, voice_id, None))
    if destination != NEW_GROUP:
        return Run(_edit(controller, planner.move, voice_id, destination))
    new_origin = yield Text("New group's origin", "", single_line=True)
    if not new_origin:
        return Cancelled()
    text = yield from _pick_accent(planner, f"Accent for {new_origin}", "", own_origin=new_origin)
    if not text:
        return Cancelled()
    return Run(_edit(controller, planner.move, voice_id, (new_origin, text)))


def guidance(controller, target=None):
    if (why_not := _busy(controller)):
        return Refused(why_not)
    planner = controller.planner
    if not planner.legacy:
        return Done(NOTES_GUIDANCE)
    limit = assignment_limit()

    def check(text):
        if len(text.strip()) > limit:
            raise ValueError(f"At most {limit} characters; this has {len(text.strip())}")
    text = yield Text(f"Accent guidance (at most {limit} characters; later books inherit it)", planner.guidance(),
                      help="Your notes and instructions so far, one per line. Remove what no longer applies or "
                           "repeats. Ctrl+S keeps the edit · Escape cancels", validate=check)
    edit = _edit(controller, planner.set_guidance, text)

    def run():
        edit()
        if planner.dirty:
            controller.log(f"Guidance changed: {act('s', 'accents')} saves it with the plan; the next "
                           f"{act('i', 'accents')} or {act('n', 'accents')} request uses it.")
    return Run(run)


# Saving and leaving -------------------------------------------------------------------------------


def save(controller, target=None):
    if (why_not := _busy(controller)):
        return Refused(why_not)
    planner = controller.planner
    if not planner.groups:
        return Refused("There is no plan to save yet")
    yield Confirm(f"Save accents for {len(planner.pending)} voice(s)? {planner.changed()} voice(s) change "
                  "accent, and their lines render again on the next render of this book.", title="Save accents")
    return Run(_save(controller))


def leave(controller, target=None, *, leave="quit", quiet=False):
    """Leaving the plan: asked save/discard/stay when it has unsaved changes (or a model request runs).

    ``leave``: what happens next ("quit", "close the accents", "show the cast"); ``quiet``: leave without
    asking when nothing could be saved now (a model request runs, or there is no plan)."""
    planner = controller.planner
    if controller.busy():
        if quiet:
            return Done(value="leave")
        # Its answer would change the plan: nothing can be saved until it is back.
        summary, can_save = "A model request for the accent plan is still running.", False
    elif planner.dirty:
        if quiet and not planner.groups:
            return Done(value="leave")
        summary, can_save = unsaved_summary(planner), bool(planner.groups)
    else:
        return Done(value="leave")
    choice = yield unsaved_choice(summary, leave=leave, can_save=can_save)
    if choice == "stay":
        return Cancelled()
    if choice == "discard":
        return Done(value="discard")
    return Run(_save(controller))


def discard(controller, target=None):
    """Drop the unsaved changes and stay; the view then reads the saved plan again."""
    yield Confirm(unsaved_summary(controller.planner) + " Discard the changes? The saved accents stay.",
                  title="Discard the changes", yes="Discard", danger=True)
    return Done(value="discard")


def _idle(controller, target=None):
    return not controller.busy()


def _a_group(controller, target=None):
    return not controller.busy() and (not target or (target.get("group") not in (None, UNASSIGNED)
                                                     and not str(target["group"]).startswith(KEPT)))


FLOWS = registry(
    FlowSpec("instruct", "Instruct", instruct, button="Say what to change", scope="plan", keys="i",
             help="Type what to change; the model revises the whole plan", available=_idle),
    FlowSpec("accent", "Accent", accent, button="Change the accent", scope="group", keys="a", help="Change the highlighted group's accent",
             available=_a_group),
    FlowSpec("origin", "Origin", origin, button="Rename the origin", scope="group", keys="o", help="Rename the highlighted group's origin",
             available=_a_group),
    FlowSpec("why", "Why", why, button="Edit the reason", scope="group", keys="w", help="Edit the reason for the highlighted group's accent",
             available=_a_group),
    FlowSpec("move", "Move", move, scope="voice", keys="m", help="Move a character to another group or a new one",
             available=_idle),
    FlowSpec("propose", "New plan", propose, button="Ask for a new plan", scope="plan", keys="n", show=False,
             help="Ask the model for a fresh plan", available=_idle),
    FlowSpec("first_plan", "First plan", first_plan, button="Plan the accents", scope="plan", show=False, menu=False,
             help="Ask the model for a first plan, with optional instructions", available=_idle),
    FlowSpec("guidance", "Guidance", guidance, scope="plan", keys="e", show=False,
             help="Edit the accent guidance saved with the plan (later books in the series inherit it)",
             available=_idle),
    FlowSpec("save", "Save", save, scope="plan", keys="s", help="Save the accents, groups and reasons",
             available=lambda controller, target=None: not controller.busy() and bool(controller.planner.groups)),
    FlowSpec("discard", "Discard", discard, button="Discard the changes", scope="plan", show=False, menu=False,
             help="Drop the unsaved changes and show the saved plan again",
             available=lambda controller, target=None: not controller.busy() and controller.planner.dirty),
    FlowSpec("leave", "Leave", leave, scope="plan", show=False, menu=False,
             help="Leave the plan: save, discard or stay when it has unsaved changes"),
)
