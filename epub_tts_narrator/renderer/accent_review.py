"""Reviewing a book's accent plan before it is saved, independent of any terminal library.

``AccentPlanner`` holds one book's proposed plan: groups of characters by
origin, each with an accent and the model's reason. A person can change a
group's accent, origin or reason, move a character to another group (or a
new one), ask the model for a fresh plan, or type instructions that the
model uses to revise the current plan. Nothing is saved until ``save``.

Every character that speaks is listed. Characters whose accent was decided
elsewhere (a cue chosen in casting, an accent in vocal traits a person set, or
an earlier book's assignment) are shown as kept groups the model works
around; moving one by hand makes it this book's own choice (``released``).

``AccentController`` runs the planner's model calls as background jobs on
one serial ``JobQueue`` for the full-screen screen (``accent_tui.py``); the
line command (``accent_assignment.run_accents_command``) calls the planner
directly.
"""

from __future__ import annotations

from copy import deepcopy
import sys
import time
import uuid

from epub_tts_narrator.tui_jobs import LoggedJobs
from epub_tts_narrator.ui_flows import act

from . import accent_assignment as assignment
from . import accent_catalog as catalog


def _joined(*notes):
    """Guidance notes joined one per line, each kept whole and once."""
    return "\n".join(dict.fromkeys(note for note in notes if note))


NOTES_GUIDANCE = ("This book's accent guidance is its voices series notes: epub-tts-narrator notes BOOK lists and "
                  "changes them (instructions typed here shape this plan only)")


def _too_long(what):
    return (f"{what} would make the accent guidance longer than {assignment.MAX_NOTES} characters, and it is never "
            "cut: shorten the saved guidance first (e in the full-screen accent review edits it)")


class AccentPlanner:
    """One book's accent plan under review."""

    def __init__(self, bundle, config, config_path, *, instructions=None, keep=False, resume=None,
                 progress=print, requests=None):
        from .book_context import resolve_book_config, voice_store
        from .speech_traits import _book_terms, accent_cues
        self.bundle = bundle
        self.config = resolve_book_config(bundle, config)
        self.config_path = config_path
        self.progress = progress
        instructions = (instructions or "").strip() or None   # blank: only what is already saved guides the plan
        if instructions is not None and len(instructions) > assignment.MAX_NOTES:
            raise ValueError(f"--instructions must contain at most {assignment.MAX_NOTES} characters")
        # The saved guidance (this book's, else the nearest earlier book's) until it is moved into series notes
        # (``legacy``); the ``voices`` series notes in effect guide every request either way.
        self.saved_notes, self.series_text, self.legacy = assignment.guidance_parts(bundle, self.config)
        self.explicit_guidance = instructions
        # Instructions join the saved guidance, never replace it.
        self.base_notes = _joined(self.saved_notes, instructions) if instructions is not None else self.saved_notes
        if self.legacy and len(self.base_notes) > assignment.MAX_NOTES:
            raise ValueError(_too_long("--instructions"))
        from .character_notes import character_notes, stale_assignments
        self.known = character_notes(bundle, self.config)  # what a person noted about characters
        from .voice_clones import with_clones  # a voice a person cloned takes its base voice's accent
        self.entries = assignment.voice_entries(with_clones(bundle, self.config),
                                                assignment.parent_bundles(self.config), self.known)
        self.fixed = assignment._fixed(bundle, self.config, self.entries, own_only=True)
        self.pending = [voice_id for voice_id in self.entries if voice_id not in self.fixed]
        # Characters whose notes changed since their accent was assigned: undecided until this plan is saved.
        stale = stale_assignments(bundle, self.config)
        self.notes_changed = [voice_id for voice_id in self.pending if voice_id in stale]
        self.locked = self._locked()  # decided elsewhere: {voice_id: {"accent", "source", "origin"}}
        self.released = {}  # kept characters moved by hand: {voice_id: source}
        self.keep = {}
        if keep:
            own = assignment.assigned_accents(bundle, self.config, own=True)
            self.keep = {voice_id: own[voice_id] for voice_id in self.pending if own.get(voice_id)}
        self.origins = assignment.series_origins(bundle, self.config, own=False)
        self.series = {}  # {origin key: accent}, nearest book first; any wording of an origin names it
        self.series_words = {}  # {origin key: the series' own words for it}
        for item in self.origins:
            self.series.setdefault(assignment._origin_key(item["origin"]), item["accent"])
            self.series_words.setdefault(assignment._origin_key(item["origin"]), item["origin"])
        self.terms = _book_terms(bundle)
        self.clues = assignment.voice_clues(bundle, self.config, store=voice_store(bundle, self.config))
        self.before = accent_cues(bundle, self.config)
        self.groups = []
        self.from_saved = False  # the plan on screen is the saved one, not a new proposal
        self.revisions = []  # instructions given while reviewing, in order
        self.dirty = False
        self.saved = False
        self._requests = requests
        self.run_id = resume
        self._resume = resume

    def _locked(self):
        from .speech_traits import accent_decisions
        decisions = accent_decisions(self.bundle, self.config, earlier_only=True, origins=True)
        return {voice_id: {"accent": accent or "", "source": decisions[voice_id]["source"],
                           "origin": decisions[voice_id]["origin"]}
                for voice_id, accent in self.fixed.items()}

    # The saved plan ---------------------------------------------------------

    def load_saved(self):
        """Open this book's saved plan for editing, without asking the model. False when there is none.

        Characters added since it was saved are left without an accent (``unassigned``).
        A book saved before groups were recorded shows one group per accent.
        """
        # Accents whose notes changed since are shown in their groups (``notes_changed``) for review.
        own = assignment.assigned_accents(self.bundle, self.config, own=True, current=False)
        accents = {voice_id: own[voice_id] for voice_id in self.pending if own.get(voice_id)}
        if not accents:
            return False
        groups, placed = [], set()
        for group in assignment.read_groups(self.bundle["directory"], self.bundle["source"]["book"]["id"]):
            members = [voice_id for voice_id in group["voice_ids"]
                       if accents.get(voice_id, "").casefold() == group["accent"].casefold() and voice_id not in placed]
            if members:
                placed.update(members)
                groups.append({"origin": group["origin"], "accent": group["accent"], "why": group["why"],
                               "voice_ids": members, "names": [self.label(voice_id) for voice_id in members]})
        by_accent = {}
        for voice_id, accent in accents.items():
            if voice_id not in placed:
                by_accent.setdefault(accent, []).append(voice_id)
        for accent, members in by_accent.items():
            groups.append({"origin": "(origin not recorded)", "accent": accent, "why": "", "voice_ids": members,
                           "names": [self.label(voice_id) for voice_id in members]})
        self.groups = groups
        self.from_saved = True
        self.dirty = False
        if self.explicit_guidance is not None:
            # On a saved plan, --instructions are a revision of it, kept with the book's earlier guidance.
            self.explicit_guidance = None
            self.base_notes = self.saved_notes
        return True

    # Model requests ---------------------------------------------------------

    def requests(self):
        if self._requests is None:
            from ..command_support import is_run_id
            root = assignment._book_cache(self.bundle, self.config_path) / "accent-assignment"
            if self._resume is None:
                self.run_id = uuid.uuid4().hex
                (root / self.run_id).mkdir(parents=True, exist_ok=False)
                self.progress(f"Fresh accent run: {self.run_id} (finish an interrupted run with --resume {self.run_id})")
            elif not is_run_id(self._resume) or not (root / self._resume).is_dir():
                raise ValueError("--resume must be an accent run ID printed by an earlier invocation for this book")
            self._requests = assignment._requests(self.bundle, self.config_path, root / self.run_id,
                                                  progress=self.progress)
            if self._requests is None:
                raise ValueError("Set provider.model in the TOML configuration to assign accents")
        return self._requests

    def _notes(self):
        """The guidance this plan saves: the base guidance and every instruction given while reviewing, whole."""
        return _joined(self.base_notes, *self.revisions)

    def request_notes(self):
        """What guides this plan's requests: the voices series notes, then the guidance and instructions."""
        return _joined(self.series_text, self.base_notes)

    def existing(self):
        """What a plan follows when a person adds nothing, in words; "" when there is nothing yet."""
        decided = len(self.series)
        parts = [*(["your saved accent guidance"] if self._notes() else []),
                 *(["your notes on voices"] if self.series_text else []),
                 *([f"the accents earlier books of the series settled ({decided} origin{'' if decided == 1 else 's'})"]
                   if decided else []),
                 *(["what you noted about characters"] if any(self.known.get(v) for v in self.pending) else [])]
        return " and ".join(filter(None, [", ".join(parts[:-1]), *parts[-1:]]))

    def guidance(self):
        """The accent guidance this plan would save."""
        if not self.legacy:
            raise ValueError(NOTES_GUIDANCE)
        return self._notes()

    def set_guidance(self, text):
        """Replace the guidance this plan saves (and later requests use) with a person's edit of it."""
        if not self.legacy:
            raise ValueError(NOTES_GUIDANCE)
        text = str(text).strip()
        if len(text) > assignment.MAX_NOTES:
            raise ValueError(f"The accent guidance must be at most {assignment.MAX_NOTES} characters; it has {len(text)}")
        if text == self._notes():
            return
        self.base_notes = self.explicit_guidance = text
        self.revisions = []
        self.dirty = True

    def _ask(self, revise=None):
        if not self.pending:
            raise ValueError("Every character's accent was decided elsewhere; move one (m) to give it an accent here")
        result = assignment.request_assignment(
            self.bundle, self.requests(), self.pending,
            {voice_id: kept["accent"] for voice_id, kept in self.locked.items() if kept["accent"]},
            notes=self.request_notes(), terms=self.terms, clues=self.clues, entries=self.entries,
            origins=self.origins, keep=self.keep, revise=revise, known=self.known)
        if assignment.asked_more_line(result):
            self.progress(assignment.asked_more_line(result))
        return result

    def propose(self, instructions=None):
        """Ask for a fresh plan (the current one is replaced), optionally with a person's ``instructions``.

        Instructions join the book's saved guidance for this plan and, once it
        is saved, for later assignments (``save``)."""
        instructions = " ".join(str(instructions or "").split())
        if instructions:
            notes = _joined(self.base_notes, instructions)
            if self.legacy and len(notes) > assignment.MAX_NOTES:
                raise ValueError(_too_long("These instructions"))
            self.base_notes = self.explicit_guidance = notes
        self._take(self._ask())
        return self.groups

    def revise(self, instructions=""):
        """Ask the model to change the current plan as ``instructions`` say.

        Blank asks for nothing new: characters without an accent are placed and the plan is brought in line
        with what is already decided and noted (``existing``); nothing is added to the saved guidance."""
        instructions = " ".join(str(instructions or "").split())
        if not instructions:
            from .accent_prompts import APPLY_EXISTING
            self._take(self._ask(revise=(deepcopy(self.groups), APPLY_EXISTING)))
            return self.groups
        if self.legacy and len(_joined(self._notes(), instructions)) > assignment.MAX_NOTES:
            raise ValueError(_too_long("These instructions"))
        result = self._ask(revise=(deepcopy(self.groups), instructions))
        self.revisions.append(instructions)
        self._take(result)
        return self.groups

    def _take(self, result):
        self.groups = [dict(group, voice_ids=list(group["voice_ids"]), names=list(group["names"]))
                       for group in result["groups"]]
        self.from_saved = False
        self.dirty = True

    # Reading ----------------------------------------------------------------

    def label(self, voice_id):
        return self.entries[voice_id]["label"]

    def about(self, voice_id):
        """What the screen says about a character: a person's notes first, then the book's summary."""
        from .character_notes import summary
        parts = []
        if voice_id in self.notes_changed:
            parts.append("your notes changed since this accent was assigned")
        if self.known.get(voice_id):
            parts.append("your notes: " + summary(self.known[voice_id]))
        parts.append(self.entries[voice_id]["about"])
        return " · ".join(part for part in parts if part)

    def accents(self):
        return {voice_id: group["accent"] for group in self.groups for voice_id in group["voice_ids"]}

    KEPT_SOURCES = {"chosen": "chosen in casting", "traits": "from vocal traits you set",
                    "inherited": "from an earlier book"}

    def _carried_into(self, kept):
        """The index of this plan's group an earlier book's character belongs to (same origin and accent), or None."""
        if kept["source"] != "inherited" or not kept["origin"]:
            return None
        key = assignment._origin_key(kept["origin"])
        return next((index for index, group in enumerate(self.groups)
                     if assignment._origin_key(group["origin"]) == key
                     and group["accent"].casefold() == kept["accent"].casefold()), None)

    def carried(self, index):
        """Earlier books' characters shown in this plan's group ``index``: same origin and accent, fixed there."""
        return [voice_id for voice_id, kept in self.locked.items() if self._carried_into(kept) == index]

    def kept_groups(self):
        """Characters decided elsewhere, grouped by where and what: [{"origin", "accent", "source", "voice_ids"}].

        An earlier book's characters whose origin and accent a group of this plan has are
        shown in that group instead (``carried``), so one origin is one row.
        """
        groups = {}
        for voice_id, kept in self.locked.items():
            if self._carried_into(kept) is not None:
                continue
            origin = kept["origin"] or self.KEPT_SOURCES[kept["source"]]
            key = (kept["source"], kept["accent"].casefold(), origin.casefold())
            groups.setdefault(key, {"origin": origin, "accent": kept["accent"], "source": kept["source"],
                                    "voice_ids": []})["voice_ids"].append(voice_id)
        return list(groups.values())

    def unassigned(self):
        placed = self.accents()
        return [voice_id for voice_id in self.pending if voice_id not in placed]

    def changed(self):
        accents = self.accents()
        return sum(1 for voice_id in self.pending if accents.get(voice_id, "") != self.before.get(voice_id, ""))

    def continues_series(self, group):
        return assignment._origin_key(group["origin"]) in self.series

    def _all_groups(self):
        """(key, group) for every group shown: this plan's by index, kept ones as "kept:N"."""
        return [*((str(index), group) for index, group in enumerate(self.groups)),
                *((f"kept:{index}", group) for index, group in enumerate(self.kept_groups()) if group["accent"])]

    def neighbours(self, key):
        """Other groups whose accent is the same as, or close to, group ``key``'s: [(relation, group)], "same" first.

        Two origins with one accent sound alike; close accents (one family of
        ``accent_catalog``, or linked there) sound related but still distinct.
        """
        shown = dict(self._all_groups())
        accent = shown[key]["accent"] if key in shown else ""
        origin = assignment._origin_key(shown[key]["origin"]) if key in shown else None
        # Another row of the same origin is the same people's accent, never a clash.
        found = [(catalog.relation(accent, group["accent"]), group) for other, group in shown.items()
                 if other != key and accent and assignment._origin_key(group["origin"]) != origin]
        return sorted(((relation, group) for relation, group in found if relation),
                      key=lambda item: item[0] != "same")

    def used_by(self):
        """{catalog accent name or bare accent (case-folded): [origin, ...]} for every group shown."""
        used = {}
        for _, group in self._all_groups():
            name = catalog.listed(group["accent"]) or catalog.split(group["accent"])[1]
            used.setdefault(name.casefold(), []).append(group["origin"])
        return used

    # Editing ----------------------------------------------------------------

    def _group(self, index):
        if not 0 <= index < len(self.groups):
            raise ValueError("Choose a group first")
        return self.groups[index]

    def _check_series(self, origin, accent):
        """``origin`` in the series' own words when an earlier book decided it (its accent must be kept)."""
        key = assignment._origin_key(origin)
        series = self.series.get(key)
        if series and series.casefold() != accent.casefold():
            raise ValueError(f"{origin!r} already has the {series} in this series; rename the origin to give it "
                             "a different accent")
        return self.series_words.get(key, origin) if series else origin

    def set_accent(self, index, accent):
        group = self._group(index)
        cue = assignment.accent_cue(catalog.canonical(accent), self.terms)
        self._check_series(group["origin"], cue)
        group["accent"] = cue
        self.dirty = True
        return cue

    def set_origin(self, index, origin):
        group = self._group(index)
        origin = " ".join(str(origin).split())[:assignment.MAX_ORIGIN]
        if not origin:
            raise ValueError("An origin needs a few words")
        group["origin"] = self._check_series(origin, group["accent"])
        self.dirty = True

    def set_why(self, index, why):
        self._group(index)["why"] = " ".join(str(why).split())[:assignment.MAX_WHY]
        self.dirty = True

    def move(self, voice_id, target):
        """Move one character to group ``target`` (an index), a new group given as (origin, accent), or None (no accent).

        A kept character (decided elsewhere) becomes this book's own choice.
        """
        if voice_id not in self.pending and voice_id not in self.locked:
            raise ValueError("That character has no lines in this book")
        if voice_id in self.locked:
            from .speech_traits import earlier_book
            earlier = earlier_book(self.bundle, self.config, voice_id)
            if earlier is not None:
                # Its accent is that book's: never this book's own choice.
                raise ValueError(f"{self.label(voice_id)} is from {earlier['title']}, so the accent is that book's: "
                                 f"change it in {earlier['title']}, or with A in the cast screen, which saves it there")
        if target is None:
            destination = None
        elif isinstance(target, tuple):
            origin, accent = target
            origin = " ".join(str(origin).split())[:assignment.MAX_ORIGIN]
            if not origin:
                raise ValueError("A new group needs an origin")
            cue = assignment.accent_cue(catalog.canonical(accent), self.terms)
            origin = self._check_series(origin, cue)
            destination = {"origin": origin, "accent": cue, "why": "", "voice_ids": [], "names": []}
        else:
            destination = self._group(target)
        if voice_id in self.locked:
            self.released[voice_id] = self.locked.pop(voice_id)["source"]
            self.pending.append(voice_id)
        for group in self.groups:
            if voice_id in group["voice_ids"]:
                position = group["voice_ids"].index(voice_id)
                del group["voice_ids"][position], group["names"][position]
        if isinstance(target, tuple):
            self.groups.append(destination)
        if destination is not None:
            destination["voice_ids"].append(voice_id)
            destination["names"].append(self.label(voice_id))
        self.groups = [group for group in self.groups if group["voice_ids"]]
        self.dirty = True

    # Saving -----------------------------------------------------------------

    def save(self):
        accents = self.accents()
        assignment.save_assignments(self.bundle, self.config,
                                    {voice_id: accents.get(voice_id, "") for voice_id in self.pending}, replace=True)
        assignment.save_groups(self.bundle, self.groups, replace=True)
        from .speech_traits import save_accent
        for voice_id, source in self.released.items():
            if source != "inherited":
                # A cue chosen in casting (or traits naming an accent) outranks assignments: the move replaces it.
                save_accent(self.bundle, self.config, voice_id, accents.get(voice_id, ""))
        if self.legacy and (self.explicit_guidance is not None or self.revisions):
            # Instructions given here shape later assignments too (new characters, later books). Once the
            # guidance is moved into series notes, a lasting instruction is written as a voices note instead.
            assignment.save_guidance(self.bundle, self._notes())
        self.dirty = False
        self.saved = True
        return len(self.pending)


class AccentController(LoggedJobs):
    """The accent screen's state: the planner plus a log and background model jobs."""

    def __init__(self, planner, *, jobs=None, on_change=None, clock=time.monotonic, describe_error=None):
        self.planner = planner
        if describe_error is None:
            from .diagnostics import configured_secrets, safe_error_text
            secrets = configured_secrets(planner.config or {})
            describe_error = lambda error: safe_error_text(error, secrets=secrets)  # noqa: E731
        self._start_log(jobs=jobs, on_change=on_change, clock=clock, describe_error=describe_error)
        planner.progress = lambda message: self.log(str(message))

    def propose(self, instructions=None):
        return self.jobs.submit("Ask for an accent plan", lambda: self._propose(instructions))

    def _propose(self, instructions=None):
        self.planner.propose(instructions)
        self.log(f"Plan: {len(self.planner.groups)} group(s), {self.planner.changed()} voice(s) would change accent.")
        self._on_change()

    def revise(self, instructions=""):
        words = " ".join(instructions.split())[:60]
        return self.jobs.submit(f"Revise the plan: {words}" if words else "Apply the existing instructions to the plan",
                                lambda: self._revise(instructions))

    def _revise(self, instructions):
        self.planner.revise(instructions)
        self.log(f"Revised: {len(self.planner.groups)} group(s), {self.planner.changed()} voice(s) would change "
                 "accent.")
        self._on_change()

    def edit(self, action, *args):
        """Apply one edit now; returns an error message, or None."""
        try:
            action(*args)
        except ValueError as error:
            self.log(str(error), "error")
            return str(error)
        self._on_change()
        return None

    def save(self):
        typed = self.planner.explicit_guidance is not None or self.planner.revisions
        count = self.planner.save()
        self.log(f"Saved accents for {count} voice(s) and the plan's groups and reasons.")
        if typed and not self.planner.legacy:
            self.log("Instructions typed here shaped this plan only; to keep one for later plans and books, add it "
                     "as a voices note (epub-tts-narrator notes BOOK).")
        self._on_change()
        return count

    def close(self):
        self.jobs.close()



# What the accent review shows, as words with tones (any front end draws them) ------------------------
#
# A piece is ``(text, tone)``; ``tone`` is "" or space-separated words from "warn" (yellow: another group has
# this accent), "dim", "bold", "good" (green), "underline", "italic". ``accent_tui`` draws them with Rich.

UNASSIGNED = "unassigned"   # the groups table's row of characters the plan leaves out
KEPT = "kept:"              # a kept group's row key: "kept:N" (decided elsewhere)
TYPE_OWN = "type-own"       # the accent picker's last row: type an accent of your own


def opening(controller, instructions=None):
    """What opening the plan does, in every front end: with no saved plan, the model is asked (with
    ``instructions``) or, without them, the flow to run first is returned ("first_plan": instructions are
    asked for); a saved plan is revised with ``instructions``, or shown as it is. Returns the flow or None."""
    planner = controller.planner
    if not planner.groups and planner.pending:
        if instructions:
            controller.propose()
            return None
        return "first_plan"
    if instructions:
        controller.revise(instructions)
    else:
        controller.log("This is the saved plan; nothing is asked of the model until you choose "
                       f"{act('i', 'accents')} or {act('n', 'accents')}.")
    return None


def shown(accent):
    """An accent as the screen shows it: "broad Scottish", not "broad Scottish accent" on every row."""
    if accent and accent.casefold().endswith(" accent"):
        return accent[:-len(" accent")]
    return accent


def plan_status(controller):
    """The plan's one-line state (the screen's subtitle)."""
    planner = controller.planner
    status = f"{len(planner.groups)} group(s) · {planner.changed()} voice(s) would change"
    if controller.busy():
        status += " · asking the model…"
    elif (planner.saved or planner.from_saved) and not planner.dirty:
        status += " · saved"
    elif planner.dirty:
        status += " · not saved"
    return status


def close_accents(name, used, unused_tone=""):
    """Pieces naming an accent's close neighbours, the ones some group already uses marked with its origin."""
    pieces = []
    for position, other in enumerate(catalog.near(name)):
        if position:
            pieces.append((", ", unused_tone))
        origins = used.get(other.casefold())
        pieces.append((other + ("*" if catalog.ACCENTS[other]["rare"] else ""), "warn" if origins else unused_tone))
        if origins:
            pieces.append((f" ({', '.join(origins)})", "warn"))
    return pieces


def accent_cell(planner, key, group):
    """The accent, "warn" when another origin has the same one, with "≈" when another's is close."""
    relations = {relation for relation, _ in planner.neighbours(key)}
    pieces = [(shown(group["accent"]), "warn" if "same" in relations else "")]
    if "near" in relations:
        pieces.append((" ≈", "dim"))
    return pieces


def group_rows(planner):
    """The groups table: ``[(key, [accent pieces, origin pieces, count pieces])]``, keys ``str(index)``, then
    ``UNASSIGNED`` (characters left out, when any), then ``"kept:N"`` (decided elsewhere)."""
    rows = []
    for index, group in enumerate(planner.groups):
        origin = [(group["origin"], "")]
        if planner.continues_series(group):
            origin.append(("  (series)", "dim"))
        count = len(group["voice_ids"]) + len(planner.carried(index))
        rows.append((str(index), [accent_cell(planner, str(index), group), origin, [(str(count), "")]]))
    missing = planner.unassigned()
    if missing:
        rows.append((UNASSIGNED, [[("no accent", "warn")], [("left out of the plan", "")], [(str(len(missing)), "")]]))
    for index, group in enumerate(planner.kept_groups()):
        # Decided elsewhere; shown so every character can be found and moved.
        rows.append((f"{KEPT}{index}", [[(shown(group["accent"]) or "no accent", "dim")],
                                        [(f"{group['origin']} (kept)", "dim")], [(str(len(group["voice_ids"])), "")]]))
    return rows


def group_of(planner):
    """``{voice_id: its row's key in group_rows}`` for every character the plan shows."""
    found = {voice_id: str(index) for index, group in enumerate(planner.groups)
             for voice_id in [*group["voice_ids"], *planner.carried(index)]}
    found.update(dict.fromkeys(planner.unassigned(), UNASSIGNED))
    found.update({voice_id: f"{KEPT}{index}" for index, group in enumerate(planner.kept_groups())
                  for voice_id in group["voice_ids"]})
    return found


def _likeness(planner, key, group):
    """Which other groups sound the same or close, and the accents near this one to tell them apart."""
    neighbours = planner.neighbours(key)
    same = [other["origin"] for relation, other in neighbours if relation == "same"]
    near = [f"{shown(other['accent'])} ({other['origin']})" for relation, other in neighbours if relation == "near"]
    pieces = []
    if same:
        pieces += [("\nSame accent as: ", "bold warn"), (", ".join(same), "warn")]
    if near:
        pieces += [("\nClose to: ", "bold"), (", ".join(near), "")]
    name = catalog.listed(group["accent"])
    if name is not None:
        pieces.append((f"\nSimilar accents ({act('a', 'accents')} chooses): ", "bold"))
        used = {k: [o for o in v if o != group["origin"]] for k, v in planner.used_by().items()}
        pieces += close_accents(name, used)
    else:
        pieces.append((f"\nNot on the accent list ({act('a', 'accents')} chooses one)", "dim"))
    return pieces


def _lines(pieces):
    """Pieces split into lines at their newlines (joining the lines with newlines gives the pieces back)."""
    lines = [[]]
    for text, tone in pieces:
        parts = text.split("\n")
        for position, part in enumerate(parts):
            if position:
                lines.append([])
            if part:
                lines[-1].append((part, tone))
    return lines


def group_detail(controller, key):
    """What the screen says about group ``key`` (a ``group_rows`` key, or None):
    ``{"lines": [[(text, tone), ...], ...], "members": [(voice_id, label, about, tone)]}``."""
    planner = controller.planner
    if key is None:
        pieces = [("Waiting for the model's plan…" if controller.busy() else f"No plan yet; {act('n', 'accents')} asks for one.", "")]
        members = []
    elif key == UNASSIGNED:
        pieces = [("Left out of the plan\n", "bold"),
                  (f"These characters get no assigned accent. {act('m', 'accents')} places one, or {act('i', 'accents')} asks "
                   "the model.", "")]
        members = planner.unassigned()
    elif key.startswith(KEPT):
        group = planner.kept_groups()[int(key[len(KEPT):])]
        pieces = [(shown(group["accent"]) or "no accent", "bold"), (f" — {group['origin']}\n", ""),
                  (f"Decided elsewhere, so the model keeps it. {act('Tab to a character and m', 'accents')} gives them "
                   "another accent in this book (or none); saving makes it this book's choice.", "dim")]
        if group["accent"]:
            pieces += _likeness(planner, key, group)
        members = group["voice_ids"]
    else:
        group = planner.groups[int(key)]
        pieces = [(f"{shown(group['accent'])}", "bold"), (f" — {group['origin']}\n", "")]
        if planner.continues_series(group):
            pieces.append(("Continues this origin from an earlier book in the series.\n", "dim"))
        carried = planner.carried(int(key))
        if carried:
            pieces.append((f"{len(carried)} character(s) from earlier books keep this accent from there "
                           "(marked below).\n", "dim"))
        pieces += [("Why (w): " if act("w", "accents") == "w" else "Why: ", "bold"), (group.get("why") or "(no reason given)", "")]
        pieces += _likeness(planner, key, group)
        members = group["voice_ids"] + carried
    fixed = {voice_id for voice_id, kept in planner.locked.items() if kept["source"] == "inherited"}
    earlier = not (key or "").startswith(KEPT)
    return {"lines": _lines(pieces),
            "members": [(voice_id, planner.label(voice_id) + (" (earlier book)" if voice_id in fixed and earlier else ""),
                         planner.about(voice_id)[:160], "dim" if voice_id in fixed and earlier else "")
                        for voice_id in members]}


PICKER_HELP = ("Type to filter by accent, family or close accent · Enter chooses · Escape cancels\n"
               "Accents of one family sound related; yellow ones are already used (by the origin shown). "
               "* seldom heard in recordings: Drama 3 may blur it into its family.")


def accent_options(current, used, own_origin=None):
    """The accent picker's rows, in catalog order (a family's accents together), then typing one's own.

    Each is ``{"value", "family", "search", "current", "label_pieces", "grouped_pieces"}``: ``search`` is what a
    filter matches (name, family, close accents, the origins using it); ``label_pieces`` the row in a filtered
    list (with its family and close accents), ``grouped_pieces`` the row under its family's heading (only links
    to other families). ``used``: ``planner.used_by()``; ``own_origin``: the group being changed (its own use is
    not marked). The last row's value is ``TYPE_OWN``."""
    current = catalog.listed(current)
    used = {key: [origin for origin in value if origin != own_origin] for key, value in used.items()}
    rows = []
    for name, entry in catalog.ACCENTS.items():
        origins = used.get(name.casefold(), [])
        head = [(name + ("*" if entry["rare"] else ""), "bold warn" if origins else "bold")]
        if name == current:
            head.append(("  (current)", "good"))
        if origins:
            head.append((f"  used: {', '.join(origins)}", "warn"))
        grouped = [("  ", "")] + head
        links = [other for other in catalog.near(name) if catalog.ACCENTS[other]["family"] != entry["family"]]
        for position, other in enumerate(links):
            grouped.append(("  ≈ " if not position else ", ", "dim"))
            grouped.append((other, "warn" if used.get(other.casefold()) else "dim"))
        flat = head + [(f"  {entry['family']}", "dim")]
        close = close_accents(name, used, "dim")
        if close:
            flat += [("  ≈ ", "dim"), *close]
        rows.append({"value": name, "family": entry["family"], "current": name == current,
                     "search": " ".join([name, entry["family"], *catalog.near(name), *origins]),
                     "label_pieces": flat, "grouped_pieces": grouped})
    rows.append({"value": TYPE_OWN, "family": "", "current": False, "search": "",
                 "label_pieces": [("Type an accent of your own…", "italic")],
                 "grouped_pieces": [("Type an accent of your own…", "italic")]})
    return rows


def report(planner, write=print):
    """The plan as text lines: each group's accent, origin, members and reason."""
    for index, group in enumerate(planner.groups):
        series = " [as earlier in the series]" if planner.continues_series(group) else ""
        carried = [planner.label(voice_id) for voice_id in planner.carried(index)]
        write(f"  {group['accent']} ({group['origin']}){series}: {', '.join(group['names'])}"
              + (f"; from earlier books: {', '.join(carried)}" if carried else ""))
        if group.get("why"):
            write(f"      why: {group['why']}")
    missing = planner.unassigned()
    if missing:
        write(f"{len(missing)} voice(s) got no accent: " + ", ".join(planner.label(v) for v in missing[:8]))
    for group in planner.kept_groups():
        names = [planner.label(voice_id) for voice_id in group["voice_ids"]]
        write(f"  kept: {group['accent'] or 'no accent'} ({group['origin']}): {', '.join(names)}")
    write(f"{planner.changed()} voice(s) would change accent; their lines render again on the next render of "
          "this book.")


def ask_line(read=None, write=print, *, ask=None):
    """The line interface's choice: ("save"|"leave"|"new"|"revise", instructions).

    ``ask(prompt)`` (e.g. the cast line menu's input) reads one answer
    without its newline and raises ``EOFError`` at the end of input; without
    it, the prompt is printed and ``read`` (default ``sys.stdin.readline``)
    reads a line.
    """
    if ask is not None:
        def read_answer(prompt):
            return ask(prompt) + "\n"
    else:
        reader = read or sys.stdin.readline

        def read_answer(prompt):
            print(prompt, end="", flush=True)
            return reader()
    read = lambda: read_answer("What should change? (blank: apply the instructions you already have) ")  # noqa: E731
    while True:
        try:
            answer = read_answer("[A] save these accents / [I] type instructions for the model to revise them / "
                                 "[N] ask the model for a new plan / [L] leave the book unchanged: ")
        except KeyboardInterrupt:
            write("\nInterrupted; leaving the book unchanged.")
            return "leave", None
        except (EOFError, OSError):
            answer = ""
        if answer == "":
            write("\nInput ended; leaving the book unchanged.")
            return "leave", None
        answer = answer.strip()
        if answer.casefold() in {"a", "l", "q"}:
            return ("save" if answer.casefold() == "a" else "leave"), None
        if answer.casefold() == "n":
            return "new", None
        if answer.casefold() == "i" or answer.casefold().startswith("i "):
            text = answer[1:].strip()
            if not text:
                try:
                    text = read()
                except (KeyboardInterrupt, EOFError, OSError):
                    text = ""
                if not text:
                    continue  # no answer at all; a blank line is one
            return "revise", text.strip()
        write("Please enter A, I, N or L.")
