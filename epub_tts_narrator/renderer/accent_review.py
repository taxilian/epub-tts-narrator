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

from collections import deque
from copy import deepcopy
import sys
import time
import uuid

from epub_tts_narrator.tui_jobs import FAILED, RUNNING, JobQueue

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
        if instructions is not None and not 1 <= len(instructions) <= assignment.MAX_NOTES:
            raise ValueError(f"--instructions must contain from 1 to {assignment.MAX_NOTES} characters")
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
        _, self.fixed = assignment._fixed(bundle, self.config, self.entries, own_only=True)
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
        from .speech_traits import accent_overrides, speech_trait_overrides
        chosen = accent_overrides(self.bundle, self.config, include_cleared=True)
        traits = speech_trait_overrides(self.bundle, self.config)
        origins = {}
        for directory in self.config.get("_voice_parents", []):
            from .common import read_json, regular_file
            from pathlib import Path
            book_id = read_json(regular_file(Path(directory) / "manifest.json"))["book"]["id"]
            for group in assignment.read_groups(directory, book_id):
                for voice_id in group["voice_ids"]:
                    origins.setdefault(voice_id, group["origin"])
        locked = {}
        for voice_id, accent in self.fixed.items():
            source = "chosen" if voice_id in chosen else "traits" if traits.get(voice_id) else "inherited"
            locked[voice_id] = {"accent": accent or "", "source": source,
                                "origin": origins.get(voice_id, "") if source == "inherited" else ""}
        return locked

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

    def revise(self, instructions):
        """Ask the model to change the current plan as ``instructions`` say."""
        instructions = " ".join(str(instructions).split())
        if not instructions:
            raise ValueError("Type what to change")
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


class AccentController:
    """The accent screen's state: the planner plus a log and background model jobs."""

    def __init__(self, planner, *, jobs=None, on_change=None, clock=time.monotonic, describe_error=None):
        self.planner = planner
        self._on_change = on_change or (lambda: None)
        self._clock = clock
        self.messages = deque(maxlen=500)
        if describe_error is None:
            from .diagnostics import configured_secrets, safe_error_text
            secrets = configured_secrets(planner.config or {})
            describe_error = lambda error: safe_error_text(error, secrets=secrets)  # noqa: E731
        self.jobs = jobs or JobQueue(on_change=self._job_changed, describe_error=describe_error, clock=clock)
        planner.progress = lambda message: self.log(str(message))

    def log(self, text, severity="info"):
        self.messages.append((self._clock(), severity, str(text)))

    def busy(self):
        return any(job.active for job in self.jobs.jobs())

    def propose(self, instructions=None):
        return self.jobs.submit("Ask for an accent plan", lambda: self._propose(instructions))

    def _propose(self, instructions=None):
        self.planner.propose(instructions)
        self.log(f"Plan: {len(self.planner.groups)} group(s), {self.planner.changed()} voice(s) would change accent.")
        self._on_change()

    def revise(self, instructions):
        return self.jobs.submit("Revise the plan: " + " ".join(instructions.split())[:60],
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

    def _job_changed(self, job):
        if job.state == RUNNING:
            self.log("Started: " + job.label)
        elif job.state == FAILED:
            self.log(f"Failed: {job.label}: {job.error}", "error")
        elif job.state == "done":
            self.log("Done: " + job.label)
        self._on_change()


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
    read = lambda: read_answer("What should change? ")  # noqa: E731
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
                    text = read().strip()
                except (KeyboardInterrupt, EOFError, OSError):
                    text = ""
            if text:
                return "revise", text
            continue
        write("Please enter A, I, N or L.")
