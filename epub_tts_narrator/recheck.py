"""``analyze BOOK --recheck``: every check of a saved book again, with fresh model answers.

A rerun of ``analyze BOOK`` normally checks only what changed: each paragraph's
speakers and directions are recorded as checked by their text and split, and
the cast, gender, group and joint-line reviews replay their cached answers when
nothing they send has changed. A recheck sets those aside once: every step
asks again, in a request cache of its own (``<analysis cache>/recheck/RUN_ID``),
and the speaker and direction checks take every paragraph.

A recheck is pending state beside the book (``<analysis cache>/recheck.json``:
its run ID and the steps already finished), so an interrupted recheck resumes
where it stopped, replaying the answers it already has, and a finished step is
not asked again. It is removed when the last step finishes. A terminal asks
before a rerun whether to recheck (``ask``); ``--recheck`` starts one without
asking.
"""

from __future__ import annotations

import json
from pathlib import Path
import uuid

FILENAME = "recheck.json"
VERSION = 1
# The one list of the rerun's checks (``analyze BOOK``), in the order it runs them, with the words a person
# sees for each: ``cli.resume_book`` announces them ("Check 3 of 10: ..."), a recheck names its steps with
# them and ``series_notes.STEP_TOPICS`` routes notes to them.
CHECKS = {
    "author": "who wrote the book (its EPUB names no author)",
    "chapter-titles": "chapters whose title does not name them",
    "splits": "paragraphs whose speech and narration are divided wrongly",
    "cast": "cast entries that are one person",
    "names": "characters listed by a description whose name the book gives",
    "character-splits": "entries your notes say hold two characters' lines",
    "genders": "each character's gender",
    "narrators": "who tells each part of the narration",
    "joint-lines": "lines several characters say together",
    "groups": "characters that may be groups",
    "attribution": "every paragraph's speakers and speech splits",
    "known-speakers": "unassigned lines of characters the book already knows",
    "voice-changes": "lines your notes give a changed voice (a disguise)",
    "voice-pitch": "how far each changed voice is pitched",
    "directions": "every line's direction",
}
# Steps a recheck asks again with fresh answers (its own request cache), in order; a step named apart from
# its check (the model's group question within "groups") says which check it belongs to.
STEPS = ("cast", "names", "genders", "joint-lines", "group-tags", "attribution", "known-speakers", "voice-changes",
         "directions")
CHECK_OF = {"group-tags": "groups"}
NAMES = {step: CHECKS[CHECK_OF.get(step, step)] for step in STEPS}
# The series-note topics each check reads (``series_notes.step_notes``), and those of the commands that run
# the same checks on their own.
TOPICS = {
    "cast": ("cast",), "names": ("cast",), "character-splits": ("cast",), "genders": ("cast",),
    "narrators": ("narration",), "group-tags": ("cast",), "joint-lines": ("speakers",),
    "attribution": ("speakers",), "known-speakers": ("speakers",), "directions": ("delivery",),
    "verify-attribution": ("speakers",), "refresh-directions": ("delivery",), "voice-changes": ("voices",),
}


class Recheck:
    def __init__(self, base, run_id, done=()):
        self.base, self.run_id, self.done = Path(base), run_id, list(done)

    def want(self, steps):
        """Ask ``steps`` again in this recheck (a person's changed series notes concern them)."""
        self.done = [step for step in self.done if step not in steps]
        self._save()

    @property
    def path(self):
        return self.base / FILENAME

    def wanted(self, step):
        """True while ``step`` has not finished in this recheck."""
        return step not in self.done

    def cache(self, step):
        """This recheck's own request cache for ``step``, or None when it already finished (ordinary rerun)."""
        if not self.wanted(step):
            return None
        directory = self.base / "recheck" / self.run_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def finished(self, step):
        if step not in self.done:
            self.done.append(step)
        if all(item in self.done for item in STEPS):
            self.path.unlink(missing_ok=True)
        else:
            self._save()

    def _save(self):
        from .pipeline import write_json
        write_json(self.path, {"version": VERSION, "run_id": self.run_id, "done": self.done}, overwrite=True)


def _base(directory, settings):
    from .analysis_progress import analysis_cache_directory
    return analysis_cache_directory(Path(directory), settings["cache_dir"])


def pending(directory, settings):
    """The unfinished recheck of this book, or None."""
    base = _base(directory, settings)
    path = base / FILENAME
    if path.is_symlink() or not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    from .command_support import is_run_id
    # The run ID names a cache folder: only one this module made (32 hex digits) is used.
    if (not isinstance(record, dict) or record.get("version") != VERSION or not is_run_id(record.get("run_id"))
            or not isinstance(record.get("done"), list)):
        return None
    return Recheck(base, record["run_id"], [step for step in record["done"] if step in STEPS])


def start(directory, settings, steps=STEPS):
    """A new recheck of this book's ``steps`` (saved at once, so an interruption resumes it)."""
    recheck = Recheck(_base(directory, settings), uuid.uuid4().hex, [step for step in STEPS if step not in steps])
    recheck._save()
    return recheck


def describe_due(document):
    """What an ordinary rerun would check now, in words, or "" when nothing changed since it was checked."""
    from .attribution_recheck import unchecked_blocks
    from .direction_review import unreviewed_blocks
    speakers, directions = len(unchecked_blocks(document)), len(unreviewed_blocks(document))
    parts = ([f"{speakers} paragraph(s)' speakers"] if speakers else []) + (
        [f"{directions} paragraph(s)' directions"] if directions else [])
    return " and ".join(parts)


def ask(document, *, input_fn=input, output=print):
    """Ask whether to recheck the whole book; True for yes."""
    due = describe_due(document)
    situation = (f"Only what changed is checked: {due}." if due else
                 "Everything in this book was already checked and has not changed since, so nothing would be "
                 "asked again.")
    output(situation)
    try:
        answer = input_fn("Check the whole book again with fresh answers (" + ", ".join(NAMES[step] for step in STEPS)
                          + ")? [y/N]: ")
    except EOFError:
        return False
    return (answer or "").strip().casefold()[:1] == "y"
