"""Delete voices with no line in the book from its cast (cast Backspace, ``W`` for several, ``cast BOOK --prune``).

Only voices that started in this book: one an earlier book of the series has is that book's, and stays. So does
one a later book uses, since that book takes its recording, accent and other settings from here ("nearest book
first"). ``voice_removal`` decides what the book itself still needs and takes the rest out; ``Removals`` adds what
the renderer and the series know, drops the voices' own settings (``character_merge_command.sidecar_changes``) and
publishes everything in one save (scope ``voice-removal``), with the usual backup. Recordings and takes stay on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..voice_removal import Uses, remove_voices
from .character_merge_command import _read, _regular, sidecar_changes


@dataclass
class RemovalPlan:
    path: Path
    title: str
    receipt: dict
    candidate: dict
    names: list       # what was chosen, by name
    others: list      # what goes with it, by name
    sidecars: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    recorded: bool = False   # one of them has a finished recording
    later: dict = field(default_factory=dict)    # {character name: [later books' titles]}

    @property
    def summary(self):
        return self.names[0] if len(self.names) == 1 else f"{len(self.names)} voices with no lines"

    @property
    def text(self):
        return describe(self)


def _earlier(registry):
    """``({voice ID: title}, {character ID: title})``: the first earlier book of the series that has each."""
    voices, characters = {}, {}
    for book in registry["books"][:-1]:
        title = book["book"].get("title") or book["source_fingerprint"][:12]
        for found, rows in ((voices, book["cast"]["voices"]), (characters, book["cast"]["characters"])):
            for row in rows:
                found.setdefault(row["id"], title)
    return voices, characters


def earlier_voices(directory):
    """``{voice ID: title}`` of the voices earlier books of the series have; they are not this book's to delete."""
    path = Path(directory) / "series-cast.json"
    return _earlier(_read(path))[0] if _regular(path) else {}


class Removals:
    """One look at a book and its later books, for listing its unused voices and planning their deletion."""

    def __init__(self, bundle, config, *, store=None):
        from ..analysis_revision import read_for_revision, related_directories
        self.path, self.store = Path(bundle["directory"]).resolve(), store
        self.document, registry, self.receipt = read_for_revision(self.path)
        self.title = self.document["source"]["book"].get("title") or self.path.name
        self.uses = Uses(self.document)
        self.earlier = _earlier(registry)
        from .voice_clones import chosen_clones
        self.clones = chosen_clones(bundle, config) if config is not None else {}
        self.later, self.used_later = [], {}   # [(title, cast)], {voice ID: title of a later book needing it}
        for other in related_directories([self.path]):
            if other == self.path:
                continue
            title = _read(other / "manifest.json")["book"].get("title") or other.name
            uses = Uses(_read(other / "analysis.json"))
            shared = set(uses.voices) & set(self.uses.voices)
            needed = (shared - set(uses.removable(shared))) | _pointed_to(other)
            self.later.append((title, uses.document["cast"]))
            for voice_id in needed:
                self.used_later.setdefault(voice_id, title)

    def _series_reason(self, voice_id):
        """Why the series keeps this voice, or one that would go with it, else None."""
        voices, characters, _ = self.uses.closure([voice_id])
        for found, titles in ((voices, self.earlier[0]), (characters, self.earlier[1])):
            if title := next((titles[item] for item in found if item in titles), None):
                return f"from {title}, an earlier book"
        title = next((self.used_later[item] for item in self.uses.voices
                      if item in voices and item in self.used_later), None)
        return None if title is None else f"used in {title}, which takes its voice and settings from this book"

    def _recording_user(self, voice_ids):
        """``(voice ID, why)``: one of ``voice_ids`` whose recording a voice that stays needs, else None."""
        gone = self.uses.closure(voice_ids)[0]
        for voice_id in self.uses.voices:
            if voice_id in gone:
                continue
            base = (self.clones.get(voice_id) or {}).get("voice_id")
            used = self.store.canonical_id(voice_id) if self.store is not None else voice_id
            needed = base if base in gone else used if used in gone else None
            if needed is not None:
                chosen = next(item for item in voice_ids if needed in self.uses.closure([item])[0])
                return chosen, f"the voice {self.uses.name(voice_id)} {'is made from' if needed == base else 'uses'}"
        return None

    def unused(self):
        """``([(voice ID, name, description)], [(name, why)])``: the voices that started in this book and nothing
        needs, and the ones without a line that something outside this book, or a recording, still needs."""
        candidates, kept = [], []
        for voice_id in self.uses.removable():
            if voice_id in self.earlier[0]:
                continue   # an earlier book's voice is not this book's unused voice
            if (why := self._series_reason(voice_id)) is not None:
                kept.append((self.uses.name(voice_id), why))
            else:
                candidates.append(voice_id)
        while True:
            candidates = self.uses.removable(candidates)
            needed = self._recording_user(candidates)
            if needed is None:
                break
            kept.append((self.uses.name(needed[0]), needed[1]))
            candidates.remove(needed[0])
        return [(voice_id, self.uses.name(voice_id),
                 " ".join(str(self.uses.voices[voice_id].get("description") or "").split()))
                for voice_id in candidates], kept

    def plan(self, voice_ids):
        """Work out the deletion without writing anything; ``ValueError`` says why a voice stays."""
        uses = self.uses
        candidate = remove_voices(self.document, voice_ids)
        record = candidate["provenance"]["voice_removals"][-1]
        for voice_id in record["voice_ids"]:
            if (why := self._series_reason(voice_id)) is not None:
                raise ValueError(f"Not deleted. {uses.name(voice_id)} is {why}")
        if (needed := self._recording_user(record["voice_ids"])) is not None:
            raise ValueError(f"Not deleted. {uses.name(needed[0])} is {needed[1]}: delete both, or give the other "
                             "its own voice first")
        gone = {row["id"] for row in record["removed_voices"]}
        later = {}
        for title, cast in self.later:
            for row in cast["characters"]:
                if row["id"] in record["removed_characters"]:
                    later.setdefault(uses.characters[row["id"]]["name"], []).append(title)
        sidecars, dropped, _ = sidecar_changes(self.path, self.document, candidate)
        return RemovalPlan(
            path=self.path, title=self.title, receipt=self.receipt, candidate=candidate,
            names=[uses.name(voice_id) for voice_id in record["voice_ids"]],
            others=[row["name"] for row in record["removed_voices"] if row["id"] not in record["voice_ids"]],
            sidecars=sidecars, dropped=dropped,
            recorded=self.store is not None and any(self.store.load(voice_id) is not None for voice_id in gone),
            later=later)


def _pointed_to(path):
    """The voices a book's own choices use the recording of (shared voices, clones)."""
    needed = set()
    if _regular(path / "voice-aliases.json"):
        needed |= set((_read(path / "voice-aliases.json").get("aliases") or {}).values())
    if _regular(path / "voice-clones.json"):
        needed |= {clone.get("voice_id") for clone in (_read(path / "voice-clones.json").get("clones") or {}).values()
                   if isinstance(clone, dict)}
    return needed


def plan_removal(bundle, config, voice_ids, *, store=None):
    """The planned deletion of these voices; ``ValueError`` says why one stays."""
    return Removals(bundle, config, store=store).plan(voice_ids)


def _listed(names, limit=12):
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _by_book(titles):
    """``{book title: [names]}`` from ``{name: [book titles]}``."""
    books = {}
    for name, found in titles.items():
        for title in found:
            books.setdefault(title, []).append(name)
    return books


def kept_lines(kept):
    """Why voices without a line stay, one line per reason."""
    reasons = {}
    for name, why in kept:
        reasons.setdefault(why, []).append(name)
    return [f"Kept, {why}: {_listed(names)}." for why, names in reasons.items()]


def describe(plan, *, asking=True):
    """The deletion, in the words a person reads before confirming it, or (``asking=False``) as it is done."""
    one = len(plan.names) == 1
    if asking:
        lines = [f"Delete {plan.names[0] if one else f'these {len(plan.names)} voices'} from the cast of {plan.title}?"]
        if not one:
            lines.append(_listed(plan.names) + ".")
    else:
        lines = [f"Deleting {len(plan.names)} unused voice{'' if one else 's'} from the cast of {plan.title}: "
                 f"{', '.join(plan.names)}."]
    lines.append(f"No line of this book is said in {'this voice' if one else 'them'}, so no audio changes.")
    if plan.others:
        lines.append(f"Goes with {'it' if one else 'them'}: {_listed(plan.others)}.")
    if plan.dropped:
        lines.append(f"Also deleted: what was set for {'it' if one else 'them'} ({', '.join(plan.dropped)}).")
    if plan.recorded:
        lines.append("Recordings and takes stay on disk.")
    for title, names in _by_book(plan.later).items():
        lines.append(f"Still in {title}: {_listed(names)}.")
    return "\n".join(lines)


def apply_removal(plan, *, progress=print):
    """Publish a planned deletion; the revision result."""
    from ..analysis_revision import publish
    return publish({plan.path: plan.candidate}, "voice-removal", plan.receipt, progress=progress,
                   sidecars={plan.path: plan.sidecars} if plan.sidecars else None)


def prune_command(bundle, config):
    """``cast BOOK --prune``: delete every unused voice that started in this book, without asking."""
    from .book_context import voice_store
    removals = Removals(bundle, config, store=voice_store(bundle, config))
    found, kept = removals.unused()
    if found:
        plan = removals.plan([voice_id for voice_id, _, _ in found])
        print(describe(plan, asking=False), flush=True)
        apply_removal(plan)
        print(f"Deleted {len(found)} unused voice{'' if len(found) == 1 else 's'}.")
    else:
        print(f"No unused voices to delete: {removals.title} has none that started in this book and nothing needs.")
    for line in kept_lines(kept):
        print(line)
    return 0
