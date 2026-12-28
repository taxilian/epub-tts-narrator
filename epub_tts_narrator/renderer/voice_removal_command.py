"""Delete voices with no line in the book from its cast (cast Backspace, and ``W`` for several at once).

``voice_removal`` decides what the book still needs and takes the rest out; this module adds what the
renderer knows (a voice that uses another's recording or is cloned from it, here or in a later book), drops
the voices' own settings files entries as a merge does (``character_merge_command.sidecar_changes``) and
publishes everything in one save (scope ``voice-removal``), with the usual backup. Recordings and takes stay
on disk: a later book may use them.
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
    names: list       # what the person chose, by name
    others: list      # what goes with it, by name
    sidecars: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    recorded: bool = False   # one of them has a finished recording
    earlier: dict = field(default_factory=dict)  # {character name: earlier book's title}
    later: dict = field(default_factory=dict)    # {character name: [later books' titles]}

    @property
    def summary(self):
        return self.names[0] if len(self.names) == 1 else f"{len(self.names)} voices with no lines"

    @property
    def text(self):
        return describe(self)


def candidates(bundle):
    """``[(voice_id, name, description)]``: this book's voices nothing in the book needs, in cast order."""
    from ..analysis_directory import _completed_directory
    uses = Uses(_completed_directory(Path(bundle["directory"]).resolve())[0])
    return [(voice_id, uses.name(voice_id), " ".join(str(uses.voices[voice_id].get("description") or "").split()))
            for voice_id in uses.removable()]


def _recording_users(bundle, config, store, uses, gone):
    """Why a voice that stays needs the recording of one in ``gone``, else None."""
    from .voice_clones import chosen_clones
    clones = chosen_clones(bundle, config) if config is not None else {}
    for voice_id in uses.voices:
        if voice_id in gone:
            continue
        base = (clones.get(voice_id) or {}).get("voice_id")
        if base in gone:
            return (f"{uses.name(voice_id)} is made from {uses.name(base)}'s voice: delete both, or stop deriving it "
                    "from that voice first")
        used = store.canonical_id(voice_id) if store is not None else voice_id
        if used in gone:
            return (f"{uses.name(voice_id)} uses {uses.name(used)}'s recording: delete both, or give "
                    f"{uses.name(voice_id)} its own voice first")
    return None


def _later_user(path, title, cast, uses, gone):
    """Why a later book's own choices need one of ``gone`` that is not in its ``cast``, else None."""
    cast = {voice["id"] for voice in cast["voices"]}
    needed = set()
    if _regular(path / "voice-aliases.json"):
        needed |= set((_read(path / "voice-aliases.json").get("aliases") or {}).values())
    if _regular(path / "voice-clones.json"):
        needed |= {clone.get("voice_id") for clone in (_read(path / "voice-clones.json").get("clones") or {}).values()
                   if isinstance(clone, dict)}
    found = next((voice_id for voice_id in uses.voices if voice_id in (gone & needed) - cast), None)
    return None if found is None else f"a voice in {title} uses {uses.name(found)}'s recording"


def plan_removal(bundle, config, voice_ids, *, store=None):
    """Work out the deletion without writing anything; ``ValueError`` says why a voice stays."""
    from ..analysis_revision import read_for_revision, related_directories
    from ..character_merge import earlier_titles
    path = Path(bundle["directory"]).resolve()
    document, registry, receipt = read_for_revision(path)
    candidate = remove_voices(document, voice_ids)
    uses = Uses(document)
    record = candidate["provenance"]["voice_removals"][-1]
    gone = {row["id"] for row in record["removed_voices"]}
    if (why := _recording_users(bundle, config, store, uses, gone)) is not None:
        raise ValueError(f"Not deleted. {why}")
    characters = {uses.characters[item]["id"]: uses.characters[item]["name"] for item in record["removed_characters"]}
    later = {}
    for other in related_directories([path]):
        if other == path:
            continue
        # ``related_directories`` has just checked the whole book; its cast alone is needed here.
        cast, title = _read(other / "cast.json"), _read(other / "manifest.json")["book"].get("title") or other.name
        if (why := _later_user(other, title, cast, uses, gone)) is not None:
            raise ValueError(f"Not deleted: {why}")
        for row in cast["characters"]:
            if row["id"] in characters:
                later.setdefault(characters[row["id"]], []).append(title)
    sidecars, dropped, _ = sidecar_changes(path, document, candidate)
    names = [uses.name(voice_id) for voice_id in record["voice_ids"]]
    earlier = earlier_titles(registry)
    return RemovalPlan(
        path=path, title=document["source"]["book"].get("title") or path.name, receipt=receipt, candidate=candidate,
        names=names, others=[row["name"] for row in record["removed_voices"] if row["id"] not in record["voice_ids"]],
        sidecars=sidecars, dropped=dropped,
        recorded=store is not None and any(store.load(voice_id) is not None for voice_id in gone),
        earlier={name: earlier[key] for key, name in characters.items() if key in earlier}, later=later)


def _listed(names, limit=12):
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _by_book(titles):
    """``{book title: [names]}`` from ``{name: [book titles]}``."""
    books = {}
    for name, found in titles.items():
        for title in found:
            books.setdefault(title, []).append(name)
    return books


def describe(plan):
    """The deletion, in the words a person reads before confirming it."""
    one = len(plan.names) == 1
    lines = [f"Delete {plan.names[0] if one else f'these {len(plan.names)} voices'} from the cast of {plan.title}?"]
    if not one:
        lines.append(_listed(plan.names) + ".")
    lines.append(f"No line of this book is said in {'this voice' if one else 'them'}, so no audio changes.")
    if plan.others:
        lines.append(f"Goes with {'it' if one else 'them'}: {_listed(plan.others)}.")
    if plan.dropped:
        lines.append(f"Also deleted: what was set for {'it' if one else 'them'} ({', '.join(plan.dropped)}).")
    if plan.recorded:
        lines.append("Recordings and takes stay on disk.")
    for title, names in _by_book({name: [title] for name, title in plan.earlier.items()}).items():
        lines.append(f"Still in {title}, and can be chosen from there again: {_listed(names)}.")
    for title, names in _by_book(plan.later).items():
        lines.append(f"Still in {title}: {_listed(names)}.")
    return "\n".join(lines)


def apply_removal(plan, *, progress=print):
    """Publish a planned deletion; the revision result."""
    from ..analysis_revision import publish
    return publish({plan.path: plan.candidate}, "voice-removal", plan.receipt, progress=progress,
                   sidecars={plan.path: plan.sidecars} if plan.sidecars else None)
