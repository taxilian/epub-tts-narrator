"""``rename-character``: a person gives a cast character a new name (a misspelling fixed, say), and it is published.

The rename (``character_rename.rename_document``) changes the book and every
later book whose entry for the same character still has the old name; earlier
books keep theirs. Book-local files that show the name follow in the same
transaction: the accent groups' names and the audition scripts' cast binding.
Voices, lines and recordings stay, so nothing is rendered again. Publication
goes through ``analysis_revision.revise_directories`` scope
``character-rename`` (backups, later books' series history rebased).
"""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import sys

from ..character_merge import name_key, resolve_character
from ..character_rename import clean_name, rename_document
from ..pipeline import fingerprint
from .character_merge_command import _AUDITIONS, _GROUPS, _read, _regular


@dataclass
class RenameBook:
    path: Path
    title: str
    original: dict
    candidate: dict
    sidecars: dict = field(default_factory=dict)


def changed_voice(document, who):
    """The changed voice (``changed_voices``) a person means by its voice ID or one of its names, else None."""
    from ..changed_voices import derived, names
    voices = [voice for voice in document["cast"]["voices"] if derived(voice) is not None]
    found = [voice for voice in voices if voice["id"] == who]
    if not found and isinstance(who, str) and who.strip():
        found = [voice for voice in voices if name_key(who) in {name_key(name) for name in names(voice)}]
    if len(found) > 1:
        raise ValueError(f"{who!r} names several changed voices; use one of their voice IDs: "
                         + ", ".join(voice["id"] for voice in found))
    return found[0] if found else None


def _plan_voice_rename(directory, paths, hashes, loaded, voice, new_name, *, basis=None):
    """Name a changed voice in this book and every later book whose same voice still has the old name."""
    from ..changed_voices import label, names, owner
    from ..character_rename import rename_changed_voice
    document, registry = loaded[directory][0], loaded[directory][1]
    character = owner(document["cast"], voice["id"])
    old = (names(voice) or [None])[0]
    candidate = rename_changed_voice(document, voice["id"], new_name, basis=basis)
    books = [RenameBook(directory, document["source"]["book"].get("title") or directory.name, document, candidate,
                        _sidecars(directory, document, candidate, voice["id"], new_name))]
    skipped = []
    for path in paths:
        if path == directory:
            continue
        later = loaded[path][0]
        row = next((item for item in later["cast"]["voices"] if item["id"] == voice["id"]), None)
        if row is None or owner(later["cast"], row["id"]) is None:
            continue
        title = later["source"]["book"].get("title") or path.name
        if name_key((names(row) or [""])[0]) != name_key(old or ""):
            skipped.append(f"{title} (calls it {names(row)[0] if names(row) else 'nothing'})")
            continue
        renamed = rename_changed_voice(later, row["id"], new_name, basis=basis)
        books.append(RenameBook(path, title, later, renamed, _sidecars(path, later, renamed, row["id"], new_name)))
    earlier = [book["book"].get("title") or book["source_fingerprint"][:12] for book in registry["books"][:-1]
               if any(row["id"] == voice["id"] for row in book["cast"]["voices"])]
    shown = {"id": voice["id"], "name": label(character["name"], voice), "voice_id": voice["id"],
             "changed_voice": True}
    return RenamePlan(directory=directory, paths=paths, hashes=hashes, character=shown, name=new_name,
                      books=books, earlier=earlier, skipped=skipped)


@dataclass
class RenamePlan:
    directory: Path
    paths: list
    hashes: dict
    character: dict
    name: str
    books: list
    earlier: list
    skipped: list

    @property
    def kept_old_name(self):
        return self.books[0].candidate["provenance"]["character_renames"][-1]["old_name_kept_as_alias"]

    @property
    def text(self):
        return describe(self)


def _sidecars(path, original, candidate, voice_id, name):
    records = {}
    target = path / _GROUPS
    if _regular(target):
        record = _read(target)
        groups = record.get("groups") if isinstance(record, dict) else None
        if not isinstance(groups, list):
            raise ValueError(f"Invalid {_GROUPS}; fix or remove it before renaming a character")
        if any(voice_id in group.get("voice_ids", []) for group in groups):
            updated = deepcopy(record)
            for group in updated["groups"]:
                group["names"] = [name if voice == voice_id else item
                                  for voice, item in zip(group["voice_ids"], group["names"])]
            if updated != record:
                records[_GROUPS] = updated
    target = path / _AUDITIONS
    if _regular(target):
        record = _read(target)
        if (isinstance(record, dict) and record.get("source_fingerprint") == fingerprint(original["source"])
                and record.get("cast_fingerprint") == fingerprint(original["cast"])):
            records[_AUDITIONS] = dict(record, cast_fingerprint=fingerprint(candidate["cast"]))
    return records


def plan_rename(bundle, who, new_name, *, basis=None):
    """Work out the rename without writing anything; ``describe(plan)`` shows it (``basis``: see ``rename_document``)."""
    from ..analysis_directory import _completed_directory
    from ..analysis_revision import related_directories
    directory = Path(bundle["directory"] if isinstance(bundle, dict) else bundle).resolve()
    new_name = clean_name(new_name)
    paths = related_directories([directory])
    hashes = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest() for path in paths}
    loaded = {path: _completed_directory(path) for path in paths}
    document, registry = loaded[directory][0], loaded[directory][1]
    changed = changed_voice(document, who)
    if changed is not None:
        return _plan_voice_rename(directory, paths, hashes, loaded, changed, new_name, basis=basis)
    character = resolve_character(document, who)
    old = character["name"]
    candidate = rename_document(document, character["id"], new_name, basis=basis)
    books = [RenameBook(directory, document["source"]["book"].get("title") or directory.name, document, candidate,
                        _sidecars(directory, document, candidate, character["voice_id"], new_name))]
    skipped = []
    for path in paths:
        if path == directory:
            continue
        later = loaded[path][0]
        row = next((item for item in later["cast"]["characters"] if item["id"] == character["id"]), None)
        if row is None:
            continue
        title = later["source"]["book"].get("title") or path.name
        if name_key(row["name"]) != name_key(old):
            skipped.append(f"{title} (calls them {row['name']})")
            continue
        renamed = rename_document(later, row["id"], new_name, basis=basis)
        books.append(RenameBook(path, title, later, renamed, _sidecars(path, later, renamed, row["voice_id"], new_name)))
    earlier = [book["book"].get("title") or book["source_fingerprint"][:12] for book in registry["books"][:-1]
               if any(row["id"] == character["id"] for row in book["cast"]["characters"])]
    return RenamePlan(directory=directory, paths=paths, hashes=hashes, character=character, name=new_name,
                      books=books, earlier=earlier, skipped=skipped)


def describe(plan):
    character = plan.character
    if character.get("changed_voice"):
        return _describe_voice(plan)
    lines = [f"Rename {character['name']} ({character['id']}, voice {character['voice_id']}) to {plan.name}."]
    lines.append(f"  The book's text uses “{character['name']}”, so it stays as an alias." if plan.kept_old_name
                 else f"  “{character['name']}” is not in the book's text, so it is dropped.")
    aliases = plan.books[0].candidate["cast"]["characters"]
    aliases = next(row for row in aliases if row["id"] == character["id"])["aliases"]
    if aliases:
        lines.append("  Also called: " + ", ".join(aliases))
    if len(plan.books) > 1:
        lines.append("  Later books renamed too: " + ", ".join(book.title for book in plan.books[1:]))
    if plan.skipped:
        lines.append("  Later books that already use another name keep it: " + ", ".join(plan.skipped))
    if plan.earlier:
        lines.append("  Earlier books keep the old name: " + ", ".join(plan.earlier)
                     + ". Rename it in the earliest book to change the whole series.")
    lines.append("  The voice, its recording and every line stay; nothing is rendered again.")
    return "\n".join(lines)


def _describe_voice(plan):
    from ..changed_voices import names
    record = plan.books[0].candidate["provenance"]["character_renames"][-1]
    voice = next(row for row in plan.books[0].candidate["cast"]["voices"] if row["id"] == plan.character["voice_id"])
    lines = [f"Call {plan.character['name']} ({plan.character['voice_id']}) {plan.name}."]
    if record["from"]:
        lines.append(f"  The book's text uses “{record['from']}”, so it stays as another name." if record[
            "old_name_kept_as_alias"] else f"  “{record['from']}” is not in the book's text, so it is dropped.")
    if names(voice)[1:]:
        lines.append("  Also called: " + ", ".join(names(voice)[1:]))
    original = plan.books[0].original["cast"]
    owner = next(row for row in original["characters"]
                 if row["voice_id"] == voice["derived_from"]["voice_id"])
    moved = [alias for alias in owner.get("aliases", []) if alias not in next(
        row for row in plan.books[0].candidate["cast"]["characters"] if row["id"] == owner["id"])["aliases"]]
    if moved:
        lines.append(f"  No longer {owner['name']}'s own names: " + ", ".join(moved))
    if len(plan.books) > 1:
        lines.append("  Later books named too: " + ", ".join(book.title for book in plan.books[1:]))
    if plan.skipped:
        lines.append("  Later books that already call it something else keep it: " + ", ".join(plan.skipped))
    if plan.earlier:
        lines.append("  Earlier books keep their name for it: " + ", ".join(plan.earlier)
                     + ". Name it in the earliest book to change the whole series.")
    lines.append("  A later book's read gives lines by these names to this voice. The voice, its recording and "
                 "every line stay; nothing is rendered again.")
    return "\n".join(lines)


def apply_rename(plan, *, progress=print):
    """Publish a planned rename atomically across the books it changes; returns the revision result."""
    from ..analysis_revision import revise_directories
    result = revise_directories({book.path: book.candidate for book in plan.books}, directories=plan.paths,
                                expected_manifest_hashes=plan.hashes, scope="character-rename",
                                sidecars={book.path: book.sidecars for book in plan.books if book.sidecars},
                                progress=progress)
    for book in plan.books:
        _restate_journal(book)
    return result


def _restate_journal(book):
    """An unfinished speaker-decision journal is keyed by the cast; carry it over unchanged (best effort)."""
    from ..analysis_progress import analysis_cache_directory
    from ..speaker_decisions import _load_decision_checkpoint, _save_decision_checkpoint, decision_checkpoint_key
    cache = analysis_cache_directory(book.path)
    journal = _load_decision_checkpoint(cache, decision_checkpoint_key(book.original))
    if journal is not None and journal.get("status") != "complete":
        _save_decision_checkpoint(cache, book.candidate, journal["decisions"], journal["status"])


def run_rename_command(bundle, args, *, input_stream=None, output_stream=None):
    """CLI: show the rename, confirm it (``--yes`` skips, ``--dry-run`` only shows), publish it."""
    input_stream = sys.stdin if input_stream is None else input_stream
    output_stream = sys.stdout if output_stream is None else output_stream
    plan = plan_rename(bundle, args.character, args.name)
    print(plan.text, file=output_stream)
    if args.dry_run:
        print("Dry run: nothing was changed.", file=output_stream)
        return 0
    if not args.yes:
        if not getattr(input_stream, "isatty", lambda: False)():
            print("Nothing was changed. Rerun with --yes to rename, or in a terminal to confirm.", file=output_stream)
            return 0
        output_stream.write("Rename? [y]es, [n]o: ")
        output_stream.flush()
        if (input_stream.readline().strip().casefold() or "n")[:1] != "y":
            print("Nothing was changed.", file=output_stream)
            return 0
    result = apply_rename(plan, progress=lambda message: print(message, file=output_stream))
    print(f"Renamed {plan.character['name']} to {plan.name}. Original files and the revision journal: "
          f"{result['backup_directory']}", file=output_stream)
    return 0
