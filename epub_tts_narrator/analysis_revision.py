"""Revise attribution while preserving voices and validated continuation history."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

from .analysis_directory import (_check_completed_directory, _completed_directory, _continuation_entry,
                                 continuation_directories, settled)
from .contracts import readiness
from .pipeline import fingerprint, write_json
from .series import _refresh_import_reviews, validate_registry


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def manifest_hash(directory):
    """The sha256 of the saved book's ``manifest.json``: what a receipt records (``receipt``)."""
    return _hash(Path(directory) / "manifest.json")


def receipt(*directories):
    """The receipt a change to these saved books is published under (``publish``).

    Take it *before* reading the books: each book's manifest hash, so a save
    made by anyone after the read refuses the change instead of overwriting it.
    It names only the books the change rewrites. A later book the change only
    relinks to the new history is taken as it is when the change is published,
    under its lock, so a save to a later book never makes this book's change
    stale (``_revise_directories``).
    """
    return {str(Path(path).resolve()): manifest_hash(path) for path in directories}


@settled
def read_for_revision(directory):
    """``(document, registry, receipt)``: the saved book and the receipt a change to it is published under.

    The receipt is taken before the book is read (see ``receipt``).
    """
    from .interrupted_saves import settle
    directory = Path(directory).resolve()
    # A save stopped between two books of a series leaves each one whole by itself, so it is looked for here.
    settle(directory)
    taken = receipt(directory)
    # Not ``_completed_directory``: settling an interrupted save changes the manifest, so the receipt is taken again.
    document, registry, _ = _check_completed_directory(directory)
    return document, registry, taken


BACKUP_LINE = "Original analysis files and revision journal: "
RERUN_HINT = "Rerun analyze on the book to try again; its answers are cached."


class SaveFailed(ValueError):
    """A prepared change was not saved, for a reason other than a book in use (nothing changed).

    ``analyze`` reports it and goes on with its other checks (``cli.resume_book``);
    elsewhere it ends the command with its message.
    """


def publish(revisions, scope, receipt, *, progress=print, label=None, resume=RERUN_HINT, revise=None,
            busy_resume=False, **options):
    """Save ``revisions`` (``{directory: candidate}``) under ``receipt``; the result of ``revise_directories``.

    Every change to a saved book goes through here: the receipt (``receipt``,
    taken before the book was read) is checked under the books' locks, every
    scope's own checks run (``_revise_directories``), and the backup is reported
    in one standard line through ``progress``. A book in use raises
    ``BookBusy`` as it is, so ``busy_retry.run_when_free`` can wait, retry or
    skip. With ``label`` (the check's name in plain words), any other failure to
    save is raised as ``SaveFailed`` naming it, with ``resume`` saying how to try
    again; ``busy_resume`` adds that to a ``BookBusy`` too (a command no
    ``busy_retry`` wraps). ``revise`` stands in for ``revise_directories``
    (tests); ``options`` are passed to it.
    """
    def failed(error, kind):
        return kind(f"{label[:1].upper()}{label[1:]}: the changes were not saved: {error}"
                    + (f" {resume}" if resume else ""))
    try:
        result = (revise or revise_directories)(revisions, expected_manifest_hashes=receipt, scope=scope,
                                                progress=progress, **options)
    except BookBusy as error:
        if label is None or not busy_resume:
            raise
        raise failed(error, BookBusy) from error
    except (OSError, ValueError) as error:
        if label is None or isinstance(error, SaveFailed):
            raise
        raise failed(error, SaveFailed) from error
    backup = result.get("backup_directory") if isinstance(result, dict) else None
    if backup:
        progress(BACKUP_LINE + str(backup))
    return result


def publish_change(directory, change, scope, *, document=None, receipt=None, progress=print, revise=None,
                   label=None):
    """Read the book in ``directory`` (unless ``document`` and its ``receipt`` are given), apply ``change(document)``
    and publish the result.

    The revision result with the saved candidate as ``"document"``, or None when ``change`` leaves the
    book as it is. A ``ValueError`` from ``change`` means nothing was saved."""
    directory = Path(directory).resolve()
    if document is None or receipt is None:
        document, _, receipt = read_for_revision(directory)
    candidate = change(document)
    if candidate == document:
        return None
    result = publish({directory: candidate}, scope, receipt, progress=progress, revise=revise, label=label)
    return dict(result if isinstance(result, dict) else {}, document=candidate)


_RENDER_LOCKS = (".audio-render.lock", ("render-work", ".render.lock"))
# Scopes a render of the book does not refuse: the running render finishes its loaded snapshot.
RENDER_ALLOWED_SCOPES = frozenset({"attribution", "narrators", "character-rename", "book-details", "chapter-titles"})


class BookBusy(ValueError):
    """A book this change needs is in use (rendering, casting, another save): try again once it is free.

    Nothing was changed. The step that raised it can run again as it is: its
    model answers are cached, so ``analyze`` offers to wait and retry instead
    of ending the run (``busy_retry.run_when_free``).
    """
# How long a revision waits for another process's save of a book in its chain (held for seconds).
LOCK_WAIT_SECONDS = 60.0
LOCK_POLL_SECONDS = 0.5


def _render_active(path):
    """Return why a renderer still holds this book, or None when it is idle.

    New renderers lock the book too, including when work_dir is customized.
    Retain the original work lock check for older/default renderer sessions.
    A marked lock whose kernel lease no live process holds is proven idle by
    the read-only probe; anything legacy, malformed, or genuinely live reports
    an actionable reason instead.
    """
    from .renderer.run_locks import directory_lock_status
    reasons = []
    for name in _RENDER_LOCKS:
        lock = path.joinpath(*name) if isinstance(name, tuple) else path / name
        reason = directory_lock_status(lock)
        if reason:
            reasons.append(f"{lock}: {reason}")
    return "; ".join(reasons) or None


@contextmanager
def reserve_revision_scope(directories, *, scope="attribution"):
    """Hold the publication write scope before expensive revision work begins.

    Every book in the chain has its ``.analysis-update.lock`` acquired before
    any costly work. For scopes a render refuses (not in ``RENDER_ALLOWED_SCOPES``), render activity is
    probed before and after the locks so a renderer that started in between is
    refused here. Attribution revisions stay saveable while renderers are live,
    including the same book and its descendants: the running renderer finishes
    its loaded snapshot, a renderer starting during the publication window
    refuses itself through the ``.analysis-update.lock`` handshake in
    ``renderer.workflow._lock_book_audio``, and the next render sees the saved
    revision and re-renders the chapters whose attribution changed. A renderer
    starting after the reservation cannot hit a late lock conflict either way.
    Yield the mapping of directory to owned lock for
    ``revise_directories(reserved_update_locks=...)``; release on exit.
    """
    paths = related_directories(directories)
    # A render blocks a change to the book it renders, not one to another book of the series: the books
    # around it are only relinked to the revised history, which a running render tolerates as it does a
    # speaker revision. A later book the change itself rewrites is checked when it is published.
    own = [Path(path).resolve() for path in directories]
    locks = {}
    try:
        if scope not in RENDER_ALLOWED_SCOPES:
            require_not_rendering(own)
        for path in paths:
            locks[path] = _acquire_update_lock(path)
        if scope not in RENDER_ALLOWED_SCOPES:
            require_not_rendering(own)
        yield dict(locks)
    finally:
        for lock in reversed(list(locks.values())):
            lock.rmdir()


UPDATE_LOCK = ".analysis-update.lock"


def _acquire_update_lock(path, progress=None):
    """Take ``path``'s ``.analysis-update.lock``, the lock every save of the book holds.

    Another process's save holds it for seconds, so this waits up to
    ``LOCK_WAIT_SECONDS`` before ``BookBusy``. Never deletes another owner's lock;
    a marked lock left by a crashed process is reclaimed by ``acquire_directory_lock``."""
    from .renderer.run_locks import acquire_directory_lock
    lock_path = Path(path) / UPDATE_LOCK
    waited = 0.0
    while True:
        try:
            return acquire_directory_lock(lock_path)
        except FileExistsError as exc:
            if waited >= LOCK_WAIT_SECONDS:
                raise BookBusy(
                    f"Another running program is saving this book; try again when it finishes: {path}") from exc
            if not waited and progress is not None:
                progress(f"Waiting for another save of {Path(path).name} to finish")
            time.sleep(LOCK_POLL_SECONDS)
            waited += LOCK_POLL_SECONDS


@contextmanager
def book_update_lock(directory, progress=None):
    """Hold the book's update lock (``_acquire_update_lock``) for a change outside a revision (a sidecar)."""
    lock = _acquire_update_lock(Path(directory), progress)
    try:
        yield
    finally:
        lock.rmdir()


def update_book_file(directory, name, change, *, default):
    """Change the book-local JSON file ``name`` under the book's update lock; the record written.

    ``change(record)`` gets the saved record (a copy of ``default`` when there is
    none) and returns the one to write, which replaces the file atomically. Every
    kept answer beside a book is written this way, so concurrent answers are never
    lost and a crash never leaves half a file."""
    path = Path(directory) / name
    with book_update_lock(directory):
        record = deepcopy(default)
        if path.is_file() and not path.is_symlink():
            record = json.loads(path.read_text(encoding="utf-8"))
        record = change(record)
        write_json(path, record, overwrite=True)
    return record


def save_blocked(directories, scope, *, action="this change"):
    """Why saving ``scope`` to ``directories`` would be refused right now (a render of one), else None.

    A read-only probe, for asking before a person is shown the dialogs whose save it would refuse; the
    publication checks again when it saves. ``directories``: the books the change rewrites (a later
    book only relinked to the new history is never refused for its render). The reason is a sentence."""
    if scope in RENDER_ALLOWED_SCOPES:
        return None
    for path in directories:
        path = Path(path).resolve()
        if _render_active(path):
            reason = (f"{path.name} is being rendered, and {action} changes it: let the render finish, or stop "
                      f"it, then try again")
            return reason[:1].upper() + reason[1:]
    return None


def refuse_before_asking(directories, scope, *, action):
    """Raise ``BookBusy`` before a person is asked about a change a render would refuse to save.

    ``BookBusy``, so ``analyze`` offers to wait, retry or skip (``busy_retry.run_when_free``)."""
    reason = save_blocked(directories, scope, action=action)
    if reason:
        raise BookBusy(reason)


def require_not_rendering(paths, action="revising analysis"):
    """Raise ``BookBusy`` when one of ``paths`` is being rendered; ``action`` names what waits for it."""
    for path in paths:
        reason = _render_active(Path(path))
        if reason:
            raise BookBusy(f"Rendering is active; finish it before {action}: {path} ({reason})")




def _require_owned_reservation(path, lock):
    from .renderer.run_locks import DirectoryLock
    if not isinstance(lock, DirectoryLock) or not lock.still_owns(path / ".analysis-update.lock"):
        raise ValueError(
            f"Reserved publication lock is not currently owned by this process: "
            f"{path / '.analysis-update.lock'}; reserve the revision scope again before publishing")


def related_directories(directories):
    """Include sibling descendants so a repaired parent cannot break their links.

    Explicit directory arguments may also identify descendants in other folders.
    There is no filesystem-wide search for unregistered forward references.
    """
    selected = {Path(path).resolve() for path in directories}
    if not selected:
        raise ValueError("At least one analysis directory is required")
    changed = True
    while changed:
        changed = False
        for parent in {path.parent for path in selected}:
            for manifest in parent.glob("*/manifest.json"):
                directory = manifest.parent.resolve()
                if directory in selected or manifest.parent.is_symlink():
                    continue
                try:
                    link = _continuation_entry(_read(manifest))
                except (ValueError, OSError, TypeError):
                    continue
                if link and (directory / link["path"]).resolve() in selected:
                    selected.add(directory)
                    changed = True
    loaded = {path: _completed_directory(path) for path in selected}
    for path in selected:
        continuation_directories(path)
    return sorted(selected, key=lambda path: (len(loaded[path][1]["books"]), str(path)))


def _snapshot(document):
    return {"source_fingerprint": fingerprint(document["source"]),
            "book": deepcopy(document["source"]["book"]), "cast": deepcopy(document["cast"]),
            "series_provenance": deepcopy(document["provenance"]["series"]),
            "issues": deepcopy(document["issues"]), "readiness": readiness(document)}


PROFILE_FIELDS = {"description", "traits", "speechTraits"}
_REFRESH_PROVENANCE = {"voice_samples", "voice_profile_refresh"}
_VOICE_FILES = frozenset({"voice-aliases.json", "voice-traits.json",
                          "voice-accents.json", "voice-accent-assignments.json",
                          "voice-accent-groups.json", "voice-clips.json", "character-notes.json",
                          "voice-accent-assignment-notes.json", "voice-clones.json", "voice-effects.json"})
_REVISION_SIDECARS = {
    "voice-profiles": frozenset({"audition-scripts.json"}),
    "source-edit": frozenset({"audition-scripts.json", "pronunciations.json", "scoped-pronunciations.json",
                              "performance-plan.json", "chapter-ignores.json"}),
    # A character merge drops the absorbed voice from every per-voice choice. Their audition scripts are rebound
    # by the publication itself (``rebound_auditions``), as every cast change's are.
    "character-rename": frozenset({"voice-accent-groups.json"}),
    "character-merge": _VOICE_FILES,
    # Voices a person deletes leave every per-voice choice too.
    "voice-removal": _VOICE_FILES,
}


def _outside_profile_fields(voice):
    return {key: value for key, value in voice.items() if key not in PROFILE_FIELDS}


def profile_revision_differences(original, candidate):
    """Return every candidate change outside the voice-profile refresh allowlist.

    Only cast voice description/traits/speechTraits, their provenance
    ``cast_fingerprint`` rebind, and the refresh audit record may differ.
    Source, segments, issues, characters, roles, voice identity and order,
    sample scripts, and all other provenance stay exact.
    """
    errors = []
    for key in ("format", "version", "source", "segments", "issues"):
        if candidate[key] != original[key]:
            errors.append(key)
    if candidate["provenance"].get("series") != original["provenance"].get("series"):
        errors.append("provenance.series")

    def unbound(document):
        return {key: value for key, value in document["provenance"].items() if key not in _REFRESH_PROVENANCE}

    if unbound(candidate) != unbound(original):
        errors.append("provenance")
    refresh = candidate["provenance"].get("voice_profile_refresh")
    if refresh is not None and not isinstance(refresh, dict):
        errors.append("provenance.voice_profile_refresh")
    before, after = original["provenance"].get("voice_samples"), candidate["provenance"].get("voice_samples")
    if before is not None or after is not None:
        def frozen(samples):
            return {key: value for key, value in samples.items() if key != "cast_fingerprint"}
        if (not isinstance(before, dict) or not isinstance(after, dict)
                or frozen(before) != frozen(after)
                or after.get("cast_fingerprint") != fingerprint(candidate["cast"])):
            errors.append("provenance.voice_samples scripts or binding")
    if candidate["cast"]["characters"] != original["cast"]["characters"]:
        errors.append("cast.characters")
    if candidate["cast"]["roles"] != original["cast"]["roles"]:
        errors.append("cast.roles")
    if ({key: value for key, value in candidate["cast"].items() if key != "voices"}
            != {key: value for key, value in original["cast"].items() if key != "voices"}):
        errors.append("cast metadata")
    before_voices, after_voices = original["cast"]["voices"], candidate["cast"]["voices"]
    if [voice.get("id") for voice in after_voices] != [voice.get("id") for voice in before_voices]:
        errors.append("cast.voices identity or order")
    elif any(_outside_profile_fields(after) != _outside_profile_fields(before)
             for before, after in zip(before_voices, after_voices)):
        errors.append("cast.voice fields outside description/traits/speechTraits")
    fixed = {"format", "version", "source", "cast", "segments", "issues", "provenance", "readiness"}
    if ({key for key in candidate if key not in fixed} != {key for key in original if key not in fixed}
            or any(candidate[key] != original[key] for key in candidate if key not in fixed)):
        errors.append("document metadata")
    return errors


def _install(source, destination):
    """An individual file replacement is atomic; the journal covers the chain."""
    destination = Path(destination)
    descriptor, temporary = tempfile.mkstemp(prefix=".analysis-replace-", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(Path(source).read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def appended_cast(before, after):
    """Voice IDs ``after`` adds when it only appends cast records to ``before``; else ``None``."""
    if set(before) != set(after):
        return None
    for key, records in before.items():
        if not isinstance(records, list):
            if after[key] != records:
                return None
            continue
        grown = after[key]
        if not isinstance(grown, list) or grown[:len(records)] != records:
            return None
        known = [row.get("id") for row in records if isinstance(row, dict)]
        added = [row.get("id") for row in grown[len(records):] if isinstance(row, dict)]
        if len(added) != len(grown) - len(records) or len(set(known + added)) != len(known) + len(added):
            return None
    return [voice["id"] for voice in after.get("voices", [])[len(before.get("voices", [])):]]


def _uncited(value):
    """``value`` with the paragraph each ``{block_id, quote}`` citation names left out.

    A source edit moves a quotation's citation to the paragraph that now holds
    it (an edited or split paragraph gets a new block ID); the record it
    supports is otherwise unchanged.
    """
    if isinstance(value, list):
        return [_uncited(item) for item in value]
    if isinstance(value, dict):
        if isinstance(value.get("block_id"), str) and isinstance(value.get("quote"), str):
            return {key: _uncited(item) for key, item in value.items() if key != "block_id"}
        return {key: _uncited(item) for key, item in value.items()}
    return value


def _bind_voice_samples(candidate, removed):
    """``candidate`` with ``provenance.voice_samples`` following its cast: ``removed`` voices' records leave, and
    a recorded cast binding names the candidate's cast (as ``character_merge`` does for an absorbed voice)."""
    samples = candidate["provenance"].get("voice_samples")
    if not isinstance(samples, dict):
        return candidate
    candidate = deepcopy(candidate)
    samples = candidate["provenance"]["voice_samples"]
    for field in ("scripts", "samples", "pending", "extra_scripts"):
        if isinstance(samples.get(field), dict):
            samples[field] = {voice: value for voice, value in samples[field].items() if voice not in set(removed)}
    if removed and "pending" in samples and not samples["pending"]:
        samples.pop("pending")
    if "cast_fingerprint" in samples:
        samples["cast_fingerprint"] = fingerprint(candidate["cast"])
    return candidate


def rebound_auditions(path, document, candidate, *, removed=()):
    """The book's ``audition-scripts.json`` bound to ``candidate``'s cast, or None when there is nothing to rebind.

    None when the book has no sidecar, or when the sidecar is already bound to an
    earlier cast: casting recovers that one (``audition_scripts.ensure_bundle_scripts``
    keeps each voice's script). ``removed`` voices' scripts leave with them. A
    corrupt sidecar bound to this cast is refused (``audition_sidecar_rebind``).
    Every revision that changes the cast rebinds through here (``_rebind_auditions``).
    """
    sidecar = Path(path) / "audition-scripts.json"
    if not (sidecar.exists() or sidecar.is_symlink()):
        return None
    try:
        bound = _read(sidecar).get("cast_fingerprint") if sidecar.is_file() and not sidecar.is_symlink() else None
    except (OSError, ValueError, AttributeError):
        bound = None
    if bound is not None and bound != fingerprint(document["cast"]):
        return None
    from .voice_profile_refresh import audition_sidecar_rebind
    return audition_sidecar_rebind(
        sidecar, source_fingerprint=fingerprint(document["source"]),
        cast_fingerprint_before=fingerprint(document["cast"]),
        cast_fingerprint_after=fingerprint(candidate["cast"]),
        voice_ids=[voice["id"] for voice in candidate["cast"]["voices"]], removed=removed)


def _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes, removed=()):
    """A changed cast (new voices, new roles, removed voices) changes the fingerprint the book's audition scripts are bound to."""
    sidecar = path / "audition-scripts.json"
    if not ((added_voices or candidate["cast"] != document["cast"]) and (sidecar.exists() or sidecar.is_symlink())):
        return
    if sidecar.name in sidecars.get(path, {}):
        if added_voices:
            raise ValueError("A revision that adds voices rebinds audition-scripts.json itself; do not supply it")
        return
    record = rebound_auditions(path, document, candidate, removed=removed)
    if record is None:
        return
    sidecars.setdefault(path, {})[sidecar.name] = record
    names[path].append(sidecar.name)
    original_hashes[path][sidecar.name] = _hash(sidecar)


def _removed_voices(document, candidate):
    kept = {voice["id"] for voice in candidate["cast"]["voices"]}
    return [voice["id"] for voice in document["cast"]["voices"] if voice["id"] not in kept]


def revise_directories(revisions, *, directories=None, expected_manifest_hashes=None, progress=print,
                       scope="attribution", sidecars=None, speaker_decision_inputs=None,
                       reserved_update_locks=None, person_text=False, profile_refresh=False):
    """Publish a revision, coordinating manual decisions with profile refreshes.

    A person's text corrections (``text_edits``) and other line choices
    (``person_choices``: direction, overlap, space, group voices, murmur,
    said-together mode) the revised books had are put back where the revision
    rebuilt their lines without them, unless ``person_text`` says the revision is
    the person's own and states them itself (review-ui, where a person may undo one).
    """
    if scope not in {"attribution", "source-edit", "voice-profiles", "speaker-decisions", "character-merge",
                     "narrators", "character-rename", "ensembles", "group-proposals", "character-split",
                     "book-details", "chapter-titles", "known-speakers", "earlier-characters", "voice-changes",
                     "voice-pitch", "voice-removal"}:
        raise ValueError("Revision scope must be attribution, source-edit, voice-profiles, speaker-decisions, "
                         "character-merge, narrators, character-rename, ensembles, group-proposals, "
                         "character-split, book-details, chapter-titles, known-speakers, earlier-characters, "
                         "voice-changes, voice-pitch, or voice-removal")
    if profile_refresh and scope != "voice-profiles":
        raise ValueError("profile_refresh is accepted only for voice-profiles revisions")
    if speaker_decision_inputs is not None and scope != "speaker-decisions":
        raise ValueError("speaker_decision_inputs are accepted only for speaker-decisions revisions")
    if reserved_update_locks is not None and scope == "speaker-decisions":
        raise ValueError("speaker-decisions revisions acquire their own locks through the profile-refresh lease")
    if scope != "speaker-decisions":
        return _revise_directories(revisions, directories=directories,
                                   expected_manifest_hashes=expected_manifest_hashes,
                                   progress=progress, scope=scope, sidecars=sidecars,
                                   reserved_update_locks=reserved_update_locks, person_text=person_text,
                                   check_profiles=not profile_refresh)
    if speaker_decision_inputs is None:
        raise ValueError("speaker-decisions revisions require trusted pre-UI input documents")
    from .voice_profile_guard import refresh_locks, require_valid_profiles
    for path in revisions:
        require_valid_profiles(path)
    paths = related_directories(directories or revisions)
    with ExitStack() as stack:
        covered = set()
        for path in paths:
            if path in covered:
                continue
            stack.enter_context(refresh_locks(path, renders_in_chain=False))
            covered.update(related_directories([path]))
            covered.update(continuation_directories(path))
        return _revise_directories(revisions, directories=paths,
                                   expected_manifest_hashes=expected_manifest_hashes,
                                   progress=progress, scope=scope, sidecars=sidecars,
                                   speaker_decision_inputs=speaker_decision_inputs, person_text=person_text,
                                   check_profiles=False)


def _revise_directories(revisions, *, directories=None, expected_manifest_hashes=None, progress=print,
                        scope="attribution", sidecars=None, speaker_decision_inputs=None,
                        reserved_update_locks=None, person_text=False, check_profiles=True):
    """Stage and validate all changes, back up originals, and refresh descendants.

    This operation revises attribution and its audit/review state. Source and book
    locations stay fixed; cast and voice identities are fixed except for validated
    manual-decision appends and recorded character merges. Voice stores, aliases, render caches, and existing
    audiobooks are never part of the write inventory.

    ``scope`` selects the change contract: ``"attribution"`` (default) permits
    speaker revisions only; ``"voice-profiles"`` instead permits exactly the
    allowlisted voice profile fields (description, traits, speechTraits), their
    provenance cast_fingerprint rebind, and the refresh audit record.
    ``"speaker-decisions"`` reconstructs manual choices from trusted pre-UI
    documents and their receipts, including exact append-only voice creation.
    ``sidecars`` optionally maps a directory to already validated JSON records
    keyed by plain existing filenames. Voice profiles accept only their audition
    binding; source edits accept that plus pronunciations.json,
    scoped-pronunciations.json, and performance-plan.json. ``"character-merge"``
    accepts exactly the deterministic result of each revised book's new
    ``provenance.character_merges`` record (``character_merge.merge_document``)
    and its per-voice renderer sidecars (aliases, traits, accents, clip counts,
    audition scripts). Every file is backed
    up, replaced, and rolled back atomically with the revision.
    ``reserved_update_locks`` optionally maps exactly the update chain's
    directories to locks already owned through ``reserve_revision_scope``;
    publication reuses them instead of acquiring the locks again, and the
    render-activity re-checks trust that reservation's probe handshake.
    ``"narrators"`` moves narration between narration roles and may append
    narration roles attached to existing characters, each with its own voice
    the renderer links to the character's recording
    (``narrator_review.validate_narrator_revision``).
    ``"voice-removal"`` accepts exactly the deletion newly recorded in
    ``provenance.voice_removals`` (``voice_removal.validate_voice_removal``) with its per-voice sidecars.
    ``"book-details"`` accepts only a new ``provenance.book_details`` (a
    title or authors chosen over the EPUB's; ``book_details``).
    ``"chapter-titles"`` accepts only a new ``provenance.chapter_titles``
    (chapter titles chosen over the EPUB's; ``chapter_titles``).
    ``"character-rename"`` accepts exactly the renames newly recorded in
    ``provenance.character_renames`` (``character_rename.validate_character_rename``)
    with the accent-group name sidecar.
    Every revision that changes the cast rebinds the book's audition scripts
    (``rebound_auditions``) and, unless ``check_profiles`` is off (a speaker-decisions
    revision checks before its refresh locks; a voice-profile refresh publishes its
    own pending refresh), refuses while a voice-profile refresh of the chain is pending.
    Scopes in ``RENDER_ALLOWED_SCOPES`` (attribution, narrators, character-rename,
    book-details, chapter-titles) never refuse live renderers (see
    ``reserve_revision_scope``); every other scope still probes render
    activity before staging and again immediately before publication.
    """
    from .cli import export_bundle
    sidecars = {} if sidecars is None else {
        Path(path).resolve(): {name: deepcopy(record) for name, record in files.items()}
        for path, files in sidecars.items()}
    if sidecars and scope not in _REVISION_SIDECARS:
        raise ValueError("Revision sidecars are supported only for voice-profile or source-edit bindings")
    revisions = {Path(path).resolve(): deepcopy(document) for path, document in revisions.items()}
    speaker_decision_inputs = {Path(path).resolve(): deepcopy(document)
                               for path, document in (speaker_decision_inputs or {}).items()}
    if scope == "speaker-decisions" and set(speaker_decision_inputs) != set(revisions):
        raise ValueError("Every speaker-decisions revision needs exactly one trusted pre-UI input document")
    paths = related_directories(directories or revisions)
    reserved = ({Path(path).resolve(): lock for path, lock in (reserved_update_locks or {}).items()}
                if reserved_update_locks is not None else {})
    if reserved and set(reserved) != set(paths):
        raise ValueError("Reserved revision locks must cover exactly the update chain")
    for path, lock in reserved.items():
        _require_owned_reservation(path, lock)
    if not set(revisions) <= set(paths):
        raise ValueError("Revision directories must be included in the update chain")
    if not set(sidecars) <= set(paths):
        raise ValueError("Sidecar directories must be included in the update chain")
    originals, manifests, names, original_hashes = {}, {}, {}, {}
    for path in paths:
        document, registry, bundle_names = _completed_directory(path)
        originals[path] = document, registry
        manifests[path] = _read(path / "manifest.json")
        names[path] = ["analysis.json", "series-cast.json", *bundle_names, "manifest.json"]
        for name in sidecars.get(path, {}):
            if name not in _REVISION_SIDECARS.get(scope, frozenset()) or name in names[path]:
                raise ValueError(f"Invalid revision sidecar name: {name}")
            target = path / name
            if target.is_symlink() or not target.is_file():
                raise ValueError(f"Revision sidecars must already exist as regular files: {name}")
            names[path].append(name)
        original_hashes[path] = {name: _hash(path / name) for name in names[path]}
        # A receipt binds the books it names; a book it leaves out (a later book that is only re-linked to
        # the revised book's new history) is taken as it is now, under its lock.
        if expected_manifest_hashes is not None and (str(path) in expected_manifest_hashes
                                                     or path in expected_manifest_hashes):
            expected = expected_manifest_hashes.get(str(path), expected_manifest_hashes.get(path))
            if expected != original_hashes[path]["manifest.json"]:
                raise ValueError(f"The saved book changed after this change was prepared; reopen it and try "
                                 f"again: {path}")
        candidate = revisions.get(path, document)
        if path in revisions and not person_text:
            # A rerun that rebuilt a passage never undoes a person's correction of its words.
            from .text_edits import carry, describe
            candidate, carried = carry(document, candidate)
            # And every other choice a person made for a line (person_choices).
            from .person_choices import carry as carry_choices, describe as describe_choices
            candidate, kept = carry_choices(document, candidate)
            revisions[path] = candidate
            for line in [*describe(carried), *describe_choices(kept)]:
                progress(line)
        if (path in revisions and check_profiles and candidate["cast"] != document["cast"]):
            # A change to the cast during a pending voice-profile refresh would be overwritten by it, or
            # make its proposals stale (``voice_profile_guard``).
            from .voice_profile_guard import require_valid_profiles
            require_valid_profiles(path)
        if scope == "attribution":
            # A line given to a character only earlier books have takes that book's records in.
            from .earlier_cast import validate_taken_in
            trimmed, added_voices = (validate_taken_in(document, candidate, registry) if path in revisions
                                     else (candidate, []))
            if (trimmed["source"] != document["source"] or trimmed["cast"] != document["cast"]
                    or trimmed["provenance"].get("series") != document["provenance"].get("series")):
                raise ValueError("Speaker revisions must preserve source, cast, and series identities")
            if added_voices:
                if reason := _render_active(path):
                    raise BookBusy("A character from an earlier book joins the cast only while the book is not "
                                   f"rendering; finish the render first: {path} ({reason})")
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
        elif scope == "source-edit":
            if path in revisions:
                if (candidate["source"].get("book") != document["source"].get("book")
                        or (added_voices := appended_cast(_uncited(document["cast"]), _uncited(candidate["cast"]))) is None
                        or candidate["provenance"].get("series") != document["provenance"].get("series")):
                    raise ValueError("Source-only updates must preserve book identity and series context, and may "
                                     "only add cast records after the saved ones")
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Source-only updates may change only the selected book")
        elif scope == "character-merge":
            if path in revisions:
                from .character_merge import validate_character_merge
                validate_character_merge(document, candidate, earlier_character_ids={
                    row["id"] for book in registry["books"][:-1] for row in book["cast"]["characters"]})
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes,
                                  _removed_voices(document, candidate))
        elif scope == "character-rename":
            if path in revisions:
                from .character_rename import validate_character_rename
                validate_character_rename(document, candidate)
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("A character rename may change only the books it names")
        elif scope == "book-details":
            if path in revisions:
                from .book_details import validate_book_details_revision
                validate_book_details_revision(document, candidate)
            elif candidate != document:
                raise ValueError("A title or author change may change only the selected book")
        elif scope == "chapter-titles":
            if path in revisions:
                from .chapter_titles import validate_chapter_titles_revision
                validate_chapter_titles_revision(document, candidate)
            elif candidate != document:
                raise ValueError("A chapter title change may change only the selected book")
        elif scope == "character-split":
            if path in revisions:
                from .character_split import validate_character_split
                added_voices = validate_character_split(document, candidate)
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("A character split may change only the selected book")
        elif scope == "known-speakers":
            if path in revisions:
                from .known_speakers import validate_known_speakers
                added_voices = validate_known_speakers(document, candidate, registry)
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Known speakers may change only the selected book")
        elif scope == "voice-changes":
            if path in revisions:
                from .voice_changes import validate_voice_changes
                added_voices = validate_voice_changes(document, candidate, registry)
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Voice changes may change only the selected book")
        elif scope == "voice-pitch":
            if path in revisions:
                from .voice_pitch import validate_voice_pitch
                validate_voice_pitch(document, candidate)
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("A voice pitch decision may change only the selected book")
        elif scope == "voice-removal":
            if path in revisions:
                from .voice_removal import validate_voice_removal
                validate_voice_removal(document, candidate)
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes,
                                  _removed_voices(document, candidate))
            elif candidate != document:
                raise ValueError("Deleting voices may change only the selected book")
        elif scope == "earlier-characters":
            if path in revisions:
                from .earlier_cast import validate_take_in_revision
                added_voices = validate_take_in_revision(document, candidate, registry)
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Taking characters in may change only the selected book")
        elif scope == "narrators":
            if path in revisions:
                from .narrator_review import validate_narrator_revision
                added_voices = validate_narrator_revision(document, candidate)
                _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Narrator revisions may change only the selected book")
        elif scope == "group-proposals":
            if path in revisions:
                from .ensembles import validate_group_proposal_revision
                validate_group_proposal_revision(document, candidate)
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Group proposals may change only the selected book")
        elif scope == "ensembles":
            if path in revisions:
                from .ensembles import validate_ensemble_revision
                validate_ensemble_revision(document, candidate, registry)
                removed = _removed_voices(document, candidate)
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes, removed)
            elif candidate != document:
                raise ValueError("Ensemble revisions may change only the selected book")
        elif scope == "voice-profiles":
            if path in revisions:
                if candidate["cast"] != document["cast"]:
                    # Bound before the check, which refuses a record that does not name the candidate's cast.
                    candidate = _bind_voice_samples(candidate, [])
                    revisions[path] = candidate
                differences = profile_revision_differences(document, candidate)
                if differences:
                    raise ValueError("Voice-profile revisions may change only cast voice description, traits, "
                                     "and speechTraits with their provenance bindings; rejected: "
                                     + "; ".join(differences[:6]))
                _rebind_auditions(path, document, candidate, [], sidecars, names, original_hashes)
            elif candidate != document:
                raise ValueError("Voice-profile revisions may change only the selected book")
        elif path in revisions:
            from .manual_speaker_revision import validate_manual_speaker_revision
            added_voices = validate_manual_speaker_revision(
                document, speaker_decision_inputs[path], candidate, registry)
            _rebind_auditions(path, document, candidate, added_voices, sidecars, names, original_hashes)
        if path in revisions and revisions[path]["cast"] != document["cast"]:
            # The analysis's own audition records follow every cast change, whichever check made it (as the
            # sidecar does, ``_rebind_auditions``): removed voices' scripts leave, and the record names the
            # new cast; added voices get theirs at casting.
            revisions[path] = _bind_voice_samples(revisions[path], _removed_voices(document, revisions[path]))
        if path in revisions:
            # Who reads narration is the narration rules' decision (the narration spans), whatever else this
            # change is: narration it touched goes back to that reader (``narrator_review.keep_span_readers``).
            # After the scope's own checks, which hold the change as its maker made it.
            from .narrator_review import keep_span_readers
            candidate, kept_readers = keep_span_readers(document, revisions[path], path)
            revisions[path] = candidate
            if kept_readers:
                progress(f"{len(kept_readers)} narration passage(s) this change gave another reader keep the "
                         "reader the narration rules give them.")
        if readiness(candidate)["errors"]:
            raise ValueError("Cannot publish an invalid speaker revision")
        if scope not in RENDER_ALLOWED_SCOPES and path in revisions:
            require_not_rendering([path])
    locks = []
    transaction = None
    installed = []
    try:
        for path in paths:
            if path in reserved:
                continue
            # Another process (an analysis of a later book saving a step) holds it for seconds.
            locks.append(_acquire_update_lock(path, progress))
        transaction = paths[0] / ".analysis-revisions" / uuid.uuid4().hex
        transaction.mkdir(parents=True)
        snapshots, prepared, journal = {}, {}, {"version": 1, "status": "preparing", "books": []}
        for number, path in enumerate(paths, 1):
            original, registry = originals[path]
            document = deepcopy(revisions.get(path, original))
            registry = deepcopy(registry)
            registry["books"] = [deepcopy(snapshots.get((registry["series_id"], book["source_fingerprint"]), book))
                                 for book in registry["books"]]
            # A resolved parent attribution may have been copied into descendants
            # as a review issue. Refresh only such inherited review records.
            history = dict(registry, books=registry["books"][:-1])
            if scope in {"attribution", "speaker-decisions", "character-merge", "narrators", "character-split",
                         "known-speakers", "voice-removal"}:
                _refresh_import_reviews(document, history, document["provenance"]["series"])
            document["readiness"] = readiness(document)
            snapshot = _snapshot(document)
            registry["books"][-1] = snapshot
            snapshots[(registry["series_id"], snapshot["source_fingerprint"])] = snapshot
            original_fingerprint = fingerprint(original["source"])
            if original_fingerprint != snapshot["source_fingerprint"]:
                snapshots[(registry["series_id"], original_fingerprint)] = snapshot
            validate_registry(registry)
            base = transaction / f"book-{number:04d}"
            before, after = base / "before", base / "after"
            before.mkdir(parents=True)
            for name in names[path]:
                (before / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path / name, before / name)
                if _hash(before / name) != original_hashes[path][name]:
                    raise ValueError(f"Analysis changed while staging the revision: {path}")
            export_bundle(document, after, allow_review=True)
            write_json(after / "analysis.json", document)
            write_json(after / "series-cast.json", registry)
            for name, record in sidecars.get(path, {}).items():
                write_json(after / name, record)
            manifest = _read(after / "manifest.json")
            if {row["path"] for row in manifest["files"]["scripts"]} != {
                    row["path"] for row in manifests[path]["files"]["scripts"]}:
                raise ValueError("Speaker revisions must preserve the chapter file layout")
            manifest["analysis_directory"] = {"version": 1, "sha256": {
                name: _hash(after / name) for name in ("analysis.json", "series-cast.json")}}
            link = deepcopy(manifests[path].get("continuation"))
            if link:
                parent = (path / link["path"]).resolve()
                parent_folder = prepared.get(parent, parent)
                parent_manifest = _read(parent_folder / "manifest.json")
                parent_document, parent_registry, _ = _completed_directory(parent_folder)
                if registry["books"][:-1] != parent_registry["books"]:
                    raise ValueError("Revised continuation histories disagree")
                link.update(source_fingerprint=fingerprint(parent_document["source"]),
                            analysis_sha256=parent_manifest["analysis_directory"]["sha256"]["analysis.json"],
                            series_cast_sha256=parent_manifest["analysis_directory"]["sha256"]["series-cast.json"])
            manifest["continuation"] = link
            write_json(after / "manifest.json", manifest, overwrite=True)
            _completed_directory(after)
            prepared[path] = after
            journal["books"].append({"directory": str(path), "backup": str(before), "prepared": str(after),
                                     "before_sha256": original_hashes[path],
                                     "after_sha256": {name: _hash(after / name) for name in names[path]}})
        journal["status"] = "prepared"
        write_json(transaction / "revision.json", journal)
        # No source file is changed until the whole chain has been prepared.
        for path in paths:
            if any(_hash(path / name) != checksum for name, checksum in original_hashes[path].items()):
                raise ValueError(f"Analysis changed before publication: {path}")
            if (scope not in RENDER_ALLOWED_SCOPES and path in revisions
                    and (reason := _render_active(path))):
                raise BookBusy(f"Rendering started during revision: {path} ({reason})")
        # A reservation destroyed or replaced after entry cannot write: each
        # handle must still prove exclusive ownership immediately before the
        # first install, with no silent reacquisition of stale ownership.
        for path, lock in reserved.items():
            _require_owned_reservation(path, lock)
        journal["status"] = "applying"
        write_json(transaction / "revision.json", journal, overwrite=True)
        for entry in journal["books"]:
            path = Path(entry["directory"])
            # The manifest last: until it is there, a kill leaves a book that visibly needs settling.
            for name in sorted(names[path], key=lambda name: name == "manifest.json"):
                # Record the attempted replacement first: an interruption may
                # arrive after os.replace succeeds but before _install returns.
                installed.append((entry, name))
                _install(Path(entry["prepared"]) / name, path / name)
            progress(f"Updated analysis and continuation metadata: {path}")
        for path in paths:
            _completed_directory(path)
            continuation_directories(path)
        journal["status"] = "complete"
        write_json(transaction / "revision.json", journal, overwrite=True)
        # The manifest hash each rewritten book was given: a caller's next receipt, which
        # re-reading the manifest after the save could not give (another save may follow).
        written = {str(Path(entry["directory"]).resolve()): entry["after_sha256"]["manifest.json"]
                   for entry in journal["books"] if "manifest.json" in entry["after_sha256"]}
        return {"directories": [str(path) for path in paths], "backup_directory": str(transaction),
                "manifest_sha256": written}
    except BaseException:
        rollback_errors = []
        for entry, name in reversed(installed):
            try:
                path = Path(entry["directory"]) / name
                if _hash(path) not in {entry["before_sha256"][name], entry["after_sha256"][name]}:
                    raise ValueError("A concurrent writer changed this file")
                _install(Path(entry["backup"]) / name, path)
            except BaseException as exc:
                rollback_errors.append(f"{entry['directory']}/{name}: {exc}")
        if transaction is not None and (transaction / "revision.json").exists():
            journal["status"] = "rollback_incomplete" if rollback_errors else "rolled_back"
            journal["rollback_errors"] = rollback_errors
            write_json(transaction / "revision.json", journal, overwrite=True)
        if rollback_errors:
            raise ValueError("The save failed and could not be undone completely; the next command on this book "
                             f"finishes undoing it from the copies in {transaction}")
        raise
    finally:
        for lock in reversed(locks):
            lock.rmdir()
