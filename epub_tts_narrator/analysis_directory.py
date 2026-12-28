"""Publish complete per-book analyses and carry series history forward read-only."""

from __future__ import annotations

from copy import deepcopy
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import threading

from .analysis_progress import (CACHE_DIRNAME, JUNK, PENDING_DIRNAME, PUBLISH_DIRNAME, fcntl, is_pending_directory,
                                is_unfinished_directory)
from .contracts import manifest_provenance, readiness, review_items, validate_document
from .pipeline import fingerprint, write_json
from .series import load_registry, save_registry, validate_registry


def default_output(input_path):
    return Path.cwd() / f"{Path(input_path).stem}.audiobook"


def validate_output(output, *, allow_pending=False):
    """Check a new destination without creating it or changing existing files.

    An empty directory, or one holding only what an unfinished run left, is as
    good as a new one (``is_unfinished_directory``); one with a run's saved
    progress needs ``allow_pending``. A directory holding anything else is
    somebody's own and is refused.
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        if not is_unfinished_directory(output) or (is_pending_directory(output) and not allow_pending):
            raise FileExistsError(f"Output directory already exists: {output}; choose another directory")
    resolved = output.resolve()
    for parent in resolved.parents:
        if parent.exists():
            if not parent.is_dir():
                raise ValueError(f"Output parent is not a directory: {parent}")
            break
    return resolved


def fresh_registry(output):
    """Use the final path for stable IDs even when a run is interrupted."""
    return load_registry(validate_output(output) / "series-cast.json")


def _identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino


def _regular_file(directory, name):
    path = directory / name
    for component in (path, *path.parents):
        if component == directory:
            break
        if component.is_symlink():
            raise ValueError(f"Analysis directory must not contain symlinked files: {name}")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Analysis directory needs a regular file: {name}")
    return path


def _read_json(path):
    def reject(value):
        raise ValueError("Non-finite numbers are not valid JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _bundle_files(manifest):
    if not isinstance(manifest, dict) or manifest.get("format") != "epub-audiobook-bundle" or manifest.get("version") != 2:
        raise ValueError("Continuation requires a completed version-2 analysis directory")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"source", "cast", "review", "scripts"}:
        raise ValueError("Invalid analysis directory file inventory")
    if any(files[key] != f"{key}.json" for key in ("source", "cast", "review")):
        raise ValueError("Invalid analysis directory file inventory")
    scripts = files["scripts"]
    if not isinstance(scripts, list):
        raise ValueError("Invalid analysis directory chapter inventory")
    names = ["source.json", "cast.json", "review.json"]
    for index, chapter in enumerate(scripts, 1):
        expected = f"scripts/chapter-{index:04d}.jsonl"
        if not isinstance(chapter, dict) or chapter.get("path") != expected:
            raise ValueError("Invalid analysis directory chapter filename")
        names.append(expected)
    checksums = manifest.get("sha256")
    if not isinstance(checksums, dict) or set(checksums) != set(names):
        raise ValueError("Analysis directory checksum inventory is incomplete")
    return names


def _continuation_entry(manifest):
    """Missing links are supported for outputs created before directory ancestry."""
    link = manifest.get("continuation")
    if link is None:
        return None
    fields = {"version", "path", "series_id", "source_fingerprint", "analysis_sha256", "series_cast_sha256"}
    if (not isinstance(link, dict) or set(link) != fields or link.get("version") != 1
            or not isinstance(link.get("path"), str) or not link["path"].strip()
            or Path(link["path"]).is_absolute() or "\x00" in link["path"]
            or not isinstance(link.get("series_id"), str) or not link["series_id"]):
        raise ValueError("Invalid analysis directory continuation link")
    for field in ("source_fingerprint", "analysis_sha256", "series_cast_sha256"):
        value = link.get(field)
        if (not isinstance(value, str) or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)):
            raise ValueError("Invalid analysis directory continuation identity")
    return link


def _readiness_matches(saved, current):
    """Accept the former advisory-review status without rewriting prior books."""
    legacy = dict(current, ready=not current["errors"] and current["review_count"] == 0)
    return saved == current or saved == legacy


def _validate_script_rows(directory, manifest, document):
    """Require chapter rows and sequence metadata to reproduce the analysis."""
    cursor = 0
    for chapter in manifest["files"]["scripts"]:
        start = cursor
        with _regular_file(directory, chapter["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if (cursor >= len(document["segments"]) or not isinstance(row, dict)
                        or row.get("sequence") != cursor
                        or any(row.get(key) != value for key, value in document["segments"][cursor].items())):
                    raise ValueError("Prior chapter scripts and analysis disagree")
                cursor += 1
        if (chapter.get("sequence_start") != start or chapter.get("sequence_end") != cursor
                or chapter.get("segment_count") != cursor - start):
            raise ValueError("Prior chapter sequence inventory is inconsistent")
    if cursor != len(document["segments"]):
        raise ValueError("Prior chapter scripts do not cover the analysis")


_VALIDATED = {}  # resolved directory -> (file stat keys, (document, registry, names)), this process only
_VALIDATED_LOCK = threading.Lock()


def _file_key(path):
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat.S_IFMT(info.st_mode), info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


def _directory_keys(directory, names):
    """The stat of every file ``_completed_directory`` reads, so any edit, replacement or link shows."""
    return tuple(_file_key(directory / name)
                 for name in ("manifest.json", "analysis.json", "series-cast.json", "scripts", *names))


_MANIFESTS = {}  # manifest path -> (stat key, parsed manifest), this process only


def _saved_manifest(directory):
    """``manifest.json`` of ``directory`` for reading only, parsed again only when the file changes."""
    path = _regular_file(Path(directory), "manifest.json")
    key = _file_key(path)
    with _VALIDATED_LOCK:
        saved = _MANIFESTS.get(path)
    if saved is not None and saved[0] == key:
        return saved[1]
    manifest = _read_json(path)
    if _file_key(path) == key:
        with _VALIDATED_LOCK:
            _MANIFESTS[path] = (key, manifest)
    return manifest


def _validated_directory(directory):
    """``_completed_directory`` for read-only use, validated once per process while its files are unchanged.

    A series' later book reaches each earlier book many times when it opens
    (every load of an earlier book checks that book's own ancestors), and each
    check reads, hashes and validates whole analyses. The result is remembered
    with the stat of every file the check read and reused while they are all
    unchanged. Callers must not modify what it returns.
    """
    directory = Path(directory).resolve()
    with _VALIDATED_LOCK:
        saved = _VALIDATED.get(directory)
    if saved is not None and _directory_keys(directory, saved[1][2]) == saved[0]:
        return saved[1]
    before = None
    try:
        names = _bundle_files(_read_json(_regular_file(directory, "manifest.json")))
        before = _directory_keys(directory, names)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass  # _completed_directory reports it
    result = _completed_directory(directory)
    if before is not None and _directory_keys(directory, result[2]) == before:
        with _VALIDATED_LOCK:
            _VALIDATED[directory] = (before, result)
    return result


def settled(read):
    """``read(directory, …)``, which first puts right a save of the book that was stopped partway.

    A program killed while it replaced a book's files leaves some old and some new. Any read that finds a book
    in disagreement finishes or undoes that save (``interrupted_saves``) and reads again."""
    @functools.wraps(read)
    def reading(directory, *args, **options):
        from . import interrupted_saves
        settled_before = interrupted_saves.settled_count
        try:
            return read(directory, *args, **options)
        except ValueError:
            # A book read on the way (the one before it in the series) may have settled it already.
            if not interrupted_saves.settle(directory) and interrupted_saves.settled_count == settled_before:
                raise
        return read(directory, *args, **options)
    return reading


@settled
def _completed_directory(directory):
    """Validate the bundle and its matching cumulative series snapshot (fresh objects the caller may change)."""
    return _check_completed_directory(Path(directory).resolve())


def _check_completed_directory(directory):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f"Previous analysis directory does not exist: {directory}")
    try:
        manifest = _read_json(_regular_file(directory, "manifest.json"))
        names = _bundle_files(manifest)
        _continuation_entry(manifest)
        for name in names:
            path = _regular_file(directory, name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Analysis directory checksum mismatch: {name} in {directory}")
        metadata = manifest.get("analysis_directory")
        if (not isinstance(metadata, dict) or metadata.get("version") != 1
                or not isinstance(metadata.get("sha256"), dict)
                or set(metadata["sha256"]) != {"analysis.json", "series-cast.json"}):
            raise ValueError("Analysis directory continuation metadata is missing or invalid")
        for name, checksum in metadata["sha256"].items():
            path = _regular_file(directory, name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Analysis directory checksum mismatch: {name} in {directory}")
        document = _read_json(_regular_file(directory, "analysis.json"))
        errors = validate_document(document)
        if errors:
            raise ValueError("Invalid prior analysis: " + "; ".join(errors[:3]))
        registry = validate_registry(_read_json(_regular_file(directory, "series-cast.json")))
        source_hash = fingerprint(document["source"])
        state = readiness(document)
        if (manifest.get("source_fingerprint") != source_hash
                or manifest.get("book") != document["source"]["book"]
                or manifest.get("chapters") != document["source"]["chapters"]
                or manifest.get("provenance") not in (manifest_provenance(document["provenance"]), document["provenance"])
                or not _readiness_matches(manifest.get("readiness"), state)
                or _read_json(directory / "source.json") != document["source"]
                or _read_json(directory / "cast.json") != document["cast"]
                or _read_json(directory / "review.json") != review_items(document)):
            raise ValueError("Prior bundle and analysis disagree; use a complete analysis output")
        _validate_script_rows(directory, manifest, document)
        series = document["provenance"].get("series", {})
        if series.get("series_id") != registry["series_id"] or not registry["books"]:
            raise ValueError("Prior analysis and series registry have different identities")
        latest = registry["books"][-1]
        expected = {"source_fingerprint": source_hash, "book": document["source"]["book"],
                    "cast": document["cast"], "series_provenance": series,
                    "issues": document["issues"]}
        if (any(latest.get(key) != value for key, value in expected.items())
                or not _readiness_matches(latest.get("readiness"), state)):
            raise ValueError("Prior analysis does not match the latest series snapshot")
        return document, registry, names
    except FileNotFoundError as exc:
        raise ValueError("Previous analysis directory is incomplete; manifest.json, analysis.json, "
                         "series-cast.json, and all bundle files are required") from exc
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Invalid analysis directory metadata") from exc


def _continuation_chain(directory, document, registry):
    """Validate each ancestor once, preserving nearest-first lookup order."""
    current = Path(directory).resolve()
    visited = {current}
    ancestors = []
    while True:
        manifest = _saved_manifest(current)
        link = _continuation_entry(manifest)
        if link is None:
            return ancestors
        parent = (current / link["path"]).resolve()
        if parent in visited:
            raise ValueError(f"Cycle in analysis directory continuation chain: {parent}")
        visited.add(parent)
        try:
            parent_document, parent_registry, _ = _validated_directory(parent)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot load continuation parent {parent}: {exc}") from exc
        parent_metadata = _saved_manifest(parent)["analysis_directory"]["sha256"]
        if (parent_registry["series_id"] != link["series_id"]
                or fingerprint(parent_document["source"]) != link["source_fingerprint"]
                or parent_metadata["analysis.json"] != link["analysis_sha256"]
                or parent_metadata["series-cast.json"] != link["series_cast_sha256"]):
            raise ValueError(f"Continuation parent identity does not match the recorded book: {parent}")
        if (registry["series_id"] != parent_registry["series_id"]
                or registry["books"][:-1] != parent_registry["books"]):
            raise ValueError(f"Continuation parent history does not match this book: {parent}")
        ancestors.append(parent)
        current, document, registry = parent, parent_document, parent_registry


@settled
def continuation_directories(directory):
    """Return validated parent book directories, nearest first, without writing.

    Paths are resolved relative to the book containing each link, so moving a
    series directory as a unit keeps its ancestry intact. Voice assets are
    deliberately excluded from validation: they can be created after analysis.
    Older standalone bundles without a continuation field have no ancestors.
    """
    directory = Path(directory).resolve()
    try:
        manifest = _saved_manifest(directory)
        if not isinstance(manifest, dict):
            raise ValueError("Invalid analysis directory manifest")
        if _continuation_entry(manifest) is None:
            return []
        document, registry, _ = _validated_directory(directory)
        return _continuation_chain(directory, document, registry)
    except OSError as exc:
        raise ValueError(f"Cannot read analysis directory continuation chain at {directory}: {exc}") from exc


@settled
def continuation_registry(previous_dir, source):
    """Read a complete previous output without updating any previous artifacts."""
    document, registry, _ = _completed_directory(previous_dir)
    _continuation_chain(previous_dir, document, registry)
    if any(book["source_fingerprint"] == fingerprint(source) for book in registry["books"]):
        raise ValueError("This book is already in the continuation history; select the preceding book's output "
                         "or start without --continue-from")
    return deepcopy(registry)


def _rollback(output, owned_directories, expected_files):
    """Remove only artifacts this publication still owns, preserving outsiders."""
    try:
        if _identity(output) != owned_directories.get(output):
            return
    except OSError:
        return
    for path, identity in reversed(list(expected_files.items())):
        try:
            if _identity(path.parent) != owned_directories.get(path.parent):
                continue
            if _identity(path) == identity:
                path.unlink()
        except OSError:
            pass
    for path, identity in reversed(list(owned_directories.items())):
        try:
            if _identity(path) == identity:
                path.rmdir()
        except OSError:
            # A concurrently added file or replaced directory belongs to its writer.
            pass


def _same_file(path, other):
    return (path.is_file() and not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(other.read_bytes()).digest())


def _hold_staging(staging, output):
    """An open descriptor holding ``staging`` for this process; the kernel frees it when the process ends."""
    descriptor = os.open(staging, os.O_RDONLY)
    try:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(descriptor)
        raise FileExistsError(f"Another analysis is saving this book: {output}; wait for it to finish") from exc
    return descriptor


def settle_publication(output):
    """Finish, or undo, a book's first save that was stopped partway; True when the book is complete.

    ``publish_directory`` links the finished files, then removes the run's progress, then links the manifest.
    When every file is there only the manifest is missing, and it is linked now. Otherwise the ones already
    linked are removed, and the run resumes from its progress and saves again."""
    output = Path(output)
    staging = output / PUBLISH_DIRNAME
    if staging.is_symlink() or not staging.is_dir():
        return (output / "manifest.json").is_file()
    descriptor = _hold_staging(staging, output)
    try:
        bundle = staging / "bundle"
        complete = (output / "manifest.json").is_file()
        if not complete:
            staged = ([path.relative_to(bundle) for path in sorted(bundle.rglob("*")) if path.is_file()]
                      if bundle.is_dir() else [])
            linked = [name for name in staged if _same_file(output / name, bundle / name)]
            try:
                _, _, names = _check_completed_directory(bundle)
            except ValueError:
                names = None  # stopped while the files were still being made
            if names is not None and {Path(name) for name in ("analysis.json", "series-cast.json", *names)} <= set(linked):
                shutil.rmtree(output / PENDING_DIRNAME, ignore_errors=True)
                os.link(bundle / "manifest.json", output / "manifest.json")
                complete = True
            else:
                for name in linked:
                    (output / name).unlink()
                try:
                    (output / "scripts").rmdir()
                except OSError:
                    pass  # never made, or holding something this save did not put there
        shutil.rmtree(staging)
        return complete
    finally:
        os.close(descriptor)


def publish_directory(document, registry, output, exporter, *, continue_from=None, source_epub=None):
    """Commit an analysis, cumulative cast, and chapter bundle without clobbering.

    A pending analysis directory (``.analysis-pending/`` checkpoints from an
    interrupted run) is finalized in place: bundle content is linked first, the
    pending state is removed only after every content link succeeded, and
    ``manifest.json`` is linked last as the completeness signal.
    """
    settle_publication(output)
    output = validate_output(output, allow_pending=True)
    continuation = None
    if continue_from is not None:
        previous = Path(continue_from).resolve()
        prior_document, prior_registry, _ = _completed_directory(previous)
        _continuation_chain(previous, prior_document, prior_registry)
        if registry != prior_registry:
            raise ValueError("Continuation parent changed during analysis or has a different history")
        metadata = _read_json(previous / "manifest.json")["analysis_directory"]["sha256"]
        continuation = {"version": 1, "path": os.path.relpath(previous, output),
                        "series_id": prior_registry["series_id"],
                        "source_fingerprint": fingerprint(prior_document["source"]),
                        "analysis_sha256": metadata["analysis.json"],
                        "series_cast_sha256": metadata["series-cast.json"]}
    pending = is_pending_directory(output)
    owned_directories, expected_files = {}, {}
    if not pending:
        # Parent folders are ordinary locations, not analysis state.
        output.mkdir(parents=True, exist_ok=True)
        owned_directories[output] = _identity(output)
    staging = output / PUBLISH_DIRNAME
    staging.mkdir()
    held = _hold_staging(staging, output)
    try:
        bundle = staging / "bundle"
        state = exporter(document, bundle, allow_review=True)
        write_json(bundle / "analysis.json", document)
        # save_registry checks its input snapshot before publication. Seeding the
        # temporary copy preserves that check and never changes the prior book.
        write_json(bundle / "series-cast.json", registry)
        save_registry(bundle / "series-cast.json", registry, document)
        manifest = _read_json(bundle / "manifest.json")
        manifest["analysis_directory"] = {"version": 1, "sha256": {
            name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
            for name in ("analysis.json", "series-cast.json")}}
        manifest["continuation"] = continuation
        write_json(bundle / "manifest.json", manifest, overwrite=True)
        _, _, bundle_names = _completed_directory(bundle)
        hint_names = []
        if source_epub is not None:
            from .source_epub import SOURCE_EPUB_HINT, remember_source_epub
            # The EPUB may have changed since it was read (a library rewriting its metadata): one that still
            # reads as this book is remembered, as on an update.
            remember_source_epub(bundle, source_epub, document["source"]["book"]["id"], saved_source=document["source"])
            hint_names.append(SOURCE_EPUB_HINT)
        names = ["analysis.json", "series-cast.json", *bundle_names, *hint_names, "manifest.json"]
        expected_files = {output / name: _identity(bundle / name) for name in names}
        allowed = {PENDING_DIRNAME, CACHE_DIRNAME, staging.name} | JUNK
        if {path.name for path in output.iterdir()} - allowed:
            raise FileExistsError(f"Output directory changed during publication: {output}")
        owned_directories[output] = _identity(output)
        scripts = output / "scripts"
        scripts.mkdir()
        owned_directories[scripts] = _identity(scripts)
        for name in names[:-1]:
            os.link(bundle / name, output / name)
        if pending:
            # Every content link succeeded, so the analyzer-owned pending
            # checkpoints are removed before manifest.json restores the
            # completeness signal. A failure above this point leaves the
            # checkpoints intact for a publish-only rerun, and _rollback never
            # registers or removes them. A kill from here on leaves only the
            # manifest to link, which ``settle_publication`` does.
            shutil.rmtree(output / PENDING_DIRNAME)
        os.link(bundle / "manifest.json", output / "manifest.json")
        return state
    except BaseException:
        # The staging folder goes last: a kill in between still shows which linked files are this save's.
        _rollback(output, owned_directories, expected_files)
        shutil.rmtree(staging, ignore_errors=True)
        _rollback(output, owned_directories, {})  # a folder made for this save, now empty
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        os.close(held)
