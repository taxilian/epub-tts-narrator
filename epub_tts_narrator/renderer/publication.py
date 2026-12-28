"""Replace only renderer-owned books after their replacement is ready."""

from __future__ import annotations

import glob
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from .book_output import (LEGACY_AUDIOBOOK_FILENAME, adopted_audiobook_filename,
                           recorded_audiobook_filename)
from .common import digest, file_hash, read_json, regular_file
from .run_locks import JUNK, acquire_directory_lock


def _backups(destination):
    return destination.parent.glob(f".{glob.escape(destination.name)}.previous-*")


def _restore_interrupted(destination, book_id):
    """Put right a publication killed between its two renames, or before it removed the book it had replaced.

    The replaced book was checked to hold nothing but this renderer's files before it was moved aside, so it is
    put back when nothing took its place, and removed when the new one is complete."""
    if not any(_backups(destination)):
        return
    try:
        reservation = acquire_directory_lock(destination.parent / f".{destination.name}.publish.lock")
    except FileExistsError:
        return  # being published right now, by another program or by the caller
    try:
        backups = sorted((path for path in _backups(destination) if path.is_dir() and not path.is_symlink()),
                         key=lambda path: path.stat().st_mtime_ns)
        if backups and not os.path.lexists(destination):
            os.rename(backups.pop(), destination)
        if backups and _published(destination, book_id) is not None:
            for path in backups:
                shutil.rmtree(path)
    finally:
        reservation.rmdir()


def published_book(directory, book_id):
    """The renderer's own book at ``directory`` (see ``_published``), after an interrupted publication is put right."""
    _restore_interrupted(Path(directory), book_id)
    return _published(directory, book_id)


def _published(directory, book_id):
    """Validate that a directory is this book's completed, renderer-owned publication.

    Published files are a derived artifact: the bundle, the render work, and
    the current configuration decide their contents, and the next publication
    recreates every one of them. A deleted, renamed, or modified published
    file therefore never blocks a render. Only ownership and foreign files the
    renderer does not own are refused.
    """
    directory = Path(directory)
    if not directory.exists() and not directory.is_symlink():
        return None
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("output must be a regular directory")
        if {path.name for path in directory.iterdir()} <= {*JUNK, "chapter-links"}:
            return None  # an empty folder, or only the links of chapters: nothing was published here
        record = read_json(regular_file(directory / "render.json"))
        if (not isinstance(record, dict) or record.get("format") != "audiobook-render"
                or record.get("version") != 1 or record.get("status") != "complete"):
            raise ValueError("not a completed renderer output")
        files = record.get("files_sha256")
        audio = record.get("audio")
        if not isinstance(audio, dict):
            raise ValueError("published audio manifest is invalid")
        recorded = recorded_audiobook_filename(audio) or LEGACY_AUDIOBOOK_FILENAME
        required = {"source.json", "cast.json", "verification.json", "audio-manifest.json",
                    "sync.json", recorded}
        if not isinstance(files, dict) or not required.issubset(files):
            raise ValueError("published file inventory is incomplete")
        expected_dirs = set()
        for name, checksum in files.items():
            path = PurePosixPath(name)
            if (not name or path.is_absolute() or path.as_posix() != name
                    or ".." in path.parts or "\\" in name or name == "render.json"
                    or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
                raise ValueError("invalid published file inventory")
            expected_dirs.update(parent.as_posix() for parent in path.parents if parent != PurePosixPath("."))
        expected = set(files)
        adopted = adopted_audiobook_filename(directory, audio)
        if adopted is not None:
            expected.discard(recorded)
            expected.add(adopted)
        found = set()
        for path in directory.rglob("*"):
            name = path.relative_to(directory).as_posix()
            if path.is_symlink():
                if name.startswith("chapter-links/"):
                    continue
                raise ValueError(f"published output contains a symlink: {name}")
            if path.is_dir():
                if name != "chapter-links" and name not in expected_dirs:
                    raise ValueError(f"output contains an untracked directory: {name}")
            elif path.is_file():
                if path.name in JUNK:
                    continue  # Finder's, from a person looking in the folder
                if name.startswith("chapter-links/"):
                    raise ValueError(f"chapter-links entries must be symlinks: {name}")
                found.add(name)
            else:
                raise ValueError(f"output contains a nonregular file: {name}")
        untracked = found - expected - {"render.json"}
        if untracked:
            raise ValueError(f"output contains untracked files: {sorted(untracked)[0]}")
        sync = read_json(regular_file(directory / "sync.json"))
        if (not isinstance(sync, dict)
                or sync.get("audio_file") is not None and sync["audio_file"] != recorded):
            raise ValueError("published audiobook filename differs between audio-manifest.json and sync.json")
        source = read_json(regular_file(directory / "source.json"))
        if (not isinstance(source, dict) or not isinstance(source.get("book"), dict)
                or source["book"].get("id") != book_id
                or not isinstance(audio, dict) or not isinstance(audio.get("book"), dict)
                or audio["book"].get("id") != book_id):
            raise ValueError("output belongs to a different book")
        chapters = audio.get("chapters")
        if (type(record.get("partial_book")) is not bool or not isinstance(chapters, list)
                or not chapters or any(not isinstance(chapter, dict)
                    or not isinstance(chapter.get("id"), str) or not chapter["id"] for chapter in chapters)
                or len({chapter["id"] for chapter in chapters}) != len(chapters)):
            raise ValueError("invalid published chapter metadata")
        if audio != read_json(regular_file(directory / "audio-manifest.json")):
            raise ValueError("published audio manifest differs from render.json")
        return record
    except (ValueError, OSError, TypeError) as exc:
        raise ValueError(f"Output already exists and cannot be safely updated: {directory}: {exc}. "
                         "Fix the reported problem or choose another output directory.") from exc


def published_gaps(directory, record):
    """Return the published files that no longer satisfy their publication.

    Missing and modified files are recreated by the next publication, so a
    published book is reused only when nothing is missing or changed.
    """
    directory = Path(directory)
    files = record.get("files_sha256") if isinstance(record, dict) else None
    missing, modified = [], []
    if not isinstance(files, dict):
        return missing, modified
    for name, checksum in sorted(files.items()):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            missing.append(name)
        elif file_hash(path) != checksum:
            modified.append(name)
    return missing, modified


def check_selection(previous, chapter_ids, *, partial):
    """An explicitly partial render must not silently replace a larger audiobook."""
    if previous is not None and partial:
        saved = [chapter.get("id") for chapter in previous["audio"]["chapters"]]
        if saved != list(chapter_ids):
            raise ValueError("The existing audiobook covers different chapters. Use --chapters-only "
                             "to update selected chapters, then render or assemble the whole book; "
                             "or choose a separate output directory for this partial audiobook.")


_UNSPECIFIED = object()


def publish(stage, destination, *, expected=_UNSPECIFIED):
    """Publish completed staging; roll back the previous book on a failed rename."""
    stage, destination = Path(stage), Path(destination)
    reservation_path = destination.parent / ("." + destination.name + ".publish.lock")
    try:
        reservation = acquire_directory_lock(reservation_path)
    except FileExistsError as exc:
        raise ValueError(
            f"Another running program is publishing this output; retry when it finishes: {destination}") from exc
    backup = None
    try:
        if destination.exists() or destination.is_symlink():
            incoming = read_json(regular_file(stage / "render.json"))
            book_id = incoming["audio"]["book"]["id"]
            previous = published_book(destination, book_id)
            check_selection(previous, (c["id"] for c in incoming["audio"]["chapters"]),
                            partial=incoming["partial_book"])
            if expected is not _UNSPECIFIED and digest(previous) != expected:
                raise ValueError("Published output changed during rendering; rerun to use its current state")
            backup = Path(tempfile.mkdtemp(prefix="." + destination.name + ".previous-",
                                           dir=destination.parent))
            backup.rmdir()
            os.rename(destination, backup)
        elif expected is not _UNSPECIFIED and expected is not None:
            raise ValueError("Published output was removed during rendering; rerun the command")
        try:
            os.rename(stage, destination)
        except BaseException:
            if backup is not None:
                try:
                    os.rename(backup, destination)
                except OSError as exc:
                    raise ValueError(f"Publication failed and rollback failed. The previous complete "
                                     f"audiobook is saved at {backup}; restore it to {destination}.") from exc
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        reservation.rmdir()


def publication_key(bundle, config, plan, voices, chapters, acceptance, engine, verifier):
    """Include all package inputs, but not transient paths to cached audio."""
    path_fields = {"wav_path", "encoded_path", "cache_directory"}
    render = config["render"]
    from .book_metadata import PUBLICATION_ASSET_VERSION
    return digest({
        "version": PUBLICATION_ASSET_VERSION, "bundle_hash": bundle["bundle_hash"],
        "source_fingerprint": plan["source_fingerprint"], "partial_book": plan["partial_book"],
        "chapters": [{k: v for k, v in chapter.items() if k not in path_fields} for chapter in chapters],
        "voice_assets": {key: value["asset_hash"] for key, value in voices.items()},
        "acceptance": acceptance, "engine": engine, "verifier": verifier,
        "quality": config["quality"], "review_items": plan["review_items"],
        "allow_review": render["allow_review"],
        "cover_epub": file_hash(render["epub"]) if render["epub"] else None,
        "require_cover": render.get("require_cover", True),
        "encoding": {key: render.get(key) for key in
                     ("chapter_format", "aac_bitrate", "mp3_bitrate", "ffmpeg", "ffprobe")},
    })
