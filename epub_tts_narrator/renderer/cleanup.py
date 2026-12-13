"""Conservative cleanup of renderer-owned speech caches.

Callers must hold the book audio-render lock and render-work lock for the whole
operation. Voice stores and all reference/casting directories are outside this
module's scope. The default keeps accepted and rejected normalized speech, the
success index, mixes, and every chapter named by a checkpoint, so speech can resume.
"""

from __future__ import annotations

from pathlib import Path
import re
import stat

from .audio_naming import validate_audio_filename
from .common import digest, read_json
from .stored_audio import audio_hash, audio_present, locate


_HASH = re.compile(r"[0-9a-f]{64}")
# Per-run retry limits do not limit cumulative take IDs. Keep canonical
# minimum-three-digit names, including attempts beyond 999, recognizable.
_ATTEMPT_NUMBER = r"(?:00[1-9]|0[1-9][0-9]|[1-9][0-9]{2,})"
# Kept audio may be a WAV or its stored FLAC (``stored_audio``); records name the WAV.
_LEGACY_RAW = re.compile(rf"attempt-({_ATTEMPT_NUMBER})-(?:raw|recovery-raw|regenerated-[0-9a-f]{{16}})\.(?:wav|flac)")
_RAW = re.compile(rf"attempt-({_ATTEMPT_NUMBER})(?![0-9]).*-(?:raw|recovery-raw|regenerated-[0-9a-f]{{16}})\.(?:wav|flac)")
_ATTEMPT = re.compile(rf"attempt-({_ATTEMPT_NUMBER})(?:\.json|\.(?:wav|flac)|-.+-take\.(?:wav|flac))")
_SPEECH = {"speech", "paragraph_speech", "speech_recovery_part"}
_STORES = ("clips", "chapters", "mixes", "completed-chapters", "speech-cache")


def _directory(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Cleanup requires a regular, nonsymlink directory: {path}")


def _file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Cleanup refuses nonregular files or symlinks: {path}")
    return info


def _json(path):
    if _file(path).st_size > 64 * 1024 * 1024:
        raise ValueError(f"Cleanup metadata is oversized: {path}")
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Cleanup metadata must be an object: {path}")
    return value


def _exists(path):
    return path.exists() or path.is_symlink()


def _logical_name(name):
    """The WAV name a record uses for a file kept as its stored FLAC."""
    return name[:-len(".flac")] + ".wav" if name.endswith(".flac") else name


def _kept_names(names):
    """Each recorded WAV name together with the stored-FLAC name it may be kept under."""
    return set(names) | {name[:-len(".wav")] + ".flac" for name in names if name.endswith(".wav")}


def _hash(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


class _Plan:
    def __init__(self, root):
        self.root = root
        self.files = {}
        self.directories = set()
        self.checked = {}

    def check_file(self, path, checksum=None):
        """Check a file; a recorded WAV kept as its stored FLAC is checked in that form."""
        located = locate(path)
        info = _file(located)
        if checksum is not None and (not _hash(checksum) or audio_hash(path) != checksum):
            raise ValueError(f"Cleanup refused a file with an invalid checksum: {path}")
        self.checked[located] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        return info

    def remove_file(self, path, category):
        info = self.check_file(path)
        self.files[path] = {"path": str(path.relative_to(self.root)),
                            "bytes": info.st_size, "category": category}

    def remove_directory(self, path):
        _directory(path)
        self.directories.add(path)

    def finish(self, *, dry_run, preserves_resumability=True):
        # Preflight the entire operation before deleting anything. The caller's
        # locks prevent normal writers; stat checks also catch unexpected edits.
        allocations = {}
        for path, expected in self.checked.items():
            actual = _file(path)
            if (actual.st_dev, actual.st_ino, actual.st_size, actual.st_mtime_ns) != expected:
                raise ValueError(f"A cleanup input changed during inspection: {path}")
            if path in self.files:
                entry = allocations.setdefault((actual.st_dev, actual.st_ino),
                                               {"removed_links": 0, "links": actual.st_nlink,
                                                "bytes": actual.st_blocks * 512})
                entry["removed_links"] += 1
        for path in self.directories:
            _directory(path)
        categories = {}
        for item in self.files.values():
            counts = categories.setdefault(item["category"], {"files_removed": 0, "bytes_removed": 0})
            counts["files_removed"] += 1
            counts["bytes_removed"] += item["bytes"]
        result = {"dry_run": dry_run, "preserves_resumability": preserves_resumability,
                  "files_removed": len(self.files),
                  "bytes_removed": sum(item["bytes"] for item in self.files.values()),
                  "estimated_bytes_freed": sum(entry["bytes"] for entry in allocations.values()
                                              if entry["removed_links"] == entry["links"]),
                  "directories_removed": len(self.directories), "categories": categories,
                  "files": sorted(self.files.values(), key=lambda item: item["path"])}
        if not dry_run:
            for path in self.files:
                path.unlink()
            for path in sorted(self.directories, key=lambda item: len(item.parts), reverse=True):
                path.rmdir()
        return result


def _request(record, path):
    request = record.get("request")
    if not isinstance(request, dict) or record.get("request_hash") != digest(request):
        raise ValueError(f"Cleanup found invalid synthesis request metadata: {path}")
    return request


def _normalized(record, directory, plan, *, request_hash, attempt=None):
    number = record.get("attempt")
    if {'exhaustion_selection', 'manual_selection'}.intersection(record.get('engine_metadata', {})):
        from .exhaustion_selection import validate_record
        validate_record(record)
        if not _hash(record.get('audio_sha256')):
            raise ValueError('Selected audio requires its bound checksum')
    if (type(number) is not int or number < 1
            or attempt is not None and number != attempt
            or record.get("request_hash") != request_hash
            or not isinstance(record.get("report"), dict)):
        raise ValueError(f"Cleanup found invalid normalized take metadata: {directory}")
    filename = validate_audio_filename(record.get("audio_file"), suffix=".wav")
    wav = directory / filename
    plan.check_file(wav, record.get("audio_sha256"))
    if not _hash(record.get("audio_sha256")):
        raise ValueError(f"Cleanup needs a normalized audio checksum: {wav}")


def drop_raw(directory, record, *, notify=print):
    """Remove one finished attempt's raw engine output, kept nowhere else once its normalized take exists.

    ``record`` is the attempt record just written: it names the raw file and a
    normalized take whose bytes match its checksum. Anything else (a missing or
    changed take, an unexpected name) leaves the raw in place, so a resume can
    still normalize it.
    """
    try:
        raw_name = validate_audio_filename(record.get("raw_file"), suffix=".wav")
        if _RAW.fullmatch(raw_name) is None or not _hash(record.get("audio_sha256")):
            return
        take = Path(directory) / validate_audio_filename(record.get("audio_file"), suffix=".wav")
        if not audio_present(take) or audio_hash(take) != record["audio_sha256"]:
            return
        for path in (Path(directory) / raw_name, Path(directory) / raw_name.replace(".wav", ".flac")):
            if _exists(path):
                _file(path)
                path.unlink()
    except (ValueError, OSError) as exc:
        notify(f"  Raw speech output kept ({type(exc).__name__}); its normalized take is saved.")


def _take(directory, plan, *, require_directory_identity=False):
    """Plan removing a speech directory's raw engine output whose normalized take is saved.

    A raw file goes once its own attempt record names a normalized take that
    matches its checksum, accepted or not: from then on only the take is read.
    An interrupted generation (a record without a normalized take, or no
    record) keeps its raw. Legacy directories whose accepted take has no
    attempt record still release that attempt's raw.
    """
    _directory(directory)
    accepted_path = directory / "accepted.json"
    accepted = None
    request_hash = directory.name if require_directory_identity else None
    if _exists(accepted_path):
        accepted = _json(accepted_path)
        plan.check_file(accepted_path)
        request = _request(accepted, accepted_path)
        # A caller accidentally passing a reference directory must never cause
        # cleanup of its audio, even if its filenames resemble speech takes.
        if request.get("kind") not in _SPEECH:
            return
        if require_directory_identity and directory.name != accepted["request_hash"]:
            raise ValueError(f"Cleanup found a speech cache with the wrong request identity: {directory}")
        request_hash = accepted["request_hash"]
        _normalized(accepted, directory, plan, request_hash=request_hash)
        if accepted["report"].get("passed") is not True:
            accepted = None
    for raw in sorted(directory.iterdir()):
        match = _RAW.fullmatch(raw.name)
        if match is None:
            continue
        _file(raw)
        attempt = int(match[1])
        metadata = directory / f"attempt-{attempt:03d}.json"
        owner = None
        if _exists(metadata):
            record = _json(metadata)
            plan.check_file(metadata)
            candidate_request = _request(record, metadata)
            if candidate_request.get("kind") not in _SPEECH:
                if not _exists(accepted_path):
                    return  # Not a speech take: nothing here is this module's to remove.
                raise ValueError(f"Cleanup found reference voice metadata in a speech take: {metadata}")
            if _exists(directory / f"attempt-{attempt:03d}-generation.json"):
                continue  # A hosted generation record binds its raw download.
            if request_hash is None:
                request_hash = record["request_hash"]
            # Interrupted generation can leave a diagnostic JSON without a
            # normalized recording. Retain the raw until a checked copy exists.
            if record.get("audio_file") is None and record.get("audio_sha256") is None:
                continue
            _normalized(record, directory, plan, request_hash=request_hash, attempt=attempt)
            owner = record
        elif accepted is not None and attempt == accepted["attempt"]:
            owner = accepted
        else:
            continue
        recorded_raw = owner.get("raw_file")
        if recorded_raw is not None:
            if _logical_name(raw.name) != validate_audio_filename(recorded_raw, suffix=".wav"):
                continue
        elif _LEGACY_RAW.fullmatch(raw.name) is None:
            continue
        plan.remove_file(raw, "speech_intermediates")
    _repair_parts(directory, plan)


def finished_raws(directory):
    """Raw engine files in one take directory (voice samples included) whose normalized take is recorded.

    A raw counts only when its own ``attempt-NNN.json`` names it and a present
    normalized take matching the recorded checksum, and no hosted generation
    record (``attempt-NNN-generation.json``) binds it. Never raises for a record
    it cannot read: that raw simply stays.
    """
    directory = Path(directory)
    found = []
    for metadata in sorted(directory.glob("attempt-*.json")):
        match = _ATTEMPT.fullmatch(metadata.name)
        if (match is None or metadata.is_symlink()
                or _exists(directory / f"attempt-{int(match[1]):03d}-generation.json")):
            continue
        try:
            record = _json(metadata)
            if not isinstance(record.get("raw_file"), str) or not _hash(record.get("audio_sha256")):
                continue
            raw_name = validate_audio_filename(record["raw_file"], suffix=".wav")
            take = directory / validate_audio_filename(record.get("audio_file"), suffix=".wav")
            if (_RAW.fullmatch(raw_name) is None or int(_RAW.fullmatch(raw_name)[1]) != int(match[1])
                    or not audio_present(take) or audio_hash(take) != record["audio_sha256"]):
                continue
        except (ValueError, OSError, KeyError, TypeError):
            continue
        for name in (raw_name, raw_name[:-len(".wav")] + ".flac"):
            path = directory / name
            if path.is_file() and not path.is_symlink():
                found.append(path)
    return found


def finished_part_raws(folder, part):
    """A clip-repair part's raw outputs (every start) once its normalized take is recorded, else none."""
    raw_file, take = part.get("raw_file"), part.get("audio_file")
    if not (isinstance(raw_file, str) and isinstance(take, str) and _hash(part.get("audio_sha256"))
            and "-start-" in raw_file):
        return []
    validate_audio_filename(raw_file, suffix=".wav")
    prefix = raw_file.rsplit("-start-", 1)[0] + "-start-"
    return [path for path in sorted(Path(folder).iterdir())
            if _logical_name(path.name).startswith(prefix) and _logical_name(path.name).endswith("-raw.wav")]


def _repair_parts(directory, plan):
    """Plan removing a clip repair's part raws whose normalized part takes are recorded."""
    folder, state_path = directory / "clip-repair-parts", directory / "clip-repair.json"
    if not _exists(folder) or not _exists(state_path):
        return
    _directory(folder)
    saved = _json(state_path)
    plan.check_file(state_path)
    body = {key: value for key, value in saved.items() if key != "record_sha256"}
    if saved.get("record_sha256") != digest(body) or not isinstance(body.get("parts"), list):
        raise ValueError(f"Cleanup found an invalid clip repair record: {state_path}")
    for part in body["parts"]:
        if not isinstance(part, dict):
            raise ValueError(f"Cleanup found an invalid clip repair record: {state_path}")
        raws = finished_part_raws(folder, part)
        if raws:
            plan.check_file(folder / validate_audio_filename(part["audio_file"], suffix=".wav"),
                            part["audio_sha256"])
        for raw in raws:
            plan.remove_file(raw, "speech_intermediates")


def clean_take_intermediates(directory, *, dry_run=False):
    """Remove raw engine output whose normalized take is saved, under caller-held locks.

    All normalized attempts, verification records, and failed/pending-only take
    directories are retained. Dry runs report the same paths and byte counts
    without changing any file.
    """
    directory = Path(directory)
    _directory(directory.parent)
    plan = _Plan(directory)
    _take(directory, plan)
    return plan.finish(dry_run=dry_run)


def discard_interrupted_raw(directory):
    """Discard unfinished raw speech before a replacement generation starts.

    The caller must identify this as a speech directory and hold its take/work
    locks. Known reference metadata opts the entire directory out. Normalized
    candidates, successful verification records, and unknown files are retained;
    no recognized unsafe file is followed or removed.
    """
    directory = Path(directory)
    _directory(directory)
    plan = _Plan(directory)
    protected = set()
    accepted_path = directory / "accepted.json"
    if _exists(accepted_path):
        accepted = _json(accepted_path)
        plan.check_file(accepted_path)
        if _request(accepted, accepted_path).get("kind") not in _SPEECH:
            return 0
        if isinstance(accepted.get("report"), dict) and accepted["report"].get("passed") is True:
            number = accepted.get("attempt")
            if type(number) is not int or number < 1:
                raise ValueError(f"Cleanup found an invalid accepted attempt: {accepted_path}")
            protected.add(number)
    paths = sorted(directory.iterdir())
    records = {}
    for metadata in paths:
        match = _ATTEMPT.fullmatch(metadata.name)
        if match is None or metadata.suffix != ".json":
            continue
        record = _json(metadata)
        plan.check_file(metadata)
        if _request(record, metadata).get("kind") not in _SPEECH:
            return 0
        number = int(match[1])
        if type(record.get("attempt")) is not int or record["attempt"] != number:
            raise ValueError(f"Cleanup found mismatched attempt metadata: {metadata}")
        if not isinstance(record.get("report"), dict):
            raise ValueError(f"Cleanup found invalid verification metadata: {metadata}")
        records[number] = record
        if record["report"].get("passed") is True:
            protected.add(number)
    for raw in paths:
        match = _RAW.fullmatch(raw.name)
        if match is None:
            continue
        _file(raw)
        number = int(match[1])
        record = records.get(number)
        recorded_raw = record.get("raw_file") if record is not None else None
        if recorded_raw is not None:
            if _logical_name(raw.name) != validate_audio_filename(recorded_raw, suffix=".wav"):
                continue
        elif _LEGACY_RAW.fullmatch(raw.name) is None:
            continue
        normalized_candidates = {directory / f"attempt-{number:03d}.wav"}
        if record is not None and record.get("audio_file") is not None:
            normalized_candidates.add(directory / validate_audio_filename(record["audio_file"], suffix=".wav"))
        normalized_candidates.update(directory.glob(f"attempt-{number:03d}-*-take.wav"))
        normalized_candidates.update(directory.glob(f"attempt-{number:03d}-*-take.flac"))
        if any(audio_present(normalized) for normalized in normalized_candidates):
            for normalized in normalized_candidates:
                if audio_present(normalized):
                    plan.check_file(normalized)
            continue
        if number not in protected:
            plan.remove_file(raw, "interrupted_speech")
    return plan.finish(dry_run=False)["files_removed"]


def _signed(path, expected_format, plan):
    record = _json(path)
    plan.check_file(path)
    checksum = record.pop("record_sha256", None)
    if (checksum != digest(record) or record.get("format") != expected_format
            or record.get("version") != 1):
        raise ValueError(f"Cleanup found invalid cache metadata: {path}")
    return record


def _chapter_audio(record):
    chapter = record["chapter"]
    kind = record["identity"]["settings"]["chapter_format"]
    recorded_wav = record.get("wav_file")
    wav = validate_audio_filename(recorded_wav if recorded_wav is not None else "chapter.wav", suffix=".wav")
    if not chapter["frames"]:
        return wav, None
    recorded_encoded = record.get("encoded_file")
    encoded = validate_audio_filename(
        recorded_encoded if recorded_encoded is not None else f"chapter.{kind}", suffix=f".{kind}")
    return wav, encoded


def _chapter(directory, plan, *, staging=False):
    _directory(directory)
    record = _signed(directory / "chapter.json", "audiobook-renderer-chapter", plan)
    identity, chapter = record.get("identity"), record.get("chapter")
    if (not isinstance(identity, dict) or not staging and digest(identity) != directory.name
            or not isinstance(identity.get("context"), dict)
            or not isinstance(identity.get("settings"), dict)
            or not isinstance(chapter, dict) or type(chapter.get("frames")) is not int
            or chapter["frames"] < 0):
        raise ValueError(f"Cleanup found invalid chapter identity: {directory}")
    kind = identity["settings"].get("chapter_format")
    if kind not in {"m4a", "mp3"}:
        raise ValueError(f"Cleanup found invalid chapter format: {directory}")
    wav, encoded = _chapter_audio(record)
    expected = {"chapter.json", wav}
    if not _hash(record.get("pcm_sha256")):
        raise ValueError(f"Cleanup needs a chapter PCM checksum: {directory}")
    plan.check_file(directory / wav, record["pcm_sha256"])
    if chapter["frames"]:
        if encoded is not None:
            expected.add(encoded)
        if not _hash(record.get("encoded_sha256")):
            raise ValueError(f"Cleanup needs an encoded chapter checksum: {directory}")
        plan.check_file(directory / encoded, record["encoded_sha256"])
    elif record.get("encoded_sha256") is not None:
        raise ValueError(f"Cleanup found encoded audio for an empty chapter: {directory}")
    children = {path.name for path in directory.iterdir()}
    if ".DS_Store" in children:
        plan.check_file(directory / ".DS_Store")
    optional = {".DS_Store"} | ({"normalized.wav"} if staging else set())
    stored = (_kept_names({wav}) - {wav}).pop() if wav.endswith(".wav") else None
    if stored is not None and wav not in children and stored in children:
        expected = expected - {wav} | {stored}
    elif stored is not None:
        # Storing the chapter as FLAC can be interrupted with both forms present.
        optional.add(stored)
    if children - optional != expected:
        raise ValueError(f"Cleanup found unrecognized files in a complete chapter: {directory}")
    return record


def _chapter_staging(directory, plan):
    if re.fullmatch(r"\.chapter-[a-z0-9_]{8}", directory.name) is None:
        return
    children = {path.name: path for path in directory.iterdir()}
    if "ready" not in children or set(children) - {"ready", ".DS_Store"}:
        return
    ready = children["ready"]
    _directory(ready)
    directories = [directory, ready]
    files = [children[".DS_Store"]] if ".DS_Store" in children else []
    for path in sorted(ready.iterdir()):
        if re.fullmatch(r"\.(?:chapter|compose)-[a-z0-9_]{8}", path.name):
            _directory(path)
            directories.append(path)
            files.extend(sorted(path.iterdir()))
        else:
            files.append(path)
    stems = set()
    for path in files:
        match = re.fullmatch(r"chapter-([0-9]{4,})\.(?:wav|flac)", path.name)
        if match and (path.parent == ready or path.parent.name.startswith(".compose-")):
            number = int(match[1])
            if number < 1 or f"{number:04d}" != match[1]:
                return
            stems.add(path.stem)
    if len(stems) != 1:
        return
    stem = stems.pop()
    encoded = {stem + ".m4a", stem + ".mp3"}
    formats = {path.suffix for path in files if path.name in encoded}
    scratch = directories[2:]
    if len(formats) > 1 or len(scratch) > 1:
        return
    if any(path.name == stem + "-loudness-normalized.wav" for path in files) and (scratch or formats):
        return
    if scratch and scratch[0].name.startswith(".compose-") and formats:
        return
    for path in files:
        if path.name == ".DS_Store":
            pass
        elif path.parent == ready:
            if path.name not in {stem + ".wav", stem + ".flac", stem + "-loudness-normalized.wav",
                                 "chapter.json"} | encoded:
                return
        elif path.parent.name.startswith(".compose-"):
            if path.name != stem + ".wav" and re.fullmatch(r"(?:masked|effect)-(?:0|[1-9][0-9]*)\.wav", path.name) is None:
                return
        elif path.name not in encoded:
            return
        _file(path)
    if _exists(ready / "chapter.json"):
        try:
            _chapter(ready, plan, staging=True)
        except (ValueError, OSError):
            return
    for path in files:
        plan.remove_file(path, "interrupted_chapters")
    for path in directories:
        plan.remove_directory(path)
    return True


def _chapters(work, plan):
    checkpoints, chapters = work / "completed-chapters", work / "chapters"
    referenced = {}
    if _exists(checkpoints):
        _directory(checkpoints)
        for path in sorted(checkpoints.iterdir()):
            if path.name == ".DS_Store":
                _file(path)
                continue
            if path.suffix != ".json":
                raise ValueError(f"Cleanup found an unrecognized chapter checkpoint: {path}")
            record = _signed(path, "audiobook-chapter-checkpoint", plan)
            if (not _hash(record.get("cache_key")) or not isinstance(record.get("context"), dict)
                    or not isinstance(record.get("acceptance"), list)):
                raise ValueError(f"Cleanup found an invalid chapter checkpoint: {path}")
            referenced.setdefault(record["cache_key"], []).append(record)
    if not _exists(chapters):
        if referenced:
            raise ValueError("Cleanup found chapter checkpoints with missing chapter audio")
        return
    _directory(chapters)
    complete = {}
    for directory in sorted(chapters.iterdir()):
        if directory.name == ".DS_Store":
            _file(directory)
            continue
        _directory(directory)
        if _HASH.fullmatch(directory.name) is None:
            _chapter_staging(directory, plan)
            continue
        if not _exists(directory / "chapter.json"):
            continue
        complete[directory.name] = _chapter(directory, plan)
    for key, records in referenced.items():
        if key not in complete:
            raise ValueError(f"Cleanup found a checkpoint referencing an incomplete chapter: {key}")
        cached = complete[key]
        for record in records:
            if record["context"] != cached["identity"]["context"]:
                raise ValueError(f"Cleanup found a checkpoint/chapter context mismatch: {key}")
            audio = record.get("audio_file")
            _, expected = _chapter_audio(cached)
            if ((cached["chapter"]["frames"] and
                    (not isinstance(audio, str) or Path(audio).name != expected or Path(audio).parent.name != key))
                    or not cached["chapter"]["frames"] and audio is not None):
                raise ValueError(f"Cleanup found an invalid checkpoint audio reference: {key}")
    for key in complete.keys() - referenced.keys():
        directory = chapters / key
        for path in sorted(directory.iterdir()):
            plan.remove_file(path, "obsolete_chapters")
        plan.remove_directory(directory)


def _purge_clip(directory, plan):
    _directory(directory)
    for path in sorted(directory.iterdir()):
        if path.name == ".DS_Store":
            plan.remove_file(path, "render_cache")
            continue
        codes = re.fullmatch(r"([0-9a-f]{64})\.codes\.json", path.name)
        if codes is not None:
            plan.check_file(path, codes[1])
            plan.remove_file(path, "render_cache")
            continue
        match = _ATTEMPT.fullmatch(path.name)
        if path.name != "accepted.json" and match is None and _RAW.fullmatch(path.name) is None:
            raise ValueError(f"Cleanup found an unrecognized speech cache file: {path}")
        _file(path)
        if path.suffix == ".json":
            record = _json(path)
            request = _request(record, path)
            if request.get("kind") not in _SPEECH:
                raise ValueError(f"Cleanup refuses to discard a voice/reference sample: {path}")
            if digest(request) != directory.name:
                raise ValueError(f"Cleanup found a speech cache with the wrong request identity: {path}")
        plan.remove_file(path, "render_cache")
    plan.remove_directory(directory)


def _mixes_names(directory, plan):
    """Trust a mixture's recorded audio name only from its own signed record.

    A missing or unreadable record leaves only the legacy generic names
    deletable, so an unknown recorded mixture can never be silently discarded;
    anything else fails closed before any file is removed.
    """
    record_path = directory / "mix.json"
    if not _exists(record_path):
        return _kept_names({"mix.json", "mix.wav"})
    try:
        record = _signed(record_path, "audiobook-renderer-mix", plan)
    except ValueError:
        return _kept_names({"mix.json", "mix.wav"})
    name = validate_audio_filename(record.get("audio_file", "mix.wav"), suffix=".wav")
    if not _hash(record.get("audio_sha256")):
        raise ValueError(f"Cleanup needs a mixture audio checksum: {directory}")
    plan.check_file(directory / name, record["audio_sha256"])
    return _kept_names({"mix.json", name})


def _purge_cache(directory, plan, store, *, staging=False):
    _directory(directory)
    if store == "chapters" and staging and _chapter_staging(directory, plan):
        return
    names = _kept_names({"chapter.json", "chapter.wav", "chapter.m4a", "chapter.mp3", "normalized.wav"}
                        if store == "chapters" else {"mix.json", "mix.wav"}) | {".DS_Store"}
    if store == "chapters" and _exists(directory / "chapter.json"):
        record = _chapter(directory, plan, staging=staging)
        wav, encoded = _chapter_audio(record)
        names = _kept_names({"chapter.json", wav}) | {".DS_Store"} | ({"normalized.wav"} if staging else set())
        if encoded is not None:
            names.add(encoded)
    if store == "mixes":
        names = _mixes_names(directory, plan) | {".DS_Store"}
    for path in sorted(directory.iterdir()):
        if staging and path.name == "ready":
            _purge_cache(path, plan, store, staging=True)
            continue
        if path.name not in names:
            raise ValueError(f"Cleanup found an unrecognized {store} cache file: {path}")
        plan.remove_file(path, "render_cache")
    plan.remove_directory(directory)


def _speech_cache(work, plan, *, discard=False):
    """Keep the success index normally; discard only its validated owned files.

    An index can outlive deliberately deleted clip audio. Validate the index's
    own binding without requiring its referenced waveform to remain available.
    """
    directory = work / "speech-cache"
    if not _exists(directory):
        return
    _directory(directory)
    for path in sorted(directory.iterdir()):
        if path.name == ".DS_Store":
            plan.check_file(path)
        else:
            if path.suffix != ".json" or not _hash(path.stem):
                raise ValueError(f"Cleanup found an unrecognized speech cache index entry: {path}")
            record = _signed(path, "audiobook-speech-cache", plan)
            identity = record.get("identity")
            if (set(record) != {"format", "version", "identity", "request_hash",
                                "accepted_sha256", "audio_sha256"}
                    or not isinstance(identity, dict) or digest(identity) != path.stem
                    or identity.get("kind") not in _SPEECH
                    or not all(_hash(record.get(key)) for key in
                               ("request_hash", "accepted_sha256", "audio_sha256"))):
                raise ValueError(f"Cleanup found invalid speech cache index metadata: {path}")
        if discard:
            plan.remove_file(path, "render_cache")
    if discard:
        plan.remove_directory(directory)


def _purge(work, plan):
    for store in _STORES:
        if store == "speech-cache":
            _speech_cache(work, plan, discard=True)
            continue
        directory = work / store
        if not _exists(directory):
            continue
        _directory(directory)
        for path in sorted(directory.iterdir()):
            if path.name == ".DS_Store":
                plan.remove_file(path, "render_cache")
                continue
            if store == "completed-chapters":
                if path.suffix != ".json":
                    raise ValueError(f"Cleanup found an unrecognized chapter checkpoint: {path}")
                _signed(path, "audiobook-chapter-checkpoint", plan)
                plan.remove_file(path, "render_cache")
            elif store == "clips" and _HASH.fullmatch(path.name):
                _purge_clip(path, plan)
            elif store in {"chapters", "mixes"}:
                staging = bool(re.fullmatch(r"\.(?:chapter|mix)-[a-z0-9_]{8}", path.name))
                if not _HASH.fullmatch(path.name) and not staging:
                    raise ValueError(f"Cleanup found an unrecognized cache directory: {path}")
                _purge_cache(path, plan, store, staging=staging)
            else:
                raise ValueError(f"Cleanup found an unrecognized speech cache directory: {path}")
        plan.remove_directory(directory)


def cleanup_work(work, *, dry_run=False, discard_render_cache=False):
    """Clean speech intermediates and obsolete chapters under caller-held locks.

    ``discard_render_cache=True`` explicitly removes speech/chapter cache stores
    and the successful speech index, requiring regeneration on the next render.
    It never traverses voice stores, casting/reference candidates, or published output.
    Every path to remove is listed in the report; in dry-run mode its counts
    describe what would be removed. No changes occur until preflight succeeds.
    """
    work = Path(work)
    plan = _Plan(work)
    if not _exists(work):
        return plan.finish(dry_run=dry_run, preserves_resumability=not discard_render_cache)
    _directory(work)
    if discard_render_cache:
        _purge(work, plan)
    else:
        _speech_cache(work, plan)
        clips = work / "clips"
        if _exists(clips):
            _directory(clips)
            for directory in sorted(clips.iterdir()):
                if directory.name == ".DS_Store":
                    _file(directory)
                    continue
                _directory(directory)
                if _HASH.fullmatch(directory.name) is None:
                    raise ValueError(f"Cleanup found an unrecognized speech cache directory: {directory}")
                _take(directory, plan, require_directory_identity=True)
        _chapters(work, plan)
    return plan.finish(dry_run=dry_run, preserves_resumability=not discard_render_cache)
