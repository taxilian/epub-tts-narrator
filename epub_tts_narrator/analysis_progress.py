"""Durable per-stage checkpoints so an interrupted analysis resumes from completed work.

The pending directory (``<output>/.analysis-pending/``) is never mistakable for a
completed bundle: it contains no ``manifest.json``, and ``_completed_directory``
requires the exact manifest inventory, so an interrupted output directory is
always invalid until publication replaces it.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

try:
    import fcntl
except ImportError:  # Non-POSIX platforms have no flock; the lease degrades to a marker file.
    fcntl = None

from .contracts import validate_document
from .pipeline import fingerprint, write_json
from .prompts import PROMPT_VERSION

PROGRESS_VERSION = 1
PENDING_DIRNAME = ".analysis-pending"
CACHE_DIRNAME = ".analysis-cache"
PUBLISH_DIRNAME = ".analysis-publish"
JUNK = frozenset({".DS_Store"})  # macOS Finder writes it into any folder a person opens
ANALYZER_VERSION = "0.1.0"
STAGES = ("analyzed", "speech-normalized-1", "samples-prepared-1",
          "speakers-decided", "speech-normalized-2", "samples-prepared-2")

_SCOPE = "analysis-progress"
_OWNER_FORMAT = "analysis-progress-owner"
_STATUSES = ("running", "interrupted", "failed")
_IDENTITY_FIELDS = ("source_fingerprint", "prompt_version", "analyzer_version",
                    "provider", "options_fingerprint")
_ERROR_LIMIT = 2000


_OPTIONS_FIELDS = ("chunk_chars", "repair_attempts", "max_request_chars",
                   "attribution_workers", "identity_consensus", "attribution_review",
                   "attribution_review_chunk_chars", "attribution_review_notes", "cast_review_notes",
                   "cast_reconciliation_notes")


MAX_ATTRIBUTION_WORKERS = 8


def _worker_mode(workers):
    """What the worker count decides about results: one at a time (each batch hears the
    batches before it) or in parallel (independent batches). How many run at once does not."""
    if type(workers) is int and workers >= 1:
        return "one_at_a_time" if workers == 1 else "parallel"
    return workers


def _options_fingerprint(settings, performance_policy, edits_fingerprint, workers):
    options = {field: settings.get(field) for field in _OPTIONS_FIELDS}
    options["attribution_workers"] = workers
    options["performance_policy"] = performance_policy
    options["edits"] = edits_fingerprint
    options["casting_policy"] = "adaptive_evidence_first_v1"
    return fingerprint(options)


def analysis_options_fingerprint(settings, performance_policy, edits_fingerprint=None):
    """Fingerprint every analyze-affecting input so a resume cannot mix configurations.

    The attribution worker count enters only as one-at-a-time versus parallel,
    so running more or fewer requests at once resumes the same run.
    """
    return _options_fingerprint(settings, performance_policy, edits_fingerprint,
                                _worker_mode(settings.get("attribution_workers")))


def equivalent_options_fingerprints(settings, performance_policy, edits_fingerprint=None):
    """Older fingerprints (which held the exact worker count) of runs this configuration may resume."""
    workers = settings.get("attribution_workers")
    mode = _worker_mode(workers)
    if mode == workers:
        return []
    counts = [1] if mode == "one_at_a_time" else range(2, MAX_ATTRIBUTION_WORKERS + 1)
    return [_options_fingerprint(settings, performance_policy, edits_fingerprint, count) for count in counts]


def _read_json(path):
    def reject(_):
        raise ValueError("Non-finite numbers are not valid JSON")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def _is_hex_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _pending_directory(output):
    return Path(output) / PENDING_DIRNAME


def analysis_cache_directory(output, configured=None):
    """Return the request cache inside an analysis output directory.

    Durable analysis state never lives beside the output. Deleting the output
    deletes its cache, pending checkpoints, and speaker-decision journal.
    """
    output = Path(output).resolve()
    if configured is not None:
        cache = Path(configured).resolve()
        if cache != output and output not in cache.parents:
            raise ValueError("analysis.cache_dir must be inside the analysis output directory")
        return cache
    return output / CACHE_DIRNAME


def _snapshot_relative(stage):
    return f"snapshots/{stage}.json"


def _next_stage(completed):
    return STAGES[len(completed)] if len(completed) < len(STAGES) else None


def _sign(record):
    return fingerprint({key: value for key, value in record.items() if key != "record_sha256"})


def _save_state(directory, record):
    signed = dict(record)
    signed["record_sha256"] = _sign(signed)
    write_json(Path(directory) / "state.json", signed, overwrite=True)


def pending_identity(document_or_source, client_identity, options_fingerprint):
    """Identity every input that must match exactly for a resume to be valid."""
    value = document_or_source
    if isinstance(value, dict) and isinstance(value.get("source"), dict):
        value = value["source"]
    looks_like_source = (isinstance(value, dict) and isinstance(value.get("book"), dict)
                         and isinstance(value.get("blocks"), list))
    if not looks_like_source:
        raise ValueError("analysis progress identity source: expected an analysis document or "
                         f"source object; received {type(value).__name__}")
    if not isinstance(client_identity, dict):
        raise ValueError("analysis progress identity provider: expected the client identity "
                         f"object; received {type(client_identity).__name__}")
    if not _is_hex_digest(options_fingerprint):
        raise ValueError("analysis progress identity options_fingerprint: expected a 64-character "
                         f"hex digest; received {options_fingerprint!r}")
    return {"source_fingerprint": fingerprint(value),
            "prompt_version": str(PROMPT_VERSION),
            "analyzer_version": ANALYZER_VERSION,
            "provider": deepcopy(client_identity),
            "options_fingerprint": options_fingerprint}


def _validate_identity(identity):
    if not isinstance(identity, dict) or set(identity) != set(_IDENTITY_FIELDS):
        raise ValueError("analysis progress identity: expected exactly "
                         f"{', '.join(_IDENTITY_FIELDS)}")
    for field in ("source_fingerprint", "options_fingerprint"):
        if not _is_hex_digest(identity[field]):
            raise ValueError(f"analysis progress identity {field}: expected a 64-character hex digest")
    for field in ("prompt_version", "analyzer_version"):
        if not isinstance(identity[field], str) or not identity[field].strip():
            raise ValueError(f"analysis progress identity {field}: expected a nonempty string")
    if not isinstance(identity["provider"], dict):
        raise ValueError("analysis progress identity provider: expected an object (client.identity)")
    return deepcopy(identity)


def _identity_differences(record, wanted, equivalent=()):
    """Identity fields that differ; a recorded options fingerprint in ``equivalent`` matches."""
    return [field for field in _IDENTITY_FIELDS if field != "provider"
            and record["identity"].get(field) != wanted[field]
            and not (field == "options_fingerprint" and record["identity"].get(field) in equivalent)]


def _entries(output):
    """The names in a real directory (Finder's own file aside), else None."""
    output = Path(output)
    try:
        if output.is_symlink() or not output.is_dir():
            return None
        return {entry.name for entry in output.iterdir()} - JUNK
    except OSError:
        return None


def is_unfinished_directory(output):
    """True for a directory holding nothing but what an unfinished run leaves: any part of it, or nothing at all.

    A run stopped between making its folder and filling it, or between emptying it and removing it, leaves an
    empty one. Such a directory is as good as a new one, never a reason to refuse."""
    entries = _entries(output)
    if entries is None or entries - {PENDING_DIRNAME, CACHE_DIRNAME, PUBLISH_DIRNAME}:
        return False
    return all((path := Path(output) / name).is_dir() and not path.is_symlink() for name in entries)


def is_pending_directory(output):
    """True when output holds pending analysis state and no published bundle."""
    return is_unfinished_directory(output) and _pending_directory(output).is_dir()


def _lease_held(path):
    """Whether a running program holds the flock on ``path`` (a file or directory); never takes it."""
    if fcntl is None or path.is_symlink():
        return False
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(descriptor)


def analysis_running(output):
    """Whether a running program is analyzing into ``output`` now; what an ended one left does not count."""
    return _lease_held(_pending_directory(output) / "lease") or _lease_held(Path(output) / PUBLISH_DIRNAME)


class _Lease:
    """Advisory exclusive lease; the kernel releases the flock when the process dies."""

    def __init__(self, path):
        self._file = None
        if path.is_symlink():
            raise ValueError(f"Pending analysis lease must be a regular file: {path}")
        self._file = open(path, "a+b")
        if fcntl is not None:
            try:
                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._file.close()
                raise

    def close(self):
        if self._file is not None and not self._file.closed:
            if fcntl is not None:
                try:
                    fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            self._file.close()
        self._file = None


def _acquire_lease(path, output):
    try:
        return _Lease(path)
    except OSError as exc:
        raise FileExistsError(f"Another analysis is running on this directory: {output}; "
                              "wait for it to finish") from exc


def _write_owner(directory):
    write_json(Path(directory) / "owner.json",
               {"format": _OWNER_FORMAT, "version": 1,
                "pid": os.getpid(), "token": uuid.uuid4().hex}, overwrite=True)


def _initial_state(identity):
    return {"scope": _SCOPE, "version": PROGRESS_VERSION, "identity": deepcopy(identity),
            "status": "running", "current_stage": None, "completed_stages": [],
            "snapshots": {}, "error": None}


class PendingAnalysis:
    """Handle owning the pending directory's lease and progress record."""

    def __init__(self, output, identity, lease):
        self.output = Path(output)
        self.directory = _pending_directory(output)
        self.identity = deepcopy(identity)
        self._lease = lease

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def close(self):
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    def _record(self):
        return _load_validated_state(self.directory)

    def begin_stage(self, stage):
        _require_stage(stage)
        record = self._record()
        completed = record["completed_stages"]
        expected = _next_stage(completed)
        if expected is None:
            raise ValueError(f"analysis progress stage {stage}: all stages are already completed")
        if stage in completed:
            raise ValueError(f"analysis progress stage {stage}: stage is already completed")
        if stage != expected:
            raise ValueError(f"analysis progress stage {stage}: expected the next stage "
                             f"{expected!r}; completed stages: {', '.join(completed) or 'none'}")
        record["status"] = "running"
        record["current_stage"] = stage
        record["error"] = None
        _save_state(self.directory, record)

    def complete_stage(self, stage, document):
        _require_stage(stage)
        record = self._record()
        completed = record["completed_stages"]
        expected = _next_stage(completed)
        if expected is None:
            raise ValueError(f"analysis progress stage {stage}: all stages are already completed")
        if stage in completed:
            raise ValueError(f"analysis progress stage {stage}: stage is already completed")
        if stage != expected:
            raise ValueError(f"analysis progress stage {stage}: expected the next stage "
                             f"{expected!r}; completed stages: {', '.join(completed) or 'none'}")
        snapshots = self.directory / "snapshots"
        snapshots.mkdir(exist_ok=True)
        path = snapshots / f"{stage}.json"
        if path.exists():
            # An unrecorded snapshot belongs to an attempt that crashed between the
            # snapshot write and the state update; identical content is reused, and
            # only such orphans may ever be replaced.
            try:
                orphan_matches = fingerprint(_read_json(path)) == fingerprint(document)
            except (OSError, ValueError):
                orphan_matches = False
            if not orphan_matches:
                path.unlink()
                write_json(path, document)
        else:
            write_json(path, document)  # Atomic no-clobber publication.
        record["snapshots"][stage] = {"path": _snapshot_relative(stage),
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        record["completed_stages"] = completed + [stage]
        record["current_stage"] = None
        record["status"] = "running"
        _save_state(self.directory, record)

    def mark_failed(self, error, *, interrupted=False):
        message = error if isinstance(error, str) else str(error)
        if not message.strip():
            message = "Analysis was interrupted" if interrupted else "Analysis failed"
        if len(message) > _ERROR_LIMIT:
            message = message[:_ERROR_LIMIT] + "[truncated]"
        record = self._record()
        record["status"] = "interrupted" if interrupted else "failed"
        record["error"] = message
        _save_state(self.directory, record)


def _require_stage(stage):
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError(f"analysis progress stage: expected one of {', '.join(STAGES)}; "
                         f"received {stage!r}")


def create_pending(output, identity, equivalent=()):
    """Hold the lease on ``output``'s progress record, made fresh when there is none.

    A new directory is made; one an ended run left (``is_unfinished_directory``) is taken as it is: the flock is
    released when a process dies, so acquiring it proves no analysis is live. A live run keeps the lease, and the
    second create is refused. ``resume_document`` has already set aside progress this run cannot use, so progress
    that does not match here was made by another run in between. A run recorded under an ``equivalent`` options
    fingerprint is adopted under the current one.
    """
    output = Path(output)
    identity = _validate_identity(identity)
    pending = _pending_directory(output)
    if (output.exists() or output.is_symlink()) and not is_unfinished_directory(output):
        raise FileExistsError(f"Output directory already exists and holds other files: {output}; "
                              "choose another directory")
    pending.mkdir(parents=True, exist_ok=True)
    handle = PendingAnalysis(output, identity, _acquire_lease(pending / "lease", output))
    try:
        if (pending / "state.json").exists():
            record = _load_validated_state(pending)
            differing = _identity_differences(record, identity, equivalent)
            if differing:
                raise ValueError(
                    "Another run started here with other settings or another text "
                    f"({', '.join('identity.' + field for field in differing)}): {output}; run the command again")
            if record["identity"]["options_fingerprint"] != identity["options_fingerprint"]:
                record["identity"]["options_fingerprint"] = identity["options_fingerprint"]
                _save_state(pending, record)
        else:
            _save_state(pending, _initial_state(identity))
        _write_owner(pending)
        (pending / "snapshots").mkdir(exist_ok=True)
    except BaseException:
        handle.close()
        raise
    return handle


def _load_validated_state(directory):
    path = Path(directory) / "state.json"

    def invalid(detail):
        return ValueError(f"Invalid pending analysis record: {path} {detail}")

    try:
        record = _read_json(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Pending analysis record is missing or unreadable: {path} ({exc})") from exc
    if not isinstance(record, dict):
        raise invalid("(expected an object)")
    if record.get("scope") != _SCOPE:
        raise invalid("(scope)")
    if record.get("version") != PROGRESS_VERSION:
        raise invalid("(version)")
    signature = record.get("record_sha256")
    if not _is_hex_digest(signature) or signature != _sign(record):
        raise invalid("(record_sha256 mismatch; the record was modified or damaged)")
    if record.get("status") not in _STATUSES:
        raise invalid(f"(status must be one of {', '.join(_STATUSES)})")
    completed = record.get("completed_stages")
    if (not isinstance(completed, list) or any(not isinstance(stage, str) for stage in completed)
            or len(set(completed)) != len(completed)
            or completed != list(STAGES[:len(completed)])):
        raise invalid("(completed_stages must be an ordered prefix of the analysis stages)")
    current = record.get("current_stage")
    if current is not None and (not isinstance(current, str) or current not in STAGES):
        raise invalid("(current_stage)")
    snapshots = record.get("snapshots")
    if not isinstance(snapshots, dict) or set(snapshots) != set(completed):
        raise invalid("(snapshots must record exactly the completed stages)")
    for stage, entry in snapshots.items():
        if (not isinstance(entry, dict) or set(entry) != {"path", "sha256"}
                or entry["path"] != _snapshot_relative(stage)
                or not _is_hex_digest(entry["sha256"])):
            raise invalid(f"(snapshots.{stage})")
    try:
        _validate_identity(record.get("identity"))
    except ValueError as exc:
        raise invalid(f"(identity: {exc})") from exc
    if record.get("error") is not None and not isinstance(record["error"], str):
        raise invalid("(error must be a string or null)")
    return record


def inspect_pending(output):
    """Return the validated progress record, or None when nothing is pending."""
    output = Path(output)
    if not is_pending_directory(output):
        return None
    return _load_validated_state(_pending_directory(output))


_CHANGED = {"source_fingerprint": "the book's text", "options_fingerprint": "the book or the analysis settings",
            "prompt_version": "this program", "analyzer_version": "this program"}


def _set_aside(pending, name, identity):
    """Move the recorded progress to ``archives/`` and start ``identity``'s record; the caller holds the lease.

    The fresh signed state precedes the snapshot move: a crash can leave only unrecorded orphans, never another
    run's completed stages."""
    archive = pending / "archives" / f"{name}-{uuid.uuid4().hex}"
    archive.mkdir(parents=True)
    shutil.copyfile(pending / "state.json", archive / "state.json")
    _save_state(pending, _initial_state(identity))
    snapshots = pending / "snapshots"
    if snapshots.exists():
        snapshots.rename(archive / "snapshots")
        snapshots.mkdir()


def _load_snapshot(pending, record, stage):
    """The document saved after ``stage``, or None when its file is missing, damaged or no valid analysis."""
    entry = record["snapshots"][stage]
    try:
        raw = (pending / entry["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            return None
        document = _read_json(pending / entry["path"])
    except (OSError, ValueError):
        return None
    return None if validate_document(document) else document


def resume_document(output, identity, equivalent=(), *, log=None):
    """Return (document, next_stage) to continue from, or None when nothing is pending.

    The last completed stage's snapshot is verified against the signed record and revalidated as an analysis
    document before it is trusted; one that cannot be used gives way to the stage before it. Progress this run
    cannot continue (another text, other settings, another version, a damaged record) is set aside under
    ``archives/`` and the run starts again, said through ``log``: what an ended run left never stops the next
    one, and the model's saved answers are used again wherever the question is the same. Only a run still
    going refuses (``FileExistsError``).
    """
    say = log or (lambda _message: None)
    wanted = _validate_identity(identity)
    if not is_pending_directory(output):
        return None
    pending = _pending_directory(output)
    lease = _acquire_lease(pending / "lease", output)
    try:
        if not (pending / "state.json").exists():
            return None, STAGES[0]
        try:
            record = _load_validated_state(pending)
        except ValueError:
            _set_aside(pending, "unreadable", wanted)
            say("The unfinished run's progress record could not be read, so it starts again; the model answers it "
                "already received are used again.")
            return None, STAGES[0]
        # Provider selection is execution policy, not analysis semantics. Completed
        # stages remain reusable across model/fallback changes; each new request is
        # still cache-keyed by the provider that actually serves it.
        differing = _identity_differences(record, wanted, equivalent)
        if differing:
            _set_aside(pending, record["identity"]["source_fingerprint"], wanted)
            changed = " and ".join(dict.fromkeys(_CHANGED[field] for field in differing))
            say(f"An unfinished run was found, but {changed} changed since, so it starts again; model answers it "
                "already received are used again where the question is the same.")
            return None, STAGES[0]
        if record["identity"]["provider"] != wanted["provider"]:
            record["identity"]["provider"] = deepcopy(wanted["provider"])
            _save_state(pending, record)
        completed = list(record["completed_stages"])
        document = None
        while completed and (document := _load_snapshot(pending, record, completed[-1])) is None:
            completed.pop()
        if len(completed) != len(record["completed_stages"]):
            say("Part of the unfinished run's saved progress could not be read, so it goes on from the last part "
                "that could.")
            record["completed_stages"] = completed
            record["snapshots"] = {stage: record["snapshots"][stage] for stage in completed}
            record["current_stage"] = None
            _save_state(pending, record)
        return document, _next_stage(completed)
    finally:
        lease.close()
