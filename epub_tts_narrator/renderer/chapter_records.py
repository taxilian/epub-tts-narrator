"""Format constants, signing, and record builders for remote chapter artifacts.

The chapter executor writes these records; the client validates downloads by
deriving expectations from the same builders. Nothing here trusts the records
themselves: callers supply every value the job spec determines.
"""

from __future__ import annotations

from copy import deepcopy

from .audio_naming import validate_audio_filename
from .common import digest


CHAPTER_FORMAT = "epub-tts-narrator-chapter"
SYNC_FORMAT = "audiobook-renderer-chapter-sync"
VERIFICATION_FORMAT = "audiobook-renderer-chapter-verification"
MANIFEST_FORMAT = "epub-tts-narrator-chapter-artifacts"


SIGNATURE = "record_sha256"


def signed_record(record):
    """The record_sha256 envelope: digest of the record without its signature."""
    return digest({key: value for key, value in record.items() if key != SIGNATURE})


def signed(record):
    """``record`` sealed for saving: every field but an old signature, then ``record_sha256`` over them.

    Every signed sidecar (chapter checkpoints and caches, mixes, repair and
    recovery states, design jobs) is written through this, and read back
    through ``unsigned``; the digest is ``common.digest`` of the other fields,
    so files written before keep verifying.
    """
    body = {key: value for key, value in record.items() if key != SIGNATURE}
    return {**body, SIGNATURE: digest(body)}


def unsigned(record):
    """The fields of a signed ``record`` without its signature, or None when it is not an object or does not verify."""
    if not isinstance(record, dict) or SIGNATURE not in record:
        return None
    body = {key: value for key, value in record.items() if key != SIGNATURE}
    return body if record[SIGNATURE] == digest(body) else None


def checkpoint_path(work, chapter):
    """A chapter's completed checkpoint in render work: from its plan entry (``id``) or its chapter number."""
    from pathlib import Path
    name = chapter["id"] if isinstance(chapter, dict) else f"chapter-{chapter:04d}"
    return Path(work) / "completed-chapters" / (name + ".json")


def write_signed(path, record):
    """Save ``record`` signed; returns what was saved."""
    from .common import write_json
    value = signed(record)
    write_json(path, value)
    return value


def audio_pointers(frames, chapter_number=None, *, audio_file=None, lossless_file=None):
    """Build fresh chapter pointers, honoring exact safe filename overrides."""
    if (type(frames) is not int or frames < 0
            or (chapter_number is not None and (type(chapter_number) is not int or chapter_number < 1))):
        raise ValueError("Chapter audio pointers require nonnegative frames and a positive chapter number")
    if not frames:
        if audio_file is not None or lossless_file is not None:
            raise ValueError("An empty chapter cannot declare audio filenames")
        return {"status": "empty", "audio_file": None, "lossless_file": None}
    default_audio = f"chapter-{chapter_number:04d}.m4a" if chapter_number is not None else "chapter.m4a"
    default_lossless = f"chapter-{chapter_number:04d}.flac" if chapter_number is not None else "chapter.flac"
    return {"status": "complete",
            "audio_file": validate_audio_filename(
                audio_file if audio_file is not None else default_audio, suffix=".m4a"),
            "lossless_file": validate_audio_filename(
                lossless_file if lossless_file is not None else default_lossless, suffix=".flac")}


def recorded_audio_pointers(metadata):
    """Read persisted pointers, defaulting only absent legacy fields to generic names."""
    if not isinstance(metadata, dict):
        raise ValueError("Chapter metadata must be an object")
    frames = metadata.get("frames")
    audio_file = metadata.get("audio_file", "chapter.m4a" if frames else None)
    lossless_file = metadata.get("lossless_file", "chapter.flac" if frames else None)
    if frames and (audio_file is None or lossless_file is None):
        raise ValueError("A completed chapter must declare its audio filenames")
    return audio_pointers(frames, metadata.get("number"), audio_file=audio_file, lossless_file=lossless_file)


def chapter_record(composed, *, spec, pcm_data_sha256):
    record = {key: deepcopy(composed[key]) for key in
              ("id", "number", "title", "frames", "channels", "sample_rate", "segments",
               "pcm_sha256", "encoded_sha256", "normalization", "track_number", "total_chapters")}
    pointers = audio_pointers(composed["frames"], composed["number"],
                              audio_file=composed.get("audio_file"), lossless_file=composed.get("lossless_file"))
    record.update(format=CHAPTER_FORMAT, version=1, spec_hash=digest(spec),
                  source_fingerprint=spec["source_fingerprint"],
                  voice_bindings=deepcopy(spec["voice_bindings"]),
                  pcm_data_sha256=pcm_data_sha256,
                  audio_file=pointers["audio_file"], lossless_file=pointers["lossless_file"],
                  status=pointers["status"])
    return record


def sync_record(*, book_id, source_fingerprint, spec_hash, chapter_id, chapter_number,
                sample_rate, frames, precision, audio_file, audio_sha256, segments):
    return {"format": SYNC_FORMAT, "version": 1, "book_id": book_id,
            "source_fingerprint": source_fingerprint, "spec_hash": spec_hash,
            "chapter_id": chapter_id, "chapter_number": chapter_number,
            "sample_rate": sample_rate, "timebase": f"1/{sample_rate}",
            "range_end": "exclusive", "frames": frames,
            "timing_basis": "PCM sample frames after trimming and inserted pauses",
            "precision": precision, "audio_file": audio_file, "audio_sha256": audio_sha256,
            "playback_note": "Use codec delay/padding-aware playback; word alignment is not provided.",
            "segments": deepcopy(segments)}


def verification_record(*, spec_hash, context, acceptance):
    return {"format": VERIFICATION_FORMAT, "version": 1, "spec_hash": spec_hash, "passed": True,
            "engine": context["engine"], "verifier": context["verifier"],
            "quality_version": context["quality_version"], "quality": context["quality"],
            "acceptance": acceptance}


def manifest_record(*, identity, spec, status, artifacts):
    return {"format": MANIFEST_FORMAT, "version": 1, "identity": identity,
            "spec_hash": digest(spec), "source_fingerprint": spec["source_fingerprint"],
            "status": status, "artifacts": artifacts}


def expected_artifact_names(metadata):
    pointers = recorded_audio_pointers(metadata)
    audio = {pointers["audio_file"], pointers["lossless_file"]} if metadata["frames"] else set()
    return {"chapter.json", "sync.json", "verification.json"} | audio
