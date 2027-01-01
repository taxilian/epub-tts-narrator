"""Resumable synthesis; no audio is published after a failed quality gate."""

from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import re
import tempfile
from threading import Lock, Thread
from time import monotonic
import unicodedata

from .assembly import ChapterAudioFailed, normalize_clip, package_audio
from .audio_naming import descriptive_audio_filename, speech_take_filename, validate_audio_filename
from .chapter_cache import (LANE_FIELDS, LANE_MIX_METHOD, LEGACY_MIX_METHOD, chapter_settings,
                            current_mixture, load_chapter, prepare_chapter,
                            mixture_identity, mixture_validation_key, prepare_mixture)
from .chapter_records import checkpoint_path, unsigned, write_signed
from .bundle import chunk_identity_fingerprint, chunk_speakers, make_plan
from .common import digest, file_hash, read_json, regular_file, write_json
from .stored_audio import audio_exists, audio_hash, audio_present, store_quietly
from .continuity import POLICY as CONTINUITY_POLICY
from .config import resolve_voice_design
from .diagnostics import configured_secrets, safe_error_text
from .generation_failures import drama3_truncation as _drama3_truncation
from .interrupts import stop_if_requested
from .quality import validation_key as make_validation_key, validate_audio, text_confirmation_unavailable
from . import stall_recovery
from .progress import (ChapterProgress, format_duration, generation_activity,
                       report_worker_activity, set_phase)
from .render_backlog import BacklogCancelled, BacklogClosed, begin_attempt_ticket
from .retry_budget import SpeechRetryBudget, generation_attempts, whole_strategy_allowance
from .run_locks import acquire_briefly, acquire_directory_lock, directory_lock_status
from .speech_text import trim_speech_text
from .voice_bindings import design_voice, designer_identity, make_room_for_designer, require_designer
from .voice_prompts import default_voice_prompt, designer_prompt, safe_voice_description, wants_strong_accent


class RenderBlocked(ValueError):
    def __init__(self, message, *, request=None):
        super().__init__(message)
        # Optional failed speech request, for chapter-failure passage linkage.
        self.request = request


# Failures a passage may recover from by splitting into shorter parts (a long
# line) or its separate passages (a paragraph): what failed may not recur in
# a shorter request. One set for both.
SPLIT_RECOVERABLE = frozenset({"text_mismatch", "audio_too_short", "audio_too_long", "silent_audio",
                               "audio_too_quiet", "excessive_silence", "internal_silence_stall",
                               "excessive_clipping", "steady_tone", "pronunciation_mismatch"})


class ChapterNeedsRendering(RenderBlocked):
    """An intact checkpoint needs fresh synthesis or derived chapter assembly."""

    def __init__(self, chapter_id, block_count, *, reason=None):
        self.block_count = block_count
        self.reason = reason or f"speech inputs changed for {block_count} block(s)"
        super().__init__(
            f"Saved {chapter_id} needs rendering: {self.reason}. Rerun render to rebuild this chapter "
            "while reusing matching verified clips.")


class VerificationUnavailable(RenderBlocked):
    """Stop batch generation while an external verification service is unavailable."""


class RenderServiceUnavailable(VerificationUnavailable):
    """Stop the run: the render's own local speech server is gone and could not be started again.

    Run-fatal like a verification outage: every later take would fail the same
    way, so no take spends its attempts on it.
    """


class ProviderAccountRefused(RenderBlocked):
    """A hosted voice designer refused the account itself (no credit, a bad key): no other voice can be made either."""


class DesignerUnavailable(RenderBlocked):
    """A local voice designer is not installed, or another speech model is loaded: no other voice can be made
    with it either. Nothing was changed, and no other designer is used in its place."""


class SpeechVerificationFailed(RenderBlocked):
    """A bounded set of generated takes failed audio or transcript checks."""

    def __init__(self, message, *, request, report):
        super().__init__(message)
        self.request = request
        self.report = report


class ChaptersRenderFailed(RenderBlocked):
    """At least one chapter failed after every otherwise renderable chapter finished."""

    def __init__(self, failed_chapters):
        self.failed_chapters = tuple(failed_chapters)
        details = "\n".join(
            f"Chapter {chapter['number']} ({chapter['error_type']}): {chapter['error']}"
            for chapter in self.failed_chapters)
        plural = "" if len(self.failed_chapters) == 1 else "s"
        super().__init__(f"Rendering incomplete: {len(self.failed_chapters)} chapter{plural} failed; "
                         f"completed chapters were retained.\n{details}")


def unexpected_chapter_error(error, chapter_label):
    """A chapter's unexpected error as a chapter failure: its type, message and where it happened.

    Only the error's own text, type and code location (file, line, function)
    are kept, as ``diagnostics.format_fatal`` keeps them; its speech request,
    when it has one, still links the failure to its passage.
    """
    import traceback
    frames = traceback.extract_tb(error.__traceback__) if error.__traceback__ is not None else []
    where = f" (at {frames[-1].name}, {Path(frames[-1].filename).name}:{frames[-1].lineno})" if frames else ""
    failure = RenderBlocked(f"{chapter_label[:1].upper()}{chapter_label[1:]} stopped on an unexpected error: "
                            f"{type(error).__name__}: {error}{where}")
    failure.request = getattr(error, "request", None)
    failure.unexpected = True  # a fault in the renderer: retrying runs the same code
    return failure


def _failure_linkage(error):
    """Stable passage linkage for a chapter failure whose speech request survived.

    Only IDs leave the run: every source segment of the failed chunk (all
    paragraph turns of a grouped paragraph), its chunk ID, and the digest that
    names the failed take's directory. Failures without a request stay
    chapter-only.
    """
    request = getattr(error, "request", None)
    chunk = request.get("chunk") if isinstance(request, dict) else None
    if not isinstance(chunk, dict) or not isinstance(chunk.get("chunk_id"), str):
        return {}
    return {"segment_ids": chunk_segment_ids(chunk), "chunk_id": chunk["chunk_id"],
            "request_hash": digest(request)}


def chunk_segment_ids(chunk):
    """The script segments a chunk speaks, in order (a paragraph chunk's turns, else its one segment)."""
    segment_ids = []
    turns = chunk.get("paragraph_turns")
    for row in turns if isinstance(turns, list) else [chunk]:
        segment = row.get("segment") if isinstance(row, dict) else None
        segment_id = segment.get("id") if isinstance(segment, dict) else None
        if isinstance(segment_id, str) and segment_id not in segment_ids:
            segment_ids.append(segment_id)
    return segment_ids


def _failure_passage(bundle, chapter, linkage):
    """Where a failed passage sits and who speaks it: ``{"block", "speakers"}`` (numbers and cast names only).

    ``block`` is the passage's 1-based place among the chapter's blocks; the
    speakers are the cast names of its source segments (``Narrator`` for
    narration). A failure without passage linkage adds nothing.
    """
    chunk_id = linkage.get("chunk_id")
    if not isinstance(chunk_id, str):
        return {}
    result = {}
    chunks = chapter.get("chunks") if isinstance(chapter.get("chunks"), list) else []
    position = next((index for index, chunk in enumerate(chunks)
                     if isinstance(chunk, dict) and chunk.get("chunk_id") == chunk_id), None)
    if position is not None:
        result["block"] = position + 1
    cast = bundle.get("cast") if isinstance(bundle.get("cast"), dict) else {}
    roles = {role.get("id"): role for role in cast.get("roles") or [] if isinstance(role, dict)}
    names = {row.get("id"): row.get("name") for row in cast.get("characters") or [] if isinstance(row, dict)}
    wanted = set(linkage.get("segment_ids") or [])
    speakers = []
    for chunk in chunks[position:position + 1] if position is not None else []:
        turns = chunk.get("paragraph_turns")
        for row in turns if isinstance(turns, list) else [chunk]:
            segment = row.get("segment") if isinstance(row, dict) else None
            if not isinstance(segment, dict) or (wanted and segment.get("id") not in wanted):
                continue
            ids = ([item.get("role_id") for item in segment["simultaneous_speakers"] if isinstance(item, dict)]
                   if isinstance(segment.get("simultaneous_speakers"), list) else [segment.get("role_id")])
            for role_id in ids:
                role = roles.get(role_id) or {}
                name = ("Narrator" if role.get("kind") == "narration"
                        else names.get(role.get("character_id")) or str(role_id or "unknown speaker"))
                if name not in speakers:
                    speakers.append(name)
    if speakers:
        result["speakers"] = speakers
    return result


def _failure_text(chapter, linkage):
    """The failed passage's spoken text, for a run shell's screen only (never saved in a failure record)."""
    chunk_id = linkage.get("chunk_id")
    chunk = next((chunk for chunk in chapter.get("chunks") or []
                  if isinstance(chunk, dict) and chunk.get("chunk_id") == chunk_id), None)
    if chunk is None:
        return None
    if isinstance(chunk.get("spoken_text"), str):
        return chunk["spoken_text"]
    turns = chunk.get("paragraph_turns")
    return " ".join(str(row.get("spoken_text") or "") for row in turns if isinstance(row, dict)) if isinstance(turns, list) else None


# Six of nine investigated narrator-read dead ends repeated Drama 3 truncation on 700+ character chunks.
_TRUNCATION_SPLIT_THRESHOLD = 2


def _rewrite_callback(synthesize_part):
    """A part callback usable for a rewritten line, or None when it binds scoped controls by span."""
    return None if getattr(synthesize_part, "needs_span", False) else synthesize_part


def _seed(base, key, attempt):
    return (base + int(digest(key)[:8], 16) + attempt) % 2**32


def _diagnostic_text(value, limit=60):
    """Keep untrusted recognition text short and inert in terminal output."""
    text = str(value)
    # Remove whole ANSI sequences before removing other terminal controls.
    text = re.sub(r"\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = "".join(" " if character.isspace() else character
                   for character in text if not unicodedata.category(character).startswith("C")
                   or character.isspace())
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _sound_alike(expected, actual):
    """Whether one difference is a spelling the direct matchers already accept."""
    if not expected or not actual:
        return False
    from .phonetic_match import phonetic_equivalence
    from .quality import word_spacing_equivalence
    left, right = " ".join(expected), " ".join(actual)
    try:
        return (word_spacing_equivalence(left, right) is not None
                or phonetic_equivalence(left, right) is not None)
    except (RuntimeError, ValueError):
        return False


def _phoneme_misread(report):
    """Whether a report failed only because the phoneme check heard a chosen reading said otherwise."""
    words = (report.get("name_phonemes") or {}).get("words") if isinstance(report.get("name_phonemes"), dict) else None
    return (report.get("reasons") == ["pronunciation_mismatch"] and not isinstance(report.get("name_shape"), dict)
            and isinstance(words, list) and any(isinstance(word, dict) and word.get("ok") is False for word in words))


def _verification_failure_detail(report):
    """Summarize a few contiguous lexical edits without dumping the script.

    When some differences are spellings that sound the same (labour/labor) and
    others are not, the ones that actually failed come first, with a word of
    context on each side, so a dropped word is not hidden behind "+N more".
    """
    if isinstance(report.get("name_shape"), dict) or _phoneme_misread(report):
        # A chosen pronunciation rejected by its shape or its phonemes: what
        # was heard for the name, not the word transcript that passed.
        from .name_shape import describe
        return describe(report)
    alignment = report.get("metrics", {}).get("alignment", [])
    groups, expected, actual, previous = [], [], [], [None]

    def finish_group(following=None):
        if expected or actual:
            groups.append({"expected": list(expected), "actual": list(actual),
                           "before": previous[0], "after": following})
            expected.clear()
            actual.clear()

    for edit in alignment if isinstance(alignment, list) else []:
        if not isinstance(edit, dict):
            continue
        if edit.get("operation") == "equal":
            words = [word for word in edit.get("expected", []) if isinstance(word, str)] \
                if isinstance(edit.get("expected"), list) else []
            finish_group(words[0] if words else None)
            previous[0] = words[-1] if words else None
        elif edit.get("operation") in {"insert", "delete", "substitute"}:
            for key, target in (("expected", expected), ("actual", actual)):
                words = edit.get(key, [])
                if isinstance(words, list):
                    target.extend(word for word in words if isinstance(word, str))
    finish_group()

    def shown(group, context=False):
        around = ([group["before"]] if context and group["before"] else [],
                  [group["after"]] if context and group["after"] else [])
        left = " ".join(around[0] + group["expected"] + around[1])
        right = " ".join(around[0] + group["actual"] + around[1])
        return (f"{_diagnostic_text(left) or '(nothing)'} → "
                f"{_diagnostic_text(right) or '(nothing)'}")

    def listed(rows, context=False):
        text = "; ".join(shown(row, context) for row in rows[:3])
        return text + (f"; +{len(rows) - 3} more" if len(rows) > 3 else "")

    details = []
    alike = [_sound_alike(group["expected"], group["actual"]) for group in groups]
    if any(alike) and not all(alike):
        failed = [group for group, ok in zip(groups, alike) if not ok]
        fine = [group for group, ok in zip(groups, alike) if ok]
        details.append("expected → heard: " + listed(failed, context=True))
        details.append("sound-alike spellings, accepted: " + listed(fine))
    elif groups:
        details.append("expected → heard: " + listed(groups))
    corroboration = report.get("corroboration", {})
    decision = corroboration.get("decision") if isinstance(corroboration, dict) else None
    explanation = {
        "mismatch_outside_reference_limits": "secondary check skipped: discrepancy exceeds reference limits",
        "unavailable": "secondary recognizer unavailable",
        "verification_failed": "secondary recognition failed",
        "disagreed": "recognizers disagreed",
    }.get(decision)
    if explanation:
        details.append(explanation)
    judge = report.get("text_judge", {})
    judge_decision = judge.get("decision") if isinstance(judge, dict) else None
    judge_explanation = {
        "different": "JEV judged the transcript unlikely for the requested speech",
        "uncertain": "JEV could not confirm a plausible transcription",
        "unavailable": "JEV transcription check unavailable",
    }.get(judge_decision)
    if judge_explanation and not report.get("text_judge_skipped"):
        details.append(judge_explanation)
    reviews = report.get("phonetic_reviews", [])
    if (isinstance(reviews, list) and reviews and isinstance(reviews[-1], dict)
            and reviews[-1].get("decision") == "rejected"):
        details.append("phonetic reviewers rejected the pronunciation match; full votes are in the attempt report")
    elif (isinstance(reviews, list) and reviews and isinstance(reviews[-1], dict)
          and reviews[-1].get("decision") == "unavailable"):
        details.append("phonetic review unavailable; saved audio is retained for retry")
    skipped = report.get("text_judge_skipped")
    if isinstance(skipped, str):
        if skipped == "incomplete_spoken_coverage":
            if isinstance(reviews, list) and reviews:
                details.append("local coverage was not established; see the recorded sound review outcome")
            else:
                details.append("coverage check failed: missing, extra, or nonmatching words; JEV cannot override this")
        else:
            details.append("JEV not called: " + skipped.replace("_", " "))
    error = report.get("provider_error") or report.get("error")
    if error:
        details.append(safe_error_text(error))
    return "; ".join(details)


def _save_elevenlabs_generation(path, payload):
    write_signed(path, payload)


def _load_elevenlabs_generation(path, request, attempt, seed):
    """Recover creation provenance only with its exact original audio and request."""
    try:
        if regular_file(path).stat().st_size > 4 * 1024 * 1024:
            raise ValueError("oversized generation record")
        payload = unsigned(read_json(path))
        if (payload is None or payload.get("version") != 1
                or payload.get("request_hash") != digest(request)
                or payload.get("attempt") != attempt or payload.get("seed") != seed):
            raise ValueError("generation identity")
        raw_name = validate_audio_filename(payload["raw_file"], suffix=".wav")
        raw = path.parent / raw_name
        if audio_hash(raw) != payload["raw_sha256"]:
            raise ValueError("generation audio checksum")
        metadata = payload["engine_metadata"]
        if (not isinstance(metadata, dict) or metadata.get("description_applied") is not True
                or metadata.get("designer") != request["designer"]
                or metadata.get("reference_text") != request["text"]
                or metadata.get("requested_description") != request["prompt"]):
            raise ValueError("generation description")
        normalized_hash = payload.get("normalized_sha256")
        if normalized_hash is not None and (not isinstance(normalized_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", normalized_hash)):
            raise ValueError("normalized audio checksum")
        return raw, metadata, payload
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise RenderBlocked(f"Saved ElevenLabs generation metadata or audio changed; inspect {path}") from None


def _heard_variant_check(report, config, verifier, request_hash, wav, purpose, notify):
    """Learn this take's heard variants; accept a failed take only when all are trusted.

    Book-local and never part of any identity (``heard_variants.py``). Off for
    references, remote chapter workers (no book directory) and
    ``verification.heard_variants = "off"``. A store problem skips learning and
    never accepts audio.
    """
    directory = config.get("_heard_variants_directory")
    if purpose != "speech" or directory is None or not isinstance(report, dict):
        return report
    from .heard_variants import POLICY, apply
    try:
        audio = audio_hash(wav)
        report, outcome = apply(report, directory=directory, verifier=verifier,
                                request_hash=request_hash, audio_sha256=audio)
    except (ValueError, OSError) as exc:
        notify("  Heard-variant learning skipped: " + safe_error_text(exc, secrets=configured_secrets(config)))
        return report
    if outcome and "accepted" in outcome:
        pairs = "; ".join(" ".join(row["expected"]) + " → " + " ".join(row["heard"])
                          + f" ({row['basis']}" + (f", {row['takes']} takes)" if row["basis"] == "repeated" else ")")
                          for row in outcome["accepted"])
        notify("  Accepted by learned heard variants, not as a verbatim match: " + _diagnostic_text(pairs, 240))
    elif outcome and "rows" in outcome:
        pairs = "; ".join(" ".join(row["expected"]) + " → " + " ".join(row["heard"])
                          + f" (heard this way in {row['takes']} of {POLICY['repeat_takes']} takes)"
                          for row in outcome["rows"] if row["basis"] is None)
        notify("  Heard variant noted: " + _diagnostic_text(pairs, 240))
    return report


def _skipped_word_check(report, verifier, request_hash, wav, directory, purpose, notify, metadata=None):
    """Accept a take whose one left-out word every take left out, when JEV calls it a source error.

    Runs after the heard-variant check on a failed take (``skipped_word.py``);
    never part of any identity. Needs the JEV text judge; otherwise inert.
    """
    if purpose != "speech" or not isinstance(report, dict) or report.get("passed") is True:
        return report
    from .skipped_word import POLICY, apply
    try:
        audio = audio_hash(wav)
        report, outcome = apply(report, directory=directory, verifier=verifier,
                                request_hash=request_hash, audio_sha256=audio, engine_metadata=metadata)
    except (ValueError, OSError):
        return report
    if not outcome:
        return report
    state, audit = next(iter(outcome.items()))
    where = _diagnostic_text(audit["context"], 120)
    if state == "accepted":
        notify(f"  Accepted with one source word left out ({where}): all {len(audit['takes'])} takes skipped it "
               "and JEV judged it an error in the source text; not a verbatim match.")
    elif state == "pending":
        notify(f"  Left-out source word noted ({where}): {len(audit['takes'])} of {POLICY['min_takes']} takes "
               "needed before JEV is asked whether it is a source error.")
    else:
        notify(f"  Every take left out one source word ({where}); JEV did not judge it a source error "
               f"({audit['judgment'].get('decision')}).")
    return report


def _plain_spelling_next(directory, request_hash):
    """Whether a passage's next take sends its chosen names as written (``spelling_recovery.plain_next``)."""
    from .history_echo import _attempt_records
    from .spelling_recovery import plain_next
    return plain_next(_attempt_records(directory, request_hash))


def verified_take(text, generate, directory, request, verifier, config, *, generate_plan_part=None, **options):
    from .clip_recovery import run
    return run(_verified_take, text, generate, directory, request, verifier, config,
               generate_plan_part=generate_plan_part, **options)


def _take_review(directory, config, verifier, request_hash):
    """The person's review handle for one passage's takes (``directory`` is its take folder).

    A split part's takes are in ``clips/HASH/parts/PART``, so the review is
    given the folder itself rather than rebuilding it from the hash.
    """
    from .take_feedback import render_work
    from .take_review import TakeReview
    work = render_work(directory) or Path(directory).parent.parent
    return TakeReview(work, config, verifier, request_hash, directory=directory)


def _rechecks_under_new_policy(previous, validation_key, text, *, stall_limit=None):
    """Whether a saved rejected take is checked again rather than remade.

    A take rejected for ``text_mismatch`` under another validation key (an
    earlier coverage or comparison policy, verifier or judge) may pass today's
    rules. So may a take rejected only for one long pause that stall recovery
    (``stall_recovery``) has never assessed, or judged too long under a lower
    limit, when it is available and the pause is within its limit. Checking unchanged audio again costs one recognition,
    while a new take costs a synthesis. So may a take the phoneme check
    (``name_phonemes``) rejected under an earlier version of its rules, which
    may hear the name as said right today, or the spelling-shape check
    (``name_shape``) under an earlier version. History echoes and other acoustic
    failures are never rechecked, and no recheck repeats.
    """
    from .history_echo import attempt_evidence
    report = previous.get("report")
    if not isinstance(report, dict) or report.get("passed") is True:
        return False
    if _phoneme_misread(report):
        from . import name_phonemes
        return (name_phonemes.available() and report["name_phonemes"].get("version") != name_phonemes.VERSION
                and isinstance(previous.get("audio_file"), str)
                and isinstance(previous.get("audio_sha256"), str)
                and attempt_evidence(report, previous.get("engine_metadata"), text) is None)
    if isinstance(report.get("name_shape"), dict):
        # Rejected by an earlier version of the spelling-shape rules (name_shape), which may not reject it today.
        from .name_shape import NAME_SHAPE_VERSION
        return (report["name_shape"].get("version") != NAME_SHAPE_VERSION
                and isinstance(previous.get("audio_file"), str)
                and isinstance(previous.get("audio_sha256"), str)
                and attempt_evidence(report, previous.get("engine_metadata"), text) is None)
    if stall_limit is not None and (stall_recovery.stalled_only(report)
                                    or stall_recovery.reassessable(report, stall_limit)):
        longest = (report.get("metrics") or {}).get("longest_internal_silence_seconds")
        return (isinstance(longest, (int, float)) and longest <= stall_limit
                and isinstance(previous.get("audio_file"), str)
                and isinstance(previous.get("audio_sha256"), str))
    return (report.get("reasons") == ["text_mismatch"]
            and isinstance(previous.get("validation_key"), str)
            and previous.get("validation_key") != validation_key
            and isinstance(previous.get("audio_file"), str)
            and isinstance(previous.get("audio_sha256"), str)
            and attempt_evidence(report, previous.get("engine_metadata"), text) is None)


def _verified_take(text, generate, directory, request, verifier, config, *, notify=print,
                  purpose="speech", resume_attempt=None, retry_budget=None, seed_identity=None,
                  generate_repaired=None, resolution_episode=None, paragraph_split_available=False,
                  fallback_parts=0, episode_reserve=0, generate_plain=None,
                  allow_split=True, failed_split_report=None, allow_resolution=True,
                  generate_direction=None, broad_recovery=False, generate_tail=None, generate_spelled=None):
    """Reuse byte-bound, request-bound accepted audio. Retain failed takes.

    Verification settings govern new candidates and pending verification. An existing
    successful verification remains provenance for the exact accepted bytes;
    changing recognizers or policy does not revoke that acceptance.
    Individual speech gets a fresh bounded generation allowance per explicit
    render invocation, separate from cumulative saved take numbers. Paragraphs
    keep their original allowance when a splitting recovery loop is available.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    accepted_path = directory / "accepted.json"
    resolver = getattr(verifier, "speech_resolver", None)
    from .performance_runtime import is_expressive
    if request.get("kind") == "speech" and is_expressive(request.get("chunk", {})):
        # Sentence recovery gives each part its exact slice of the scoped
        # controls; a line whose split would cut a pronunciation cannot split.
        # Paragraph fallback may still use its original, fully bound turns.
        from .speech_recovery import scoped_split_parts
        if scoped_split_parts(request.get("chunk")) is None:
            allow_split = False
    adaptive = (allow_resolution and resolver is not None and purpose == "speech"
                and "recovery" not in request
                and request.get("kind") in {"speech", "speech_recovery_part", "paragraph_speech"})
    if adaptive and retry_budget is None:
        retry_budget = SpeechRetryBudget(retry_paragraphs=True)
    fresh_speech = (retry_budget is not None and purpose == "speech"
                    and (request.get("kind") in {"speech", "speech_recovery_part"}
                         or (request.get("kind") == "paragraph_speech"
                             and (adaptive or retry_budget.retry_paragraphs))))
    request_hash = digest(request)
    set_phase(notify, "checking saved audio")

    def finish(wav, record):
        from .exhaustion_selection import validate_record
        validate_record(record)
        if ("direction_repair" in record.get("engine_metadata", {})
                and 'exhaustion_selection' not in record['engine_metadata']):
            from .direction_repair import confirm_metadata
            confirm_metadata(request, record["engine_metadata"])
        # Acceptance remains attached to the normalized bytes. Raw synthesis
        # output is redundant only after acceptance; reference samples stay intact.
        if purpose == "speech" and not config["render"].get("keep_intermediate_audio", False):
            from .cleanup import clean_take_intermediates
            try:
                clean_take_intermediates(directory)
            except (ValueError, OSError) as exc:
                notify("  Intermediate audio cleanup skipped; accepted speech is retained: "
                       + safe_error_text(exc, secrets=configured_secrets(config)))
        return wav, record

    def pending_confirmation(report):
        return text_confirmation_unavailable(report) or report.get("resolution_pending") is True

    def stop_for_confirmation(report=None):
        judge = (report or {}).get("text_judge")
        why = judge.get("error") if isinstance(judge, dict) and isinstance(judge.get("error"), str) else None
        raise VerificationUnavailable(
            "Speech text confirmation is unavailable" + (f": {why}" if why else "") + ". Saved audio was retained; "
            "rerun the same command to retry verification without regenerating it. "
            f"Inspect {directory}"
        )

    if resume_attempt is not None:
        if (purpose != "reference" or type(resume_attempt) is not int
                or not 1 <= resume_attempt <= 10):
            raise RenderBlocked("Invalid pending reference attempt")
        if accepted_path.exists() or accepted_path.is_symlink():
            raise RenderBlocked("A pending reference cannot resume an accepted candidate")
        pending_path = directory / f"attempt-{resume_attempt:03d}.json"
        if pending_path.is_symlink() or not pending_path.is_file():
            raise RenderBlocked("Pending reference verification requires the saved attempt and audio")
        pending = read_json(pending_path)
        if (not isinstance(pending, dict) or pending.get("request_hash") != digest(request)
                or not pending_confirmation(pending.get("report", {}))):
            raise RenderBlocked("Saved reference is not awaiting text confirmation")
        pending_wav = directory / validate_audio_filename(pending.get("audio_file"), suffix=".wav")
        if not audio_exists(pending_wav):
            raise RenderBlocked("Pending reference verification requires the saved attempt and audio")

    accepted = None
    missing_accepted_attempt = None
    demoted_attempt = None
    judged_bad = frozenset()
    if purpose == "speech":
        # A take a person listened to and marked bad is never used again: a
        # used one is retired (renamed) and no recheck, resume or choice
        # brings it back, so the passage renders again.
        from .take_feedback import judged_bad_audio
        from .take_review import retire_judged_bad
        try:
            judged_bad = judged_bad_audio(directory)
            if judged_bad and retire_judged_bad(directory):
                notify("  You marked the take used for this passage bad; rendering it again.")
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Could not read the takes marked while listening: {exc}") from exc
    if accepted_path.exists() or accepted_path.is_symlink():
        try:
            accepted = read_json(regular_file(accepted_path))
        except (ValueError, OSError) as exc:
            raise RenderBlocked("Invalid cached acceptance record") from exc
        if not isinstance(accepted, dict):
            raise RenderBlocked("Invalid cached acceptance record")
        try:
            name = validate_audio_filename(accepted.get("audio_file", ""), suffix=".wav")
        except ValueError as exc:
            raise RenderBlocked("Invalid cached audio path") from exc
        wav = directory / name
        if accepted.get("request_hash") != digest(request):
            raise RenderBlocked("Cached audio changed; refusing to trust or silently overwrite it")
        if not (isinstance(accepted.get("report"), dict)
                and accepted["report"].get("passed") is True):
            # Old versions wrote failed revalidation into the acceptance file.
            # Keep that outcome as an attempt diagnostic, never as a cache hit,
            # even if verification is interrupted again before recovery finishes.
            demoted_attempt = accepted.get("attempt")
            if (type(demoted_attempt) is not int or demoted_attempt < 1
                    or (purpose != "speech" and demoted_attempt > 10)):
                raise RenderBlocked("Invalid failed acceptance attempt")
            diagnostic_path = directory / f"attempt-{demoted_attempt:03d}.json"
            if diagnostic_path.exists() or diagnostic_path.is_symlink():
                previous = read_json(regular_file(diagnostic_path))
                if not isinstance(previous, dict) or previous.get("request_hash") != request_hash:
                    raise RenderBlocked("Attempt belongs to a different synthesis request")
            write_json(diagnostic_path, accepted)
            accepted_path.unlink()
            accepted = None
        elif not audio_present(wav):
            missing_accepted_attempt = accepted.get("attempt")
            if (type(missing_accepted_attempt) is not int or missing_accepted_attempt < 1
                    or (purpose != "speech" and missing_accepted_attempt > 10)):
                raise RenderBlocked("Invalid cached attempt for missing accepted audio")
            notify("  Saved accepted audio was removed; generating a replacement.")
            accepted_path.unlink()
            accepted = None
        else:
            try:
                checksum = audio_hash(wav)
            except (ValueError, OSError) as exc:
                raise RenderBlocked("Cached accepted audio is not a readable regular file") from exc
            if checksum != accepted.get("audio_sha256"):
                raise RenderBlocked("Cached audio changed; refusing to trust or silently overwrite it")
            from .history_echo import ECHO_CHOICE_FILES, archive, rejected_pick
            echo = rejected_pick(accepted) if purpose == "speech" else None
            if echo is not None:
                # A best-effort choice of a take that replayed another line
                # was never a rendition of this passage. Retire it (renamed,
                # never deleted) so the history-echo ladder renders the line.
                archive(directory, ECHO_CHOICE_FILES, echo)
                notify("  The saved best-effort take repeats an earlier line of this chapter's history; "
                       "retired it and rendering the line again.")
                accepted = None
            elif isinstance(accepted.get("report"), dict) and accepted["report"].get("passed") is True:
                return finish(wav, accepted)
    if purpose == "speech" and accepted is None:
        # A person who marked a retained take good wants it used: no new take.
        from .take_review import use_judged_good
        judged = use_judged_good(directory, request_hash)
        if judged is not None:
            notify(f"  Using take {judged.get('attempt')}, which you marked good.")
            return finish(directory / judged["audio_file"], judged)

    def chosen_meanwhile():
        """A take chosen while this passage rendered (by a person in the run shell): used at once."""
        from .take_selection import current_acceptance
        chosen = current_acceptance(directory, request_hash)
        if chosen is None:
            return None
        notify(f"  Using take {chosen.get('attempt')}, which you chose; no further takes are made.")
        return finish(directory / chosen["audio_file"], chosen)

    from .performance_runtime import verification_options
    performance_options = verification_options(request)
    validation_key = make_validation_key(text, verifier, config["quality"], purpose=purpose, **performance_options)
    attempts = config["render"]["max_attempts"]
    episode_maximum = None
    episode = resolution_episode or request.get("parent_request_hash", request_hash)
    resolution_session, rewrite, delivery = None, None, None
    direction_session, direction_marker = None, None
    if adaptive:
        from .recurring_resolution import RecurringResolution, accepted_report
        from .speech_recovery import split_recovery_text
        from .delivery_recovery import delivery_marker, plain_delivery_request
        settings = config.get("verification", {})
        episode_maximum = settings.get("max_resolution_attempts", 12)
        attempts = whole_strategy_allowance(episode_maximum, fallback_parts)
        resolution_session = RecurringResolution(
            directory, request, text, resolver, settings,
            can_rewrite=generate_repaired is not None,
            can_plain_delivery=generate_plain is not None and plain_delivery_request(request) is not None,
            can_split=(allow_split and ((request.get("kind") == "paragraph_speech" and paragraph_split_available)
                       or (request.get("kind") == "speech" and split_recovery_text(text) is not None))))
        if failed_split_report is not None:
            resolution_session.note_failed_split(failed_split_report)
        rewrite = resolution_session.active_rewrite()
        delivery_decision = resolution_session.active_delivery()
        if delivery_decision is not None:
            delivery = delivery_marker(request, delivery_decision)
        repair_factory = getattr(resolver, "direction_repair", None)
        legacy_direction = not broad_recovery
        if broad_recovery and (directory / 'direction-repair.json').exists():
            saved_direction = read_json(regular_file(directory / 'direction-repair.json'))
            legacy_direction = saved_direction.get('phase') in {'approved', 'generating'}
        if (generate_direction is not None and callable(repair_factory)
                and legacy_direction):
            direction_session = repair_factory(directory, request)
            if direction_session is not None:
                direction_session.check_trial()
                direction_marker = direction_session.active()
                if direction_marker is not None:
                    rewrite, delivery = None, None

    def resolve_failure(record):
        nonlocal rewrite, delivery, attempts, direction_marker
        if resolution_session is None:
            return None
        stop_if_requested()
        if direction_session is not None and pending_confirmation(record["report"]):
            stop_for_confirmation(record["report"])
        if direction_session is not None and direction_session.failed(record):
            raise SpeechVerificationFailed(
                f"Reviewed direction repair failed its bounded trial. Inspect {directory}",
                request=request, report=dict(record["report"], resolution_action="stop"))
        resolution_session.records[record["attempt"]] = record
        if resolution_session.can_split and _drama3_truncation(record["report"]):
            truncation_failures = sum(
                _drama3_truncation(saved["report"])
                and not (saved["report"].get("retry_on_resume") is True
                         and saved["report"].get("reasons") == ["generation_incomplete"])
                for saved in resolution_session.records.values())
            if truncation_failures >= _TRUNCATION_SPLIT_THRESHOLD:
                notify("  Speech recovery: split — repeated Drama 3 truncation.")
                raise SpeechVerificationFailed(
                    f"Speech recovery selected split. Inspect {directory}",
                    request=request, report=dict(record["report"], resolution_action="split"))
        from .name_shape import REASON as MISREAD
        if record["report"].get("reasons") == [MISREAD]:
            # A misread chosen name is never published: the best-effort chooser
            # refuses it and a repair's shorter parts misread it as often. Only
            # another take can say it right, so takes continue within the
            # passage's allowance instead of ending in a repair after three.
            return None
        if broad_recovery and direction_session is None:
            observed = {**resolution_session.records, record['attempt']: record}
            failed = sum(row.get('audio_file') is not None and row.get('report', {}).get('passed') is False
                         and bool(row['report'].get('reasons')) for row in observed.values())
            if failed >= resolution_session.threshold:
                raise SpeechVerificationFailed(
                    f"Repeated failures require broad clip-local recovery. Inspect {directory}",
                    request=request, report=dict(record['report'], resolution_action='broad_repair'))
        result = resolution_session.consider(record, notify=notify)
        if result is None and (direction_session is not None or broad_recovery):
            result = resolution_session.saved_stop()
        if result is None:
            return None
        action = result["action"]
        if action == "stop" and direction_session is not None:
            from .direction_repair_state import DirectionRepairUnavailable
            try:
                direction_marker = direction_session.prepare(result["failures"])
            except DirectionRepairUnavailable as exc:
                raise VerificationUnavailable(str(exc)) from exc
            if direction_marker is not None:
                rewrite, delivery = None, None
                if (fallback_parts and retry_budget.started(directory, request_hash) >= attempts
                        and retry_budget.episode_started(episode) < episode_maximum - fallback_parts):
                    attempts += 1
                notify("  Testing an independently reviewed scene-control repair; words and permanent traits unchanged.")
                return None
        if action == "unavailable":
            record["report"]["resolution_pending"] = True
            write_json(directory / f"attempt-{record['attempt']:03d}.json", record)
            description = ("Speech recovery exhausted the model output budget."
                           if result["audit"].get("error_code") == "output_truncated"
                           else "Speech recovery model is unavailable.")
            raise VerificationUnavailable(
                description + " The candidate and recurrence counts "
                f"are saved; rerun to resume without new synthesis. Inspect {directory}"
                + ("\n" + result["audit"]["error"] if result["audit"].get("error") else ""))
        notify("  Speech recovery: " + action + " — " + _diagnostic_text(result.get("reason", ""), 240))
        if action == "accept":
            chosen = chosen_meanwhile()
            if chosen is not None:
                return chosen
            record = deepcopy(record)
            record["report"] = accepted_report(record["report"], result)
            record["validation_key"] = validation_key
            from .acceptance_gate import refusal
            why = refusal(record, directory)
            if why is not None:
                notify(f"  The recovery's accepting vote is not used: {why}.")
                return None
            write_json(accepted_path, record)
            return finish(directory / record["audio_file"], record)
        if action == "rewrite":
            rewrite = resolution_session.active_rewrite()
        if action == "plain_delivery":
            delivery = delivery_marker(request, result)
        if action in {"rewrite", "plain_delivery"}:
            # Give a newly reviewed input one real test when it arrives at the
            # strategy boundary. It may borrow from the split reserve, but never
            # the last opportunity belonging to another part or the hard cap.
            if (fallback_parts and retry_budget.started(directory, request_hash) >= attempts
                    and retry_budget.episode_started(episode) < episode_maximum - fallback_parts):
                attempts += 1
                kind = "pronunciation" if action == "rewrite" else "delivery"
                notify(f"  Testing the new {kind} once before shorter-part recovery.")
        if action in {"split", "stop"}:
            report = dict(record["report"], resolution_action=action)
            if (action == "stop" and resolution_session.can_split and fallback_parts >= 2
                    and retry_budget.episode_started(episode) <= episode_maximum - fallback_parts):
                # The planner's stop remains in its hash-bound audit. Runtime routing
                # must try an executable, untried strategy before giving up.
                action = "split"
                report.update(planner_resolution_action="stop", resolution_action=action)
                record["report"] = report
                write_json(directory / f"attempt-{record['attempt']:03d}.json", record)
                notify("  Trying the available shorter-part strategy before stopping; "
                       "the shared generation allowance and full verification still apply.")
            raise SpeechVerificationFailed(
                f"Speech recovery selected {action}. Inspect {directory}", request=request, report=report)
        return None

    # A resumed run can resolve an existing recurring failure before spending
    # another TTS attempt. Recheck the candidate under today's acoustic policy.
    if resolution_session is not None and resolution_session.records:
        from .retained_candidates import recheck_retained_candidates

        retained = recheck_retained_candidates(resolution_session, verifier, config, notify=notify)
        if retained is not None:
            from .acceptance_gate import refusal
            why = refusal(retained, directory)
            if why is not None:
                notify(f"  Retained take {retained.get('attempt')} is not used: {why}.")
                retained = None
        if retained is not None:
            if "direction_repair" in retained.get("engine_metadata", {}):
                from .direction_repair import confirm_metadata
                confirm_metadata(request, retained["engine_metadata"])
            write_json(accepted_path, retained)
            notify("  Retained speech passed fresh verification and review; reusing its unchanged audio.")
            return finish(directory / retained["audio_file"], retained)
        eligible = [number for number in resolution_session.records
                    if direction_session is None or not direction_session.abandoned(number)]
        latest = resolution_session.records[max(eligible)]
        name = latest.get("audio_file")
        if (isinstance(name, str) and audio_present(directory / name)
                and latest.get("audio_sha256") not in judged_bad):
            name = validate_audio_filename(name, suffix=".wav")
            if audio_hash(directory / name) != latest.get("audio_sha256"):
                raise RenderBlocked("Speech recovery candidate changed on disk")
            # Pending decisions and recurring failures are reconsidered; no saved
            # transcript is substituted for independent recognition here.
            latest = deepcopy(latest)
            if "direction_repair" in latest.get("engine_metadata", {}):
                from .direction_repair import confirm_metadata
                confirm_metadata(request, latest["engine_metadata"])
            latest["report"] = validate_audio(directory / name, text, verifier, config["quality"], purpose=purpose, **performance_options)
            if purpose == "speech":
                latest["report"] = stall_recovery.recover(
                    latest["report"], directory / name, text, verifier, config, request,
                    performance=performance_options.get("performance"), notify=notify)
            marker = latest.get("engine_metadata", {}).get("speech_resolution")
            if marker is not None:
                from .recurring_resolution import confirm_rewritten_report
                latest["report"] = confirm_rewritten_report(latest["report"], marker)
            from .history_echo import attempt_evidence
            if attempt_evidence(latest["report"], latest.get("engine_metadata", {}), text) is None:
                # A take replaying a history turn never teaches or uses a variant.
                latest["report"] = _heard_variant_check(latest["report"], config, verifier, request_hash,
                                                        directory / name, purpose, notify)
                latest["report"] = _skipped_word_check(latest["report"], verifier, request_hash,
                                                       directory / name, directory, purpose, notify,
                                                       latest.get("engine_metadata"))
            if latest["report"].get("passed"):
                from .acceptance_gate import refusal, refused_report
                why = refusal(latest, directory)
                if why is not None:
                    notify(f"  Saved take {latest.get('attempt')} is not used: {why}.")
                    latest["report"] = refused_report(latest["report"], why)
            if latest["report"].get("passed"):
                latest["validation_key"] = validation_key
                write_json(accepted_path, latest)
                return finish(directory / name, latest)
            result = resolve_failure(latest)
            if result is not None:
                return result
    secrets = configured_secrets(config)
    last_report = None
    # A take that said the start of the passage and stopped is finished
    # (take_completion): its next attempt generates only the missing words. A
    # finished take that stops again is finished from where it got to, up to
    # MAX_COMPLETIONS times, each further along than the last.
    completion_source = None
    from .take_completion import MAX_COMPLETIONS
    completions_left = MAX_COMPLETIONS if (generate_tail is not None and purpose == "speech") else 0
    if completions_left:
        # A take a person marked truncated is right as far as it goes: finish it first.
        from .take_completion import marked_truncated_source
        completion_source, unplaced = marked_truncated_source(directory, request_hash, text, generate_tail)
        if completion_source is not None:
            point = completion_source["point"]
            notify(f"  You marked take {completion_source['attempt']} truncated; keeping its first "
                   f"{point['heard_words']} words and generating only the last {point['missing_words']}.")
        elif unplaced is not None:
            attempt_marked, why = unplaced
            notify(f"  You marked take {attempt_marked} truncated, but {why}; rendering ordinary takes.")
    # A history echo moves to the next ladder rung with at most one extra
    # attempt per rung, so every rung gets a real test within this request.
    from .history_echo import LADDER as ECHO_LADDER
    echo_cap = attempts + len(ECHO_LADDER)
    first_attempt = missing_accepted_attempt or resume_attempt or 1
    if fresh_speech:
        saved_attempts = generation_attempts(directory)
        if missing_accepted_attempt is not None and missing_accepted_attempt not in saved_attempts:
            saved_attempts = sorted([*saved_attempts, missing_accepted_attempt])
        next_attempt = max(saved_attempts, default=0) + 1
        # The run budget's claim bounds real generations; numbering leaves room
        # for the history-echo ladder's extra attempts.
        attempt_numbers = ([number for number in saved_attempts if number >= first_attempt]
                           + list(range(next_attempt,
                                        next_attempt + (episode_maximum or attempts) + len(ECHO_LADDER))))
    else:
        saved_attempts = []
        attempt_numbers = range(first_attempt, max(echo_cap, first_attempt) + 1)
    for attempt in attempt_numbers:
        if not fresh_speech and attempt > max(attempts, first_attempt):
            break
        chosen = chosen_meanwhile()
        if chosen is not None:
            return chosen
        if direction_session is not None and direction_session.abandoned(attempt):
            continue
        prefix = f"attempt-{attempt:03d}"
        raw = directory / speech_take_filename(request, attempt, role="raw")
        wav = directory / speech_take_filename(request, attempt)
        result_path = directory / (prefix + ".json")
        seed = _seed(config["render"]["seed"],
                     request if seed_identity is None else seed_identity, attempt)
        report = None
        generation_ordinal = None
        attempt_ticket = None
        metadata = {}
        policy_recheck = None
        completing = None
        elevenlabs = request.get("designer", {}).get("engine") == "elevenlabs_voice_design"
        generation_path = directory / (prefix + "-generation.json")
        generation = None
        # Completed rejected speech remains diagnostic only. Pending verification
        # can resume from its saved waveform, but a definitive failure needs a new take.
        if result_path.exists():
            previous = read_json(result_path)
            if previous.get("request_hash") != digest(request):
                raise RenderBlocked("Attempt belongs to a different synthesis request")
            if previous.get("audio_file") is not None:
                wav = directory / validate_audio_filename(previous["audio_file"], suffix=".wav")
            if previous.get("raw_file") is not None:
                raw = directory / validate_audio_filename(previous["raw_file"], suffix=".wav")
            elif audio_present(directory / (prefix + "-raw.wav")):
                raw = directory / (prefix + "-raw.wav")
            if previous.get("audio_file") is not None and previous.get("audio_sha256") in judged_bad:
                # A person listened and marked it bad: whatever verification
                # said, it is never rechecked or used; a new take follows.
                last_report = previous.get("report", {})
                continue
            if (fresh_speech and not audio_present(wav) and attempt != missing_accepted_attempt
                    and not previous.get("report", {}).get("passed")):
                # No waveform exists to recheck, even if verification settings
                # changed. Preserve the failed request and append a new take.
                last_report = previous.get("report", {})
                continue
            # A rejected joined recovery recording stays terminal: never rechecked.
            recheck = (purpose == "speech" and "recovery" not in request and _rechecks_under_new_policy(
                           previous, validation_key, text,
                           stall_limit=stall_recovery.limit_seconds(
                               config, request, text, performance_options.get("performance")))
                       and audio_present(wav))
            if ((purpose == "speech" or previous.get("validation_key") == validation_key)
                    and previous.get("report", {}).get("passed") is not True
                    and not pending_confirmation(previous.get("report", {}))
                    and not previous.get("report", {}).get("retry_on_resume", False)
                    and not ("recovery" in request and previous.get("audio_file") is None)
                    and not (purpose == "reference" and attempt == demoted_attempt)
                    and not recheck):
                last_report = previous.get("report", {})
                continue
            if recheck:
                # Recognition and review run again on the unchanged saved audio;
                # nothing is synthesized and the generation allowance is untouched.
                policy_recheck = {"previous_validation_key": previous.get("validation_key"),
                                  "previous_report": previous.get("report")}
                why = ("one long pause" if stall_recovery.stalled_only(previous.get("report"))
                       or stall_recovery.reassessable(previous.get("report"), stall_recovery.limit_seconds(
                           config, request, text, performance_options.get("performance")))
                       else "a name under an earlier phoneme check" if _phoneme_misread(previous.get("report") or {})
                       else "its words under an earlier verification policy")
                notify(f"  Rechecking saved take {attempt}, rejected for {why}, before making a new take.")
            metadata = previous.get("engine_metadata", {})
        if (fresh_speech and attempt in saved_attempts and not audio_present(wav)
                and attempt != missing_accepted_attempt):
            # Interrupted raw-only takes reserve their IDs but cannot be
            # verified. Append a new seed rather than recycling an orphan.
            continue
        if (purpose == "speech" and not result_path.exists() and audio_present(wav)
                and not (elevenlabs and (generation_path.exists() or generation_path.is_symlink()))):
            # Audio with no record of how it was made (a stop between writing it
            # and saving its record) is never verified as this take: its engine
            # metadata, such as a joined recording's parts, is unknown. It stays
            # on disk and this take is made again under another name.
            notify(f"  Take {attempt} has audio but no record of how it was made; making it again.")
            wav = directory / speech_take_filename(request, attempt, role="unrecorded-" + os.urandom(8).hex())
        try:
            if (elevenlabs and attempt != missing_accepted_attempt
                    and (generation_path.exists() or generation_path.is_symlink())):
                raw, metadata, generation = _load_elevenlabs_generation(
                    generation_path, request, attempt, seed)
            if audio_present(wav):
                if result_path.exists():
                    expected_hash = read_json(result_path).get("audio_sha256")
                    if expected_hash and audio_hash(wav) != expected_hash:
                        raise RenderBlocked("Candidate audio changed on disk")
                if generation is not None:
                    checksum = audio_hash(wav)
                    if generation.get("normalized_sha256") is None:
                        # A crash may occur between normalization and recording
                        # its checksum. Recreate privately and compare, retaining
                        # the original rather than trusting an unbound WAV.
                        with tempfile.TemporaryDirectory(prefix=".verify-normalized-", dir=directory) as stage:
                            expected = Path(stage) / wav.name
                            normalize_clip(raw, expected, sample_rate=config["render"]["sample_rate"],
                                           ffmpeg=config["render"]["ffmpeg"])
                            if checksum != file_hash(expected):
                                raise RenderBlocked("Candidate audio does not match the saved ElevenLabs generation")
                    elif checksum != generation["normalized_sha256"]:
                        raise RenderBlocked("Candidate audio changed after ElevenLabs generation")
                    generation["normalized_sha256"] = checksum
                    _save_elevenlabs_generation(generation_path, generation)
            else:
                # Orphans from interruption are retained; choose another raw name.
                if attempt == missing_accepted_attempt:
                    raw = directory / speech_take_filename(
                        request, attempt, role="regenerated-" + os.urandom(8).hex())
                elif audio_present(raw) and generation is None:
                    raw = directory / speech_take_filename(request, attempt, role="recovery-raw")
                    if audio_present(raw):  # interrupted there too
                        raw = directory / speech_take_filename(
                            request, attempt, role="recovery-raw-" + os.urandom(8).hex())
                if generation is None:
                    # A running take finishes its quality checks and cache
                    # publication. Cancellation only prevents starting a new one.
                    stop_if_requested()
                    # Attempt backlog reservation: acquired while the take
                    # lock is owned, before the retry claim and synthesis.
                    # A recovery assembly's generation recurses into child
                    # takes, so it reserves nothing here; its joined audio
                    # adopts a ticket at the ASR boundary after every child
                    # ticket is gone.
                    if "recovery" not in request:
                        attempt_ticket = begin_attempt_ticket(True)
                    if fresh_speech:
                        generation_ordinal = retry_budget.claim(
                            directory, request_hash, attempts,
                            episode=episode if adaptive else None,
                            episode_maximum=episode_maximum,
                            episode_reserve=episode_reserve)
                        if generation_ordinal is None:
                            break
                        # Reserve this take before discarding abandoned raw
                        # audio. Even an interruption before the engine writes
                        # anything must retain the cumulative ID and seed.
                        if attempt != missing_accepted_attempt:
                            write_json(result_path, {
                                "request_hash": request_hash, "request": request,
                                "attempt": attempt, "seed": seed, "validation_key": validation_key,
                                "report": {"passed": False, "reasons": ["generation_incomplete"],
                                           "retry_on_resume": True},
                                "engine_metadata": {}, "audio_file": None, "raw_file": raw.name,
                                "audio_sha256": None,
                            })
                        from .cleanup import discard_interrupted_raw
                        try:
                            discard_interrupted_raw(directory)
                        except (ValueError, OSError) as exc:
                            raise RenderBlocked(f"Could not remove interrupted raw speech: {exc}") from exc
                        if generation_ordinal == 1 and saved_attempts and missing_accepted_attempt is None:
                            notify(f"  Retrying failed speech with up to {attempts} new attempts; "
                                   "previous rejection reports retained.")
                    kind = "paragraph" if request.get("kind") == "paragraph_speech" else "speech"
                    current_attempt = generation_ordinal if fresh_speech else attempt
                    set_phase(notify, f"generating {kind}, attempt {current_attempt}/{attempts}", generated=True)
                    if purpose == "speech":
                        notify(f"  Generating {kind}, attempt {current_attempt}/{attempts}")
                    from .continuity import history_recovery
                    # How much chapter history this take hears after earlier
                    # takes failed because of it (history_plan: one precedence).
                    from .history_plan import for_request
                    echo_mode = for_request(directory, request_hash, text, request)[0] if purpose == "speech" else None
                    completing, completion_source = completion_source, None
                    with generation_activity(notify), history_recovery(echo_mode):
                        if direction_marker is not None:
                            direction_session.begin(attempt)
                            metadata = generate_direction(
                                text, direction_marker["proposal"]["replacement_direction"], raw, seed)
                            metadata = {**metadata, "direction_repair": deepcopy(direction_marker)}
                            from .direction_repair import confirm_metadata
                            confirm_metadata(request, metadata)
                        elif delivery is not None:
                            metadata = generate_plain(rewrite["tts_text"] if rewrite else text, raw, seed)
                            metadata = {**metadata, "delivery_recovery": deepcopy(delivery)}
                            if rewrite is not None:
                                metadata["speech_resolution"] = deepcopy(rewrite)
                        elif rewrite is not None:
                            metadata = generate_repaired(rewrite["tts_text"], raw, seed)
                            metadata = {**metadata, "speech_resolution": deepcopy(rewrite)}
                        elif completing is not None:
                            from .take_completion import complete
                            metadata = complete(completing, generate_tail, raw, seed, text=text,
                                                directory=directory, config=config)
                        elif generate_spelled is not None and purpose == "speech" and _plain_spelling_next(
                                directory, request_hash):
                            # Tagged takes kept misreading a chosen name: send it as
                            # written; the take is still judged against the reading.
                            from .spelling_recovery import marker as spelling_marker
                            notify("  A chosen name kept being misread with its phoneme tags; this take "
                                   "sends it as written and must still say the chosen reading.")
                            metadata = generate_spelled(raw, seed)
                            metadata = {**metadata, "spelling_recovery": spelling_marker(request)}
                        else:
                            metadata = generate(raw, seed)
                    from .continuity_codes import persist
                    metadata = persist(directory, raw, metadata)
                    if attempt_ticket is not None:
                        # The raw candidate is materialized untranscribed
                        # audio the moment generation returns, before any
                        # queued normalization starts.
                        attempt_ticket.materialize(regular_file(raw).stat().st_size)
                    if elevenlabs:
                        generation = {"version": 1, "request_hash": digest(request), "attempt": attempt,
                                      "seed": seed, "raw_file": raw.name,
                                      "raw_sha256": audio_hash(raw),
                                      "engine_metadata": metadata, "normalized_sha256": None}
                        _save_elevenlabs_generation(generation_path, generation)
                report_worker_activity(notify, "source", metadata.get("render_worker"))
                set_phase(notify, "normalizing speech")
                normalize_clip(raw, wav, sample_rate=config["render"]["sample_rate"],
                               ffmpeg=config["render"]["ffmpeg"])
                if "continuity_codes" in metadata:
                    marker = metadata["continuity_codes"]
                    if marker["raw_audio_sha256"] != audio_hash(raw):
                        raise ValueError("Continuity generated audio changed before normalization")
                    metadata = dict(metadata, continuity_codes=dict(
                        marker, accepted_audio_sha256=audio_hash(wav)))
                if generation is not None:
                    generation["normalized_sha256"] = audio_hash(wav)
                    _save_elevenlabs_generation(generation_path, generation)
                # Persist the actual synthesis input and its byte binding before
                # recognition can be interrupted. In particular, a pronunciation
                # rewrite must retain its reviewed spelling and audit when this
                # already-generated waveform is verified on the next run.
                if adaptive or fresh_speech or purpose == "speech":
                    write_json(result_path, {
                        "request_hash": request_hash, "request": request,
                        "attempt": attempt, "seed": seed, "validation_key": validation_key,
                        "report": {"passed": False, "reasons": ["generation_incomplete"],
                                   "retry_on_resume": True},
                        "engine_metadata": metadata, "audio_file": wav.name, "raw_file": raw.name,
                        "audio_sha256": audio_hash(wav),
                    })
                if attempt_ticket is not None:
                    attempt_ticket.materialize(regular_file(wav).stat().st_size)
            report_worker_activity(notify, "source", metadata.get("render_worker"))
            if fresh_speech and generation_ordinal is None:
                set_phase(notify, f"verifying saved take {attempt}")
            else:
                current_attempt = generation_ordinal if fresh_speech else attempt
                set_phase(notify, f"verifying speech, attempt {current_attempt}/{attempts}")
            report = validate_audio(wav, text, verifier, config["quality"], purpose=purpose, **performance_options)
            if purpose == "speech":
                # One long pause between words is shortened at assembly; the
                # words are verified in full before the take can be used.
                report = stall_recovery.recover(report, wav, text, verifier, config, request,
                                                performance=performance_options.get("performance"),
                                                notify=notify)
            if "direction_repair" in metadata:
                from .direction_repair import confirm_metadata
                confirm_metadata(request, metadata)
            if metadata.get("speech_resolution") is not None:
                from .recurring_resolution import confirm_rewritten_report
                report = confirm_rewritten_report(report, metadata["speech_resolution"])
            if "recovery" in request and metadata.get("recovery") is not None:
                from .recurring_resolution import confirm_recovery_report
                report = confirm_recovery_report(report, request, metadata, directory)
        except RenderBlocked:
            raise
        except (BacklogCancelled, BacklogClosed):
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            error = safe_error_text(exc, secrets=secrets)
            report = {"passed": False, "reasons": ["generation_or_verification_error"],
                      "error": error, "error_type": type(exc).__name__}
            from .gemini_voice_design import GeminiVoiceError
            from .elevenlabs_voice_design import ElevenLabsVoiceError
            if isinstance(exc, (GeminiVoiceError, ElevenLabsVoiceError)):
                report["provider_error"] = error
            if getattr(exc, "retryable", True) is False:
                report["retryable"] = False
            if getattr(exc, "account_refused", False):
                # Credit or a key can be put right between runs, so a resumed request asks again.
                report["account_refused"] = report["retry_on_resume"] = True
            if getattr(exc, "transport_error", False):
                # A new invocation may have repaired credentials/connectivity.
                # Permanent HTTP errors still stop immediately within this run.
                report["retry_on_resume"] = True
        finally:
            # Primary ASR returned or the take exited earlier: release the
            # attempt slot and its bytes before any review, planner, or
            # recursive child work, even when the wave file stays on disk.
            if attempt_ticket is not None:
                attempt_ticket.release()
        if completing is not None and report.get("retryable") is False:
            # Finishing a stopped take is an extra; a request the worker refuses
            # for it must not stop the passage, whose ordinary takes still follow.
            report = {key: value for key, value in report.items() if key != "retryable"}
            notify("  Finishing the stopped take failed; continuing with ordinary takes.")
        if purpose == "speech" and report.get("passed") is not True and "history_echo" not in report:
            from .history_echo import attempt_evidence
            echo = attempt_evidence(report, metadata, text)
            if echo is not None:
                report = {**report, "history_echo": echo}
        if audio_present(wav):
            report = _heard_variant_check(report, config, verifier, request_hash, wav, purpose, notify)
            if "history_echo" not in report:
                report = _skipped_word_check(report, verifier, request_hash, wav, directory, purpose, notify, metadata)
        if purpose == "speech" and report.get("passed") is True and audio_present(wav):
            # Whatever made it pass (ordinary checks, a learned spelling, a
            # skipped word), one gate decides whether it may be used.
            from .acceptance_gate import refusal, refused_report
            why = refusal({"report": report, "request": request, "engine_metadata": metadata,
                           "audio_sha256": audio_hash(wav)}, directory)
            if why is not None:
                notify(f"  Take {attempt} is not used: {why}.")
                report = refused_report(report, why)
        if (purpose == "speech" and report.get("passed") is not True
                and (metadata or {}).get("finish_reason") == "silence"):
            # A take that went silent before ending and did not pass is a
            # truncation (split recovery), never a best-effort candidate.
            report = {**report, "generation_stopped": "silence"}
        record = {
            "request_hash": digest(request), "request": request, "attempt": attempt, "seed": seed,
            "validation_key": validation_key, "report": report, "engine_metadata": metadata,
            "audio_file": wav.name if audio_present(wav) else None,
            "raw_file": raw.name if audio_present(raw) else None,
            "audio_sha256": audio_hash(wav) if audio_present(wav) else None,
        }
        if policy_recheck is not None:
            record["policy_recheck"] = policy_recheck
        write_json(result_path, record)
        if record["audio_file"] is not None:
            # Kept takes (speech, voice designs, murmur lanes) live as exact FLAC copies;
            # the record still names the WAV.
            store_quietly(wav, expected_sha256=record["audio_sha256"])
        if (record["audio_file"] is not None and record["raw_file"] is not None
                and not config["render"].get("keep_intermediate_audio", False)
                and not (generation_path.exists() or generation_path.is_symlink())):
            # The engine's float output is read only to make the normalized take, now recorded
            # with its checksum; resumes, rechecks, recoveries and choosers all read the take.
            # (A hosted ElevenLabs generation record binds its raw download, which stays.)
            from .cleanup import drop_raw
            drop_raw(directory, record, notify=notify)
        last_report = report
        if report.get("passed") is True:
            chosen = chosen_meanwhile()
            if chosen is not None:
                return chosen
            write_json(accepted_path, record)
            judgment = report.get("text_judge", {})
            if judgment.get("decision") == "equivalent":
                notify("  JEV accepted the transcript as plausible recognition of the requested speech.")
            elif report.get("text_confirmation_method") in {"phonetic_primary", "phonetic_secondary"}:
                covered = any(check.get("passed") is True
                              and check.get("transcript") == report.get("verified_transcript")
                              for check in report.get("speech_coverage", []))
                if covered:
                    notify("  Three pronunciation reviews resolved the spelling differences; full word coverage passed.")
                elif purpose == "reference":
                    notify("  Three sound reviews approved the reference transcription; local coverage was not established.")
                else:
                    notify("  Three pronunciation reviews resolved the spelling differences.")
            return finish(wav, record)
        stop_if_requested()
        if pending_confirmation(report):
            stop_for_confirmation(report)
        if report.get("retryable") is False:
            refused = ProviderAccountRefused if report.get("account_refused") is True else RenderBlocked
            raise refused(report["provider_error"] if "provider_error" in report else report["error"])
        if policy_recheck is not None:
            # Rejected again: it was reported and recovered from when it was
            # first rejected, so it starts no recovery decision now.
            notify(f"  Saved take {attempt} is still rejected under current verification.")
            continue
        detail = _verification_failure_detail(report)
        suffix = f" ({detail})" if detail else ""
        if fresh_speech:
            label = (f"Saved take {attempt}" if generation_ordinal is None
                     else f"Attempt {generation_ordinal}/{attempts}")
            if generation_ordinal is not None and attempt != generation_ordinal:
                label += f" (saved take {attempt})"
        else:
            label = f"Attempt {attempt}/{attempts}"
        notify(f"  {label} rejected: {', '.join(report.get('reasons', []))}{suffix}")
        if purpose == "speech" and record.get("audio_file") is not None:
            # A run shell lists every rejected take for a person to review (a
            # generation error made no audio, so there is no take to hear).
            from .progress import report_rejected_take
            report_rejected_take(notify, {"request_hash": record["request_hash"], "attempt": attempt,
                                          "reasons": list(report.get("reasons", [])), "detail": detail},
                                 lambda: _take_review(directory, config, verifier, record["request_hash"]))
        stop_if_requested()
        if purpose == "speech" and isinstance(report.get("history_echo"), dict):
            from .history_echo import applied_mode
            from .history_plan import for_request
            following, how = for_request(directory, request_hash, text, request)
            if following is not None and following != applied_mode(record):
                # The prompt caused the echo; another seed of it would too.
                # The next rung gets a real attempt before any other recovery.
                notify("  History echo: the take repeated an earlier line of this chapter's history; "
                       f"the next attempt hears {how}.")
                used = generation_ordinal if generation_ordinal is not None else attempt
                if used >= attempts and attempts < echo_cap:
                    attempts += 1
                continue
        if completions_left and record.get("audio_file") is not None and policy_recheck is None:
            from .take_completion import completable, completion_point, got_further
            point = completion_point(report, text) if completable(metadata) else None
            if point is not None and got_further(metadata, point) and generate_tail.supports(point["start"]):
                completions_left -= 1
                completion_source = {"attempt": attempt, "wav": wav, "metadata": metadata, "point": point}
                if resolution_session is not None:
                    # It still counts toward repeated truncation (split recovery).
                    resolution_session.records[record["attempt"]] = record
                notify(f"  Take {attempt} said the first {point['heard_words']} words and stopped; the next "
                       f"attempt keeps them and generates only the last {point['missing_words']} after them.")
                used = generation_ordinal if generation_ordinal is not None else attempt
                if used >= attempts:
                    attempts += 1  # finishing this take does not cost the passage a fresh one
                continue
        resolved = resolve_failure(record)
        if resolved is not None:
            return resolved
        if (adaptive and report.get("reasons") == ["generation_or_verification_error"]
                and generation_ordinal is not None and generation_ordinal >= config["render"]["max_attempts"]):
            break  # Transport/generator errors are not pronunciation experiments.
    if fresh_speech:
        used = retry_budget.started(directory, request_hash)
        total_used = retry_budget.episode_started(episode) if adaptive else used
        recoverable = SPLIT_RECOVERABLE
        reasons = (last_report or {}).get("reasons", [])
        if (adaptive and fallback_parts and reasons
                and all(reason in recoverable for reason in reasons)):
            last_report = dict(last_report, resolution_action="split")
            notify(f"  Whole-speech strategy stopped after {used} new takes; switching to shorter parts "
                   f"with {max(0, episode_maximum - total_used)} of {episode_maximum} generation starts remaining.")
        if used:
            shared = (f" The shared speech recovery allowance used {total_used}/{episode_maximum} starts."
                      if adaptive and total_used != used else "")
            failure = f"Speech verification failed after {used} attempts in this run.{shared} Inspect {directory}"
        elif adaptive:
            failure = (f"No new take was generated: the shared speech recovery allowance has used "
                       f"{total_used}/{episode_maximum} starts"
                       + (f" and reserves {episode_reserve} for remaining parts" if episode_reserve else "")
                       + f". Saved parts are retained. Inspect {directory}")
        else:
            failure = f"The speech generation allowance for this run is already spent. Inspect {directory}"
    else:
        failure = f"Speech verification failed after {attempts} attempts. Inspect {directory}"
    error = (last_report or {}).get("provider_error") or (last_report or {}).get("error")
    if error:
        failure += "\nLast error: " + safe_error_text(error, secrets=secrets)
    elif purpose == "reference" and (last_report or {}).get("reasons"):
        failure += "\nLast take rejected: " + ", ".join(last_report["reasons"])
    raise SpeechVerificationFailed(failure, request=request, report=last_report or {})


DERIVED_VOICE_VERSION = 2  # 2: the accent cue and every part of the change are separate tags


def derived_direction(derived_from, instruction=None, accent=None):
    """The synthesis direction that turns the base voice into its changed self, in the line-direction form.

    The change is the analysis's instruction or a person's edited one (the cast
    menu's ``e``). Like every rendered line (``performance_compiler.direction_tags``),
    the voice's accent cue goes first and each part of the change is its own
    tag: ``[thick Scottish accent][older][rougher][slower]``. Sentences are
    parts too, so a change written as a description ("Male, light and bright.
    Quick and eager.") never becomes one long bracket.
    """
    # Storytelling wording, never a minor's age: also the better acting direction.
    raw = instruction if isinstance(instruction, str) and instruction.strip() else derived_from["instruction"]
    text = safe_voice_description(re.sub(r"[\[<]", "(", re.sub(r"[\]>]", ")", raw)))
    text = re.sub(r"\s*[.!?]+(?:\s+|$)", ", ", " ".join(text.split())).strip(" ,;")
    text = ", ".join(part.strip() for part in re.split(r"[,;]", text) if part.strip())[:240].rstrip(" ,")
    cue = " ".join(str(accent or "").split())
    return f"{cue}; {text}" if cue else text


def line_cues(bundle, config, *, store=None):
    """What opens every rendered line of each voice: its accent cue and, for a derived voice, its change.

    Drama 3 does not reliably carry a style from a reference recording alone
    (the accent cue opens every line for that reason), so a clone's change
    ("growly, deep, raspy") would otherwise reach only the sample it was cloned
    from. It goes after the accent cue as separate tags
    (``[Texan accent][growly][deep][raspy]``), then the line's own direction.
    The change is the one the voice's accepted clone was made with, else the
    analysis's or a person's (``voice_clones``).
    """
    from .speech_traits import accent_cues
    from .voice_clones import cast_voices
    cues = dict(accent_cues(bundle, config, store=store))
    profiles = {profile["id"]: profile for profile in cast_voices(bundle, config)}

    def change_of(voice_id):
        derived = profiles.get(voice_id, {}).get("derived_from")
        if not isinstance(derived, dict):
            return None
        selected = store.load(voice_id) if store is not None else None
        made = ((selected or {}).get("creation") or {}).get("derived_from")
        return derived, made.get("instruction") if isinstance(made, dict) else None
    for voice_id in profiles:
        # A voice using a derived voice's recording (cast d) speaks with its change too, after its own accent.
        source = voice_id if voice_id in profiles and isinstance(profiles[voice_id].get("derived_from"), dict) else (
            store.canonical_id(voice_id) if store is not None else voice_id)
        found = change_of(source)
        if found is not None:
            cues[voice_id] = derived_direction(found[0], found[1], cues.get(voice_id))
    return {voice_id: cue for voice_id, cue in cues.items() if cue}


def derive_voice_take(engine, verifier, config, base, profile, text, directory, *, series_id, voice_id,
                      notify=print, resume_attempt=None, nonce=None, instruction=None, accent=None,
                      pitch=None):
    """Clone a changed voice from ``base``'s reference recording.

    The engine speaks ``text`` in the base voice with the voice's accent cue and
    the change as separate tags (``derived_direction``), the form every
    rendered line uses, and the take passes the same reference verification as
    any designed voice. Drama 3 takes pitch from the recording, not the tags,
    so a voice with a pitch (``pitch`` = a person's choice, 0 for none, else
    ``derived_from.pitch``) is cloned from the base recording transformed that
    many semitones away (``pitch_shift.shifted_reference``: pitch, a third as
    much formant shift, flatter intonation when lowered). Returns (wav, accepted,
    request, metadata) for publication.
    """
    from .pitch_shift import METHOD as PITCH_METHOD, pitch_words, shifted_reference, valid_pitch
    from .reference_parts import recording_sha256
    derived = profile["derived_from"]
    direction = derived_direction(derived, instruction, accent)
    semitones = pitch if pitch is not None else derived.get("pitch")
    semitones = semitones if valid_pitch(semitones) else None
    request = {"kind": "derive_voice", "version": DERIVED_VOICE_VERSION, "engine": engine.identity,
               "series_id": series_id, "voice_id": voice_id, "profile": profile, "text": text,
               "base": {"voice_id": base["voice_id"], "reference_sha256": recording_sha256(base)},
               "direction": direction, "base_seed": config["render"]["seed"]}
    if semitones is not None:
        request.update(pitch=semitones, pitch_method=PITCH_METHOD)
    if nonce is not None:
        request["nonce"] = nonce
    source = base if semitones is None else shifted_reference(
        base, semitones, Path(directory) / "pitch-shifted-references", config["render"]["ffmpeg"])
    directory = Path(directory) / digest(request)

    def generate(path, seed):
        return {**engine.synthesize(text, source, path, seed=seed, direction=direction),
                "description_applied": True}

    shift = f" ({pitch_words(semitones)})" if semitones is not None else ""
    notify(f"Cloning {voice_id} from {base['voice_id']}{shift}: {direction}")
    wav, accepted = verified_take(text, generate, directory, request, verifier, config,
                                  notify=notify, purpose="reference", resume_attempt=resume_attempt)
    reference_text = text  # the script, never the recognizer's words
    metadata = {
        **accepted.get("engine_metadata", {}),
        "method": "derived_clone", "description_applied": True,
        "derived_from": {"voice_id": base["voice_id"], "reference_sha256": recording_sha256(base),
                         "kind": derived["kind"], "direction": direction,
                         # The change as written (the cast menu's ``e`` starts from it).
                         "instruction": instruction if isinstance(instruction, str) and instruction.strip()
                         else derived["instruction"],
                         # The shift it was cloned with; a person's 0 (unshifted) is kept as a choice.
                         **({"pitch": semitones or 0} if semitones is not None or pitch == 0 else {}),
                         **({"pitch_method": PITCH_METHOD} if semitones is not None else {})},
        "requested_description": profile["description"], "requested_reference_text": text,
        "reference_text": reference_text, "engine": engine.identity,
        "note": "Cloned from the base voice's reference" + (f" shifted {pitch_words(semitones)}" if semitones else "")
                + " with the change as its direction; listening determines suitability.",
        "seed": accepted["seed"], "request_hash": accepted["request_hash"],
        "verifier": deepcopy(verifier.identity), "quality": deepcopy(config["quality"]),
        "validation_key": make_validation_key(reference_text, verifier, config["quality"], purpose="reference"),
    }
    return wav, accepted, request, metadata


def voice_owner(bundle, voice_id, *, with_id=True):
    """Who a voice is for, for log lines: "Mara (voice_id)", or the bare ID when the cast does not say.

    ``with_id`` False leaves the ID out where a person reads the name on its own."""
    cast = bundle.get("cast") if isinstance(bundle, dict) else None
    if not isinstance(cast, dict):
        return voice_id
    characters = {row.get("id"): row.get("name") for row in cast.get("characters", []) if isinstance(row, dict)}
    names = [row.get("name") for row in cast.get("characters", [])
             if isinstance(row, dict) and row.get("voice_id") == voice_id and row.get("name")]
    if not names:
        names = list(dict.fromkeys(
            characters[role["character_id"]] + (" (narration)" if role.get("kind") == "narration" else "")
            for role in cast.get("roles", []) if isinstance(role, dict) and role.get("voice_id") == voice_id
            and characters.get(role.get("character_id"))))
    if not names and any(isinstance(role, dict) and role.get("voice_id") == voice_id and role.get("kind") == "narration"
                         for role in cast.get("roles", [])):
        names = ["Narrator"]
    return (f"{', '.join(names)} ({voice_id})" if with_id else ", ".join(names)) if names else voice_id


def ensure_voice(store, voice_id, profile, engine, verifier, config, work, *, notify=print,
                 designer=None, bundle=None):
    import sys
    import uuid

    owner = voice_owner(bundle, voice_id)
    if owner != voice_id:
        # Every line about this voice (attempts and verification included) says whose it is.
        outer = notify
        notify = lambda message: outer(f"{owner}: {message}")
    store.persist_aliases()
    requested_id = voice_id
    voice_id = store.canonical_id(voice_id)
    profile = dict(profile, id=voice_id)
    binding_identity = getattr(engine, "voice_binding_identity", engine.identity)
    existing = store.load(voice_id)
    candidate_root = Path(work) / "voice-candidates"
    source_fingerprint = (bundle or {}).get("manifest", {}).get("source_fingerprint")

    def saved_request(directory):
        path = directory / "voice-request.json"
        from_attempt = not path.exists() and not path.is_symlink()
        if from_attempt:
            path = directory / "accepted.json"
            if not path.exists() and not path.is_symlink():
                from .take_selection import attempt_paths
                path = next((first for _, first in attempt_paths(directory)), path)
        if (candidate_root.is_symlink() or directory.is_symlink() or path.is_symlink()
                or not path.is_file() or path.stat().st_size > 4 * 1024 * 1024):
            raise ValueError("Automatic voice recovery requires a bounded original request")
        request = read_json(path)
        if from_attempt:
            request = request.get("request") if isinstance(request, dict) else None
        if (not isinstance(request, dict) or digest(request) != directory.name
                or request.get("kind") != "create_voice"
                or not isinstance(request.get("designer"), dict)
                or request["designer"].get("engine") != "gemini_voice_design"
                or not isinstance(request["designer"].get("model"), str)):
            raise ValueError("Automatic Gemini voice request integrity check failed")
        return request

    def release_remote(source, directory, request, *, preserve_error=False):
        release = getattr(source, "release_voice", None)
        if not callable(release):
            return True
        marker_path = directory / "gemini-cleanup-pending.json"
        was_cleaned = (directory / "gemini-voice-cleanup.json").exists()
        try:
            from .gemini_voice_design import _read_state
            fingerprint = digest({"designer": request["designer"], "description": request["prompt"]})
            for name in ("gemini-voice.json", "gemini-voice-pending.json"):
                path = directory / name
                if path.exists() or path.is_symlink():
                    _read_state(path, fingerprint)
            released = release(directory)
            if marker_path.is_symlink():
                raise ValueError("Gemini cleanup retry marker must not be a symlink")
            marker_path.unlink(missing_ok=True)
        except (Exception, KeyboardInterrupt) as exc:
            detail = safe_error_text(exc, secrets=configured_secrets(config))
            try:
                if (directory.is_symlink() or not directory.is_dir()
                        or marker_path.is_symlink() or digest(request) != directory.name):
                    raise ValueError("Cannot safely save the Gemini cleanup retry marker")
                marker = {"format": "audiobook-gemini-cleanup-pending", "version": 1,
                          "request_hash": directory.name, "series_id": request["series_id"],
                          "voice_id": request["voice_id"]}
                write_json(marker_path, dict(marker, sha256=digest(marker)))
            except (OSError, ValueError, KeyError) as marker_error:
                detail += "\nCleanup retry could not be saved: " + safe_error_text(
                    marker_error, secrets=configured_secrets(config))
            notify("Warning: Gemini remote voice cleanup failed. Saved local recordings remain available. "
                   f"Rerun the same command to retry cleanup; inspect {directory}.\n{detail}")
            if isinstance(exc, KeyboardInterrupt) and not preserve_error:
                raise
            return False
        if released and not was_cleaned:
            notify("Removed temporary Gemini voice(s): " + ", ".join(released)
                   + ". Saved recordings remain available locally.")
        return True

    cleanup_pending = False
    cleanup_directories = set(path.parent for path in candidate_root.glob("*/gemini-cleanup-pending.json"))
    for state_name in ("gemini-voice.json", "gemini-voice-pending.json"):
        cleanup_directories.update(path.parent for path in candidate_root.glob("*/" + state_name)
                                   if not (path.parent / "gemini-voice-cleanup.json").exists())
    for directory in sorted(cleanup_directories):
        marker_path = directory / "gemini-cleanup-pending.json"
        cleanup_designer = None
        close_cleanup_designer = False
        try:
            request = saved_request(directory)
            if (source_fingerprint and request.get("source_fingerprint")
                    and request["source_fingerprint"] != source_fingerprint):
                continue
            if (request.get("series_id") != store.series_id
                    or not isinstance(request.get("voice_id"), str)
                    or store.canonical_id(request["voice_id"]) != voice_id):
                continue
            if marker_path.exists() or marker_path.is_symlink():
                if (marker_path.is_symlink() or not marker_path.is_file()
                        or marker_path.stat().st_size > 8192):
                    raise ValueError("Invalid automatic Gemini cleanup retry marker")
                marker = read_json(marker_path)
                if not isinstance(marker, dict) or set(marker) != {
                        "format", "version", "request_hash", "series_id", "voice_id", "sha256"}:
                    raise ValueError("Invalid automatic Gemini cleanup retry marker")
                payload = {key: value for key, value in marker.items() if key != "sha256"}
                if (marker["format"] != "audiobook-gemini-cleanup-pending" or type(marker["version"]) is not int
                        or marker["version"] != 1 or marker["sha256"] != digest(payload)
                        or marker["request_hash"] != directory.name
                        or request.get("series_id") != marker["series_id"]
                        or request.get("voice_id") != marker["voice_id"]):
                    raise ValueError("Automatic Gemini cleanup retry identity changed")
            if (designer is not None and designer_identity(designer).get("engine") == "gemini_voice_design"
                    and designer_identity(designer).get("model") == request["designer"].get("model")):
                cleanup_designer = designer
            else:
                from .config import select_voice_designer
                from .voice_design import create_designer
                settings = (resolve_voice_design(config)
                            if config.get("voice_design", {}).get("type") == "gemini"
                            else select_voice_designer(config, "gemini")["voice_design"])
                settings["model"] = request["designer"]["model"]
                cleanup_designer = create_designer(settings)
                close_cleanup_designer = True
            if not callable(getattr(cleanup_designer, "release_voice", None)):
                raise ValueError("Configured Gemini designer does not support remote voice cleanup")
            cleanup_pending = not release_remote(cleanup_designer, directory, request) or cleanup_pending
        except (ValueError, RuntimeError, OSError) as exc:
            cleanup_pending = True
            notify(f"Warning: Could not retry automatic Gemini cleanup at {directory}: "
                   + safe_error_text(exc, secrets=configured_secrets(config)))
        finally:
            if close_cleanup_designer:
                close = getattr(cleanup_designer, "close", None)
                if callable(close):
                    close()
    if existing is not None:
        from .recorded_voices import fits_engine
        if not fits_engine(existing["created_with"], binding_identity):
            raise RenderBlocked("Existing voice was created for a different model; use an explicit compatible binding")
        cloned = existing.get("creation", {}).get("derived_from")
        if isinstance(cloned, dict):
            base = store.load(cloned.get("voice_id"))
            from .reference_parts import same_recording
            if base is not None and not same_recording(base, cloned.get("reference_sha256")):
                # References are never implicitly replaced; say how to re-clone.
                notify(f"Note: {voice_id} was cloned from an earlier recording of {cloned['voice_id']}. "
                       f"Regenerate {voice_id} in the casting menu (G) to clone it from the current one.")
        return existing
    if cleanup_pending:
        raise RenderBlocked(
            "Gemini voice cleanup is still pending; rerun to finish cleanup before creating another "
            "reference. The cleanup warning above carries the provider error; fix its cause before "
            "rerunning. After confirming in Google AI Studio that the pending voice does not exist, "
            "removing its gemini-voice-pending.json clears the state.")
    regeneration = store.regeneration_status(voice_id)
    if regeneration is not None:
        raise RenderBlocked(
            f"Voice {voice_id} regeneration is {regeneration['state']}; no active reference. "
            "Generate it again in cast (G) before rendering."
        )
    draft = store.directory / "casting-drafts" / (digest(voice_id)[:24] + ".json")
    if store.list_candidates(voice_id) or draft.exists() or draft.is_symlink():
        raise RenderBlocked(
            f"Voice {voice_id} has casting edits or saved audition candidates. "
            "Run the cast command to prepare its selected sample before rendering."
        )
    if isinstance(profile.get("derived_from"), dict):
        # A changed voice is cloned from its base voice, never designed afresh.
        base_id = profile["derived_from"]["voice_id"]
        base = store.load(base_id)
        if base is None and bundle is not None:
            base_profile = next((voice for voice in bundle["cast"]["voices"] if voice["id"] == base_id), None)
            if base_profile is not None:
                base = ensure_voice(store, base_id, base_profile, engine, verifier, config, work,
                                    notify=notify, designer=designer, bundle=bundle)
        if base is None:
            raise RenderBlocked(f"Voice {voice_id} is derived from {base_id}, which has no reference yet; "
                                "cast it first.")
        text = config["voices"]["reference_text"]
        if bundle is not None:
            from .samples import MissingSampleScript, select_sample
            for sample_voice in (requested_id, base_id):
                # The same person: the main voice's script serves when the clone has none.
                try:
                    text = select_sample(bundle, sample_voice, canonical_id=store.canonical_id,
                                         fallback_text=text)["reference_text"]
                    break
                except MissingSampleScript:
                    continue
        from .samples import as_spoken
        text = as_spoken(bundle, text)  # a say-as word is spoken (and kept) as its chosen spelling
        accent = None
        if bundle is not None:
            try:
                from .speech_traits import accent_cues
                accent = accent_cues(bundle, config, store=store).get(requested_id)
            except (ValueError, OSError):
                accent = None
        wav, accepted, _request, metadata = derive_voice_take(
            engine, verifier, config, base, profile, text, candidate_root, series_id=store.series_id,
            voice_id=voice_id, notify=notify, accent=accent)
        return store.publish(voice_id, profile, wav, metadata["reference_text"], binding_identity,
                             accepted["report"], metadata, level=True)
    owned_designer = None
    try:
        settings = resolve_voice_design(config)
        if designer is None and settings["type"] != "engine":
            from .voice_design import create_designer
            owned_designer = designer = create_designer(deepcopy(settings), config, notify=notify)
        try:
            source = require_designer(engine, designer)
        except ValueError as exc:
            raise RenderBlocked(str(exc)) from exc
        text = config["voices"]["reference_text"]
        sample_source = None
        if bundle is not None:
            from .samples import select_sample
            sample = select_sample(
                bundle, requested_id, canonical_id=store.canonical_id, fallback_text=text)
            text = sample["reference_text"]
            sample_source = sample["source"]
        from .samples import as_spoken, scripts_as_spoken
        text = as_spoken(bundle, text)  # a say-as word is spoken (and kept) as its chosen spelling
        prompt = default_voice_prompt(profile)
        from . import accent_readiness
        accent_readiness.require(bundle, config, [requested_id], error=RenderBlocked)
        if isinstance(bundle, dict) and {"directory", "cast", "source"} <= set(bundle):
            # Designed with the accent its lines will be cued with, so the recording and the cue agree.
            from .speech_traits import accent_cues, with_accent
            prompt = with_accent(prompt, accent_cues(bundle, config, store=store).get(requested_id, ""),
                                 strong=wants_strong_accent(designer_identity(source)))
        prompt = designer_prompt(prompt, designer_identity(source))
        request = {"kind": "create_voice", "engine": engine.identity, "designer": designer_identity(source),
                   "series_id": store.series_id, "voice_id": voice_id, "profile": profile,
                   "prompt": prompt, "text": text, "base_seed": config["render"]["seed"]}
        if sample_source is not None:
            request["sample_source"] = sample_source
        from . import reference_clips
        extra_scripts = reference_clips.plan_scripts(config, request["designer"], bundle, voice_id,
                                                     store.canonical_id, sample_source)
        if extra_scripts:
            # More clips of the same hosted voice, each kept as its own file (reference_clips).
            request["reference_clips"] = scripts_as_spoken(bundle, extra_scripts)
        notify(f"Creating persistent reference voice {voice_id}")
        make_room_for_designer(source, engine)
        gemini = request["designer"].get("engine") == "gemini_voice_design"
        if gemini and source_fingerprint:
            request["source_fingerprint"] = source_fingerprint
        directory = candidate_root / digest(request)
        original_request = deepcopy(request)
        if gemini:
            matches = []
            for path in sorted(candidate_root.glob("*/voice-request.json")):
                previous = saved_request(path.parent)
                if {key: value for key, value in previous.items() if key != "nonce"} == original_request:
                    matches.append((path.stat().st_mtime_ns, path.parent.name, path.parent, previous))
            if matches:
                _, _, directory, request = max(matches, key=lambda item: item[:2])
            elif source_fingerprint:
                # Older automatic requests predate per-book fingerprints. Preserve
                # their accepted recording in the explicitly chosen work directory.
                legacy = {key: value for key, value in request.items() if key != "source_fingerprint"}
                legacy_directory = candidate_root / digest(legacy)
                if legacy_directory.exists() and saved_request(legacy_directory) == legacy:
                    request, directory = legacy, legacy_directory

        class FreshGeminiVoiceRequired(RenderBlocked):
            pass

        for generation_round in range(2):
            if gemini:
                if candidate_root.is_symlink() or directory.is_symlink():
                    raise RenderBlocked("Automatic Gemini voice candidates must not use symlinks")
                directory.mkdir(parents=True, exist_ok=True)
                request_path = directory / "voice-request.json"
                if request_path.exists() or request_path.is_symlink():
                    if saved_request(directory) != request:
                        raise RenderBlocked("Automatic Gemini voice request changed")
                else:
                    write_json(request_path, request)
            cleanup_path = directory / "gemini-voice-cleanup.json"
            cleaned = gemini and (cleanup_path.exists() or cleanup_path.is_symlink())
            if cleaned:
                from .gemini_voice_design import _read_state
                cleanup = _read_state(cleanup_path, digest({
                    "designer": request["designer"], "description": request["prompt"]}))
                if cleanup.get("remote_deleted") is not True:
                    raise RenderBlocked("Invalid Gemini voice cleanup record")

            def generate(path, seed):
                if cleaned:
                    raise FreshGeminiVoiceRequired("The previous temporary Gemini voice was removed")
                return design_voice(source, prompt, text, path, seed=seed)

            try:
                wav, accepted = verified_take(
                    text, generate, directory, request, verifier, config,
                    notify=notify, purpose="reference")
                if accepted.get("engine_metadata", {}).get("description_applied") is not True:
                    if cleaned:
                        raise FreshGeminiVoiceRequired(
                            "Interrupted reference audio has no saved voice-description binding")
                    raise RenderBlocked("Saved generation has no evidence that the voice description was applied")
                clips, recording = [], [{"audio": wav, "text": text}]
                if request.get("reference_clips"):
                    try:
                        recording, accepted, clips = reference_clips.add_clips(
                            wav, accepted, request["reference_clips"], designer=source, prompt=prompt,
                            directory=directory, request=request, verifier=verifier, config=config,
                            label=voice_id, notify=notify)
                    except reference_clips.FreshVoiceRequired as exc:
                        raise FreshGeminiVoiceRequired(str(exc)) from exc
                reference_text = " ".join(clip["text"] for clip in recording)  # every clip's script, for the key
                return store.publish(voice_id, profile, recording, None, binding_identity,
                                     accepted["report"], {
                                 **accepted.get("engine_metadata", {}),
                                 **reference_clips.creation_metadata(clips),
                                 "description_applied": True, "designer": designer_identity(source),
                                 "engine": engine.identity,
                                 "requested_description": prompt,
                                 "requested_reference_text": text,
                                 **({"reference_text": reference_text} if len(recording) == 1 else {}),
                                 **({"sample_source": sample_source} if sample_source is not None else {}),
                                 "verifier": verifier.identity, "quality": config["quality"],
                                 "validation_key": make_validation_key(
                                     reference_text, verifier, config["quality"], purpose="reference"),
                             }, level=True)
            except (FreshGeminiVoiceRequired, SpeechVerificationFailed):
                if not cleaned or generation_round:
                    raise
                notify("The saved reference needs a new take and its temporary Gemini voice was removed; "
                       "creating a fresh voice sample.")
            finally:
                if gemini:
                    release_remote(source, directory, request, preserve_error=sys.exc_info()[0] is not None)
            request = dict(original_request, nonce=uuid.uuid4().hex)
            directory = candidate_root / digest(request)
    finally:
        close = getattr(owned_designer, "close", None)
        if callable(close):
            close()


def import_voice(bundle, voice_id, audio, transcript, config, engine, verifier, *, verification=None):
    """Save a supplied recording as a voice's reference after verifying it.

    ``audio`` is one recording read with ``transcript``, or (``transcript``
    None) another book's voice's clips ``[{"audio", "text"}]``, each
    normalized and kept as its own file. ``verification`` is the source voice's
    saved report when the recording is another book's voice: its clips, whose
    words were verified when they were made, pass the acoustic gates; an older
    joined reference too (``reference_clips.recheck``).
    """
    from .book_context import resolve_book_config, voice_store
    config = resolve_book_config(bundle, config)
    expected_series = bundle["manifest"].get("provenance", {}).get("series", {}).get("series_id")
    if expected_series and expected_series != config["voices"]["series_id"]:
        raise ValueError("Configured voices.series_id must match the analyzer's series ID")
    profiles = {voice["id"]: voice for voice in bundle["cast"]["voices"]}
    if voice_id not in profiles:
        raise ValueError("Voice ID is not in the bundle cast")
    clips = list(audio) if isinstance(audio, (list, tuple)) else [{"audio": audio, "text": transcript}]
    if any(not isinstance(clip.get("text"), str) or not clip["text"].strip() for clip in clips):
        raise ValueError("A reference recording needs its exact transcript")
    store = voice_store(bundle, config)
    lock = store.lock()
    try:
        from ..voice_profile_guard import require_valid_profiles
        require_valid_profiles(bundle["directory"])
        store.persist_aliases()
        requested_id = voice_id
        voice_id = store.canonical_id(voice_id)
        profile = dict(profiles.get(voice_id, profiles[requested_id]), id=voice_id)
        existing = store.load(voice_id)
        if existing is not None and not existing.get("inherited"):
            raise ValueError("Voice already exists; immutable bindings cannot be replaced by import")
        with tempfile.TemporaryDirectory(prefix=".import-", dir=store.directory) as temp:
            from .stored_audio import materialize
            recording = []
            for number, clip in enumerate(clips, 1):
                wav = Path(temp) / descriptive_audio_filename(
                    "import-normalized-reference" + (f"-clip-{number}" if len(clips) > 1 else ""), voice_id,
                    Path(clip["audio"]).stem, suffix=".wav")
                with materialize(clip["audio"]) as source:  # another book's clip may be kept as FLAC
                    normalize_clip(source, wav, sample_rate=config["render"]["sample_rate"],
                                   ffmpeg=config["render"]["ffmpeg"])
                recording.append({"audio": wav, "text": clip["text"]})  # its words, never the recognizer's
            from .reference_clips import recheck, recheck_voice
            if len(recording) == 1:
                report = recheck(recording[0]["audio"], recording[0]["text"], verification, verifier,
                                 config["quality"])
            else:
                report = recheck_voice({"clips": [{"reference_audio": str(clip["audio"]), "reference_text": clip["text"],
                                                   "reference_sha256": None} for clip in recording]},
                                       verifier, config["quality"], verification=verification or {})
            if not report["passed"]:
                raise RenderBlocked("Reference recording failed verification: " + ", ".join(report["reasons"]))
            text = " ".join(clip["text"] for clip in recording)
            identity = engine.identity
            binding_identity = getattr(engine, "voice_binding_identity", identity)
            return store.publish(voice_id, profile, recording, None, binding_identity, report,
                                 {"method": "supplied_reference", "description_applied": False,
                                  "engine": identity, "requested_reference_text": recording[0]["text"],
                                  **({"reference_text": text} if len(recording) == 1 else {}),
                                  "verifier": verifier.identity, "quality": config["quality"]}, level=True)
    finally:
        lock.rmdir()


def _publish(stage, destination, **kwargs):
    """Install a finished book, preserving the previous output until it is ready."""
    from .publication import publish
    try:
        publish(stage, destination, **kwargs)
    except ValueError as exc:
        raise RenderBlocked(str(exc)) from exc


def _reuse_inputs(chunk):
    """What decides whether a chunk's saved audio is still this chunk's: words, voice, direction, controls."""
    import json
    from .performance_compiler import performance_kwargs
    from .speech_identity import _direction
    voice = chunk["segment"].get("voice_id")
    return (chunk.get("spoken_text"), voice, _direction(chunk, voice),
            json.dumps(performance_kwargs(chunk, voice), sort_keys=True))


def _reuse_digest(chunk):
    """``digest`` of ``_reuse_inputs`` (equal exactly when the inputs are), or None when it has none."""
    try:
        return digest(list(_reuse_inputs(chunk)))
    except (ValueError, KeyError, TypeError):
        return None


def make_render_plan(bundle, config, *, capabilities=None, ending=True, read_only=False):
    """Group new paragraphs while preserving legacy accepted chunk boundaries.

    ``capabilities`` is the engine's (``RenderPool.capabilities``) or, without
    one, ``pool.planned_capabilities(config)``: its ``multi_speaker`` and
    ``single_speaker_paragraph`` decide which paragraphs may be grouped.
    ``None`` groups every paragraph (``multi_speaker``), as legacy plans did.

    ``read_only=True`` (``plan``, ``cache-report``, ``prune``) leaves the
    book's render work untouched: the saved-takes snapshot is read, never saved.

    A whole-book plan opens with the spoken opening chapter and ends with the
    spoken ending chapter (``spoken_ending``) unless ``[render] opening`` or
    ``ending = false``, or ``ending=False`` (remote chapter services, which
    cannot speak a line that is not in the bundle: neither is added).
    """
    from .voice_sound import SNAPSHOT_KEY as SOUNDS_KEY, attach as attach_sounds, snapshot as voice_sound_snapshot
    # A voice's sound (``voice_sound``) joins the chapters that use the voice, after every other change:
    # chunks and paragraph groups are never changed by it, so no take is rendered again for it.
    sounds = config[SOUNDS_KEY] if SOUNDS_KEY in config else voice_sound_snapshot(bundle, config)
    plan = make_plan(bundle, config)
    work = config["render"].get("work_dir")
    saved_takes = []
    if work:
        from .incremental_identity import accepted_plan_rows, completed_chunks, reanchor_export_sequences
        try:
            saved_takes = accepted_plan_rows(work, save=not read_only)
            plan = reanchor_export_sequences(
                plan, anchors=[anchor for row in saved_takes for anchor in row["anchors"]], completed=completed_chunks(
                    # Ignored chapters are never read: a corrupt old checkpoint
                    # of an ignored chapter cannot block planning, and unignoring
                    # restores the ordinary integrity checks.
                    work, [chapter for chapter in plan["chapters"] if not chapter.get("ignored")]))
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Invalid saved synthesis identity: {exc}") from exc
    from . import spoken_ending
    if ending:
        # Added before and after every source chapter, so no existing chapter,
        # chunk or checkpoint identity changes; their narrator lines take the
        # voice's accent cue below like any other line.
        opening = (spoken_ending.opening_chapter(bundle, plan, config)
                   if spoken_ending.enabled(config, "opening") else None)
        closing = (spoken_ending.ending_chapter(bundle, plan, config)
                   if spoken_ending.enabled(config, "ending") else None)
        credits = [chapter for chapter in (opening, closing) if chapter is not None]
        if credits:
            plan = dict(plan, chapters=[*([opening] if opening else []), *plan["chapters"],
                                        *([closing] if closing else [])],
                        voice_ids=sorted(set(plan["voice_ids"]) | {
                            chunk["segment"]["voice_id"] for chapter in credits for chunk in chapter["chunks"]}))
    # Voice speech traits (pace, timbre, habits) are not sent with each line:
    # Drama 3 clones identity from the reference recording and the voice's own
    # earlier takes, and a long per-line description dilutes the line's own
    # delivery direction. A voice's short accent cue is the exception: Drama 3
    # does not reliably carry an accent from the reference alone (blind tests
    # preferred the cued take in 9 of 11 sets), so it opens every line in that
    # voice, ahead of the line's delivery direction. A voice nobody chose a
    # cue for uses the accent its description names (speech_traits.accent_cues).
    from .speech_traits import accent_cues, bind_plan_speech_traits
    accents = config.get("_accent_snapshot")
    if accents is None:
        accents = line_cues(bundle, config)
    if accents:
        plan = bind_plan_speech_traits(plan, bundle["cast"], overrides=accents, profile_traits=False)
    from .performance_runtime import bind_traits
    plan = bind_traits(plan)
    if capabilities is None:
        capabilities = {"multi_speaker": True}
    multi_speaker = capabilities.get("multi_speaker") is True
    if (not (multi_speaker or capabilities.get("single_speaker_paragraph") is True)
            or not config["render"].get("paragraph_synthesis", True)):
        return attach_sounds(plan, sounds)
    from .paragraphs import group_paragraphs
    preserved, preserved_groups = set(), []
    # A saved boundary is kept only while its audio can still be reused: once
    # a member's words, voice, direction or controls changed (a pronunciation
    # chosen since, say), it renders again anyway, so it is grouped afresh
    # under the current limits instead of at an older, longer size.
    current = {chunk["chunk_id"]: chunk for chapter in plan["chapters"] for chunk in chapter["chunks"]
               if isinstance(chunk.get("chunk_id"), str)}

    def unchanged(chunk_id, saved_digest):
        chunk = current.get(chunk_id)
        return chunk is not None and saved_digest is not None and _reuse_digest(chunk) == saved_digest
    if work:
        from .paragraph_recovery import load_paragraph_fallbacks
        try:
            fallback_members = load_paragraph_fallbacks(work)
            preserved.update(fallback_members)
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Invalid saved paragraph recovery: {exc}") from exc
        for row in saved_takes:
            # A deleted WAV still preserves its request boundary: only that
            # deliberately removed clip should need regeneration on resume.
            if "speech" in row:
                if unchanged(*row["speech"]):
                    preserved.add(row["speech"][0])
            elif "paragraph" in row:
                members = [chunk_id for chunk_id, _ in row["paragraph"]]
                # An older accepted performance can exist under a previous
                # voice/model. It must not re-form a group that failed with
                # the currently selected voices.
                if not fallback_members.intersection(members) and all(unchanged(*turn) for turn in row["paragraph"]):
                    preserved_groups.append(members)
    return attach_sounds(group_paragraphs(plan, max_chars=config["render"].get("max_paragraph_chars", 1000),
                                          preserved_chunk_ids=preserved, preserved_groups=preserved_groups),
                         sounds)


def _preflight(bundle, config, *, chapters_only=False, capabilities=None, voice_store_override=None, ending=True,
               read_only=False):
    from .book_context import resolve_book_config, voice_store
    _check_analysis_update(bundle)
    try:
        config = resolve_book_config(bundle, config)
    except ValueError as exc:
        raise RenderBlocked(str(exc)) from exc
    from ..chapter_ignores import SNAPSHOT_KEY, freeze as freeze_chapter_ignores
    if SNAPSHOT_KEY not in config:
        # Every explicit invocation freezes this book's ignored partitions.
        # Recovery and paragraph-fallback replans reuse the snapshot, so a
        # choice saved mid-run applies to the next invocation, never mid-run.
        try:
            freeze_chapter_ignores(bundle, config)
        except ValueError as exc:
            raise RenderBlocked(str(exc)) from exc
    from ..line_ignores import SNAPSHOT_KEY as LINES_KEY, freeze as freeze_line_ignores, whole_blocks
    if LINES_KEY not in config:
        # Ignored lines are frozen the same way (line_ignores); a stale choice refuses the render.
        try:
            freeze_line_ignores(bundle, config)
        except ValueError as exc:
            raise RenderBlocked(str(exc)) from exc
    from .pronunciation_runtime import confirmed_pronunciations
    # Every explicit invocation reloads current choices. Recovery within this
    # invocation uses this private snapshot, including remote resubmissions.
    # Only controls actually used by a chunk enter synthesis/cache identities.
    config["_pronunciation_snapshot"] = confirmed_pronunciations(bundle["directory"])
    from .name_pronunciation_runtime import name_pronunciation_snapshot
    from .bundle import ignored_block_ids
    config["_name_pronunciation_snapshot"] = name_pronunciation_snapshot(
        bundle, config["_pronunciation_snapshot"],
        ignored_blocks=ignored_block_ids(bundle, config[SNAPSHOT_KEY]) | whole_blocks(bundle, config[LINES_KEY]))
    from .name_pronunciation_tags import named_pronunciation_snapshot
    try:
        config["_tagged_name_snapshot"] = named_pronunciation_snapshot(bundle, ignored=config[SNAPSHOT_KEY],
                                                                       lines=config[LINES_KEY])
    except ValueError as exc:
        raise RenderBlocked(str(exc)) from exc
    from .speech_traits import accent_cues, speech_trait_overrides
    config["_speech_traits_snapshot"] = speech_trait_overrides(bundle, config)
    from .voice_sound import SNAPSHOT_KEY as SOUNDS_KEY, snapshot as voice_sound_snapshot
    # Each voice's sound (effect, space): applied while chapters are composed (make_render_plan attaches it).
    config[SOUNDS_KEY] = voice_sound_snapshot(bundle, config)
    store = voice_store(bundle, config) if voice_store_override is None else voice_store_override
    # Accent cues, and a derived voice's change after its cue, bind into every line of their voice (make_render_plan).
    config["_accent_snapshot"] = line_cues(bundle, config, store=store)
    # Learned recognizer variants live beside the analysis (heard_variants.py).
    # Only the path is carried, so copies of this config stay plain data.
    config["_heard_variants_directory"] = (
        str(bundle["directory"]) if config.get("verification", {}).get("heard_variants", "learn") == "learn" else None)
    plan = make_render_plan(bundle, config, capabilities=capabilities, ending=ending, read_only=read_only)
    if plan["errors"]:
        raise RenderBlocked("\n".join(plan["errors"]))
    output = Path(config["render"]["output_dir"])
    if not chapters_only:
        from .publication import published_book, check_selection
        from .book_metadata import check_publication_source
        try:
            check_publication_source(bundle, config)
            previous = published_book(output, bundle["source"]["book"]["id"])
            check_selection(previous, (c["id"] for c in plan["chapters"]), partial=plan["partial_book"])
        except ValueError as exc:
            raise RenderBlocked(str(exc)) from exc
        config["_publication_expected"] = digest(previous) if previous is not None else None
    epub = config["render"]["epub"]
    if epub and not chapters_only:
        from .book_metadata import source_epub_digest
        # The original EPUB, the latest update's EPUB, or the same book by content.
        if source_epub_digest(bundle, epub) != file_hash(epub):
            raise RenderBlocked("Configured EPUB does not match the analyzed book")
    return config, plan, store


def _check_analysis_update(bundle):
    from ..voice_profile_guard import require_valid_profiles
    if directory_lock_status(Path(bundle["directory"]) / ".analysis-update.lock"):
        raise RenderBlocked("Another program is saving this book's analysis; retry when it finishes: "
                            f"{bundle['directory']}")
    require_valid_profiles(bundle["directory"])


def _lock_book_audio(bundle):
    """Coordinate analysis revisions even when render work is outside the book."""
    lock = Path(bundle["directory"]) / ".audio-render.lock"
    try:
        lock = acquire_briefly(lock)
    except FileExistsError as exc:
        raise RenderBlocked(
            f"Another running program is rendering or assembling this book. Let it finish, or stop it: "
            f"{bundle['directory']}") from exc
    try:
        # Revision takes its own lock before checking ours; neither may proceed
        # if both processes acquired their locks at almost the same time.
        _check_analysis_update(bundle)
        if digest(read_json(regular_file(Path(bundle["directory"]) / "manifest.json"))) != bundle["bundle_hash"]:
            raise RenderBlocked("This book's analysis changed after it was loaded; rerun the command")
    except BaseException:
        lock.rmdir()
        raise
    return lock


BOOK_BUSY = "Another render, assembly, casting session or cleanup is using this book; retry after it finishes: {}"


@contextmanager
def exclusive_book_locks(work, bundle=None, *, store=None):
    """Hold everything a render holds on a book, for a command that rewrites its audio while none runs.

    In order: the render work's ``.render.lock`` (when the work directory
    exists), the book's ``.audio-render.lock`` with its analysis checks
    (``_lock_book_audio``, when ``bundle`` is given) and the voice store's lock
    (when ``store`` is given and its directory exists, since casting writes
    under it). A held one raises ``RenderBlocked``; all are released in
    reverse order. Used by ``prune``, ``convert-flac``, ``cleanup`` and the
    history-echo retirement.
    """
    work = Path(work)
    locks = []

    def take(path):
        try:
            locks.append(acquire_directory_lock(path))
        except FileExistsError as exc:
            raise RenderBlocked(BOOK_BUSY.format(path)) from exc
    try:
        if work.is_dir():
            take(work / ".render.lock")
        if bundle is not None:
            locks.append(_lock_book_audio(bundle))
        if store is not None and store.directory.is_dir():
            take(store.directory / ".lock")
        yield
    finally:
        for lock in reversed(locks):
            lock.rmdir()


def _cache_engine_identity(engine_identity, config):
    """Attach explicit reuse policy without changing actual model provenance."""
    identity = deepcopy(engine_identity)
    identity.pop("cache_model_alias", None)
    alias = config["engine"].get("cache_model_alias")
    if alias:
        identity["cache_model_alias"] = alias
    return identity


def history_reuse_tolerant(config):
    """Whether a take is kept when an earlier take in its chapter changed.

    ``render.history_reuse = "tolerant"`` (the default) keeps a verified take
    whose own text, voice, delivery, engine and continuity policy are
    unchanged although an earlier take it heard as history was regenerated;
    takes generated afterwards hear the current history. ``"strict"``
    regenerates the rest of that voice's chapter after any change.
    """
    return config["render"].get("history_reuse", "tolerant") == "tolerant"


def _request_engine(chunk, engine_identity, config):
    """The cache engine identity, with character-speech sampling when it differs."""
    from .role_sampling import chunk_overrides, with_overrides
    return with_overrides(_cache_engine_identity(engine_identity, config), chunk_overrides(chunk, config))


def _speech_request(chunk, voice, engine_identity, config, *, performer=None):
    request = {
        "kind": "speech", "engine": _request_engine(chunk, engine_identity, config),
        "voice_asset_hash": voice["asset_hash"],
        "chunk": chunk, "base_seed": config["render"]["seed"],
        "sample_rate": config["render"]["sample_rate"],
    }
    if performer is not None:
        request["performer"] = dict(performer)
    return request


def _paragraph_request(chunk, voices, engine_identity, config):
    return {"kind": "paragraph_speech", "version": 1,
            "engine": _request_engine(chunk, engine_identity, config),
            "chunk": chunk, "base_seed": config["render"]["seed"],
            "sample_rate": config["render"]["sample_rate"],
            "voice_assets": {speaker["voice_id"]: voices[speaker["voice_id"]]["asset_hash"]
                             for speaker in chunk_speakers(chunk)}}


def _chapter_audio_plan(chapter):
    """Return the chapter plan inputs that can change its rendered audio.

    Attribution bookkeeping (reasons, evidence, candidate speakers, review
    flags) and delivery evidence never reach synthesis, composition, or the
    published synchronization, so an annotation-only revision must not
    invalidate a completed chapter's verified audio. Spoken text, speakers,
    delivery directions, pronunciation/performance controls, paragraph
    structure, chunk identities, and the chapter's own metadata stay bound.
    """
    def bind_row(row):
        if not isinstance(row, dict):
            return row
        row = dict(row)
        row.pop("attribution", None)
        delivery = row.get("delivery")
        if isinstance(delivery, dict):
            row["delivery"] = {key: value for key, value in delivery.items() if key != "evidence"}
        return row

    def bind_chunk(chunk):
        chunk = dict(chunk)
        if isinstance(chunk.get("segment"), dict):
            chunk["segment"] = bind_row(chunk["segment"])
        turns = chunk.get("paragraph_turns")
        if isinstance(turns, list):
            chunk["paragraph_turns"] = [bind_chunk(turn) for turn in turns]
        return chunk

    return dict(chapter, chunks=[bind_chunk(chunk) for chunk in chapter["chunks"]])


def _chapter_context(bundle, chapter, config, voices, engine_identity, verifier_identity):
    from .quality import QUALITY_VERSION
    used = {speaker["voice_id"] for chunk in chapter["chunks"] if not chunk["silent_control"]
            for speaker in chunk_speakers(chunk)}
    engine_config = dict(config["engine"])
    # The optional alias is enforced by the engine compatibility comparison;
    # omitting it must preserve old configuration hashes and checkpoints.
    engine_config.pop("cache_model_alias", None)
    engine_identity = _cache_engine_identity(engine_identity, config)
    # The original model was implicit before engine.model existed. Its explicit
    # default must not invalidate already completed chapter checkpoints.
    from .drama3_models import DEFAULT_DRAMA3_MODEL
    if (engine_config.get("type") != "drama3_mlx"
            or engine_config.get("model") == DEFAULT_DRAMA3_MODEL):
        engine_config.pop("model", None)
    if engine_identity.get("engine") == "fish_tts_pool":
        from .pool import pool_sampling
        from .drama3_models import get_drama3_model
        selected = get_drama3_model(config["engine"].get("model", DEFAULT_DRAMA3_MODEL))
        engine_config = {"sampling": pool_sampling(config),
                         "model_revision": config.get("render_pool", {}).get("model_revision", selected.revision)}
        if selected.repo != DEFAULT_DRAMA3_MODEL:
            engine_config["model"] = selected.repo
    from .role_sampling import dialogue_overrides
    if dialogue_overrides(config):
        # Bound only when it changes audio, so existing checkpoints keep their hash.
        engine_config["dialogue_sampling"] = dialogue_overrides(config)
    return {
        "version": 1, "bundle_hash": bundle["bundle_hash"],
        "continuity": CONTINUITY_POLICY,
        # Appended chapters leave earlier chapters' source identity unchanged.
        "source_fingerprint": chunk_identity_fingerprint(bundle["manifest"]),
        "chapter_hash": digest(chapter), "total_chapters": len(bundle["chapters"]),
        # Audio-scoped plan binding: unlike chapter_hash it ignores analysis
        # bookkeeping that cannot change this chapter's audio (see
        # _chapter_audio_plan). Checkpoints saved without it keep the strict
        # chapter_hash comparison until a legitimate change re-renders them.
        "plan_audio_hash": digest(_chapter_audio_plan(chapter)),
        "voice_assets": {key: voices[key]["asset_hash"] for key in sorted(used)},
        "engine": engine_identity, "verifier": verifier_identity,
        "engine_config_hash": digest(engine_config),
        "verification_config_hash": digest(config["verification"]),
        "quality": config["quality"], "quality_version": QUALITY_VERSION,
        "base_seed": config["render"]["seed"], "settings": chapter_settings(
            config["render"], censorship_policy=config.get("censorship")),
    }


def create_voices(bundle, config, engine, verifier, *, store=None, voice_ids=None, notify=print):
    """Make every voice of the book's plan (``voice_ids``) that has no recording yet; the voices.

    Cast and ``create-voices`` make voices; render only uses them.
    """
    from .book_context import voice_store
    from .voice_clones import cast_voices
    store = voice_store(bundle, config) if store is None else store
    if voice_ids is None:
        from .bundle import make_plan
        voice_ids = make_plan(bundle, config)["voice_ids"]
    profiles = {voice["id"]: voice for voice in cast_voices(bundle, config)}
    lock = store.lock()
    try:
        store.persist_aliases()
        return {voice_id: ensure_voice(store, voice_id, profiles.get(store.canonical_id(voice_id), profiles[voice_id]),
                                       engine, verifier, config, config["render"]["work_dir"], notify=notify,
                                       bundle=bundle)
                for voice_id in voice_ids}
    finally:
        lock.rmdir()


def missing_voices_message(bundle, voice_ids):
    """Why a render stops before its first chapter when voices have no recording yet: make them in cast."""
    names = {}
    for character in bundle["cast"]["characters"]:
        names.setdefault(character["voice_id"], character["name"])
    for role in bundle["cast"]["roles"]:
        names.setdefault(role["voice_id"], names.get(role["voice_id"]) or role["id"])
    shown = [names.get(voice_id, voice_id) for voice_id in voice_ids]
    listed = ", ".join(shown[:8]) + (f" and {len(shown) - 8} more" if len(shown) > 8 else "")
    return (f"{len(voice_ids)} voice(s) have no recording yet: {listed}. Render makes no voices; make them in "
            f"cast (audiobook-render cast {bundle['directory']}), then render again.")


def _attach_murmurs(plan, voices, config, work, *, notify=print):
    """Attach each planned murmur bed cast made to its chapter (render and assemble make none).

    A remote chapter service composes chapters without beds, so they are
    attached only for local composition.
    """
    spans = [chapter for chapter in plan["chapters"] if chapter.get("murmur_spans") and not chapter.get("ignored")]
    if not spans:
        return
    if (config.get("remote_chapters") or {}).get("url"):
        notify("Crowd murmurs are mixed only in local chapter composition; this remote render leaves them out.")
        return
    from .murmur import prepare_chapter_murmurs
    for chapter in spans:
        prepare_chapter_murmurs(chapter, voices, config, work, notify=notify)


def _tagged_chapter(bundle, chapter):
    """The chapter with its track tag: ``N / total``, the spoken ending as the last track of its own total,
    the spoken opening (numbered after the ending, though it plays first) as track 1."""
    from .spoken_ending import is_opening
    if is_opening(chapter):
        return dict(chapter, _ordinal=1, _total_chapters=max(len(bundle["chapters"]), 1))
    return dict(chapter, _ordinal=chapter["number"],
                _total_chapters=max(len(bundle["chapters"]), chapter["number"]))


def _chapter_label(bundle, chapter):
    from .spoken_ending import is_credits, label
    if is_credits(chapter):
        return label(chapter)
    return f"chapter {chapter['number']} / {len(bundle['chapters'])}"


_IGNORED_PROVENANCE = {"engine": "chapter-ignored", "model": "none"}


def _compose_ignored_chapter(bundle, chapter, config, *, notify=print):
    """Materialize an ignored chapter's zero-frame record without any synthesis.

    The record carries no acceptance and never replaces the chapter's
    checkpoint, so unignoring restores a previously verified chapter
    unchanged. The fixed provenance keeps the zero-frame cache folder stable
    across local render, local assemble, and remote assembly.
    """
    context = _chapter_context(bundle, chapter, config, {}, _IGNORED_PROVENANCE, _IGNORED_PROVENANCE)
    return prepare_chapter(
        _tagged_chapter(bundle, chapter),
        [], Path(config["render"]["work_dir"]) / "chapters", book=bundle["source"]["book"],
        render_settings=config["render"], context=context, notify=notify, acceptance=[],
        **({"censorship_policy": config["censorship"]}
           if config.get("censorship", {}).get("enabled", False) else {}))


def _same_chapter_audio_context(saved, current):
    """Compare inputs that affect audio, retaining old verification provenance."""
    return not _chapter_audio_differences(saved, current)


def _chapter_audio_differences(saved, current):
    """The context keys whose difference means a saved chapter's audio is out of date (empty: it is current).

    ``"engine"`` names an incompatible engine; the others are context keys
    (``chapter_changes.why_rendered`` words them for the log).
    """
    # chapter_hash still binds this chapter's full plan. A revision elsewhere
    # changes bundle_hash without changing any of this chapter's audio inputs.
    ignored = {"verifier", "verification_config_hash", "quality", "quality_version", "bundle_hash"}
    from .speech_identity import engines_compatible
    old_engine, new_engine = saved["engine"], current["engine"]
    if not engines_compatible(old_engine, new_engine):
        return ["engine"]
    # Once both contexts carry the audio-scoped plan digest it replaces the
    # full-plan chapter_hash, so analysis bookkeeping that never reaches
    # synthesis no longer rebuilds a completed chapter. A checkpoint saved
    # before plan_audio_hash existed keeps the strict chapter_hash comparison.
    if "plan_audio_hash" in saved and "plan_audio_hash" in current:
        ignored.add("chapter_hash")
    else:
        ignored.add("plan_audio_hash")
    # Runtime metadata remains provenance, including for completed chapters.
    # Model content and synthesis settings are checked by engines_compatible.
    ignored.add("engine")
    routing_change = ((old_engine.get("engine") == "fish_tts_pool")
                      != (new_engine.get("engine") == "fish_tts_pool"))
    if routing_change or new_engine.get("cache_model_alias"):
        ignored.add("engine_config_hash")
    return sorted(key for key in set(saved) | set(current)
                  if key not in ignored and saved.get(key, _MISSING) != current.get(key, _MISSING))


_MISSING = object()


def _total_restore_context(saved, current):
    """The context to restore a chapter with when only the book's chapter count changed.

    Appending chapters changes ``total_chapters`` (the track tag) of every
    earlier chapter and nothing else that affects its audio. Such a chapter is
    restored under its saved total and then retagged; any other difference
    returns ``current`` unchanged so the ordinary staleness rules apply.
    """
    if (saved.get("total_chapters") == current.get("total_chapters")
            or not isinstance(saved.get("total_chapters"), int)
            or not _same_chapter_audio_context(dict(saved, total_chapters=current["total_chapters"]), current)):
        return current
    return dict(current, total_chapters=saved["total_chapters"])


def _display_restore_context(record, current, chapter):
    """Reconstruct the saved title and track context before proving audio equality."""
    restore = current
    if record["title"] != chapter["title"]:
        previous = dict(chapter, title=record["title"])
        restore = dict(current, chapter_hash=digest(previous),
                       plan_audio_hash=digest(_chapter_audio_plan(previous)))
    return _total_restore_context(record["context"], restore)


def _retag_chapter(work, composed, chapter, context, bundle, config, *, notify=print):
    """Re-encode verified chapter PCM with the current display metadata."""
    from .chapter_cache import reencode_chapter
    return reencode_chapter(
        composed, Path(work) / "chapters", book=bundle["source"]["book"],
        render_settings=config["render"], context=context, notify=notify,
        censorship_policy=config.get("censorship") if config.get("censorship", {}).get("enabled", False) else None,
        total_chapters=context["total_chapters"], title=chapter["title"])


def _saved_chapter_engines_match(work, record, current_engine, chapter, config):
    """Check actual worker provenance before choosing chapter reuse over rendering.

    Each take is compared with the engine identity its own line is generated
    with: character speech under ``[dialogue_sampling]`` carries its own
    sampling (``role_sampling``), so comparing it with the chapter's
    narration identity rebuilt every chapter with dialogue on every run.
    """
    from .role_sampling import chunk_overrides, with_overrides
    from .speech_identity import engines_compatible
    expected = [chunk for chunk in chapter["chunks"] if not chunk["silent_control"]]
    for index, accepted in enumerate(record["acceptance"]):
        # A record that does not match the plan is reported by _restore_chapter's
        # integrity checks, never silently rebuilt here.
        chunk = expected[index] if index < len(expected) else None
        engine = (with_overrides(current_engine, chunk_overrides(chunk, config)) if chunk is not None
                  else current_engine)
        for lane in accepted.get("speaker_lanes", [accepted]):
            saved = read_json(regular_file(Path(work) / "clips" / lane["request_hash"] / "accepted.json"))
            if not engines_compatible(saved["request"]["engine"], engine,
                                      engine_metadata=saved.get("engine_metadata")):
                return False
    return True


def _has_accepted_verification(record):
    return (isinstance(record.get("report"), dict) and record["report"].get("passed") is True
            and isinstance(record.get("validation_key"), str)
            and re.fullmatch(r"[0-9a-f]{64}", record["validation_key"]) is not None)


def _saved_chapter_clips_present(work, record):
    """Honor clip deletion while refusing to overwrite existing changed bytes."""
    acceptance = record.get("acceptance")
    if not isinstance(acceptance, list):
        raise RenderBlocked("Invalid saved chapter verification records")
    present = True
    for entry in acceptance:
        if not isinstance(entry, dict):
            raise RenderBlocked("Invalid saved chapter verification records")
        lanes = entry.get("speaker_lanes", [entry])
        if not isinstance(lanes, list):
            raise RenderBlocked("Invalid saved chapter speaker verification records")
        for lane in lanes:
            key = lane.get("request_hash") if isinstance(lane, dict) else None
            if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
                raise RenderBlocked("Invalid saved chapter synthesis request")
            directory = Path(work) / "clips" / key
            path = directory / "accepted.json"
            if directory.is_symlink() or path.is_symlink():
                raise RenderBlocked("Cached accepted audio must not use symlinks")
            if not path.exists():
                present = False
                continue
            try:
                cached = read_json(regular_file(path))
                if not isinstance(cached, dict) or not _has_accepted_verification(cached):
                    present = False
                    continue
                from .exhaustion_selection import validate_record
                validate_record(cached)
                name = cached.get("audio_file") if isinstance(cached, dict) else None
                if (not isinstance(name, str) or name != Path(name).name or not name.endswith(".wav")
                        or cached.get("request_hash") != key):
                    raise ValueError("Invalid accepted clip metadata")
                wav = directory / name
                if not audio_present(wav):
                    present = False
                    continue
                checksum = audio_hash(wav)
                if checksum != cached.get("audio_sha256"):
                    raise ValueError("Cached audio changed")
                if checksum != lane.get("audio_sha256"):
                    # The accepted take changed after the checkpoint. Keep scanning:
                    # another constituent may still prove actual corruption.
                    present = False
            except (ValueError, OSError) as exc:
                raise RenderBlocked(f"Invalid saved chapter clip {key}: {exc}") from exc
    return present


def _saved_chapter_takes(work, chapter):
    """Chunk ID -> request hash of the take the chapter's saved checkpoint uses (``{}`` without one)."""
    if not isinstance(chapter.get("id"), str):
        return {}
    try:
        record = read_json(regular_file(checkpoint_path(work, chapter)))
        return {entry["chunk_id"]: entry["request_hash"] for entry in record.get("acceptance", [])
                if isinstance(entry, dict) and isinstance(entry.get("chunk_id"), str)
                and isinstance(entry.get("request_hash"), str)}
    except (ValueError, OSError, TypeError, AttributeError):
        return {}


def _read_checkpoint(work, chapter):
    path = checkpoint_path(work, chapter)
    if not path.exists() and not path.is_symlink():
        return None
    try:
        record = read_json(regular_file(path))
        if not isinstance(record, dict):
            raise ValueError("Checkpoint must be a JSON object")
        record = unsigned(record)
        if (record is None or record.get("format") != "audiobook-chapter-checkpoint"
                or record.get("version") != 1
                or not isinstance(record.get("context"), dict)
                or not isinstance(record.get("cache_key"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["cache_key"])):
            raise ValueError("Checkpoint integrity check failed")
        return record
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise RenderBlocked(f"Invalid chapter checkpoint; inspect {path}: {exc}") from exc


def _restore_chapter(work, chapter, record, context, voices, config, *, speech_cache=None, notify=print):
    if speech_cache is None:
        from .speech_cache import SpeechCache
        speech_cache = SpeechCache(work, voices)
    from .continuity import ChapterContinuity, is_pinnable
    from .reading_examples import for_work
    from .history_review import load_avoid
    continuity = ChapterContinuity(context["engine"], voices, examples=for_work(work), avoid=load_avoid(work))
    tolerant = history_reuse_tolerant(config)

    def matches_request(request, accepted, chunk):
        # Identical source requests can prepare different engine inputs after
        # a delivery-formatting update. Check the actual recorded performance.
        # An obsolete take never enters the replayed history, so the later
        # takes of the same voice that heard it no longer match either, while
        # other voices' takes are unaffected.
        # Under tolerant history reuse an earlier take's change keeps it.
        # The examples its saved takes heard are heard again while they still
        # are examples, so unchanged work restores on every render.
        with continuity.transaction(request, pinnable=is_pinnable(chunk),
                                    heard=speech_cache.heard(request, first=accepted.get("request_hash"))) as bound:
            continuity.bind(digest(speech_cache.identity(bound)))
            if not speech_cache.matches(bound, accepted, tolerate_history=tolerant):
                return False
            directory = Path(work) / "clips" / accepted["request_hash"]
            full = read_json(regular_file(directory / "accepted.json"))
            from .history_echo import rejected_pick
            if rejected_pick(full) is not None:
                # A best-effort choice that replayed another line is re-rendered.
                return False
            continuity.accept(directory / full["audio_file"], full, tolerate_history=tolerant)
            return True

    if not _same_chapter_audio_context(record["context"], context):
        raise RenderBlocked(
            f"Completed {chapter['id']} is stale: source, selected voices, synthesis model, or "
            "render settings changed. Run render --chapters-only for this chapter again.")
    if not _saved_chapter_clips_present(work, record):
        raise RenderBlocked(f"A saved clip for {chapter['id']} was removed or its accepted take changed. "
                            "Run render --chapters-only for this chapter to restore it.")
    try:
        # A checkpoint binds every spoken chunk to a successful verification,
        # including exact expected words and the voice selected for that chunk.
        expected = [chunk for chunk in chapter["chunks"] if not chunk["silent_control"]]
        acceptance = record["acceptance"]
        if not isinstance(acceptance, list) or len(acceptance) != len(expected):
            raise ValueError("Incomplete chapter verification records")
        for chunk, accepted in zip(expected, acceptance):
            if not isinstance(accepted, dict) or not isinstance(accepted.get("report"), dict):
                raise ValueError("Invalid chapter verification record")
            if accepted.get("chunk_id") != chunk["chunk_id"] or not _has_accepted_verification(accepted):
                raise ValueError("Chapter verification does not match the current plan")
        folder = Path(work) / "chapters" / record["cache_key"]
        if not folder.exists() and not folder.is_symlink() and not folder.parent.is_symlink():
            raise ChapterNeedsRendering(chapter["id"], 0, reason="assembled chapter output was removed")
        composed = load_chapter(folder, ffprobe=config["render"]["ffprobe"])
        if composed["context"] != record["context"] or composed["settings"] != context["settings"]:
            raise ValueError("Chapter cache and checkpoint disagree")
        cache_record = read_json(Path(composed["cache_directory"]) / "chapter.json")
        cached_clips = {clip["chunk_id"]: clip for clip in cache_record["identity"]["clips"]}
        timings = {item["chunk_id"]: item for item in composed["segments"]}
        stale_chunks = set()
        for chunk, accepted in zip(expected, acceptance):
            cached = cached_clips[chunk["chunk_id"]]
            if accepted["audio_sha256"] != cached["audio_sha256"]:
                raise ValueError("Chapter verification does not match the current plan")
            speakers = chunk_speakers(chunk)
            if "paragraph_turns" in chunk:
                request = _paragraph_request(chunk, voices, context["engine"], config)
                if not matches_request(request, accepted, chunk):
                    stale_chunks.add(chunk["chunk_id"])
            elif len(speakers) > 1:
                lanes, mix = accepted.get("speaker_lanes"), accepted.get("mix")
                if (not isinstance(lanes, list) or len(lanes) != len(speakers)
                        or not isinstance(mix, dict)
                        or any(not isinstance(lane, dict) or not isinstance(lane.get("report"), dict)
                               or type(lane.get("start_frame")) is not int or lane["start_frame"] < 0
                               or type(lane.get("end_frame")) is not int
                               or lane["end_frame"] <= lane["start_frame"] for lane in lanes)):
                    raise ValueError("Incomplete simultaneous speaker verification")
                lane_metadata = [{key: lane[key] for key in LANE_FIELDS} for lane in lanes]
                legacy_mix = mix.get("version") == 1
                if (cached.get("speaker_lanes") != lane_metadata or cached.get("mix") != mix
                        or mix.get("cache_key") != digest(mixture_identity(lanes, config["render"]["sample_rate"], mix))
                        or (mix.get("method"), mix.get("version")) not in {
                            (LEGACY_MIX_METHOD, 1), (LANE_MIX_METHOD, 2)}
                        or legacy_mix and (any(lane["start_frame"] != 0 for lane in lanes)
                                           or mix.get("weight") != 1 / len(lanes))
                        or mix.get("sample_rate") != config["render"]["sample_rate"]
                        or mix.get("frames") != max(lane["end_frame"] for lane in lanes)
                        or mix.get("audio_sha256") != accepted["audio_sha256"]
                        or accepted["request_hash"] != mix["cache_key"]
                        or accepted["validation_key"] != mixture_validation_key(lanes)
                        or accepted["report"].get("method") != "independently_verified_simultaneous_lanes"):
                    raise ValueError("Simultaneous mixture does not match its verified speaker lanes")
                timing = timings[chunk["chunk_id"]]
                if ([{key: lane[key] for key in LANE_FIELDS} for lane in timing.get("speaker_lanes", [])]
                        != lane_metadata or timing.get("mix") != mix
                        or timing["chapter_end_frame"] - timing["chapter_start_frame"] != mix["frames"]):
                    raise ValueError("Simultaneous synchronization differs from its verified lanes")
                for speaker, lane in zip(speakers, lanes):
                    request = _speech_request(chunk, voices[speaker["voice_id"]], context["engine"],
                                              config, performer=speaker)
                    if (lane["role_id"] != speaker["role_id"] or lane["voice_id"] != speaker["voice_id"]
                            or not _has_accepted_verification(lane)):
                        raise ValueError("A simultaneous speaker lacks matching verification")
                    if not matches_request(request, lane, chunk):
                        stale_chunks.add(chunk["chunk_id"])
                from .ensemble_plan import lane_recipe
                if not current_mixture(mix) or mix.get("recipe") != lane_recipe(chunk):
                    # An older mixing recipe, or a person chose another: re-mixed from the same verified takes.
                    stale_chunks.add(chunk["chunk_id"])
            else:
                request = _speech_request(chunk, voices[speakers[0]["voice_id"]], context["engine"], config)
                if not matches_request(request, accepted, chunk):
                    stale_chunks.add(chunk["chunk_id"])
        if [item["chunk_id"] for item in composed["segments"]] != [c["chunk_id"] for c in chapter["chunks"]]:
            raise ValueError("Chapter timing map does not cover the complete plan")
    except ChapterNeedsRendering:
        raise
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise RenderBlocked(f"Invalid saved chapter {chapter['id']}: {exc}") from exc
    if stale_chunks:
        # Finish every integrity check first. A valid but obsolete performance
        # is a cache miss; changed bytes or broken provenance remain fatal.
        raise ChapterNeedsRendering(chapter["id"], len(stale_chunks))
    _publish_work_chapter_link(config, composed, notify=notify)
    return composed, acceptance


def _save_checkpoint(work, chapter, composed, context, acceptance):
    record = {
        "format": "audiobook-chapter-checkpoint", "version": 1,
        "chapter_number": chapter["number"], "title": chapter["title"],
        "cache_key": composed["cache_key"], "context": context, "acceptance": acceptance,
        "audio_file": composed["encoded_path"],
    }
    write_signed(checkpoint_path(work, chapter), record)


def _package(bundle, config, plan, store, voices, rendered, acceptance,
             engine_identity, verifier_identity, *, notify):
    from .book_output import resolve_audiobook_filename
    from .publication import published_book, publication_key
    output = Path(config["render"]["output_dir"])
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous = published_book(output, bundle["source"]["book"]["id"])
    except ValueError as exc:
        raise RenderBlocked(str(exc)) from exc
    expected = config.get("_publication_expected", digest(previous) if previous is not None else None)
    if (digest(previous) if previous is not None else None) != expected:
        raise RenderBlocked("Published output changed during rendering; rerun to use its current state")
    key = publication_key(bundle, config, plan, voices, rendered, acceptance, engine_identity, verifier_identity)
    unchanged = previous is not None and previous.get("publication_key") == key
    if previous is not None and not unchanged:
        # If all actual chapter audio and publication inputs are unchanged,
        # runtime updates, scheduling, or an explicit model alias need not
        # re-encode the book.
        from .speech_identity import engines_compatible
        if engines_compatible(previous.get("engine"), _cache_engine_identity(engine_identity, config)):
            unchanged = previous.get("publication_key") == publication_key(
                bundle, config, plan, voices, rendered, acceptance, previous["engine"], verifier_identity)
            if not unchanged and isinstance(previous.get("verifier"), dict):
                # Verification provenance never enters the published audio:
                # restored chapters keep their accepted takes and reports, and
                # the acceptance records themselves are compared directly, so a
                # verifier-side update (policy version, ASR package) need not
                # re-encode the book. The reused publication keeps the verifier
                # that produced its accepted evidence.
                unchanged = previous.get("publication_key") == publication_key(
                    bundle, config, plan, voices, rendered, acceptance,
                    previous["engine"], previous["verifier"])
    if unchanged:
        from .publication import published_gaps
        missing, modified = published_gaps(output, previous)
        if not missing and not modified:
            filename = resolve_audiobook_filename(previous_audio=previous["audio"], output_dir=output)
            notify(f"Audiobook unchanged; reusing {output / filename}")
            _publish_chapter_links(config, rendered, notify=notify)
            return previous
        notify(f"Published audiobook files are missing or changed ({len(missing)} missing, "
               f"{len(modified)} changed); recreating the audiobook.")
    with tempfile.TemporaryDirectory(prefix=".audiobook-", dir=output.parent) as temporary:
        stage = Path(temporary) / "ready"
        stage.mkdir()
        from .book_metadata import publication_assets
        book, cover, artwork = publication_assets(bundle, config, stage / "artwork", notify=notify)
        filename = resolve_audiobook_filename(
            book, previous["audio"] if previous is not None else None, output)
        audio = package_audio(
            rendered, stage, book=book, cover_path=cover, audiobook_name=filename,
            chapter_format=config["render"]["chapter_format"],
            aac_bitrate=config["render"].get("aac_bitrate", "128k"),
            mp3_bitrate=config["render"].get("mp3_bitrate", "128k"),
            ffmpeg=config["render"]["ffmpeg"], ffprobe=config["render"]["ffprobe"],
            source_fingerprint=bundle["manifest"]["source_fingerprint"], notify=notify)
        if artwork is not None:
            audio["audiobook"]["artwork"] = artwork
            write_json(stage / "audio-manifest.json", audio)
        write_json(stage / "source.json", bundle["source"])
        write_json(stage / "cast.json", bundle["cast"])
        write_json(stage / "verification.json", acceptance)
        result = {
            "format": "audiobook-render", "version": 1, "status": "complete",
            "publication_key": key,
            "bundle_hash": bundle["bundle_hash"], "source_fingerprint": plan["source_fingerprint"],
            "partial_book": plan["partial_book"], "series_id": store.series_id,
            "voice_assets": {key: value["asset_hash"] for key, value in voices.items()},
            "engine": engine_identity, "verifier": verifier_identity, "quality": config["quality"],
            "verification_policy": "preserve_successful_acceptance",
            "verification_provenance": {
                "reports": "verification.json",
                "note": "Verifier and quality metadata do not imply cached audio was rechecked. "
                        "Each clip retains its original successful validation key and report.",
            },
            "review_items": plan["review_items"], "allow_review": config["render"]["allow_review"],
            "audio": audio, "files_sha256": {
                p.relative_to(stage).as_posix(): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()
            },
        }
        write_json(stage / "render.json", result)
        _publish(stage, output, expected=expected)
    notify(f"Audiobook ready: {output / audio['audiobook']['path']}")
    _publish_chapter_links(config, rendered, notify=notify)
    return result


def _render_ending_for_assembly(bundle, chapter, config, voices, work, components, *, speech_cache, notify):
    """Render and verify only the spoken opening or ending, then save it like a rendered chapter."""
    from .spoken_ending import is_opening, label
    kind = "opening" if is_opening(chapter) else "ending"
    if components is None:
        raise RenderBlocked(f"{label(chapter)[:1].upper()}{label(chapter)[1:]} has not been rendered yet. Run "
                            f"render for this book: it renders only the {kind} and reuses every finished "
                            f"chapter. Or set render.{kind} = false to publish without it.")
    notify(f"Rendering {label(chapter)}; every other chapter is reused as saved.")
    engine, verifier = components()
    from .continuity import require_support
    require_support(engine, notify=notify)
    from .pool import bind_engine_verifier
    verifier = bind_engine_verifier(engine, verifier)
    from .performance_runtime import require_engine_support
    require_engine_support({"chapters": [chapter]}, engine)
    chapter, clips, chapter_acceptance = _render_chapter_with_recovery(
        bundle, chapter, voices, engine, engine.identity, verifier, config, work,
        notify=notify, speech_cache=speech_cache)
    context = _chapter_context(bundle, chapter, config, voices, engine.identity, verifier.identity)
    composed = prepare_chapter(
        _tagged_chapter(bundle, chapter), clips, Path(work) / "chapters", book=bundle["source"]["book"],
        render_settings=config["render"], context=context, notify=notify, acceptance=chapter_acceptance,
        **({"censorship_policy": config["censorship"]}
           if config.get("censorship", {}).get("enabled", False) else {}))
    _save_checkpoint(work, chapter, composed, context, chapter_acceptance)
    _publish_work_chapter_link(config, composed, notify=notify)
    return composed, chapter_acceptance


def _start_run(work, plan, mode):
    work.mkdir(parents=True, exist_ok=True)
    lock = work / ".render.lock"
    try:
        lock = acquire_briefly(lock)
    except FileExistsError as exc:
        raise RenderBlocked(
            f"Another running program is rendering or assembling into this work folder. Let it finish, or "
            f"stop it: {work}") from exc
    try:
        plan_hash = digest(plan)
        write_json(work / "runs" / plan_hash / "plan.json", plan)
        write_json(work / "status.json", {"status": "running", "mode": mode, "plan_hash": plan_hash})
    except BaseException:
        lock.rmdir()
        raise
    return lock


def cleanup_render_work(bundle, config, *, dry_run=False, discard_render_cache=False):
    """Clean only this book's speech caches while excluding concurrent renders."""
    from .book_context import resolve_book_config
    from .cleanup import cleanup_work
    config = resolve_book_config(bundle, config)
    work = Path(config["render"]["work_dir"])
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise RenderBlocked("Cleanup work directory must not use symlinks")
    if not work.exists():
        return cleanup_work(work, dry_run=dry_run, discard_render_cache=discard_render_cache)
    if not work.is_dir():
        raise RenderBlocked("Cleanup work directory must be a directory")
    with exclusive_book_locks(work, bundle):
        return cleanup_work(work, dry_run=dry_run, discard_render_cache=discard_render_cache)


def _failed_run(work, exc, notify):
    status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "blocked"
    record = {"status": status, "error": str(exc), "error_type": type(exc).__name__}
    if isinstance(exc, ChaptersRenderFailed):
        record["failed_chapters"] = list(exc.failed_chapters)
    write_json(work / "status.json", record)
    notify(f"Verified clips and completed chapters are retained in {work}. Rerun the same command to resume.")


def _recheck_saved_whole_take(text, directory, request, verifier, config, *, notify):
    """Reconsider one saved whole take before resuming an existing split plan.

    This path never synthesizes or asks a language model for a new decision.
    Only fresh recognition plus deterministic comparisons (or an already
    audited pronunciation input) can avoid resuming the saved recovery parts.
    """
    class RecognitionOnly:
        identity = verifier.identity

        def transcribe(self, path):
            return verifier.transcribe(path)

    directory = Path(directory)
    request_hash = digest(request)
    for attempt in reversed(generation_attempts(directory)):
        result_path = directory / f"attempt-{attempt:03d}.json"
        if not result_path.exists():
            continue
        record = read_json(regular_file(result_path))
        if (not isinstance(record, dict) or record.get("request_hash") != request_hash
                or digest(record.get("request")) != request_hash or record.get("attempt") != attempt):
            raise RenderBlocked("Saved whole speech candidate does not match its original request")
        filename = record.get("audio_file")
        if filename is None:
            continue  # Interrupted synthesis has no normalized candidate to check.
        try:
            filename = validate_audio_filename(filename, suffix=".wav")
        except ValueError as exc:
            raise RenderBlocked("Invalid saved whole speech candidate path") from exc
        wav = directory / filename
        if not audio_present(wav):
            continue
        if audio_hash(wav) != record.get("audio_sha256"):
            raise RenderBlocked("Saved whole speech candidate changed on disk")
        metadata = record.get("engine_metadata")
        if not isinstance(metadata, dict):
            raise RenderBlocked("Invalid saved whole speech generation metadata")
        notify("  Rechecking saved whole speech before resuming its split parts.")
        # Hiding model judgment hooks must never turn a permissive configured
        # WER threshold into permission to skip a missing or extra full word.
        policy = {**config["quality"], "max_wer": 0.0}
        from .performance_runtime import verification_options
        report = validate_audio(wav, text, RecognitionOnly(), policy, purpose="speech",
                                **verification_options(request))
        if metadata.get("speech_resolution") is not None:
            from .recurring_resolution import confirm_rewritten_report
            try:
                report = confirm_rewritten_report(report, metadata["speech_resolution"])
            except ValueError:
                return None  # An obsolete input audit cannot bypass the existing split plan.
        proven = (report.get("metrics", {}).get("wer") == 0
                  or report.get("text_confirmation_method") in {
                      "word_spacing", "double_metaphone", "technical_notation", "close_match",
                      "pronunciation_rewrite"})
        if report.get("passed") is not True or not proven:
            return None
        report["saved_whole_take_recheck"] = {
            "method": "deterministic", "model_judgment_requested": False,
            "previous_validation_key": record.get("validation_key"),
        }
        accepted = {**deepcopy(record), "report": report,
                    "validation_key": make_validation_key(text, verifier, config["quality"], purpose="speech",
                                                          **verification_options(request))}
        from .acceptance_gate import refusal
        if refusal(accepted, directory) is not None:
            return None
        write_json(directory / "accepted.json", accepted)
        notify("  Saved whole speech passed current deterministic verification; reusing it.")
        return wav, accepted
    return None


def _person_chose_take(directory):
    """Whether a person chose one of this request's own whole takes (``take_selection``)."""
    path = Path(directory) / "accepted.json"
    try:
        record = read_json(path) if path.is_file() and not path.is_symlink() else None
    except (ValueError, OSError):
        return False
    return isinstance(record, dict) and "manual_selection" in (record.get("engine_metadata") or {})


def _render_chunk(chunk, number, total, voices, engine, engine_identity, verifier,
                  config, work, take_locks, take_locks_guard, *, notify, retry_budget=None,
                  speech_cache=None, paragraph_split_available=False, continuity=None, saved_takes=None):
    """Render one complete performance; publication and ordering stay upstream.

    ``saved_takes`` maps chunk IDs to the take the chapter's saved checkpoint
    uses, whose heard examples history composition keeps (``speech_cache.heard``).
    """
    saved_takes = saved_takes or {}
    if chunk["silent_control"]:
        return dict(chunk, wav_path=None), None
    if retry_budget is None and getattr(verifier, "speech_resolver", None) is not None:
        retry_budget = SpeechRetryBudget(retry_paragraphs=True)
    if speech_cache is None:
        from .speech_cache import SpeechCache
        speech_cache = SpeechCache(work, voices)
    voices_by_asset = {voice["asset_hash"]: voice for voice in voices.values()}
    tolerant_history = history_reuse_tolerant(config)

    def execute_take(text, generate, request, *, synthesize_part=None, generate_repaired=None,
                     generate_plain=None, generate_direction=None, generate_plan_part=None,
                     generate_tail=None, generate_spelled=None):
        set_phase(notify, "checking saved audio")
        identity = speech_cache.identity(request)
        key = digest(identity)
        resolution_episode = None
        if getattr(verifier, "speech_resolver", None) is not None:
            from .paragraph_recovery import paragraph_retry_episode
            resolution_episode = paragraph_retry_episode(work, request["chunk"])
        with take_locks_guard:
            lock = take_locks.setdefault(key, Lock())
        # Duplicate logical jobs must never race over the same attempt files.
        with lock:
            try:
                cached = speech_cache.find(identity, request=request)
                if cached is not None:
                    from .history_echo import rejected_pick
                    if rejected_pick(cached[1]) is not None:
                        # Never reuse an echo choice; this request's own take
                        # directory retires its copy in verified_take.
                        cached = None
                if cached is not None:
                    report_worker_activity(notify, "source",
                                           cached[1].get("engine_metadata", {}).get("render_worker"))
                    if not config["render"].get("keep_intermediate_audio", False):
                        from .cleanup import clean_take_intermediates
                        try:
                            clean_take_intermediates(cached[0].parent)
                        except (ValueError, OSError) as exc:
                            notify("  Intermediate audio cleanup skipped; accepted speech is retained: "
                                   + safe_error_text(exc, secrets=configured_secrets(config)))
                    notify("  Reusing verified speech with matching text, voice, and generation settings.")
                    return cached
                if continuity is not None and tolerant_history:
                    earlier = speech_cache.find_earlier_history(identity, request=request,
                                                                exclude=continuity.accepted_audio())
                    if earlier is not None:
                        report_worker_activity(notify, "source",
                                               earlier[1].get("engine_metadata", {}).get("render_worker"))
                        notify("  Reusing verified speech; an earlier take in this chapter changed since "
                               "it was recorded (render.history_reuse = \"tolerant\").")
                        return earlier
                # Full original requests remain the IDs of take/provenance
                # directories. They are not the successful audio lookup key.
                # Bind preparation semantics too: an old successful take with
                # different engine input must not bypass the content lookup.
                request = dict(request, synthesis_identity=identity)
                directory = work / "clips" / digest(request)
                from .speech_recovery import recovery_available, recover_speech, split_recovery_text
                from .take_completion import tail_generator

                def recover_or_retry_whole():
                    try:
                        return recover_speech(
                            text, synthesize_part, directory, request, verifier, config,
                            notify=notify, retry_budget=retry_budget,
                            resolution_episode=resolution_episode, voices_by_asset=voices_by_asset,
                            synthesize_plain=generate_plain, synthesize_direction=generate_direction,
                            synthesize_plan_part=generate_plan_part)
                    except SpeechVerificationFailed as exc:
                        # A failed child still needs its own recovery. Only a
                        # completed join can retire the split strategy; provider
                        # outages and deliberate model stops retain their paths.
                        parts = split_recovery_text(text)
                        joined_request = {**request, "recovery": {
                            "version": 1, "strategy": "sentence_split", "parts": parts}}
                        # With or without a resolver: a retry's fresh allowance
                        # makes new whole takes instead of ending at the same join.
                        if (parts is None or exc.request != joined_request
                                or exc.report.get("resolution_action") == "stop"):
                            raise
                        notify("  The joined recording failed verification; returning to whole-speech recovery "
                               "with the remaining shared allowance. The failed split will not be repeated.")
                        started = retry_budget.started(directory, digest(request)) if retry_budget else 0
                        try:
                            return verified_take(
                                text, generate, directory, request, verifier, config,
                                notify=notify, retry_budget=retry_budget, seed_identity=identity,
                                generate_repaired=generate_repaired or _rewrite_callback(synthesize_part),
                                generate_plain=generate_plain, resolution_episode=resolution_episode,
                                generate_direction=generate_direction,
                                generate_plan_part=generate_plan_part,
                                allow_split=False, failed_split_report=exc.report,
                                generate_tail=generate_tail or tail_generator(text, synthesize_part),
                                generate_spelled=generate_spelled)
                        except SpeechVerificationFailed:
                            if retry_budget is None or retry_budget.started(directory, digest(request)) == started:
                                # No whole take was left to make in this run: the join's failure says why.
                                raise exc from None
                            raise

                if (synthesize_part is not None and not _person_chose_take(directory)
                        and recovery_available(directory, request, text, verifier, config,
                                               voices_by_asset=voices_by_asset)):
                    # A whole take a person chose is used as chosen (verified_take
                    # below), never passed over to resume a failed split.
                    result = None
                    if getattr(verifier, "speech_resolver", None) is not None:
                        result = _recheck_saved_whole_take(
                            text, directory, request, verifier, config, notify=notify)
                    if result is None:
                        # Preserve the persisted strategy and verified parts;
                        # never generate more whole takes on this resume path.
                        stop_if_requested()
                        result = recover_or_retry_whole()
                else:
                    sentence_parts = split_recovery_text(text) if synthesize_part is not None else None
                    fallback_parts = (len(sentence_parts) if sentence_parts else
                                      len(request.get("chunk", {}).get("paragraph_turns", []))
                                      if paragraph_split_available else 0)
                    try:
                        result = verified_take(text, generate, directory, request,
                                               verifier, config, notify=notify, retry_budget=retry_budget,
                                               seed_identity=identity,
                                               generate_repaired=generate_repaired or _rewrite_callback(synthesize_part),
                                               generate_plain=generate_plain,
                                               generate_direction=generate_direction,
                                               generate_plan_part=generate_plan_part,
                                               resolution_episode=resolution_episode,
                                               paragraph_split_available=(paragraph_split_available or
                                                   sentence_parts is not None),
                                               fallback_parts=fallback_parts,
                                               generate_tail=generate_tail or tail_generator(text, synthesize_part),
                                               generate_spelled=generate_spelled)
                    except SpeechVerificationFailed as exc:
                        stop_if_requested()
                        if (synthesize_part is None or exc.report.get("resolution_action") == "stop"
                                or (exc.report.get("reasons") != ["text_mismatch"]
                                    and exc.report.get("resolution_action") != "split")
                                or split_recovery_text(text) is None):
                            raise
                        result = recover_or_retry_whole()
                speech_cache.remember(identity, result[1])
                return result
            except RenderBlocked as exc:
                # Keep the subtype and cause; only fill in the failed request
                # when the raise site did not record one.
                if exc.request is None:
                    exc.request = request
                raise
            except ValueError as exc:
                raise RenderBlocked(str(exc), request=request) from exc

    def take(text, generate, request, **options):
        from .role_sampling import chunk_sampling
        with chunk_sampling(chunk, config):
            return sampled_take(text, generate, request, **options)

    def sampled_take(text, generate, request, **options):
        if continuity is None:
            # Direct callers outside a chapter (tools, previews) have no history.
            return execute_take(text, generate, request, **options)
        from .continuity import is_pinnable
        # The chunk's source position: history never includes a later line
        # that another voice's queue accepted first.
        with continuity.transaction(request, pinnable=is_pinnable(chunk), position=number,
                                    heard=speech_cache.heard(request, first=saved_takes.get(chunk.get("chunk_id")))) as bound:
            continuity.bind(digest(speech_cache.identity(bound)))
            result = execute_take(text, generate, bound, **options)
            continuity.accept(*result, tolerate_history=tolerant_history)
            return result

    if "paragraph_turns" in chunk:
        request = _paragraph_request(chunk, voices, engine_identity, config)
        from .speech_traits import performance_direction
        from .performance_runtime import synthesis_direction, is_expressive
        from .performance_compiler import performance_kwargs
        turns = [{"text": turn["spoken_text"], "voice": voices[turn["segment"]["voice_id"]],
                  "direction": synthesis_direction(turn, turn["segment"]["voice_id"]),
                  **performance_kwargs(turn, turn["segment"]["voice_id"])}
                 for turn in chunk["paragraph_turns"]]
        from .speech_identity import paragraph_rewrite_turn
        repaired_turn = paragraph_rewrite_turn(
            request, {voice["asset_hash"]: voice for voice in voices.values()})
        generate_repaired = None
        synthesize_part = None
        generate_plan_part = None
        if len(set(request['voice_assets'].values())) == 1:
            def generate_plan_part(part, path, seed):
                from .clip_repair_contract import part_direction
                prepared = trim_speech_text(part['text'])
                metadata = engine.synthesize(prepared, turns[0]['voice'], path, seed=seed,
                                             direction=part_direction(part))
                return {'synthesis_text': prepared, **metadata}
        if repaired_turn is not None:
            def generate_repaired(text, path, seed):
                from .engines import format_dialogue
                repaired = [dict(repaired_turn, text=text)]
                formatted, _, _ = format_dialogue(repaired)
                metadata = engine.synthesize_dialogue(repaired, path, seed=seed)
                return {"synthesis_text": formatted, **metadata}
            def synthesize_part(text, path, seed):
                prepared = trim_speech_text(text)
                metadata = engine.synthesize(prepared, repaired_turn["voice"], path, seed=seed,
                                             direction=repaired_turn["direction"])
                return {"synthesis_text": prepared, **metadata}
        if is_expressive(chunk):
            # A spelling/split repair needs a newly bound scoped plan. Preserve
            # ordinary retries and complete-take review without silently losing
            # controls in the legacy text-only recovery callbacks.
            generate_repaired = synthesize_part = generate_plan_part = None
        notify(f"  Chunk {number}/{total}: checking paragraph cache "
               f"({len(turns)} passages, {len(request['voice_assets'])} voices)")
        from .take_completion import paragraph_tail
        wav, accepted = take(chunk["spoken_text"],
            lambda path, seed: engine.synthesize_dialogue(turns, path, seed=seed), request,
            generate_repaired=generate_repaired, synthesize_part=synthesize_part,
            generate_plan_part=generate_plan_part,
            # A one-voice paragraph that stopped early keeps its start.
            generate_tail=paragraph_tail(chunk, turns, engine.synthesize_dialogue))
        acceptance = dict(chunk_id=chunk["chunk_id"], **{key: accepted[key] for key in
            ("audio_sha256", "request_hash", "validation_key", "report")})
        return dict(chunk, wav_path=str(wav)), acceptance

    from .speech_traits import performance_direction
    from .performance_runtime import synthesis_direction, is_expressive
    from .performance_compiler import performance_kwargs
    # Formatting at the edges is not speech. Keep the original chunk for
    # verification, request/cache identity, and source synchronization.
    synthesis_text = trim_speech_text(chunk["spoken_text"])
    if is_expressive(chunk):
        synthesis_text = chunk["spoken_text"]
    speakers = chunk_speakers(chunk)
    lanes = []
    for lane_number, speaker in enumerate(speakers, 1):
        voice = voices[speaker["voice_id"]]
        direction = synthesis_direction(chunk, speaker["voice_id"])
        expressive_options = performance_kwargs(chunk, speaker["voice_id"])
        request = _speech_request(chunk, voice, engine_identity, config,
                                  performer=speaker if len(speakers) > 1 else None)
        lane_label = f", simultaneous speaker {lane_number}/{len(speakers)}" if len(speakers) > 1 else ""
        notify(f"  Chunk {number}/{total}{lane_label}: checking speech cache ({speaker['voice_id']})")
        def generate(path, seed, v=voice):
            metadata = engine.synthesize(synthesis_text, v, path, seed=seed, direction=direction,
                                         **expressive_options)
            return {"synthesis_text": synthesis_text, **metadata}

        def synthesize_part(text, path, seed, v=voice):
            prepared = trim_speech_text(text)
            metadata = engine.synthesize(prepared, v, path, seed=seed, direction=direction)
            return {"synthesis_text": prepared, **metadata}

        def synthesize_plain(text, path, seed, v=voice, voice_id=speaker["voice_id"]):
            prepared = trim_speech_text(text)
            plain_direction = deepcopy(chunk)
            plain_direction["segment"]["delivery"]["direction"] = ""
            metadata = engine.synthesize(
                prepared, v, path, seed=seed,
                direction=performance_direction(plain_direction, voice_id),
            )
            return {"synthesis_text": prepared, **metadata}

        def synthesize_direction(text, replacement, path, seed, v=voice, voice_id=speaker["voice_id"]):
            prepared = trim_speech_text(text)
            metadata = engine.synthesize(
                prepared, v, path, seed=seed,
                direction=performance_direction(chunk, voice_id, scene_direction=replacement))
            return {"synthesis_text": prepared, **metadata}

        def synthesize_plan_part(part, path, seed, v=voice, performance=None):
            from .clip_repair_contract import part_direction
            prepared = part['text'] if performance is not None else trim_speech_text(part['text'])
            options = ({'performance': performance, 'traits': expressive_options.get('traits', '')}
                       if performance is not None else {})
            metadata = engine.synthesize(prepared, v, path, seed=seed,
                                         direction=part_direction(part), **options)
            if performance is None:
                return {'synthesis_text': prepared, **metadata}
            return metadata

        def synthesize_scoped_part(text, path, seed, v=voice, span=None):
            # One sentence of a line with scoped controls, with exactly its slice of them.
            from ..performance_plan import slice_performance
            if span is None or chunk["spoken_text"][span[0]:span[1]] != text:
                raise ValueError("A sentence part of speech with scoped controls needs its exact span")
            performance = slice_performance(chunk["expressive_performance"], chunk["spoken_text"], *span)
            return engine.synthesize(text, v, path, seed=seed, direction=direction, performance=performance,
                                     traits=expressive_options.get("traits", ""))
        synthesize_scoped_part.needs_span = True

        def check_scoped_span(span):
            # Raises ValueError when the span would cut a control (take_completion asks first).
            from ..performance_plan import slice_performance
            slice_performance(chunk["expressive_performance"], chunk["spoken_text"], *span)
        synthesize_scoped_part.check_span = check_scoped_span

        from .spelling_recovery import plain_spelling_request
        spelled_request = plain_spelling_request(request)

        def generate_spelled(path, seed, v=voice, voice_id=speaker["voice_id"], spelled=spelled_request):
            # The same line with its chosen phoneme tags left out (spelling_recovery).
            spelled_chunk = spelled["chunk"]
            text_sent = (spelled_chunk["spoken_text"] if is_expressive(spelled_chunk)
                         else trim_speech_text(spelled_chunk["spoken_text"]))
            metadata = engine.synthesize(text_sent, v, path, seed=seed,
                                         direction=synthesis_direction(spelled_chunk, voice_id),
                                         **performance_kwargs(spelled_chunk, voice_id))
            return {"synthesis_text": text_sent, **metadata}

        from .speech_recovery import scoped_split_parts
        recovery = ({'generate_plan_part': synthesize_plan_part,
                     **({'generate_spelled': generate_spelled} if spelled_request is not None else {}),
                     **({'synthesize_part': synthesize_scoped_part}
                        if len(speakers) == 1 and scoped_split_parts(chunk) is not None else {})}
                    if is_expressive(chunk) else {
            "synthesize_part": synthesize_part, "generate_plain": synthesize_plain,
            "generate_direction": synthesize_direction, "generate_plan_part": synthesize_plan_part})
        wav, accepted = take(chunk["spoken_text"], generate, request, **recovery)
        lanes.append(dict(speaker, wav_path=str(wav), **{key: accepted[key] for key in
            ("audio_sha256", "request_hash", "validation_key", "report")}))
    if len(lanes) > 1:
        censor_lanes = config.get("censorship", {}).get("enabled", False)
        from .ensemble_plan import lane_recipe
        mixed = prepare_mixture(lanes, work / "mixes", sample_rate=config["render"]["sample_rate"], notify=notify,
                                recipe=lane_recipe(chunk), **({"preserve_lanes": True} if censor_lanes else {}))
        mix, speaker_lanes = mixed["mix"], mixed["speaker_lanes"]
        acceptance = {
            "chunk_id": chunk["chunk_id"], "audio_sha256": mix["audio_sha256"],
            "request_hash": mix["cache_key"], "validation_key": mixture_validation_key(speaker_lanes),
            "report": {"passed": True, "method": "independently_verified_simultaneous_lanes"},
            "speaker_lanes": speaker_lanes, "mix": mix}
        return dict(chunk, wav_path=mixed["wav_path"], mix=mix,
                    speaker_lanes=[{key: lane[key] for key in LANE_FIELDS} for lane in speaker_lanes],
                    **({"censorship_lanes": mixed["censorship_lanes"]} if censor_lanes else {})), acceptance
    lane = lanes[0]
    acceptance = dict(chunk_id=chunk["chunk_id"], **{key: lane[key] for key in
        ("audio_sha256", "request_hash", "validation_key", "report")})
    return dict(chunk, wav_path=lane["wav_path"]), acceptance


def _render_chapter_chunks(chapter, voices, engine, engine_identity, verifier, config, work, *, notify,
                           total_chapters=None, retry_budget=None, take_locks=None, take_locks_guard=None,
                           speech_cache=None, paragraph_split_available=False, scheduler_owner=None,
                           display_total=None, display_ordinal=None):
    """Bound in-flight jobs and restore source order before composing a chapter."""
    chunks = chapter["chunks"]
    if not chunks:
        # No speech work exists: no progress row, continuity, or synthesis to
        # report, so the chapter composes its empty record without any of them.
        return [], []
    from .continuity import ChapterContinuity, require_support
    from .reading_examples import for_work
    require_support(engine)
    from .history_review import load_avoid
    continuity = ChapterContinuity(engine_identity, voices, examples=for_work(work), avoid=load_avoid(work))
    saved_takes = _saved_chapter_takes(work, chapter)
    if retry_budget is None:
        # The chapter service passes a submission-bound budget; this permissive
        # default remains for direct callers such as tools and benchmarks.
        retry_budget = SpeechRetryBudget(retry_paragraphs=True)
    if (take_locks is None) != (take_locks_guard is None):
        raise ValueError("Shared take locks require both the mapping and its guard")
    if take_locks is None:
        take_locks, take_locks_guard = {}, Lock()
    if speech_cache is None:
        from .speech_cache import SpeechCache
        speech_cache = SpeechCache(work, voices)
    # Each take hears earlier accepted takes of its own voices only, so a
    # chapter's takes form per-voice queues (history_dependencies): lines of
    # unrelated voices render at the same time, and chapters overlap too.
    scheduler = getattr(engine, "logical", None)
    resources = getattr(engine, "resources", None)
    owner = scheduler_owner or (None, chapter.get("number", 1))

    with ChapterProgress(chapter.get("number", 1),
                         display_total or total_chapters or chapter.get("number", 1), chunks,
                         notify=notify, parallel=getattr(engine, "max_parallel", 1),
                         ordinal=display_ordinal) as progress:
        def run(index):
            stop_if_requested()
            def transaction():
                admit = getattr(engine, "admit_chunk", None)
                from .progress import working_passage
                with (admit() if callable(admit) else nullcontext()), progress.task(index) as task_notify, \
                        working_passage(task_notify, {"work": str(work), "chapter": chapter.get("number"),
                                                      "block": index + 1,
                                                      "segment_ids": chunk_segment_ids(chunks[index])}):
                    result = _render_chunk(chunks[index], index + 1, len(chunks), voices, engine,
                                           engine_identity, verifier, config, work, take_locks,
                                           take_locks_guard, notify=task_notify, retry_budget=retry_budget,
                                           speech_cache=speech_cache,
                                           continuity=continuity, saved_takes=saved_takes,
                                           paragraph_split_available=paragraph_split_available)
                    if result[0].get("wav_path"):
                        # The live book view: this passage has its take now, before its chapter is assembled.
                        from .progress import report_take_accepted
                        report_take_accepted(task_notify, {
                            "work": str(work), "chapter": chapter.get("number"),
                            "chunk_id": chunks[index]["chunk_id"],
                            "segment_ids": chunk_segment_ids(chunks[index]), "audio": result[0]["wav_path"]})
                    return result
            if resources is not None:
                # Every logical runner carries its chapter's resource scope
                # before any take-lock work, so leaf operations route to the
                # pipeline lanes under the shared owner key.
                from .render_resource_context import resource_scope
                with resource_scope(resources, owner):
                    return transaction()
            return transaction()

        if scheduler is not None:
            # One shared FIFO scheduler admits only this chapter's
            # next transaction; other chapters' transactions overlap with it.
            # Results return in source order, and the first terminal failure
            # closes the chapter's admission before new work starts.
            from .continuity import history_dependencies
            from .render_chapter_flow import collect_chapter, retire_owner
            try:
                results = collect_chapter(scheduler, owner, len(chunks), run,
                                          dependencies=history_dependencies(chunks))
            finally:
                retire_owner(scheduler, owner)
        else:
            results = [run(index) for index in range(len(chunks))]
        stop_if_requested()
        clips = [result[0] for result in results]
        acceptance = [result[1] for result in results if result[1] is not None]
        if config.get("censorship", {}).get("enabled", False):
            from .censorship_runtime import prepare_chapter_censorship
            clips = prepare_chapter_censorship(
                clips, acceptance, config["censorship"], verifier=verifier,
                cache_dir=Path(work) / "censorship-alignment", notify=notify)
        render = config.get("render", {})
        if (verifier is not None and render.get("normalize_pauses", True)
                and render.get("normalize_take_pauses", True)):
            from .take_pauses import align_missing_timings
            clips = align_missing_timings(clips, acceptance, verifier,
                                          Path(work) / "pause-word-timings", notify=notify)
        return clips, acceptance


def _render_chapter_with_recovery(bundle, chapter, voices, engine, engine_identity,
                                verifier, config, work, *, notify, retry_budget=None, speech_cache=None,
                                take_locks=None, take_locks_guard=None, scheduler_owner=None,
                                display_total=None, display_ordinal=None):
    """Split only exhausted paragraph performances, retaining verified work."""
    from .paragraph_recovery import record_paragraph_fallback

    if retry_budget is None:
        retry_budget = SpeechRetryBudget()
    recoverable = SPLIT_RECOVERABLE
    while True:
        stop_if_requested()
        try:
            clips, acceptance = _render_chapter_chunks(
                chapter, voices, engine, engine_identity, verifier, config, work,
                notify=notify, total_chapters=len(bundle["chapters"]), retry_budget=retry_budget,
                speech_cache=speech_cache, paragraph_split_available=True,
                take_locks=take_locks, take_locks_guard=take_locks_guard,
                scheduler_owner=scheduler_owner, display_total=display_total,
                display_ordinal=display_ordinal)
            return chapter, clips, acceptance
        except SpeechVerificationFailed as exc:
            stop_if_requested()
            request, report = exc.request, exc.report
            reasons = report.get("reasons", [])
            chunk = request.get("chunk", {})
            drama3_split = (report.get("resolution_action") == "split"
                            and reasons == ["generation_or_verification_error"]
                            and _drama3_truncation(report))
            if (request.get("kind") != "paragraph_speech"
                    or report.get("resolution_action") == "stop"
                    or not isinstance(reasons, list) or not reasons
                    or (not drama3_split and any(reason not in recoverable for reason in reasons))
                    or text_confirmation_unavailable(report)
                    or not any(item == chunk for item in chapter["chunks"])):
                raise
            # Record before any child generation so an interruption cannot
            # re-form the failed group on the next invocation. This changes
            # synthesis boundaries, never the script, voices, or quality gates.
            try:
                record_paragraph_fallback(work, request)
            except (ValueError, OSError) as error:
                raise RenderBlocked(f"Could not save paragraph recovery: {error}") from error
            new_plan = make_render_plan(bundle, config)
            replacement = next(item for item in new_plan["chapters"] if item["id"] == chapter["id"])
            if (new_plan["errors"] or any(item["chunk_id"] == chunk["chunk_id"]
                                         for item in replacement["chunks"])
                    or "".join(item["spoken_text"] for item in chapter["chunks"])
                       != "".join(item["spoken_text"] for item in replacement["chunks"])):
                raise RenderBlocked("Paragraph recovery did not preserve the complete speech plan") from exc
            notify(f"  Paragraph failed verification; retrying its {len(chunk['paragraph_turns'])} "
                   "passages separately with their assigned voices. Verified clips are retained.")
            chapter = replacement


def _publish_chapter_link(config, composed, *, notify):
    """Point a stable chapter-links/chapter-NN name at the finished chapter file."""
    encoded = composed.get("encoded_path")
    if not encoded:
        return
    try:
        links = Path(config["render"]["output_dir"]) / "chapter-links"
        encoded = Path(encoded)
        suffix = encoded.suffix
        name = composed.get("audio_stem") or f"chapter-{composed['track_number']:02d}"
        link = links / f"{name}{suffix}"
        relative = os.path.relpath(encoded, links)
        if link.exists() and not link.is_symlink():
            notify(f"Chapter link not created: {link} already exists")
            return
        if link.is_symlink() and os.readlink(link) == relative:
            return
        temporary = links / f".{name}{suffix}.link"
        if temporary.is_symlink():
            temporary.unlink()  # a run stopped between making it and putting it in place
        links.mkdir(parents=True, exist_ok=True)
        os.symlink(relative, temporary)
        os.replace(temporary, link)
        notify(f"Chapter link updated: {link.name} -> {relative}")
    except OSError as exc:
        notify(f"Could not create the chapter link: {exc}")


def _publish_work_chapter_link(config, composed, *, notify):
    """Expose a completed local chapter outside publication during a run."""
    settings = config["render"]
    _publish_chapter_link({"render": dict(settings, output_dir=settings["work_dir"])}, composed, notify=notify)


def _link_completed_chapters(work, records, *, notify):
    """Backfill meaningful work filenames and chapter links from valid checkpoints."""
    from .chapter_cache import load_chapter
    work = Path(work)
    for checkpoint in records:
        audio = checkpoint.get("audio_file")
        if not isinstance(audio, str) or not audio:
            continue
        cached = load_chapter(work / "chapters" / checkpoint["cache_key"])
        suffix = cached["settings"]["chapter_format"]
        base = cached["cache_directory"]
        from .chapter_cache import chapter_audio_stem
        wav = f"{chapter_audio_stem(cached)}.wav"
        encoded = f"{chapter_audio_stem(cached)}.{suffix}"
        record = dict(cached, wav_path=str(Path(base) / wav), encoded_path=str(Path(base) / encoded))
        legacy_names = set()
        if Path(audio) != Path(record["encoded_path"]):
            legacy_names.add(Path(audio).name)
        legacy_names.update({"chapter.wav", f"chapter.{suffix}"})
        if Path(base) == Path(audio).parent:
            legacy_names.add(Path(audio).name)
        for name in legacy_names:
            if name != Path(name).name:
                raise ValueError("Saved chapter filename must be a plain file")
            path = Path(base) / name
            if path.is_symlink() or not path.is_file():
                continue
            digest = file_hash(path)
            if name.endswith(".wav"):
                expected = cached["pcm_sha256"]
            else:
                expected = cached["encoded_sha256"]
            if digest != expected:
                raise ValueError(f"Saved chapter audio failed integrity checks: {path}")
            target = Path(base) / (wav if name.endswith(".wav") else encoded)
            if target.exists() or target.is_symlink():
                raise ValueError(f"Cannot rename chapter audio without replacing an existing file: {target}")
            path.rename(target)
        _publish_work_chapter_link(config, record, notify=notify)


def _publish_chapter_links(config, rendered, *, notify):
    """After publication, link each chapter to its copy inside the output."""
    output = Path(config["render"]["output_dir"])
    for composed in rendered:
        encoded = composed.get("encoded_path")
        if not encoded:
            continue
        published = output / "chapters" / (
            (composed.get("audio_stem") or f"chapter-{composed['track_number']:04d}") + Path(encoded).suffix)
        _publish_chapter_link(config, dict(composed, encoded_path=str(published)), notify=notify)


def render(bundle, config, engine, verifier, *, notify=print, chapters_only=False,
           voice_store_override=None, on_synthesis_ready=None,
           chapter_coordinators=None, queue_position=0):
    """Render a book; on a terminal, chapters keep live rows below scrolling logs."""
    from .progress import live_board, report_book_state
    with live_board(notify) as notify:
        book = Path(bundle["directory"]).name
        report_book_state(notify, book, "rendering")
        try:
            result = _render(bundle, config, engine, verifier, notify=notify, chapters_only=chapters_only,
                             voice_store_override=voice_store_override, on_synthesis_ready=on_synthesis_ready,
                             chapter_coordinators=chapter_coordinators, queue_position=queue_position)
        except BaseException as error:
            # A person stopping the run, or cancelling or refreshing this book, is
            # not a failure of it. A failure carries its own error (type, message,
            # where), never the book's last log line.
            from .interrupts import stop_requested
            if isinstance(error, KeyboardInterrupt) or stop_requested():
                report_book_state(notify, book, "stopped")
            else:
                from .diagnostics import format_fatal
                report_book_state(notify, book, "failed",
                                  error=format_fatal(error, configured_secrets(config)))
            raise
        report_book_state(notify, book, "done")
        return result


def _render(bundle, config, engine, verifier, *, notify, chapters_only, voice_store_override,
            on_synthesis_ready=None, chapter_coordinators=None, queue_position=0):
    from .continuity import require_support
    require_support(engine, notify=notify)
    run_started = monotonic()
    retry_budget = SpeechRetryBudget()
    from .pool import bind_engine_verifier
    verifier = bind_engine_verifier(engine, verifier)
    config, plan, store = _preflight(
        bundle, config, chapters_only=chapters_only,
        capabilities=getattr(engine, "capabilities", None) or {},
        voice_store_override=voice_store_override)
    from .performance_runtime import require_engine_support
    require_engine_support(plan, engine)
    work = Path(config["render"]["work_dir"])
    lock = _start_run(work, plan, "chapters" if chapters_only else "render")
    # A run shell lists every chapter of the render from the start, marking
    # those with a checkpoint from an earlier run (checked when reached).
    from .progress import report_chapter_plan, report_chapter_state
    book_key = Path(bundle["directory"]).name
    from .spoken_ending import is_opening
    report_chapter_plan(notify, book_key, lambda: [
        {"number": chapter["number"], "title": chapter["title"], "blocks": len(chapter["chunks"]),
         "saved": checkpoint_path(work, chapter).is_file(), "first": is_opening(chapter)}
        for chapter in plan["chapters"]])
    # Display counts cover chapters with speech work only: a zero-chunk chapter
    # renders nothing and stays hidden from plain output, like the M4B it never
    # joins. Source numbers are untouched; the ordinal is the visible position.
    spoken_ordinals = {}
    spoken_total = 0
    for index, item in enumerate(plan["chapters"]):
        if item["chunks"]:
            spoken_total += 1
            spoken_ordinals[index] = spoken_total
    book_lock = None
    voice_lock = None
    assembly_executor = None
    retries = retry_thread = None
    retry_threads = []
    try:
        book_lock = _lock_book_audio(bundle)
        # Passages whose used take a person marked bad lose that take before
        # any chapter checkpoint or the speech cache can reuse it.
        from .take_review import retire_all_judged_bad
        try:
            rejected = retire_all_judged_bad(work)
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Could not read the takes marked while listening: {exc}") from exc
        if rejected:
            notify(f"Rendering {len(rejected)} passage(s) again whose used take you marked bad.")
        # Takes in use whose chosen pronunciation was heard with its syllables
        # rearranged (accepted before the check existed) are rendered again.
        from .name_shape import retire_misread
        try:
            misread = retire_misread(work)
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Could not check the takes in use for misread names: {exc}") from exc
        if misread:
            notify(f"Rendering {len(misread)} passage(s) again whose chosen pronunciation was heard "
                   "with its syllables rearranged.")
        # Best-effort takes in use that say a number wrong, leave out the label
        # opening their line or skip words (chosen before that was refused) are rendered again.
        from .acceptance_gate import retire_unsaid
        try:
            unsaid = retire_unsaid(work)
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Could not check the takes in use for wrong numbers and skipped words: {exc}") from exc
        if unsaid:
            notify(f"Rendering {len(unsaid)} passage(s) again whose best-effort or rescued take says a number wrong, "
                   "leaves out its opening label or skips words.")
        # Takes in use carrying a steady high-pitched tone (accepted before the
        # check existed) are rendered again, so later takes stop hearing it.
        from .steady_tone import retire_tonal
        try:
            tonal = retire_tonal(work, notify=notify)
        except (ValueError, OSError) as exc:
            raise RenderBlocked(f"Could not check the takes in use for a steady tone: {exc}") from exc
        if tonal:
            notify(f"Rendering {len(tonal)} passage(s) again whose take carries a steady high-pitched tone.")
        from .voice_clones import cast_voices  # a person's clones are made from their base voices
        profiles = {voice["id"]: voice for voice in cast_voices(bundle, config)}
        voice_lock = store.lock()
        store.persist_aliases()
        # Render makes no voice: every voice is made (designed, cloned) and troubleshot in cast.
        unmade = [voice_id for voice_id in plan["voice_ids"] if store.load(store.canonical_id(voice_id)) is None]
        if unmade:
            raise RenderBlocked(missing_voices_message(bundle, unmade))
        # A sample is sent with the words it read, never the recognizer's transcript, and says no
        # word whose reading a person chose (sample_scripts.review_book fixes them before render).
        from .sample_scripts import problems
        unsafe = problems(bundle, config, store, plan["voice_ids"])
        if unsafe:
            raise RenderBlocked("These voices' samples cannot be sent to Drama 3 yet; open cast for this book "
                                "(or the book that chose the voice) to fix or remake them: "
                                + "; ".join(f"{voice_owner(bundle, voice_id)}: {reason}"
                                            for voice_id, reason in unsafe.items()))
        voices = {}
        for voice_id in plan["voice_ids"]:
            stop_if_requested()
            voices[voice_id] = ensure_voice(
                store, voice_id, profiles.get(store.canonical_id(voice_id), profiles[voice_id]),
                engine, verifier, config, work, notify=notify, bundle=bundle)
        voice_lock.rmdir()
        voice_lock = None
        stop_if_requested()
        _attach_murmurs(plan, voices, config, work, notify=notify)
        if on_synthesis_ready is not None and chapter_coordinators is None:
            on_synthesis_ready()
        rendered, acceptance = [], []
        engine_identity, verifier_identity = engine.identity, verifier.identity
        from .speech_cache import SpeechCache
        speech_cache = SpeechCache(work, voices)
        scheduler = getattr(engine, "logical", None)
        chapter_limit = 1
        if scheduler is not None:
            from .render_pipeline_config import effective_scheduling
            chapter_limit = effective_scheduling(config)["chapter_concurrency"]
        from .node_activity import ACTIVITY
        # How many chapters may render at once (shared by every book in a queue).
        ACTIVITY.set_chapter_capacity(getattr(chapter_coordinators, "capacity", None) or chapter_limit)
        assembly_executor = ThreadPoolExecutor(
            max_workers=2 if scheduler is not None else 1, thread_name_prefix="audiobook-assemble")
        pending_assembly = {}  # manifest index -> (future, acceptance, label, started)
        composed_records = {}  # manifest index -> (composed, chapter_acceptance)
        chapter_failures = {}  # chapter number -> persisted failure reason
        plan_lock = Lock()
        # Take locks are shared across every chapter of this run, local and
        # remote alike, so duplicate work coordinates instead of racing.
        take_locks, take_locks_guard = {}, Lock()
        run_key = digest(plan)[:12]
        rank_group = getattr(scheduler, "set_group_rank", None)
        if callable(rank_group):
            # A render queue's earlier book takes the workers first, block by
            # block, not only when its chapters start.
            rank_group(run_key, queue_position)
        if config.get("_link_checkpoint_records") is not None:
            _link_completed_chapters(work, config["_link_checkpoint_records"], notify=notify)

        def completed(index, composed, chapter_acceptance, chapter_label, chapter_started, reused=False):
            composed_records[index] = (composed, chapter_acceptance)
            report_chapter_state(notify, book_key, plan["chapters"][index]["number"], "done", reused=reused)
            if not plan["chapters"][index]["chunks"]:
                return
            ready = sum(1 for done_index in composed_records if plan["chapters"][done_index]["chunks"])
            notify(f"=== Completed {chapter_label} in {format_duration(monotonic() - chapter_started)}; "
                   f"run elapsed {format_duration(monotonic() - run_started)} "
                   f"({ready} / {spoken_total} selected chapters ready). ===")

        reported_assembly = set()  # manifest indexes whose assembly failure was already shown

        def assembly_failure(error, label):
            if isinstance(error, (RenderBlocked, OSError, ChapterAudioFailed)):
                return error if isinstance(error, RenderBlocked) else RenderBlocked(f"Assembling {label} failed: {error}")
            return unexpected_chapter_error(error, label)

        def assembled(done, index, label):
            """A chapter shows done as soon as its own assembly is saved, or failed as soon as it fails."""
            if done.cancelled():
                return
            error = done.exception()
            if error is None:
                report_chapter_state(notify, book_key, plan["chapters"][index]["number"], "done")
            elif isinstance(error, Exception):
                with plan_lock:
                    reported_assembly.add(index)
                try:
                    chapter_failed(index, plan["chapters"][index], label, assembly_failure(error, label))
                except Exception:
                    with plan_lock:
                        reported_assembly.discard(index)  # finish_completed shows it instead

        def finish_completed(final=False):
            # Publication, notification, and checkpoint bookkeeping stay in
            # manifest order even when chapters complete out of order.
            for index in sorted(pending_assembly):
                future, chapter_acceptance, chapter_label, chapter_started = pending_assembly[index]
                if not final and not future.done():
                    continue
                del pending_assembly[index]
                try:
                    composed = future.result()
                except Exception as exc:
                    # Assembling one chapter failed (a corrupt saved take, FFmpeg on its
                    # audio, or an unexpected error): that chapter fails like a failed
                    # render, not the book. It was shown when it happened (assembled).
                    with plan_lock:
                        shown = index in reported_assembly
                    if not shown:
                        chapter_error(index, assembly_failure(exc, chapter_label))
                    continue
                completed(index, composed, chapter_acceptance, chapter_label, chapter_started)

        def compose(chapter, clips, context, chapter_acceptance):
            composed = prepare_chapter(
                _tagged_chapter(bundle, chapter),
                clips, work / "chapters", book=bundle["source"]["book"],
                render_settings=config["render"], context=context, notify=notify,
                acceptance=chapter_acceptance,
                **({"censorship_policy": config["censorship"]}
                   if config.get("censorship", {}).get("enabled", False) else {}))
            with plan_lock:
                _save_checkpoint(work, chapter, composed, context, chapter_acceptance)
                _publish_work_chapter_link(config, composed, notify=notify)
            return composed

        def chapter_failed(chapter_index, chapter, chapter_label, exc):
            """Record one chapter's failure and offer a run shell its passage, takes and a retry."""
            stop_if_requested()
            reason = safe_error_text(exc, secrets=configured_secrets(config))
            linkage = _failure_linkage(exc)
            try:
                passage = _failure_passage(bundle, chapter, linkage)
            except Exception:  # where the passage sits is a convenience; the failure is still reported
                passage = {}
            failure = {"number": chapter["number"], "error_type": type(exc).__name__,
                       "error": reason, **linkage, **passage,
                       **({"unexpected": True} if getattr(exc, "unexpected", False) else {})}
            with plan_lock:
                chapter_failures[chapter["number"]] = failure
            notify(f"=== Failed {chapter_label}: {reason}; continuing remaining chapters. ===")
            from .progress import report_chapter_failure
            repair = None
            if retries is not None and failure.get("request_hash"):
                # The shell can play this passage's takes and accept one a person judges good.
                from .take_review import TakeReview
                try:
                    repair = TakeReview(work, config, verifier, failure["request_hash"],
                                        book=bundle.get("directory"))
                except Exception as error:  # the failure is shown and retryable without its takes
                    notify(f"  Its takes cannot be listed: {safe_error_text(error, secrets=configured_secrets(config))}")
            try:
                text = _failure_text(chapter, linkage)
            except Exception:
                text = None
            report_chapter_failure(notify, failure, retry=(
                None if retries is None else lambda index=chapter_index: retries.request(index)),
                repair=repair, passage=text)

        def process(chapter_index, budget=None):
            """One chapter. Any error of its own, a verification outage included, is shown at once as this
            chapter's failure and the other chapters carry on; only a stop (a person's, or a book's cancel)
            ends the run."""
            try:
                return process_chapter(chapter_index, budget)
            except Exception as exc:
                chapter_error(chapter_index, exc)

        def chapter_error(chapter_index, exc):
            """Show one chapter's error as its failure; never lets it pass unseen, even if showing it fails."""
            chapter = plan["chapters"][chapter_index]
            try:
                label = _chapter_label(bundle, chapter)
            except Exception:
                label = f"chapter {chapter.get('number')}"
            failure = exc if isinstance(exc, RenderBlocked) else unexpected_chapter_error(exc, label)
            try:
                chapter_failed(chapter_index, chapter, label, failure)
            except Exception as report_error:
                # The failure is still this chapter's: recorded for the run's summary and said in plain words.
                reason = safe_error_text(failure, secrets=configured_secrets(config))
                with plan_lock:
                    chapter_failures.setdefault(chapter["number"], {
                        "number": chapter["number"], "error_type": type(failure).__name__, "error": reason,
                        **({"unexpected": True} if getattr(failure, "unexpected", False) else {})})
                notify(f"=== Failed {label}: {reason}; continuing remaining chapters. (Its details could not "
                       f"be shown: {type(report_error).__name__}: "
                       f"{safe_error_text(report_error, secrets=configured_secrets(config))}) ===")

        def process_chapter(chapter_index, budget=None):
            chapter = plan["chapters"][chapter_index]
            stop_if_requested()
            chapter_started = monotonic()
            chapter_label = _chapter_label(bundle, chapter)
            if chapter.get("ignored"):
                # No synthesis, no checkpoint read, and no checkpoint write:
                # a pre-ignore checkpoint stays untouched for a later unignore.
                completed(chapter_index, _compose_ignored_chapter(bundle, chapter, config, notify=notify),
                          [], chapter_label, chapter_started)
                return
            audible = bool(chapter["chunks"])
            context = _chapter_context(bundle, chapter, config, voices, engine_identity, verifier_identity)
            saved = _read_checkpoint(work, chapter)
            composed = None
            # Display title and track-total changes restore under their proven
            # saved plan context, then retag the same verified PCM.
            restore_context = (_display_restore_context(saved, context, chapter)
                               if saved is not None else context)
            # Why this chapter needs new audio, said in the log (chapter_changes).
            why = "it has no saved version"
            if saved is not None:
                from .chapter_changes import why_rendered
                differences = _chapter_audio_differences(saved["context"], restore_context)
                if differences:
                    why = why_rendered(saved["context"], restore_context, differences,
                                       owner=lambda voice_id: voice_owner(bundle, voice_id))
                elif not _saved_chapter_clips_present(work, saved):
                    why = "some of its saved takes are missing or were replaced"
                elif not _saved_chapter_engines_match(work, saved, context["engine"], chapter, config):
                    why = "some of its takes were made with a different speech model"
                else:
                    try:
                        composed, chapter_acceptance = _restore_chapter(
                            work, chapter, saved, restore_context, voices, config, speech_cache=speech_cache,
                            notify=notify)
                    except ChapterNeedsRendering as exc:
                        why = exc.reason
                    else:
                        if restore_context is not context:
                            composed = _retag_chapter(work, composed, chapter, context, bundle, config, notify=notify)
                            with plan_lock:
                                _save_checkpoint(work, chapter, composed, context, chapter_acceptance)
                                _publish_work_chapter_link(config, composed, notify=notify)
                        if audible:
                            notify(f"Reusing completed {chapter_label}: {chapter['title']}; nothing in it changed "
                                   f"({composed['encoded_path']})")
            if composed is None:
                report_chapter_state(notify, book_key, chapter["number"], "rendering", why=why)
                if audible:
                    notify(f"{chapter_label[:1].upper()}{chapter_label[1:]} needs new audio: {why}. "
                           "Takes that still match are reused.")
                    notify(f"Processing {chapter_label}: {chapter['title']} ({len(chapter['chunks'])} blocks)")
                try:
                    rendered_chapter, clips, chapter_acceptance = _render_chapter_with_recovery(
                        bundle, chapter, voices, engine, engine_identity, verifier, config, work,
                        notify=notify, retry_budget=budget or retry_budget, speech_cache=speech_cache,
                        take_locks=take_locks, take_locks_guard=take_locks_guard,
                        scheduler_owner=(run_key, chapter["number"]),
                        display_total=spoken_total, display_ordinal=spoken_ordinals.get(chapter_index))
                except RenderBlocked as exc:
                    # Every chapter render failure, a verification outage included, is this
                    # chapter's: it is shown now and the other chapters keep rendering (an
                    # outage keeps its saved audio, so a retry re-verifies it without new takes).
                    chapter_failed(chapter_index, chapter, chapter_label, exc)
                    return
                if rendered_chapter != chapter:
                    with plan_lock:
                        plan["chapters"][chapter_index] = rendered_chapter
                        write_json(work / "runs" / digest(plan) / "plan.json", plan)
                chapter = rendered_chapter
                context = _chapter_context(bundle, chapter, config, voices, engine_identity, verifier_identity)
                stop_if_requested()
                from .chapter_changes import describe_changes, passage_changes
                changed, passages = passage_changes(saved["acceptance"] if saved is not None else None,
                                                    chapter_acceptance)
                if audible:
                    notify(f"{chapter_label[:1].upper()}{chapter_label[1:]}: "
                           f"{describe_changes(changed, passages, saved=saved is not None)}.")
                if scheduler is None:
                    # Legacy keeps exactly one outstanding assembly, in order.
                    finish_completed(final=True)
                report_chapter_state(notify, book_key, chapter["number"], "assembling", why=why,
                                     changed=changed, passages=passages)
                future = assembly_executor.submit(compose, chapter, clips, context, chapter_acceptance)
                # Publication bookkeeping stays in manifest order (finish_completed),
                # but a chapter is shown done as soon as its own assembly is saved.
                future.add_done_callback(lambda done, index=chapter_index, label=chapter_label: assembled(
                    done, index, label))
                pending_assembly[chapter_index] = (future, chapter_acceptance, chapter_label, chapter_started)
            else:
                completed(chapter_index, composed, chapter_acceptance, chapter_label, chapter_started, reused=True)

        # A run shell can ask to render a failed chapter again while the run
        # continues (plain and custom notify never offer retries). A retried
        # chapter goes to the front of the queue: its own coordinator starts
        # at once, its clips dispatch ahead of every waiting clip, and a
        # sequential engine renders it next. Each retry gets a fresh retry
        # allowance, as a rerun would.
        from .progress import offers_chapter_retries
        retry_errors = []
        sequential = scheduler is None and chapter_coordinators is None
        if offers_chapter_retries(notify):
            from .render_chapter_flow import ChapterRetries
            retries = ChapterRetries()

            def run_retry(index):
                number = plan["chapters"][index]["number"]
                owner = (run_key, number)
                prioritize = getattr(scheduler, "set_priority", None)
                try:
                    with plan_lock:
                        chapter_failures.pop(number, None)
                    notify(f"Retrying {_chapter_label(bundle, plan['chapters'][index])} first, "
                           "with a fresh retry allowance.")
                    if callable(prioritize):
                        prioritize(owner)
                    process(index, budget=SpeechRetryBudget())
                except Exception as error:  # noqa: BLE001 - a retry a person asked for fails only its chapter
                    # process shows every error of its own; this is only reached if that failed too.
                    chapter_error(index, error)
                except BaseException as error:  # noqa: BLE001 - re-raised by the run after the drain
                    retry_errors.append(error)
                    retries.close()
                finally:
                    if callable(prioritize):
                        prioritize(owner, False)
                    retries.done()

            def dispatch_retries():
                import contextvars
                while (index := retries.take()) is not None:
                    thread = Thread(target=contextvars.copy_context().run, args=(run_retry, index),
                                    name=f"chapter-retry-{plan['chapters'][index]['number']}", daemon=True)
                    retry_threads.append(thread)
                    thread.start()

            def run_waiting_retries():
                """Sequential engines: render every requested retry now, before the next chapter."""
                while (index := retries.take_nowait()) is not None:
                    run_retry(index)
                    if retry_errors:
                        raise retry_errors[0]

            # A person who changes the take a finished chapter uses asks for
            # that chapter to be rebuilt from its clips; it goes to the front too.
            index_by_number = {chapter["number"]: index for index, chapter in enumerate(plan["chapters"])}
            from .progress import report_rebuild_handler
            report_rebuild_handler(notify, lambda number: number in index_by_number
                                   and retries.request(index_by_number[number]))
            if not sequential:
                import contextvars
                retry_thread = Thread(target=contextvars.copy_context().run, args=(dispatch_retries,),
                                      name="chapter-retries", daemon=True)
                retry_thread.start()
        if sequential:
            for chapter_index in range(len(plan["chapters"])):
                stop_if_requested()
                finish_completed()
                if retries is not None:
                    run_waiting_retries()
                process(chapter_index)
        else:
            # Bounded chapter coordinators share one logical scheduler; only a
            # stop closes the run's admission (started chapters drain), and a
            # chapter's own error is shown at once through chapter_error.
            from .render_chapter_flow import ChapterRunAdmission, run_units
            run_units([lambda index: process(index) for index in range(len(plan["chapters"]))],
                      chapter_limit, ChapterRunAdmission(), coordinator_pool=chapter_coordinators,
                      priority=queue_position,
                      on_submitted=on_synthesis_ready if chapter_coordinators is not None else None,
                      on_error=chapter_error)
        finish_completed(final=True)
        if retries is not None:
            # Hold while the person retries failed chapters; finishing (or a
            # stop) lets the run report what still failed, as it always has.
            from .progress import report_retry_hold
            while True:
                if sequential:
                    run_waiting_retries()
                retries.wait_idle(stop_check=stop_if_requested)
                finish_completed(final=True)
                if retry_errors:
                    raise retry_errors[0]
                if not chapter_failures:
                    break
                report_retry_hold(notify, retries.release, len(chapter_failures))
                if not retries.wait_for_request(stop_check=stop_if_requested):
                    break
            retries.wait_idle(stop_check=stop_if_requested)
            finish_completed(final=True)
            report_retry_hold(notify, None, 0)
        rendered = [composed_records[index][0] for index in sorted(composed_records)]
        acceptance = [record for index in sorted(composed_records)
                      for record in composed_records[index][1]]
        stop_if_requested()
        if chapter_failures:
            raise ChaptersRenderFailed(
                [chapter_failures[number] for number in sorted(chapter_failures)])
        if chapters_only:
            result = {
                "format": "audiobook-chapters", "version": 1, "status": "chapters_complete",
                "partial_book": plan["partial_book"], "chapter_count": len(rendered),
                "chapters": [{"number": c["number"], "title": c["title"], "audio_file": c["encoded_path"],
                              "cache_directory": c["cache_directory"]} for c in rendered],
            }
            # Ignored chapters write no checkpoint: the display count covers
            # the chapters this run actually saved, while the machine chapter
            # count keeps every composed record.
            checkpointed = len([chapter for chapter in plan["chapters"] if not chapter.get("ignored")])
            notify(f"Saved {checkpointed} chapter checkpoint(s) in {work / 'completed-chapters'}. "
                   "Use assemble to create the M4B.")
        else:
            from .progress import report_book_state
            report_book_state(notify, Path(bundle["directory"]).name, "assembling")
            result = _package(bundle, config, plan, store, voices, rendered, acceptance,
                              engine_identity, verifier_identity, notify=notify)
        write_json(work / "status.json", {
            "status": result["status"], "plan_hash": digest(plan),
            "output": None if chapters_only else config["render"]["output_dir"],
            "chapters": [c["number"] for c in rendered]})
        return result
    except BaseException as exc:
        _failed_run(work, exc, notify)
        raise
    finally:
        if retries is not None:
            retries.close()
            if retry_thread is not None:
                retry_thread.join()
            for thread in retry_threads:
                thread.join()
        if assembly_executor is not None:
            assembly_executor.shutdown(wait=True, cancel_futures=True)
        if voice_lock is not None:
            voice_lock.rmdir()
        if book_lock is not None:
            book_lock.rmdir()
        lock.rmdir()


def assemble(bundle, config, *, notify=print, chapters_only=False, alignment_verifier_factory=None,
             ending_components=None):
    """Recompose verified clips and publish without loading a synthesis model.

    Censorship changes rebuild PCM from originals. Optional ASR alignment is
    lazy and separate from speech acceptance; existing timing needs no model.
    The one exception is a spoken opening or ending that is missing or out of
    date (a book rendered before it existed, or reworded):
    ``ending_components()`` returns ``(engine, verifier)`` to render and
    verify only those lines (loaded once for both), and without it assembly
    stops and says to render.
    """
    if ending_components is not None:
        loaded = []
        load_components = ending_components
        def ending_components():
            if not loaded:
                loaded.append(load_components())
            return loaded[0]
    config, plan, store = _preflight(bundle, config, chapters_only=chapters_only)
    work = Path(config["render"]["work_dir"])
    lock = _start_run(work, plan, "assemble")
    book_lock = None
    alignment_verifier = None
    def get_alignment_verifier():
        nonlocal alignment_verifier
        if alignment_verifier is None:
            if alignment_verifier_factory is None:
                raise RenderBlocked("Censorship needs word alignment; rerun assemble through the CLI with a configured verifier. Original speech is retained.")
            alignment_verifier = alignment_verifier_factory()
        return alignment_verifier
    try:
        book_lock = _lock_book_audio(bundle)
        voices = {voice_id: store.load(voice_id) for voice_id in plan["voice_ids"]}
        missing = [key for key, value in voices.items() if value is None]
        if missing:
            raise RenderBlocked("Selected voices are missing: " + ", ".join(missing))
        records = [None if chapter.get("ignored") else _read_checkpoint(work, chapter)
                   for chapter in plan["chapters"]]
        from .spoken_ending import is_credits
        missing = [chapter["number"] for chapter, record in zip(plan["chapters"], records)
                   if record is None and not chapter.get("ignored") and not is_credits(chapter)]
        if missing:
            raise RenderBlocked("Chapters have not finished rendering: " + ", ".join(map(str, missing))
                                + ". Run render --chapters-only first.")
        rendered, acceptance = [], []
        identities = None
        publication_provenance = None
        # The spoken opening/ending to render first: (place in ``rendered``, chapter).
        credits = []
        from .speech_cache import SpeechCache
        speech_cache = SpeechCache(work, voices)
        # Murmur beds the render made are reused as they are; assemble records no new speech.
        _attach_murmurs(plan, voices, config, work, notify=notify)
        for chapter, record in zip(plan["chapters"], records):
            if is_credits(chapter) and record is None:
                credits.append((len(rendered), chapter))
                rendered.append(None)
                continue
            if chapter.get("ignored"):
                # No checkpoint validation and no TTS/ASR: the ignored chapter
                # contributes a zero-frame record only, and any earlier
                # checkpoint stays untouched for a later unignore.
                rendered.append(_compose_ignored_chapter(bundle, chapter, config, notify=notify))
                continue
            saved = record["context"]
            current_engine = _cache_engine_identity(saved["engine"], config)
            if current_engine.get("cache_model_alias"):
                # Assembly has no live engine identity. Apply the requested
                # model/sampling so alias reuse cannot hide changed settings.
                from .drama3_models import DEFAULT_DRAMA3_MODEL, get_drama3_model
                selected = get_drama3_model(config["engine"].get("model", DEFAULT_DRAMA3_MODEL))
                current_engine["model"] = selected.repo
                if current_engine.get("engine") == "fish_tts_pool":
                    from .pool import pool_sampling
                    current_engine["sampling"] = pool_sampling(config)
                else:
                    current_engine["engine"] = "drama3_mlx" if selected.runtime == "sogni" else "drama3_mlx_audio"
                    for key, default in (("temperature", 1.0), ("top_p", .9),
                                         ("top_k", 30), ("max_new_tokens", 2048)):
                        current_engine[key] = config["engine"].get(key, default)
            current = (current_engine, saved["verifier"])
            from .speech_identity import engines_compatible
            if identities is not None and not engines_compatible(identities[0], current[0]):
                raise RenderBlocked("Completed chapters used different synthesis models; rerun render "
                                    "--chapters-only with consistent settings before assembly.")
            identities = current
            publication_provenance = (saved["engine"], saved["verifier"])
            context = _chapter_context(bundle, chapter, config, voices, *identities)
            # Encoding is independent of verified speech and its PCM timeline.
            # Allow repackaging as MP3 or at a different bitrate without models;
            # Gain, pauses, source and voice changes still block; accepted
            # verification remains attached to the unchanged saved audio.
            encoding_keys = {"chapter_format", "aac_bitrate", "mp3_bitrate", "ffmpeg", "ffprobe"}
            restore_context = deepcopy(context)
            for key in encoding_keys:
                restore_context["settings"][key] = saved["settings"][key]
            censorship_changed = context["settings"].get("censorship") != saved["settings"].get("censorship")
            if "censorship" in saved["settings"]:
                restore_context["settings"]["censorship"] = saved["settings"]["censorship"]
            else:
                restore_context["settings"].pop("censorship", None)
            # A book that gained chapters renumbers its spoken opening and
            # ending: each is proven under its saved number and recomposed
            # from its verified take, like a censorship change below.
            renumbered = is_credits(chapter) and record.get("chapter_number") != chapter["number"]
            saved_chapter = dict(chapter, number=record.get("chapter_number")) if renumbered else chapter
            if renumbered:
                restore_context = dict(restore_context, chapter_hash=digest(saved_chapter),
                                       plan_audio_hash=digest(_chapter_audio_plan(saved_chapter)))
            # Title and track-total metadata use the saved plan only for restoration.
            restore_context = _display_restore_context(record, restore_context, saved_chapter)
            total_changed = restore_context["total_chapters"] != context["total_chapters"]
            title_changed = record["title"] != chapter["title"]
            if is_credits(chapter) and not (_same_chapter_audio_context(saved, restore_context)
                                            and _saved_chapter_clips_present(work, record)):
                # Reworded, or its take was retired: only that line renders again.
                credits.append((len(rendered), chapter))
                rendered.append(None)
                continue
            try:
                composed, chapter_acceptance = _restore_chapter(
                    work, saved_chapter, record, restore_context, voices, config, speech_cache=speech_cache)
            except ChapterNeedsRendering:
                if not is_credits(chapter):
                    raise
                credits.append((len(rendered), chapter))
                rendered.append(None)
                continue
            _publish_work_chapter_link(config, composed, notify=notify)
            if censorship_changed or renumbered:
                from .censorship_runtime import restore_verified_clips, prepare_chapter_censorship
                clips = restore_verified_clips(chapter, chapter_acceptance, work,
                                               sample_rate=config["render"]["sample_rate"], notify=notify)
                clips = prepare_chapter_censorship(
                    clips, chapter_acceptance, config.get("censorship"),
                    cache_dir=work / "censorship-alignment", verifier_factory=get_alignment_verifier,
                    notify=notify)
                composed = prepare_chapter(
                    _tagged_chapter(bundle, chapter),
                    clips, work / "chapters", book=bundle["source"]["book"],
                    render_settings=config["render"], context=context, notify=notify,
                    acceptance=chapter_acceptance,
                    **({"censorship_policy": config["censorship"]}
                       if config.get("censorship", {}).get("enabled", False) else {}))
                _save_checkpoint(work, chapter, composed, context, chapter_acceptance)
            elif title_changed or total_changed or any(context["settings"][key] != saved["settings"][key]
                                                       for key in ("chapter_format", "aac_bitrate", "mp3_bitrate")):
                from .chapter_cache import reencode_chapter
                composed = reencode_chapter(
                    composed, work / "chapters", book=bundle["source"]["book"],
                    render_settings=config["render"], context=context, notify=notify,
                    censorship_policy=config.get("censorship"),
                    total_chapters=context["total_chapters"] if total_changed else None,
                    title=chapter["title"])
                _save_checkpoint(work, chapter, composed, context, chapter_acceptance)
            rendered.append(composed)
            acceptance.extend(chapter_acceptance)
            notify(f"Verified saved {_chapter_label(bundle, chapter)}: {chapter['title']}")
        if identities is None:
            raise RenderBlocked("Every selected chapter is ignored, so assembly would produce no audio. "
                                "Clear the chapter ignores before assembling, or render non-ignored chapters first.")
        for place, chapter in credits:
            # Each takes its own place, so the order stays the plan's.
            composed, chapter_acceptance = _render_ending_for_assembly(
                bundle, chapter, config, voices, work, ending_components,
                speech_cache=speech_cache, notify=notify)
            rendered[place] = composed
            acceptance.extend(chapter_acceptance)
        if chapters_only:
            result = {"format": "audiobook-chapters", "version": 1, "status": "chapters_complete",
                      "partial_book": plan["partial_book"], "chapter_count": len(rendered),
                      "chapters": [{"number": c["number"], "title": c["title"], "audio_file": c["encoded_path"],
                                    "cache_directory": c["cache_directory"]} for c in rendered]}
        else:
            result = _package(bundle, config, plan, store, voices, rendered, acceptance,
                              *publication_provenance, notify=notify)
        write_json(work / "status.json", {"status": result["status"], "plan_hash": digest(plan),
                                          "output": None if chapters_only else config["render"]["output_dir"]})
        return result
    except BaseException as exc:
        _failed_run(work, exc, notify)
        raise
    finally:
        if alignment_verifier is not None:
            close = getattr(alignment_verifier, "close", None)
            if callable(close):
                close()
        if book_lock is not None:
            book_lock.rmdir()
        lock.rmdir()
