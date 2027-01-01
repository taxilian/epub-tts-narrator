"""The one check every take passes before it becomes its passage's accepted take.

Takes are accepted on many paths: an ordinary verified take, a learned
recognizer spelling or a skipped-word acceptance turning a word mismatch into a
pass, a speech resolver's vote, a retained or saved take rechecked, a clip
repair (new or restored), the best-effort chooser and a tone-filtered copy.
Whatever path proposes a take, ``refusal`` says why it must never be published:

- a person listened and marked it bad (or truncated);
- it misread a pronunciation a person chose (``name_shape.misread``; on paths
  that skip ordinary word verification a chosen name that is missing counts
  too);
- it replays a heard history turn instead of its passage (``history_echo``);
- it carries a steady high-pitched tone, unless it is the filtered copy;
- on paths that skip ordinary word verification, no recognizer heard its
  numbers digit for digit (``spoken_numbers``) or any of its opening label
  (``opening_label.left_out``), or every recognizer missed the same run of its
  words (``skipped_words``): a listener cannot tell that a number is wrong or
  that words were skipped.

A take a person chose themselves (``manual_selection``) is their decision and
is never refused. Each caller decides what a refusal means on its path: a new
take counts as a failed attempt (``refused_report``), a saved or restored take
is simply not republished.
"""

from __future__ import annotations

# Acceptances that bypass ordinary word verification, so a chosen name must be
# shown present, not merely not misread.
RESCUED_METHODS = frozenset({"heard_variant", "skipped_source_word", "recurring_resolution"})
REFUSED = "acceptance_refused"


def rescued(record):
    """Whether a record was accepted without ordinary word verification."""
    report = record.get("report") or {}
    metadata = record.get("engine_metadata") or {}
    return (report.get("text_confirmation_method") in RESCUED_METHODS
            or "acceptance_policy" in report or "exhaustion_selection" in metadata)


def unsaid(record):
    """Why a take accepted without ordinary word verification leaves out or changes what must be right, or ``None``.

    ``record`` may also be a rejected take considered for a best-effort
    choice. One recognizer hearing it right is enough here: the other may have
    misheard, and which take to use is then the chooser's decision.
    """
    report = record.get("report") or {}
    report = report.get("original_failed_report") or report
    if report.get("passed") is True and not rescued({"report": report}):
        return None
    corroboration = report.get("corroboration")
    transcripts = [report.get("transcript"), corroboration.get("transcript") if isinstance(corroboration, dict) else None]
    expected = report.get("expected_text") or ""
    from .opening_label import left_out
    from .skipped_words import skipped_run
    from .spoken_numbers import wrong_numbers
    numbers = wrong_numbers(expected, transcripts)
    if numbers:
        return f"it says a number wrong ({numbers})"
    label = left_out(expected, transcripts)
    if label:
        return f"it leaves out the opening \"{label}\""
    skipped = skipped_run(expected, transcripts)
    return f"it skips the words \"{skipped}\"" if skipped else None


SWEEP_FILENAME, SWEEP_VERSION = "unsaid-sweep.json", 2


def retire_unsaid(work):
    """Retire every take in use accepted without ordinary word verification that says a number wrong, leaves out its label or skips words; their folders.

    Read from saved transcripts; nothing is recognized again. A take a person
    chose or marked good is theirs and is kept. Each acceptance is read once
    per version (``SWEEP_FILENAME``).
    """
    import time
    from pathlib import Path
    from .common import read_json, write_json
    from .take_feedback import load
    from .take_review import retire_acceptance
    work = Path(work)
    clips, marker = work / "clips", work / SWEEP_FILENAME
    if not clips.is_dir() or clips.is_symlink():
        return []
    saved = read_json(marker) if marker.is_file() and not marker.is_symlink() else {}
    since = saved.get("checked_through", 0) if saved.get("version") == SWEEP_VERSION else 0
    good = {entry.get("audio_sha256") for entry in load(work)["takes"].values() if entry.get("verdict") == "good"}
    started, retired = time.time(), []
    for path in sorted([*clips.glob("*/accepted.json"), *clips.glob("*/parts/*/accepted.json")]):
        if path.is_symlink() or not path.is_file() or path.stat().st_mtime < since - 2:
            continue
        saved_bytes = path.read_bytes()
        if not any(name in saved_bytes for name in (b'"exhaustion_selection"', b'"acceptance_policy"',
                                                    *(method.encode() for method in RESCUED_METHODS))):
            continue
        record = read_json(path)
        metadata = record.get("engine_metadata") or {}
        if (not rescued(record) or "manual_selection" in metadata
                or record.get("audio_sha256") in good):
            continue
        why = unsaid(record)
        if why:
            retire_acceptance(path.parent, record, "unsaid", {"reason": REFUSED, "why": why})
            retired.append(path.parent)
    write_json(marker, {"version": SWEEP_VERSION, "checked_through": started})
    return retired


def refusal(record, directory):
    """Why ``record`` must not become its passage's accepted take, or ``None``."""
    metadata = record.get("engine_metadata") or {}
    if "manual_selection" in metadata:
        return None
    from .take_feedback import judged_bad_audio
    if record.get("audio_sha256") in judged_bad_audio(directory):
        return "a person marked it bad"
    from .name_shape import misread
    words = misread(record, require_heard=rescued(record), directory=directory)
    if words:
        return f"it misread a chosen pronunciation ({words})"
    # Said as chosen, by its phonemes (name_phonemes; skipped without the model).
    from .name_phonemes import describe, judge
    verdicts = judge(record, directory)
    if verdicts and not all(verdict["ok"] for verdict in verdicts):
        return f"it misread a chosen pronunciation ({describe(verdicts)})"
    report = record.get("report") or {}
    if report.get("history_echo"):
        return "it replays a heard history turn instead of its passage"
    from .steady_tone import MARKER, REASON as TONE
    if TONE in (report.get("reasons") or []) and MARKER not in metadata:
        return "it carries a steady high-pitched tone"
    if rescued(record):
        return unsaid(record)
    return None


def refused_report(report, why):
    """``report`` as a failure for ``why`` (a misread name keeps its own reason)."""
    from .name_shape import REASON as MISREAD
    reason = MISREAD if why.startswith("it misread") else REFUSED
    return {**report, "passed": False, "reasons": [reason], "acceptance_refused": why,
            "text_confirmation_method": None}
