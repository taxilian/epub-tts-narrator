"""Plain words for whether a chapter needs new audio, and how much of it changed.

A render restores a chapter from its saved checkpoint when nothing that
affects its audio changed (``workflow._chapter_audio_differences``). These
helpers say, for the log and the run shell, why a chapter was rendered again
and how many of its passages ended up sounding different from the saved
version, so "it did not re-render" can be told apart from "it re-rendered and
reused the takes it already had".
"""

from __future__ import annotations

# Context keys (workflow._chapter_context) in the order a person cares about them.
_WORDS = {
    "voice_assets": None,  # worded from the voices themselves (_voice_words)
    "plan_audio_hash": "its passages changed (words, speakers, directions or pronunciations)",
    "chapter_hash": "its passages changed (words, speakers, directions or pronunciations)",
    "engine": "the speech model changed",
    "engine_config_hash": "the speech settings changed",
    "base_seed": "the render seed changed",
    "continuity": "how takes hear earlier takes changed",
    "source_fingerprint": "the book's source changed",
    "total_chapters": "the book's number of chapters changed",
    "settings": "how chapters are put together changed (pauses, loudness or format)",
    "version": "its saved record is from an older renderer",
}


def _voice_words(saved, current, owner):
    before, after = saved.get("voice_assets") or {}, current.get("voice_assets") or {}
    parts = []
    recorded = [voice_id for voice_id in after if voice_id in before and before[voice_id] != after[voice_id]]
    if recorded:
        parts.append("new recording for " + ", ".join(owner(voice_id) for voice_id in recorded))
    if set(before) != set(after):
        parts.append("the voices speaking in it changed")
    return parts


def why_rendered(saved, current, differences, *, owner=str):
    """Why a chapter with a saved checkpoint is rendered again: ``differences`` from
    ``workflow._chapter_audio_differences``; ``owner`` names a voice ID for people."""
    reasons = []
    for key in differences:
        if key == "voice_assets":
            reasons += _voice_words(saved, current, owner)
        else:
            reasons.append(_WORDS.get(key) or f"its {key.replace('_', ' ')} changed")
    return "; ".join(dict.fromkeys(reasons))


def passage_changes(saved_acceptance, acceptance):
    """``(changed, total)``: how many spoken passages differ in audio from the saved chapter.

    A passage is compared by its chunk ID and accepted audio (a said-together
    line by its mix), so a passage whose take was replaced, or that is new,
    counts as changed; ``saved_acceptance`` None counts every passage.
    """
    total = len(acceptance)
    if saved_acceptance is None:
        return total, total
    saved = {entry.get("chunk_id"): _audio(entry)
             for entry in (saved_acceptance if isinstance(saved_acceptance, list) else [])
             if isinstance(entry, dict)}
    changed = sum(1 for entry in acceptance if saved.get(entry.get("chunk_id")) != _audio(entry))
    return changed, total


def _audio(entry):
    mix = entry.get("mix")
    return (mix.get("audio_sha256") if isinstance(mix, dict) else None) or entry.get("audio_sha256")


def describe_changes(changed, total, *, saved):
    """One log clause for ``passage_changes``."""
    if not saved:
        return f"{total} passage(s) rendered; it had no saved version"
    if not changed:
        return f"none of its {total} passages sound different; it is only put together again"
    return f"{changed} of {total} passages sound different from the saved chapter; {total - changed} kept as they were"
