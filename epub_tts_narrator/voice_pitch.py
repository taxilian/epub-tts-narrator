"""How far each changed voice is pitched: ``derived_from.pitch``, set when ``analyze BOOK`` is rerun.

A changed voice (``derived_from``: an age change, a disguise) is cloned by the renderer from its character's
own recording with the change as a direction. Drama 3 copies pitch from the recording and not from the
direction, so a disguise "pitched lower" sounded like the character's own voice. The renderer therefore clones
from the recording transformed ``derived_from.pitch`` semitones away (``renderer/pitch_shift``), and this step decides
that number once for every changed voice that has none: one request (``rerun_review_prompts.VOICE_PITCH``)
answers each voice with its semitones (0 = the character's own pitch). A voice carried from an earlier book
keeps that book's decision. A person's choice in the cast tool (``P``) replaces it for the next clone.

Publication is scope ``voice-pitch`` (``validate_voice_pitch``): only ``pitch`` is added to saved voices'
``derived_from``; nothing else changes and nothing rerenders until the voice is cloned again.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import sys
from pathlib import Path

PITCH_LIMIT = 12


def undecided(document):
    """This book's changed voices without a pitch decision (not carried from an earlier book)."""
    return [voice for voice in document["cast"]["voices"]
            if isinstance(voice.get("derived_from"), dict) and "pitch" not in voice["derived_from"]
            and "series_origin" not in voice]


def _line(document, voice):
    derived = voice["derived_from"]
    base = next((row for row in document["cast"]["voices"] if row["id"] == derived["voice_id"]), {})
    character = next((row for row in document["cast"]["characters"] if row.get("voice_id") == derived["voice_id"]),
                     {})
    role = next((row for row in document["cast"]["roles"] if row.get("voice_id") == voice["id"]), {})
    parts = [voice["id"], character.get("name", ""), character.get("sex", ""), base.get("description", ""),
             derived["kind"], derived.get("instruction", ""), role.get("description", "")]
    return "|".join(" ".join(str(part).replace("|", "/").split())[:400] for part in parts)


def decide(document, voices, run):
    """``{voice_id: (semitones, reason)}`` for ``voices``."""
    from .narrator_read import _unwrap
    from .rerun_review_prompts import VOICE_PITCH, VOICE_PITCH_VERSION
    ids = {voice["id"] for voice in voices}
    payload = {"mode": "voice_pitch", "v": VOICE_PITCH_VERSION, "voices": [_line(document, voice) for voice in voices]}

    def validate(response):
        rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
        if not isinstance(rows, list):
            raise ValueError('response must be {"r":[[id,semitones,reason]]}')
        found = {}
        for row in rows:
            if not (isinstance(row, list) and len(row) >= 2 and row[0] in ids):
                raise ValueError("each row must be [id,semitones,reason] with a listed voice id")
            value = row[1]
            if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
                value = int(value.strip())
            if type(value) is not int or abs(value) > PITCH_LIMIT:
                raise ValueError(f"semitones must be a whole number from -{PITCH_LIMIT} to {PITCH_LIMIT}")
            reason = " ".join(row[2].split())[:200] if len(row) > 2 and isinstance(row[2], str) else ""
            found[row[0]] = (value, reason)
        missing = ids - set(found)
        if missing:
            raise ValueError(f"every voice needs a row; missing {', '.join(sorted(missing))}")
        return found
    return run(VOICE_PITCH, payload, validate)


def with_pitches(document, decisions):
    result = deepcopy(document)
    for voice in result["cast"]["voices"]:
        if voice["id"] in decisions:
            voice["derived_from"]["pitch"] = decisions[voice["id"]][0]
    return result


def validate_voice_pitch(document, candidate):
    """Refuse a ``voice-pitch`` revision that changes more than saved changed voices' undecided ``pitch``."""
    if candidate.get("source") != document.get("source") or candidate.get("segments") != document.get("segments") \
            or candidate.get("provenance") != document.get("provenance") or candidate.get("issues") != document.get("issues"):
        raise ValueError("A voice pitch decision may change only changed voices' pitch")
    before, after = document["cast"], candidate["cast"]
    if {key: value for key, value in before.items() if key != "voices"} != \
            {key: value for key, value in after.items() if key != "voices"} or len(before["voices"]) != len(after["voices"]):
        raise ValueError("A voice pitch decision may change only changed voices' pitch")
    for old, new in zip(before["voices"], after["voices"]):
        if old == new:
            continue
        derived = old.get("derived_from")
        if (not isinstance(derived, dict) or "pitch" in derived or "series_origin" in old
                or {key: value for key, value in new.items() if key != "derived_from"}
                != {key: value for key, value in old.items() if key != "derived_from"}
                or not isinstance(new.get("derived_from"), dict)
                or {key: value for key, value in new["derived_from"].items() if key != "pitch"} != derived):
            raise ValueError(f"Voice {old.get('id')}: a voice pitch decision may only add the pitch of a changed voice "
                             "without one")


def review_voice_pitch(directory, config, client_factory, progress, *, recheck_cache=None):
    """``analyze BOOK``: decide the pitch of every changed voice without one; True when saved."""
    from .analysis_directory import _completed_directory
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import related_directories, revise_directories
    from .pipeline import CachedRequests
    directory = Path(directory).resolve()
    original_hash = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    document, _, _ = _completed_directory(directory)
    voices = undecided(document)
    if not voices:
        return False
    if not config["provider"]["model"]:
        print("Voice pitch: set provider.model to decide how far changed voices are pitched.")
        return False
    settings = config["analysis"]
    client = client_factory(config["provider"])
    requests = CachedRequests(client, recheck_cache or analysis_cache_directory(directory, settings["cache_dir"]),
                              repair_attempts=settings["repair_attempts"],
                              max_request_chars=settings["max_request_chars"], progress=progress)
    print(f"Voice pitch: deciding the pitch of {len(voices)} changed voice(s) with {client.model} at "
          f"{client.base_url}; their descriptions will be sent to this endpoint.", file=sys.stderr)
    decisions = decide(document, voices, requests.run)
    candidate = with_pitches(document, decisions)
    directories = related_directories([directory])
    hashes = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest() for path in directories}
    if hashes[str(directory)] != original_hash:
        raise ValueError(f"Analysis changed while its voice pitch was being decided: {directory}")
    result = revise_directories({directory: candidate}, directories=directories, expected_manifest_hashes=hashes,
                                scope="voice-pitch", progress=print)
    for voice in voices:
        semitones, reason = decisions[voice["id"]]
        words = (f"{abs(semitones)} semitone{'s' if abs(semitones) != 1 else ''} "
                 f"{'lower' if semitones < 0 else 'higher'}" if semitones else "its character's own pitch")
        print(f"Voice pitch: {voice['id']} {words}" + (f" ({reason})" if reason else "")
              + ("; audiobook-render cast BOOK clones it again with g" if semitones else "") + ".")
    print(f"Original analysis files and revision journal: {result['backup_directory']}")
    return True
