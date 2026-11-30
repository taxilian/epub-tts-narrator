"""Revising voice-design descriptions from a person's instructions (the cast screen's ``i``).

A person types what should change ("make her sound older") and the analysis text model rewrites the chosen voices'
descriptions accordingly. Each voice is sent with its current description
and the accent cue the application adds by itself when the voice is
designed (``speech_traits.with_accent``), so the model can tell which
wording would conflict with it. The rest of the cast goes along for
reference (``cast``: every other voice's name, description and accent), so
instructions can name other characters ("deeper than Ben") and a revised
voice is described with the others in view. Nothing is saved here: ``revise`` returns
the proposed descriptions for the person to review, and saving one is an
ordinary casting edit (``CastingSession.update_prompt``) that changes the
draft only, never a recording.

Requests go through the book's request cache, so the same instructions on
the same descriptions ask nothing new.
"""

from __future__ import annotations

from .description_revision_prompts import CAST, CLONES, KNOWN, REVISE

BATCH = 60  # voices per request: a chosen group is considered together
CLONE_CHANGE_CHARACTERS = 240  # a clone's change, as ``derived_from.instruction``


def _plain(description, limit):
    from .casting import _validate_text
    text = " ".join(description.split()) if isinstance(description, str) else ""
    _validate_text(text, "Voice description", limit)
    if any(character in text for character in "[]<>`{}"):
        raise ValueError("a description must be plain direction without brackets or markup")
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        raise ValueError("a description must not be wrapped in quotation marks")
    from ..speech_traits import ACCENT_FREE, accent_words
    named = accent_words(text)
    if named:
        raise ValueError(f"a description {ACCENT_FREE.format(words=', '.join(named))}")
    return text


def revise(requests, voices, instructions, *, cast=(), progress=lambda text: None):
    """Proposed descriptions: ``{voice_id: new description}`` for the voices the model changed.

    ``voices`` are ``[{"voice_id", "name", "description", "accent"}]``, each
    optionally with ``"known"``: a person's notes about the character
    (``character_notes``), sent as a fifth field (with ``KNOWN``) only in
    requests where some voice has notes, and ``"clone_of"``: the name of the
    voice it is cloned from, when its "description" is the change it is cloned
    with (sent as ``"clones"`` with ``CLONES`` only when some voice is one);
    unchanged voices are left out of the result. All of them go in one
    request when they fit, so the model considers them together. ``cast`` (same shape) is the book's whole cast: each request
    also carries, as ``"cast"`` (with ``CAST``), every voice of it and of
    ``voices`` outside that request, for reference only.
    """
    from .voice_prompts import MAX_PROMPT_CHARACTERS
    instructions = " ".join(str(instructions or "").split())
    if not instructions:
        raise ValueError("Type what should change in the descriptions")
    voices = [voice for voice in voices if voice.get("description")]
    if not voices:
        raise ValueError("None of the chosen voices has a description to revise")
    everyone = list({voice["voice_id"]: voice for voice in [*cast, *voices] if voice.get("description")}.values())
    proposals = {}
    for start in range(0, len(voices), BATCH):
        batch = voices[start:start + BATCH]
        ids = {f"v{index + 1}": voice for index, voice in enumerate(batch)}
        from .character_notes import model_row
        noted = any(voice.get("known") for voice in batch)
        asked = {voice["voice_id"] for voice in batch}
        others = [[voice["name"], " ".join(voice["description"].split()), voice.get("accent") or ""]
                  for voice in everyone if voice["voice_id"] not in asked]
        clones = {short: voice["clone_of"] for short, voice in ids.items() if voice.get("clone_of")}
        payload = {"mode": "voice_description_revision", "v": 1, "instructions": instructions,
                   "voices": [[short, voice["name"], voice["description"], voice.get("accent") or "",
                               *([model_row(voice["known"])] if voice.get("known") else [])]
                              for short, voice in ids.items()],
                   **({"clones": clones} if clones else {}),
                   **({"cast": others} if others else {})}
        system = (REVISE + KNOWN if noted else REVISE) + (CLONES if clones else "") + (CAST if others else "")

        def validate(response, ids=ids):
            rows = response.get("d") if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"d":[[id,description]]}')
            found, problems = {}, []
            for row in rows:
                if not (isinstance(row, list) and len(row) == 2 and row[0] in ids):
                    problems.append('each changed voice must be [id, description] with an id from "voices"')
                    continue
                try:
                    limit = CLONE_CHANGE_CHARACTERS if ids[row[0]].get("clone_of") else MAX_PROMPT_CHARACTERS
                    found[ids[row[0]]["voice_id"]] = _plain(row[1], limit)
                except ValueError as error:
                    problems.append(f"voice {row[0]}: {error}")
            if problems:
                raise ValueError("; ".join(dict.fromkeys(problems)))
            return found
        if len(voices) > BATCH:
            progress(f"Revising descriptions {start + 1}–{start + len(batch)} of {len(voices)}")
        proposals.update(requests.run(system, payload, validate))
    current = {voice["voice_id"]: " ".join(voice["description"].split()) for voice in voices}
    return {voice_id: text for voice_id, text in proposals.items() if text != current[voice_id]}


def book_requests(bundle, config_path, *, progress):
    """The analysis model through the book's request cache, or None without ``provider.model``."""
    from epub_tts_narrator.config import load_config
    from epub_tts_narrator.pipeline import CachedRequests
    from epub_tts_narrator.provider import OpenAICompatibleClient
    from .accent_assignment import _book_cache
    analysis = load_config(config_path)
    if not analysis["provider"]["model"]:
        return None
    client = OpenAICompatibleClient(**analysis["provider"])
    progress(f"Revising voice descriptions with {client.model} at {client.base_url}; character names and voice "
             "descriptions are sent to this endpoint.")
    settings = analysis["analysis"]
    return CachedRequests(client, _book_cache(bundle, config_path), repair_attempts=settings["repair_attempts"],
                          max_request_chars=settings["max_request_chars"], progress=progress)
