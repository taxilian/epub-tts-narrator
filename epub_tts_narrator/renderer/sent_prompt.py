"""Exactly what Drama 3 was given for an accepted take, rebuilt from the take's own records.

A take records the wire text it generated (its continuity codes ``text``), the
chapter history turns it could hear (``request.continuity.takes``, each with its
own codes file), the references' transcripts (``request.synthesis_identity``),
how many history turns the prompt kept and a digest of exactly those turns
(``engine_metadata.history_turns``/``history_sha256``), and any history-echo
retry (``engine_metadata.history_recovery``, ``history_layout``).

``describe`` lays those out as the literal prompt the pinned runtime builds
(``drama3_mlx.prompt.build_prompt`` for Fish's directing layout,
``drama3_layouts.streaming_segments`` for the streaming one), with each audio
part shown as a labelled placeholder. The kept history is confirmed against the
recorded digest; a take whose records cannot confirm it says so instead of
guessing. Read-only and stdlib-only: no model, tokenizer or audio is loaded.
"""

from __future__ import annotations

from pathlib import Path
import re
from types import SimpleNamespace

from .common import digest, read_json

# The pinned runtime's literals (drama3_mlx/prompt.py); tests compare them with the vendored module.
TTS_INSTRUCTION = "convert the provided text to speech"
REFERENCE_INSTRUCTION = "convert the provided text to speech reference to the following:"
MESSAGE_END = "<|im_end|>\n"
GENERATION_START = "<|im_start|>assistant\n<|voice|>"
SPEAKER_TAG = re.compile(r"<\|speaker:([0-9]+)\|>")
# The Unicode White_Space property (not str.isspace, which adds U+001C..U+001F).
UNICODE_WHITE_SPACE = "".join(map(chr, (*range(0x9, 0xE), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
                                        0x2028, 0x2029, 0x202F, 0x205F, 0x3000)))


class Audio:
    """An audio part of the prompt, shown as a placeholder."""

    def __init__(self, label):
        self.label = label

    def __repr__(self):
        return f"Audio({self.label!r})"


def with_speaker_tag(text):
    """``drama3_mlx.prompt.with_speaker_tag``: prefix <|speaker:0|> unless a tag leads."""
    if not SPEAKER_TAG.match(text.lstrip(UNICODE_WHITE_SPACE)):
        return f"<|speaker:0|> {text}"
    return text


def directing_segments(text, references, history):
    """``build_prompt``'s segments: strings and ``Audio`` parts, in prompt order.

    ``references`` are ``(transcript, audio)`` with the transcript already
    speaker-tagged as the engine sends it; ``history`` is ``(text, audio)`` turns.
    """
    segments = ["<|im_start|>system\n", REFERENCE_INSTRUCTION if references else TTS_INSTRUCTION]
    for index, (transcript, audio) in enumerate(references, 1):
        tagged = with_speaker_tag(transcript)
        body = tagged.lstrip(UNICODE_WHITE_SPACE)
        tag = SPEAKER_TAG.match(body)
        leading = tagged[: len(tagged) - len(body)]
        transcript = tag.group(0) + leading + body[tag.end():]
        segments += [f"\n\n[Reference {index}]\nText: {transcript}\nSpeech: ", audio]
    segments.append(MESSAGE_END)
    for turn_text, audio in history:
        segments += ["<|im_start|>user\n", with_speaker_tag(turn_text), MESSAGE_END, GENERATION_START, audio,
                     MESSAGE_END]
    segments += ["<|im_start|>user\n", with_speaker_tag(text), MESSAGE_END, GENERATION_START]
    return segments


def _retag(text, mapping):
    return SPEAKER_TAG.sub(lambda match: f"<|speaker:{mapping[int(match.group(1))]}|>", text)


def _references(request):
    """The request's reference identities in speaker order."""
    identity = request.get("synthesis_identity") or {}
    if isinstance(identity.get("voice"), dict):
        return [identity["voice"]]
    return [voice for voice in identity.get("references") or [] if isinstance(voice, dict)]


def _voice_ids(request):
    """asset hash -> voice ID, from the request's own records."""
    result = {}
    segment = (request.get("chunk") or {}).get("segment") or {}
    if request.get("voice_asset_hash") and segment.get("voice_id"):
        result[request["voice_asset_hash"]] = segment["voice_id"]
    for voice_id, asset in (request.get("voice_assets") or {}).items():
        result[asset] = voice_id
    return result


def _short(text, limit=60):
    text = " ".join(str(text or "").split()).strip("\"'“”‘’ ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _seconds(value):
    return f"{value:.1f} s" if isinstance(value, (int, float)) else "length unknown"


class Unavailable(ValueError):
    """The take's records cannot show what was sent."""


def describe(clip_directory, *, voice_names=None):
    """What Drama 3 was given for the accepted take in ``clip_directory``.

    Returns ``{"take", "worker", "sampling", "seed", "layout", "recovery",
    "confirmed", "note", "segments", "prompt", "wire"}``; ``prompt`` is the
    literal prompt text with ``«…»`` audio placeholders, ``wire`` the line's
    text, history turns (text, codes) and sampling as a worker is sent them.
    Raises ``Unavailable``.
    """
    names = voice_names or {}
    clip = Path(clip_directory)
    accepted_path = clip / "accepted.json"
    if not accepted_path.is_file():
        raise Unavailable("This chunk has no accepted take.")
    accepted = read_json(accepted_path)
    request, metadata = accepted.get("request") or {}, accepted.get("engine_metadata") or {}
    marker = metadata.get("continuity_codes")
    own = _codes(clip, marker) if isinstance(marker, dict) else None
    if own is None:
        raise Unavailable("This take was not one Drama 3 generation (a join, repair or chosen take), "
                          "so there is no single prompt to show.")
    text = own["text"]
    if metadata.get("backend") == "fish_http":
        # The worker trims each turn's body before building the prompt (``synthesize_fish``).
        from .fish_http import trim_wire_text
        try:
            text = trim_wire_text(text, set(range(len(own["speakers"]))))
        except Exception:  # noqa: BLE001 - shown untrimmed; the note says the trim could not be repeated
            pass

    voice_ids = _voice_ids(request)
    references, order = {}, list(own["speakers"])
    for asset, reference in zip(own["speakers"], _references(request)):
        references[asset] = reference

    def label(asset):
        voice_id = voice_ids.get(asset)
        name = names.get(voice_id) or voice_id or f"voice {asset[:8]}"
        return name

    available = []
    from .reading_examples import take_folders
    # The render work holding this take: a split passage's part folder is clips/<passage>/parts/<part>.
    work = next((folder.parent for folder in clip.parents if folder.name == "clips"), clip.parent.parent)
    for take in (request.get("continuity") or {}).get("takes") or []:
        request_hash = str(take.get("request_hash", ""))
        marker = {"file": f"{take.get('codes_sha256')}.codes.json"}
        found = [(folder, _codes(folder, marker)) for folder in
                 (take_folders(work, request_hash) if Path(request_hash).name == request_hash not in ("", ".", "..") else [])]
        turn_clip, codes = next(((folder, codes) for folder, codes in found if codes is not None), (None, None))
        if codes is None:
            available.append(None)
            continue
        turn_accepted = read_json(turn_clip / "accepted.json") if (turn_clip / "accepted.json").is_file() else {}
        turn_request = turn_accepted.get("request") or {}
        voice_ids.update(_voice_ids(turn_request))
        for asset, reference in zip(codes["speakers"], _references(turn_request)):
            references.setdefault(asset, reference)
        segment = (turn_request.get("chunk") or {}).get("segment") or {}
        spoken = (turn_request.get("chunk") or {}).get("spoken_text")
        duration = (turn_accepted.get("engine_metadata") or {}).get("duration_seconds")
        available.append({"codes": codes, "speakers": codes["speakers"],
                          "where": segment.get("id") or take.get("request_hash", "")[:12],
                          "words": spoken, "duration": duration, "clip": str(turn_clip),
                          "codes_file": f"{take.get('codes_sha256')}.codes.json"})

    recovery = (metadata.get("history_recovery") or {}).get("applied")
    layout = metadata.get("history_layout") or "directing"
    kept_count = metadata.get("history_turns")
    confirmed, note = False, ""
    history = []
    if any(turn is None for turn in available):
        note = "A history turn's codes are missing, so the history could not be confirmed."
    else:
        if recovery == "reading":
            note = "Only turns saying the line's chosen reading were heard."
        # The prompt keeps a prefix (Fish's fallback drops the latest turns) or, for a reading-only
        # retry, the turns saying the reading: find the kept turns whose digest the take recorded.
        # A turn's opening label is sent with a full stop (``opening_label``); takes made before that heard
        # the turn's recorded words.
        from itertools import combinations, product
        from .opening_label import with_full_stops
        for size in range(len(available), -1, -1):
            for picked, worded in product(combinations(available, size), (with_full_stops, str)):
                mapped_order, turns = list(order), []
                for turn in picked:
                    mapping = {}
                    for index, asset in enumerate(turn["speakers"]):
                        if asset not in mapped_order:
                            mapped_order.append(asset)
                        mapping[index] = mapped_order.index(asset)
                    turns.append((worded(_retag(turn["codes"]["text"], mapping)), turn))
                if digest([{"text_sha256": digest(words), "codes_sha256": digest(turn["codes"]["codes"])}
                           for words, turn in turns]) == metadata.get("history_sha256"):
                    history, order, confirmed = turns, mapped_order, True
                    break
            if confirmed:
                break
        if not confirmed:
            note = "The recorded history digest matches none of the turns this take could hear."
    if not confirmed and isinstance(kept_count, int):
        history = [(turn["codes"]["text"], turn) for turn in available[:kept_count] if turn is not None]

    tags = {int(index) for item in [text, *[words for words, _ in history]] for index in SPEAKER_TAG.findall(item)}
    prompt_references = []
    for speaker, asset in enumerate(order):
        if speaker not in tags:
            continue
        reference = references.get(asset) or {}
        clips = ((reference.get("sent_as_clips") or {}).get("scripts")
                 or [clip.get("reference_text") or "" for clip in reference.get("clips") or []])
        transcript = reference.get("reference_text")
        if transcript is None and not clips:
            note = (note + " " if note else "") + f"The reference transcript of speaker {speaker} is not recorded."
            transcript = ""
        if len(clips) > 1:
            # Sent as its clips, each its own reference with the voice's speaker tag (reference_parts).
            prompt_references += [(f"<|speaker:{speaker}|> {script}",
                                   Audio(f"{label(asset)}'s reference clip {number} of {len(clips)}"))
                                  for number, script in enumerate(clips, 1)]
            continue
        prompt_references.append((f"<|speaker:{speaker}|> {transcript}",
                                  Audio(f"{label(asset)}'s reference recording")))
    history_parts = [(words, Audio(f"take of {turn['where']} \"{_short(turn['words'])}\", "
                                   f"{label(turn['speakers'][0]) if len(turn['speakers']) == 1 else 'several voices'}, "
                                   f"{_seconds(turn['duration'])}"))
                     for words, turn in history]
    if layout == "streaming":
        from .drama3_layouts import streaming_segments
        # One voice: each of its clips is a round, in order.
        reference = ([SimpleNamespace(text=words, codes=audio) for words, audio in prompt_references]
                     or [SimpleNamespace(text="", codes=Audio("reference"))])
        segments = streaming_segments(text, reference, history_parts)
    else:
        segments = directing_segments(text, prompt_references, history_parts)
    prompt = "".join(segment if isinstance(segment, str) else f"«audio: {segment.label}»" for segment in segments)
    sampling = (request.get("engine") or {}).get("sampling") or {}
    return {"take": accepted.get("attempt"), "worker": metadata.get("render_worker") or metadata.get("worker"),
            "sampling": {key: sampling[key] for key in ("temperature", "top_p", "top_k") if key in sampling},
            "seed": metadata.get("seed"), "layout": layout, "recovery": recovery, "confirmed": confirmed,
            "note": note, "history_heard": len(history), "history_available": len(available),
            "segments": segments, "prompt": prompt,
            # The takes the line heard, in prompt order: their clip directories hold their audio.
            "heard": [{"where": turn["where"], "clip": turn["clip"], "codes_file": turn["codes_file"]}
                      for _words, turn in history],
            # What a worker is sent to repeat this prompt: the line's wire text and each kept turn's
            # wire text with its generated codes.
            "wire": {"text": text, "history": [(words, turn["codes"]["codes"]) for words, turn in history],
                     "sampling": dict(sampling)}}


def _codes(directory, marker):
    path = Path(directory) / str(marker.get("file", ""))
    if not marker.get("file") or not path.is_file():
        return None
    payload = read_json(path)
    if not isinstance(payload.get("text"), str) or not isinstance(payload.get("speakers"), list):
        return None
    return payload


def lines(description):
    """Readable lines: a short header, then the literal prompt."""
    sampling = ", ".join(f"{key} {value}" for key, value in description["sampling"].items())
    layout = {"directing": "Fish's history conversation", "streaming": "streaming continuation"}.get(
        description["layout"], description["layout"])
    header = [f"Take {description['take']} on {description['worker'] or 'an unknown worker'}; "
              f"seed {description['seed']}; {sampling}.",
              f"Layout: {layout}; history turns heard: {description['history_heard']} of "
              f"{description['history_available']}."]
    if description["recovery"]:
        header.append(f"History-echo retry: {description['recovery']}.")
    header.append("Confirmed against the take's recorded history digest." if description["confirmed"]
                  else "Not confirmed: " + (description["note"] or "the records do not say."))
    if description["confirmed"] and description["note"]:
        header.append(description["note"])
    return header + ["", *description["prompt"].split("\n")]
