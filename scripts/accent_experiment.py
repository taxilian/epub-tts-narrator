#!/usr/bin/env python3
"""Listen to what makes a voice's accent come and go: the same lines under changed prompts.

``run`` picks some of one voice's spoken lines whose takes the book already
accepted (or the ``--segments`` you name), and for each one rebuilds exactly
what Drama 3 was given (``renderer/sent_prompt.describe``: the wire text, the
chapter history turns with their codes, the take's own sampling). It then
renders every line again under each variant below, with the same seeds in
every variant and on every worker, so only the variant differs:

``as-rendered``      the book's prompt as it was sent, history included
``history-accent-only`` the book's history, but the line and every heard turn open with
                     only the accent tag: no delivery tags, as if directions were sent
                     only where a line needs one
``batched``          the same prompts, all sent at once so a worker decodes them
                     together (the others are sent one at a time)
``no-history``       the line's text and sampling, no chapter history
``accent-last``      no history; the delivery tags first and the accent tag last,
                     right before the words (a tag lasts until the next tag)
``accent-only``      no history; only the accent tag opens the line
``one-bracket``      no history; one bracket, "[accent, quiet, uncertain]"
``strong-accent``    no history; delivery tags, then "[speaking with a strong …]"
``strong-only``      no history; only "[speaking with a strong …]" opens the line
``strong-card``      ``strong-accent`` at the model card's sampling (below)
``engine-sampling``  no history; ``[engine]`` sampling (0.7 / 0.7 / 30 by default) instead
                     of the line's own (``[dialogue_sampling]`` for character speech)
``card-sampling``    no history; the Drama 3 model card's production benchmark
                     sampling, 1.0 / 0.9 / 30 (see DRAMA3_SAMPLING.md)
``plain-history``    the same with ``--plain-take`` segments (takes without the accent)
``accented-history`` the book's line with ``--accented-take`` segments as its only
                     history (only when given): does a heard accent carry over?
``first-take-only``  the book's history without its latest turn: only the chapter's
                     first take of the voice (the pinned one)
``sample-history``   one of the voice's own reference clips (``--sample-clip``, the
                     first by default) as the only history turn, its text opened by
                     the accent tag: does a long known-good example hold the accent?
``sample-then-latest`` that clip in place of the pinned first turn, the book's
                     latest turn kept
``trusted-latest``   the book's history with ``--accented-take`` segments in place of its
                     latest turn (the pinned first turn kept when there were two): what a
                     retry that restarts from a trusted take would hear
``other-reference``  no history; ``--reference-voice``'s recording instead of the
                     voice's own (only when given)
``separate-as-rendered``, ``separate-history-accent-only``, ``separate-accent-only``
                     the same as the variant named after ``separate-``, but the voice's
                     clips are sent as separate references (one ``[Reference N]`` block
                     each, in order) instead of the joined recording: only for a voice
                     made from several clips, and only on a worker that takes several
                     references for one voice (``serve`` /health ``references_per_speaker``)

Renders go to each worker named by ``--workers`` (``local`` is this Mac's
``serve`` worker, started if none is running; others are ``[[render_pool.workers]]``
names). With ``--share`` the workers share them instead: each take is made once,
on whichever worker is free, each worker keeping as many requests in flight as its
server decodes at once (``/health`` ``concurrent_requests``), and the page shows
one column. Nothing is verified or kept by the book: this writes only under
``--output`` (default ``render-work/accent-experiment/<voice>``), with an
``index.html`` that puts each line's book take beside every variant.
``--run NAME`` makes a follow-up its own experiment: its own folder
(``<voice>-<NAME>``) and its own marks in the browser, so marks of one run
never land on another run's lines. Each take is marked clear (the voice's own
accent), faint, another accent, or none; a take an earlier page marked only
"accent" is shown as waiting to be sorted. Each take is also marked for its
delivery against the scene shown above the line (the paragraphs before it, and
the direction the book sent): it fits, it is too flat, or it is wrong or
overdone. Together they say whether Drama 3 does well enough without the
delivery tags, and what the tags cost the accent.

Rerun the same command to resume; finished renders are reused. ``--dry-run``
lists the chosen lines and the exact text each variant sends, without loading
any model: the tags each variant sends, never the book's words (those are only in
``index.html``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import html
import json
import os
from pathlib import Path
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from epub_tts_narrator.renderer.audio_naming import descriptive_audio_filename
from epub_tts_narrator.renderer.common import digest, read_json, write_json
from epub_tts_narrator.renderer.stored_audio import audio_hash, audio_present, locate, open_wave, tool_path
from compare_reference_clips import keep_audio


VERSION = 1
VARIANTS = ("as-rendered", "history-accent-only", "batched", "no-history", "accent-last", "accent-only", "one-bracket", "strong-accent",
            "strong-only", "strong-card", "engine-sampling", "card-sampling", "accented-history", "plain-history", "other-reference",
            "first-take-only", "sample-history", "sample-then-latest", "trusted-latest",
            "separate-as-rendered", "separate-history-accent-only", "separate-accent-only")
# Variants that send the voice's clips as separate references; each is its base variant otherwise.
SEPARATE = "separate-"
OPTIONAL = {"accented-history": "accented_take", "plain-history": "plain_take", "other-reference": "reference_voice",
            "trusted-latest": "accented_take"}
LABELS = {
    "as-rendered": "As the book sent it (history included)",
    "history-accent-only": "History, accent tag only (no delivery tags)",
    "batched": "As sent, decoded together",
    "no-history": "No history",
    "accent-last": "No history, accent tag last",
    "accent-only": "No history, accent tag only",
    "one-bracket": "No history, one bracket",
    "strong-accent": "No history, strong accent last",
    "strong-only": "No history, strong accent only",
    "strong-card": "No history, strong accent last, model-card sampling",
    "engine-sampling": "No history, [engine] sampling",
    "card-sampling": "No history, model-card sampling",
    "accented-history": "Accented takes as history",
    "plain-history": "Unaccented takes as history",
    "other-reference": "No history, other reference",
    "first-take-only": "Only the chapter's first take as history",
    "sample-history": "A reference clip as history",
    "sample-then-latest": "A reference clip, then the latest take, as history",
    "trusted-latest": "The chapter's first take, then a trusted take in place of the latest",
    "separate-as-rendered": "As the book sent it, clips as separate references",
    "separate-history-accent-only": "History, accent tag only, clips as separate references",
    "separate-accent-only": "No history, accent tag only, clips as separate references",
}
SPEAKER = re.compile(r"^(\s*<\|speaker:[0-9]+\|>\s*)")
LEADING_TAGS = re.compile(r"^((?:\[[^\[\]]*\])+)\s*")
TAG = re.compile(r"\[([^\[\]]*)\]")
WORDS = re.compile(r"[\w’']+")
MIN_WORDS, MAX_WORDS = 3, 25
ATTEMPTS = 2
# The Drama 3 model card's production benchmark (DRAMA3_SAMPLING.md).
CARD_SAMPLING = {"temperature": 1.0, "top_p": 0.9, "top_k": 30}


# ---------------------------------------------------------------- the line's text

def split_text(text):
    """``(speaker prefix, leading tag contents, the rest)`` of a wire text."""
    speaker = SPEAKER.match(text)
    prefix = speaker.group(1) if speaker else ""
    body = text[len(prefix):]
    tags = LEADING_TAGS.match(body)
    if not tags:
        return prefix, [], body
    return prefix, TAG.findall(tags.group(1)), body[tags.end():]


def join_text(prefix, tags, rest):
    opening = "".join(f"[{tag}]" for tag in tags)
    return f"{prefix}{opening} {rest}" if opening else f"{prefix}{rest}"


def accent_only_turns(history, accent):
    """The heard turns with only their accent tag opening each: their delivery tags dropped, the audio unchanged."""
    result = []
    for text, codes in history:
        prefix, tags, rest = split_text(text)
        result.append((join_text(prefix, [tag for tag in tags if tag == accent], rest), codes))
    return result


def book_direction(text, accent):
    """The delivery tags the book's line opened with, besides its accent tag."""
    return [tag for tag in split_text(text)[1] if tag != accent]


def variant_text(text, variant, accent):
    """The wire text ``variant`` sends for a line whose leading tags include ``accent``."""
    prefix, tags, rest = split_text(text)
    others = [tag for tag in tags if tag != accent]
    if variant == "accent-last":
        return join_text(prefix, [*others, accent], rest)
    if variant == "accent-only":
        return join_text(prefix, [accent], rest)
    if variant == "one-bracket":
        return join_text(prefix, [", ".join([accent, *others])], rest)
    if variant == "strong-accent":
        return join_text(prefix, [*others, f"speaking with a strong {accent}"], rest)
    if variant == "strong-only":
        return join_text(prefix, [f"speaking with a strong {accent}"], rest)
    return text


# ---------------------------------------------------------------- choosing lines

def accepted_takes(work_dir, published=None):
    """Every accepted take in a book's render work: ``(clip directory, record, chunk, segment)``.

    The one listing the experiment scripts share. With ``published`` (a
    chapter checkpoint's ``acceptance``) only the takes that chapter uses,
    never an older acceptance left beside them.
    """
    used = None if published is None else {entry["chunk_id"]: entry["audio_sha256"] for entry in published}
    for accepted in sorted(Path(work_dir, "clips").glob("*/accepted.json")):
        record = read_json(accepted)
        chunk = (record.get("request") or {}).get("chunk") or {}
        if used is not None and used.get(chunk.get("chunk_id")) != record.get("audio_sha256"):
            continue
        yield accepted.parent, record, chunk, chunk.get("segment") or {}


def is_single(record, chunk):
    """A take one voice spoke with chapter history (not an ensemble lane mix)."""
    return not chunk.get("ensemble") and isinstance((record.get("engine_metadata") or {}).get("continuity_codes"), dict)


def voice_takes(work_dir, voice_id):
    """``(sequence, segment ID, clip directory)`` of every accepted single take spoken in ``voice_id``."""
    found = [(segment.get("sequence", 0), segment.get("id"), clip)
             for clip, record, chunk, segment in accepted_takes(work_dir)
             if segment.get("voice_id") == voice_id
             and isinstance((record.get("engine_metadata") or {}).get("continuity_codes"), dict)]
    return sorted(found, key=lambda item: (item[0], str(item[1])))


def accent_of(clip, voice_id):
    """The accent cue the voice's lines open with, from the take's own request."""
    chunk = (read_json(Path(clip) / "accepted.json").get("request") or {}).get("chunk") or {}
    return ((chunk.get("speech_traits") or {}).get(voice_id) or "").strip()


def eligible(text, accent):
    _prefix, tags, rest = split_text(text)
    return accent in tags and len(tags) >= 2 and MIN_WORDS <= len(WORDS.findall(rest)) <= MAX_WORDS


def choose_lines(takes, count, describe, voice_id, segments=None):
    """``count`` lines spread over the voice's takes (or exactly ``segments``), each with its prompt."""
    by_segment = {segment: (sequence, clip) for sequence, segment, clip in takes}
    if segments:
        missing = [segment for segment in segments if segment not in by_segment]
        if missing:
            raise ValueError(f"No accepted single take of this voice for segment(s) {', '.join(missing)}")
        picked = [(segment, by_segment[segment][1]) for segment in segments]
        return [line(segment, clip, describe, voice_id) for segment, clip in picked]
    candidates = []
    for _sequence, segment, clip in takes:
        try:
            item = line(segment, clip, describe, voice_id)
        except ValueError:
            continue
        if item["accent"] and item["confirmed"] and eligible(item["text"], item["accent"]):
            candidates.append(item)
    if len(candidates) <= count:
        return candidates
    step = len(candidates) / count
    return [candidates[int(index * step)] for index in range(count)]


def line(segment, clip, describe, voice_id):
    described = describe(clip)
    record = read_json(Path(clip) / "accepted.json")
    chunk = (record.get("request") or {}).get("chunk") or {}
    wire = described["wire"]
    return {"segment": segment, "clip": str(clip), "chapter": (chunk.get("segment") or {}).get("chapter_id"),
            "block_id": (chunk.get("segment") or {}).get("block_id"),
            "words": chunk.get("spoken_text", ""), "accent": accent_of(clip, voice_id), "text": wire["text"],
            "history": wire["history"], "sampling": wire["sampling"], "confirmed": described["confirmed"],
            "book_audio": book_audio(clip, record), "heard": [heard_take(turn) for turn in described.get("heard", [])]}


def scene_of(blocks, block_id, before=2):
    """The line's paragraph and up to ``before`` paragraphs before it in its chapter: what its delivery is judged against."""
    from epub_tts_narrator.source_context import scene_window
    index = next((number for number, block in enumerate(blocks) if block["id"] == block_id), None)
    return [] if index is None else [block["text"] for block in scene_window(blocks, index, before=before)]


def heard_take(turn):
    """A take the line heard as history: its segment, its audio, and whether that audio is the one heard."""
    accepted = Path(turn["clip"]) / "accepted.json"
    record = read_json(accepted) if accepted.is_file() else {}
    marker = (record.get("engine_metadata") or {}).get("continuity_codes") or {}
    return {"segment": turn["where"], "audio": book_audio(turn["clip"], record) if record else None,
            "same": marker.get("file") == turn["codes_file"]}


def book_audio(clip, record):
    """The file holding a take's audio: its WAV, or the exact FLAC it is kept as."""
    path = locate(Path(clip) / str(record.get("audio_file", "")))
    return str(path) if path.is_file() else None


# ---------------------------------------------------------------- a reference clip as history

def reference_clips(record):
    """``(text, first sample, end sample)`` of each clip in a voice's reference recording.

    A joined reference (``reference_clips`` in its creation record) is its
    clips with ``reference_clip_pause_seconds`` of exact digital silence
    between them (``renderer/reference_clips.join_wavs``): it is cut at those
    runs of zero samples. A single-clip reference is one clip."""
    import numpy as np
    creation = record.get("creation") or {}
    clips = creation.get("reference_clips") or []
    with open_wave(record["reference_audio"]) as source:  # a recording may be kept as FLAC
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError("Only 16-bit mono reference recordings can be cut into clips")
        rate, samples = source.getframerate(), np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    if len(clips) < 2:
        return [(record["reference_text"], 0, len(samples))], rate
    minimum = round(rate * float(creation.get("reference_clip_pause_seconds", 0.5)))
    zero = np.concatenate(([False], samples == 0, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(zero))
    gaps = [(int(start), int(end)) for start, end in zip(edges[0::2], edges[1::2])
            if end - start >= minimum and start > 0 and end < len(samples)]
    if len(gaps) != len(clips) - 1:
        raise ValueError(f"The reference recording should join {len(clips)} clips with silence, "
                         f"but {len(gaps)} joining pauses were found")
    bounds = [0, *[edge for gap in gaps for edge in gap], len(samples)]
    return [(clip["reference_text"], bounds[2 * index], bounds[2 * index + 1])
            for index, clip in enumerate(clips)], rate


def sample_clip(record, number, root, name, checkpoint, *, may_encode, encode=True):
    """Reference clip ``number`` (from 1) as a history turn: ``{"text", "codes", "audio", "seconds"}``.

    Its codes come from the Drama 3 codec, as the engine encodes every
    reference; they are kept under ``root/sample-clips``. ``may_encode()``
    says whether the codec may be loaded now (no Drama 3 model running).
    With ``encode=False`` (a dry run, a page rewrite) a clip not encoded yet
    has ``codes`` None and nothing is written."""
    import wave
    clips, rate = reference_clips(record)
    if not 1 <= number <= len(clips):
        raise ValueError(f"The reference recording has {len(clips)} clip(s); --sample-clip {number} is not one")
    text, start, end = clips[number - 1]
    folder = Path(root) / "sample-clips"
    audio = folder / descriptive_audio_filename(f"reference-clip-{number}-as-history", name, suffix=".wav")
    saved = folder / f"reference-clip-{number}.codes.json"
    identity = {"reference_sha256": record["reference_sha256"], "clip": number, "start": start, "end": end}
    if saved.is_file() and audio_present(audio):
        record_codes = read_json(saved)
        if {key: record_codes.get(key) for key in identity} == identity and record_codes.get("audio_sha256") == audio_hash(audio):
            return {"text": text, "codes": record_codes["codes"], "audio": str(audio), "seconds": (end - start) / rate}
    if not encode:
        return {"text": text, "codes": None, "audio": None, "seconds": (end - start) / rate}
    if not may_encode():
        raise ValueError("Encoding a reference clip loads the Drama 3 codec, and a Drama 3 model is running: "
                         "stop it first (audiobook-render local-server stop), one model at a time")
    with open_wave(record["reference_audio"]) as source:
        width = source.getsampwidth()
        source.setpos(start)
        frames = source.readframes(end - start)
    folder.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(width)
        target.setframerate(rate)
        target.writeframes(frames)
    codes = encode_audio(audio, checkpoint)
    write_json(saved, {**identity, "audio_sha256": keep_audio(audio), "codes": codes})
    return {"text": text, "codes": codes, "audio": str(audio), "seconds": (end - start) / rate}


def separate_clips(record, root, name, *, write=True):
    """The voice's clips as separate references, cut from its joined recording (``reference_clips``).

    Each clip is kept under ``root/separate-clips`` (as FLAC) and checked
    against the recording's checksum and its clip bounds, so a recording made
    again is cut again. ``write=False`` (a dry run) only checks the clips."""
    import wave
    clips, rate = reference_clips(record)
    if len(clips) < 2:
        return None
    if " ".join(text for text, _start, _end in clips) != record["reference_text"]:
        raise ValueError("The voice's clip scripts do not join to its reference text; review them in cast (T)")
    folder = Path(root) / "separate-clips"
    references = []
    for number, (text, start, end) in enumerate(clips, 1):
        audio = folder / descriptive_audio_filename(f"reference-clip-{number}-separate", name, suffix=".wav")
        saved = folder / f"reference-clip-{number}.json"
        identity = {"reference_sha256": record["reference_sha256"], "clip": number, "start": start, "end": end}
        checksum = None
        if saved.is_file() and audio_present(audio):
            kept = read_json(saved)
            if {key: kept.get(key) for key in identity} == identity and kept.get("audio_sha256") == audio_hash(audio):
                checksum = kept["audio_sha256"]
        if checksum is None:
            if not write:
                references.append({"kind": "reference", "reference_audio": str(audio.resolve()),
                                   "reference_text": text, "reference_sha256": None})
                continue
            with open_wave(record["reference_audio"]) as source:
                width = source.getsampwidth()
                source.setpos(start)
                frames = source.readframes(end - start)
            folder.mkdir(parents=True, exist_ok=True)
            with wave.open(str(audio), "wb") as target:
                target.setnchannels(1)
                target.setsampwidth(width)
                target.setframerate(rate)
                target.writeframes(frames)
            checksum = keep_audio(audio)
            write_json(saved, {**identity, "audio_sha256": checksum})
        references.append({"kind": "reference", "reference_audio": str(audio.resolve()), "reference_text": text,
                           "reference_sha256": checksum})
    return references


def encode_audio(path, checkpoint):
    """Drama 3 codec codes ``[codebook][frame]`` of a recording, as the engine encodes a reference."""
    import gc
    import mlx.core as mx
    import soundfile
    from drama3_mlx.codec import FishCodec
    checkpoint = Path(checkpoint)
    codec_path = next((path for path in (checkpoint / "codec.safetensors", checkpoint / "codec.pth") if path.is_file()), None)
    if codec_path is None:
        raise ValueError(f"No Drama 3 codec in {checkpoint}")
    audio, rate = soundfile.read(str(tool_path(path)), dtype="float32")
    codec = FishCodec(codec_path)
    try:
        return [[int(value) for value in row] for row in codec.encode(audio, rate).tolist()]
    finally:
        del codec
        gc.collect()
        mx.clear_cache()


def sample_turns(clip):
    """``turn(line)``: the clip as one history turn, spoken by the line's speaker, opened by its accent tag."""
    def turn(item):
        prefix, _tags, _rest = split_text(item["text"])
        return join_text(prefix, [item["accent"]] if item["accent"] else [], clip["text"]), clip["codes"]
    return turn


# ---------------------------------------------------------------- the requests

def requests(lines, variants, *, accented_history=None, plain_history=None, engine_sampling=None, sample_turn=None):
    """Every ``(variant, line number, text, history, sampling, reference key)`` to render."""
    result = []
    for number, item in enumerate(lines, 1):
        accent = item["accent"]
        for named in variants:
            text, history, sampling, reference = item["text"], [], item["sampling"], "own"
            variant = named.removeprefix(SEPARATE)
            if variant != named:
                reference = "separate"
            if variant in ("as-rendered", "batched"):
                history = item["history"]
            elif variant == "history-accent-only":
                history = accent_only_turns(item["history"], accent)
                text = variant_text(item["text"], "accent-only", accent) if accent else text
            elif variant == "accented-history":
                history = accented_history or []
            elif variant == "plain-history":
                history = plain_history or []
            elif variant == "trusted-latest":
                pinned = item["history"][:1] if len(item["history"]) > 1 else []
                history = [*pinned, *(accented_history or [])]
            elif variant == "first-take-only":
                history = item["history"][:1]
            elif variant in ("sample-history", "sample-then-latest"):
                turn = sample_turn(item) if sample_turn else None
                history = [turn] if turn else []
                if variant == "sample-then-latest" and len(item["history"]) > 1:
                    history = [*history, item["history"][-1]]
                elif variant == "sample-then-latest":
                    history = [*history, *item["history"]]
            elif variant == "engine-sampling":
                sampling = engine_sampling or {}
            elif variant == "card-sampling":
                sampling = dict(CARD_SAMPLING)
            elif variant == "strong-card":
                sampling = dict(CARD_SAMPLING)
                text = variant_text(item["text"], "strong-accent", accent) if accent else text
            elif variant == "other-reference":
                reference = "other"
            elif accent:
                text = variant_text(item["text"], variant, accent)
            result.append({"variant": named, "number": number, "text": text, "history": history,
                           "sampling": sampling, "reference": reference})
    return result


def render_path(root, name, request, worker, seed_index):
    folder = Path(root) / "renders" / request["variant"] / worker
    return folder / descriptive_audio_filename(
        f"{request['variant']}-{worker}-line-{request['number']:02d}-seed-{seed_index}", name, suffix=".wav")


def reference_identity(reference):
    """A reference's checksum; separate clips (a list of references) by their checksums and words in order."""
    if isinstance(reference, dict):
        return reference["reference_sha256"]
    return digest([[clip["reference_sha256"], clip["reference_text"]] for clip in reference])


def binding(request, reference, worker, seed):
    return digest({"text": request["text"], "history": digest([[text, codes] for text, codes in request["history"]]),
                   "sampling": request["sampling"], "reference": reference_identity(reference),
                   "worker": worker, "seed": seed, "version": VERSION})


class NoTake(Exception):
    """Every attempt of a take failed; ``failures`` holds each engine error."""

    def __init__(self, failures):
        super().__init__("; ".join(failures))
        self.failures = failures


def take_with_retries(make, output, *, seed, attempts, sampling=None):
    """``(make(seed of this attempt), attempt index)`` for the first attempt the engine finishes.

    Attempt N uses ``seed + N``; a failed attempt's partial ``output`` is
    removed; after ``attempts`` failures raises ``NoTake``. Every experiment
    script renders its takes through this, under ``sampling`` when given.
    """
    from epub_tts_narrator.renderer.engines import EngineError
    from epub_tts_narrator.renderer.request_sampling import request_sampling
    failures = []
    with request_sampling(sampling) if sampling else nullcontext():
        for attempt in range(attempts):
            try:
                return make((seed + attempt) % 2**32), attempt
            except EngineError as exc:
                Path(output).unlink(missing_ok=True)
                failures.append(str(exc))
    raise NoTake(failures)


def render_one(engine, worker, request, reference, output, seed, *, bound_to=None):
    """One take; a saved one made from the same inputs is reused. Returns its record. ``bound_to`` names
    what the take is bound to instead of its worker (``SHARED`` when any worker may make it)."""
    record_path = output.with_suffix(".json")
    key = binding(request, reference, bound_to or worker, seed)
    if record_path.is_file() and audio_present(output):
        record = read_json(record_path)
        if record.get("binding_sha256") == key and record.get("audio_sha256") == audio_hash(output):
            return record
        raise ValueError(f"Saved render {output} was made from other inputs; remove it to render again")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Separate clips are several references of one voice, all speaker 0, in their order.
    voices = [{**clip, "speaker": 0} for clip in ([reference] if isinstance(reference, dict) else reference)]
    try:
        metadata, attempt = take_with_retries(
            lambda attempt_seed: engine.synthesize_fish(request["text"], voices, output, seed=attempt_seed,
                                                        history=request["history"]),
            output, seed=seed, attempts=ATTEMPTS, sampling=request["sampling"])
    except NoTake as exc:
        record = {"binding_sha256": key, "failed": str(exc)}
        write_json(record_path, record)
        return record
    record = {"binding_sha256": key, "audio_sha256": keep_audio(output), "seed": (seed + attempt) % 2**32,
              "history_turns": metadata.get("history_turns"), "finish_reason": metadata.get("finish_reason"),
              "duration_seconds": metadata.get("duration_seconds"), "worker": worker}
    write_json(record_path, record)
    return record


def render_all(engines, root, name, plan_requests, references, *, seeds, seed_base, notify=print):
    """Every request on every worker with every seed; ``batched`` ones are sent together."""
    jobs = [(worker, request, index) for worker in engines for request in plan_requests
            for index in range(seeds)]
    alone = [job for job in jobs if job[1]["variant"] != "batched"]
    together = [job for job in jobs if job[1]["variant"] == "batched"]

    def run(job):
        worker, request, index = job
        output = render_path(root, name, request, worker, index + 1)
        record_path = output.with_suffix(".json")
        if record_path.is_file() and read_json(record_path).get("failed") and not audio_present(output):
            record_path.unlink()  # a failed render is tried again on a rerun
        seed = (seed_base + request["number"] * 1000 + index * 100) % 2**32
        return render_one(engines[worker], worker, request, references[request["reference"]], output, seed)

    def on_worker(worker):
        # Each worker takes its requests one at a time, then its batched ones all at once;
        # workers run beside each other.
        mine = [job for job in alone if job[0] == worker]
        for count, job in enumerate(mine, 1):
            notify(f"  {worker} {count} of {len(mine)}: {job[1]['variant']} line {job[1]['number']}, "
                   f"seed {job[2] + 1}")
            run(job)
        batch = [job for job in together if job[0] == worker]
        if batch:
            notify(f"  {worker}: {len(batch)} batched renders, sent together")
            with ThreadPoolExecutor(max_workers=min(8, len(batch))) as pool:
                list(pool.map(run, batch))

    with ThreadPoolExecutor(max_workers=len(engines)) as pool:
        list(pool.map(on_worker, list(engines)))


SHARED = "shared"  # the take folder and page column of a run whose workers share the renders (--share)


def worker_rows(engine):
    """Requests a worker decodes at once: its ``/health`` ``concurrent_requests`` (1 when it does not say)."""
    try:
        health = engine._get_json(engine.url.rsplit("/v1/", 1)[0] + "/health")
    except Exception:
        return 1
    rows = health.get("concurrent_requests")
    return rows if isinstance(rows, int) and rows > 0 else 1


def render_shared(engines, root, name, plan_requests, references, *, seeds, seed_base, rows, notify=print):
    """Every request with every seed once, on whichever worker is free: each worker keeps ``rows[worker]``
    requests in flight, so a batching server decodes them together. A take's seed does not depend on
    its worker; its record says which one made it."""
    import queue
    import threading
    jobs = queue.Queue()
    for request in plan_requests:
        for index in range(seeds):
            jobs.put((request, index))
    total = jobs.qsize()
    done = [0]
    lock = threading.Lock()

    def slot(worker):
        while True:
            try:
                request, index = jobs.get_nowait()
            except queue.Empty:
                return
            output = render_path(root, name, request, SHARED, index + 1)
            record_path = output.with_suffix(".json")
            if record_path.is_file() and read_json(record_path).get("failed") and not audio_present(output):
                record_path.unlink()  # a failed render is tried again on a rerun
            seed = (seed_base + request["number"] * 1000 + index * 100) % 2**32
            record = render_one(engines[worker], worker, request, references[request["reference"]], output, seed,
                                bound_to=SHARED)
            with lock:
                done[0] += 1
                notify(f"  {done[0]} of {total}: {worker} {request['variant']} line {request['number']}, "
                       f"seed {index + 1}" + (" failed" if record.get("failed") else ""))

    slots = [worker for worker in engines for _ in range(rows[worker])]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        list(pool.map(slot, slots))


# ---------------------------------------------------------------- the page

# Listening speed on every experiment page: the button or ``>`` toggles 1x/2x for every player, pitch kept,
# remembered by the browser (as ``>`` does wherever the renderer plays audio to a person).
SPEED_BUTTON = '<button id="speed" title="Listening speed (>)">Speed 1x</button>'
SPEED_SCRIPT = """
(() => {
  const KEY = "experiment-listening-speed";
  let rate = Number(localStorage.getItem(KEY)) === 2 ? 2 : 1;
  const button = document.getElementById("speed");
  function apply() {
    document.querySelectorAll("audio").forEach(a => { a.preservesPitch = true; a.playbackRate = rate; });
    if (button) button.textContent = "Speed " + rate + "x";
  }
  function toggle() { rate = rate === 2 ? 1 : 2; localStorage.setItem(KEY, String(rate)); apply(); }
  if (button) button.addEventListener("click", toggle);
  document.addEventListener("keydown", e => {
    if (e.key === ">" && !/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) { e.preventDefault(); toggle(); } });
  // A player that starts (or loads) keeps the chosen speed.
  document.addEventListener("play", e => { e.target.playbackRate = rate; }, true);
  document.addEventListener("loadedmetadata", e => { e.target.playbackRate = rate; }, true);
  apply();
})();
"""


def relative(path, root):
    """The page's link to ``path``: the file that holds it (a logical WAV may be kept as its FLAC)."""
    return os.path.relpath(locate(path).resolve(), Path(root).resolve())


def write_index(root, plan, plan_requests, workers, seeds):
    root = Path(root)
    escape = html.escape
    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
             f"<title>Accent experiment: {escape(plan['name'])}</title><style>"
             "body{font:15px/1.4 system-ui,sans-serif;margin:16px}"
             "table{border-collapse:collapse;margin:8px 0 28px}"
             "td,th{border:1px solid #ccc;padding:6px;vertical-align:top;text-align:left}"
             "audio{width:200px;display:block}code{font-size:12px;white-space:pre-wrap}.wire{max-width:360px}"
             ".failed{color:#a00}.marks button{margin:2px 4px 8px 0}.marks button.on[data-value=clear]{background:#2a7;color:#fff}"
             ".marks button.on[data-value=faint]{background:#9c6;color:#000}"
             ".marks button.on[data-value=other]{background:#e90;color:#000}"
             ".marks button.on[data-value=no]{background:#c44;color:#fff}"
             ".marks.unsorted button[data-value=clear],.marks.unsorted button[data-value=faint],"
             ".marks.unsorted button[data-value=other]{outline:2px dashed #e90}.marks .which{color:#b60;font-size:13px}body.blind .label{color:transparent;user-select:none}"
             "#tally td,#tally th,#dtally td,#dtally th{text-align:right}#tally td:first-child,#dtally td:first-child{text-align:left}"
             ".before{color:#666;font-size:14px}.paragraph{border-left:3px solid #ccc;padding-left:8px}"
             ".dmarks button.on[data-value=fits]{background:#2a7;color:#fff}"
             ".dmarks button.on[data-value=flat]{background:#e90;color:#000}"
             ".dmarks button.on[data-value=wrong]{background:#c44;color:#fff}.dmarks{margin-bottom:10px}"
             ".dmarks:before{content:'delivery: ';font-size:12px;color:#666}.marks:before{content:'accent: ';font-size:12px;color:#666}"
             "</style></head><body>",
             f"<h1>Accent experiment: {escape(plan['name'])}</h1>",
             "<p>Each line is rendered again under every variant with the same seeds on every worker, so only "
             "the variant differs. Seed N is the same seed in each column. The first row is the take the book "
             "accepted.</p>"
             "<p>Mark each take as you listen: the voice's own accent <b>clear</b>, only <b>faint</b> (barely "
             "there), <b>another accent</b> (British, say), or <b>none</b>. Marks are kept in this browser and "
             "counted below. A take marked only <i>accent</i> on an earlier version of this page shows dashed "
             "outlines until you say which. <label><input type='checkbox' id='blind'> Blind: hide what each row is "
             "and shuffle the rows</label></p>"
             "<p>Mark each take's <b>delivery</b> too, against the paragraphs shown above the line: it <b>fits</b> "
             "the scene, it is <b>too flat</b> (the scene asks for more), or it is <b>wrong</b> (the wrong feeling, "
             "or overdone). The book's direction is shown for each line; a take need not follow it to fit.</p>"
             "<h2>Accent tally (clear · faint · another accent · none, of marked)</h2>"
             "<table id='tally'></table><p id='unsorted'></p>"
             "<h2>Delivery tally (fits · too flat · wrong, of marked)</h2><table id='dtally'></table>"
             "<p><button id='copy'>Copy the tally</button> <button id='clear'>Clear all marks</button> " + SPEED_BUTTON + "</p>"]
    if plan.get("sample_clip"):
        clip = plan["sample_clip"]
        parts.append(f"<p>Reference clip {clip['number']} ({clip['seconds']} s), heard as history by the "
                     f"reference-clip variants: <audio controls preload='none' "
                     f"src='{escape(relative(clip['audio'], root))}'></audio></p>")
    by_line = {}
    for request in plan_requests:
        by_line.setdefault(request["number"], []).append(request)
    for number, item in enumerate(plan["lines"], 1):
        scene = item.get("scene") or []
        direction = book_direction(item["text"], item["accent"]) if item.get("accent") else []
        parts.append(f"<h2>Line {number}: {escape(item['segment'])} ({escape(str(item['chapter']))})</h2>"
                     + "".join(f"<p class='before'>{escape(text)}</p>" for text in scene[:-1])
                     + (f"<p class='paragraph'>{escape(scene[-1])}</p>" if scene else "")
                     + f"<p><b>Line:</b> {escape(item['words'])}</p>"
                     + f"<p class='direction'>The book's direction: <b>{escape(', '.join(direction) or 'none')}</b></p>"
                     + "<table><tr><th>Variant</th><th>Sent</th>"
                     + "".join(f"<th>{escape(worker)}</th>" for worker in workers) + "</tr>")
        book = (f"<audio controls preload='none' src='{escape(relative(item['book_audio'], root))}'></audio>"
                + marks("book", "book", number, 1) if item.get("book_audio") else "missing")
        parts.append(f"<tr class='book'><td><b>Book's take</b></td><td class='wire'><code>{escape(item['text'])}</code><br>"
                     f"{item.get('history_turns', len(item.get('history', [])))} history turns</td>"
                     f"<td colspan='{len(workers)}'>{book}</td></tr>")
        for turn_number, turn in enumerate(item.get("heard", []), 1):
            heard = ("missing" if not turn.get("audio") else
                     f"<audio controls preload='none' src='{escape(relative(turn['audio'], root))}'></audio>"
                     + marks("heard", "book", number, turn_number)
                     + ("" if turn.get("same") else " <i>(this take was redone after; the line heard the earlier one)</i>"))
            parts.append(f"<tr class='heard'><td><b>Heard as history, turn {turn_number}</b></td>"
                         f"<td>{escape(turn['segment'])}</td><td colspan='{len(workers)}'>{heard}</td></tr>")
        for request in by_line.get(number, []):
            cells = []
            for worker in workers:
                players = []
                for index in range(seeds):
                    wav = render_path(root, plan["name"], request, worker, index + 1)
                    record_path = wav.with_suffix(".json")
                    record = read_json(record_path) if record_path.is_file() else {}
                    if audio_present(wav):
                        players.append(f"seed {index + 1}<audio controls preload='none' "
                                       f"src='{escape(relative(wav, root))}'></audio>"
                                       + marks(request["variant"], worker, number, index + 1))
                    elif record.get("failed"):
                        players.append(f"<span class='failed'>seed {index + 1} failed</span>")
                    else:
                        players.append(f"seed {index + 1}: not rendered")
                cells.append("<td>" + "".join(players) + "</td>")
            sent = (f"<code>{escape(request['text'])}</code><br>{len(request['history'])} history turns"
                    + (f"; {escape(json.dumps(request['sampling']))}" if request["sampling"] else "")
                    + ("; other reference" if request["reference"] == "other" else "")
                    + ("; clips as separate references" if request["reference"] == "separate" else ""))
            parts.append(f"<tr class='variant'><td class='label'><b>{escape(LABELS[request['variant']])}</b></td>"
                         f"<td class='wire label'>{sent}</td>"
                         + "".join(cells) + "</tr>")
        parts.append("</table>")
    order = ["book", "heard", *dict.fromkeys(request["variant"] for request in plan_requests)]
    labels = {"book": "Book's take", "heard": "Book's takes it heard as history",
              **{variant: LABELS[variant] for variant in order[2:]}}
    parts.append("<script>" + TALLY_SCRIPT.replace("__ORDER__", json.dumps(order))
                 .replace("__LABELS__", json.dumps(labels)).replace("__WORKERS__", json.dumps(list(workers)))
                 .replace("__STORE__", json.dumps(store_key(plan)))
                 + SPEED_SCRIPT + "</script></body></html>")
    page = root / "index.html"
    page.write_text("".join(parts), encoding="utf-8")
    return page


def store_key(plan):
    """Where the page keeps its marks in the browser: one place per voice, book and named run."""
    key = f"accent-marks:{plan['voice_id']}:{plan.get('book', '')}"
    return f"{key}:{plan['run']}" if plan.get("run") else key


# What a take can be marked. "yes" is the one mark earlier versions of the page had (any accent at all):
# such takes are shown as waiting to be sorted into clear, faint or another accent.
MARKS = (("clear", "clear"), ("faint", "faint"), ("other", "another accent"), ("no", "none"))


# How a take's delivery suits its scene.
DELIVERY_MARKS = (("fits", "fits"), ("flat", "too flat"), ("wrong", "wrong or overdone"))


def marks(variant, worker, number, seed):
    key = html.escape(f"{variant}|{worker}|{number}|{seed}")
    return (f"<div class='marks' data-key='{key}'>"
            + "".join(f"<button data-value='{value}'>{label}</button>" for value, label in MARKS)
            + "<span class='which'></span></div>"
            + f"<div class='dmarks' data-key='{key}'>"
            + "".join(f"<button data-value='{value}'>{label}</button>" for value, label in DELIVERY_MARKS)
            + "</div>")


TALLY_SCRIPT = r"""
const ORDER = __ORDER__, LABELS = __LABELS__, WORKERS = __WORKERS__, STORE = __STORE__;
let marks = JSON.parse(localStorage.getItem(STORE) || "{}");
const DSTORE = STORE + ":delivery";
let dmarks = JSON.parse(localStorage.getItem(DSTORE) || "{}");
function save() { localStorage.setItem(STORE, JSON.stringify(marks)); localStorage.setItem(DSTORE, JSON.stringify(dmarks)); draw(); }
const DKINDS = ["fits", "flat", "wrong"];
function drawDelivery() {
  document.querySelectorAll(".dmarks").forEach(box => {
    const mark = dmarks[box.dataset.key];
    box.querySelectorAll("button").forEach(button => button.classList.toggle("on", button.dataset.value === mark));
  });
  const count = {};
  for (const [key, mark] of Object.entries(dmarks)) {
    const [variant, worker] = key.split("|");
    const cell = count[variant + "|" + worker] ??= {fits: 0, flat: 0, wrong: 0, all: 0};
    cell.all++; cell[mark]++;
  }
  const show = cell => cell && cell.all ? DKINDS.map(kind => cell[kind]).join(" · ") + " of " + cell.all : "";
  const rows = ["<tr><th>Variant</th>" + WORKERS.map(w => "<th>" + w + "</th>").join("") + "<th>all</th></tr>"];
  for (const variant of ORDER) {
    const own = variant === "book" || variant === "heard";
    const total = {fits: 0, flat: 0, wrong: 0, all: 0};
    const tds = WORKERS.map(worker => {
      const cell = count[variant + "|" + worker];
      if (cell) for (const kind in total) total[kind] += cell[kind];
      return "<td>" + show(cell) + "</td>";
    });
    const all = own ? count[variant + "|book"] : total;
    rows.push("<tr><td>" + LABELS[variant] + "</td>" + (own ? "<td colspan=" + WORKERS.length + "></td>" : tds.join(""))
              + "<td>" + show(all) + "</td></tr>");
  }
  document.getElementById("dtally").innerHTML = rows.join("");
}
const KINDS = ["clear", "faint", "other", "no"];
function draw() {
  document.querySelectorAll(".marks").forEach(box => {
    const mark = marks[box.dataset.key];
    box.querySelectorAll("button").forEach(button => button.classList.toggle("on", button.dataset.value === mark));
    box.classList.toggle("unsorted", mark === "yes");
    box.querySelector(".which").textContent = mark === "yes" ? "marked accent before: which?" : "";
  });
  const count = {};
  let unsorted = 0;
  for (const [key, mark] of Object.entries(marks)) {
    const [variant, worker] = key.split("|");
    const cell = count[variant + "|" + worker] ??= {clear: 0, faint: 0, other: 0, no: 0, yes: 0, all: 0};
    cell.all++; cell[mark] = (cell[mark] || 0) + 1;
    if (mark === "yes") unsorted++;
  }
  const show = cell => cell && cell.all ? KINDS.map(kind => cell[kind]).join(" · ") + " of " + cell.all
                                          + (cell.yes ? " (" + cell.yes + " unsorted)" : "") : "";
  const rows = ["<tr><th>Variant</th>" + WORKERS.map(w => "<th>" + w + "</th>").join("") + "<th>all</th></tr>"];
  for (const variant of ORDER) {
    // The book's own takes (the line's, and the ones it heard) have one column, not one per worker.
    const own = variant === "book" || variant === "heard";
    const total = {clear: 0, faint: 0, other: 0, no: 0, yes: 0, all: 0};
    const tds = WORKERS.map(worker => {
      const cell = count[variant + "|" + worker];
      if (cell) for (const kind in total) total[kind] += cell[kind] || 0;
      return "<td>" + show(cell) + "</td>";
    });
    const all = own ? count[variant + "|book"] : total;
    rows.push("<tr><td>" + LABELS[variant] + "</td>" + (own ? "<td colspan=" + WORKERS.length + "></td>" : tds.join(""))
              + "<td>" + show(all) + "</td></tr>");
  }
  document.getElementById("tally").innerHTML = rows.join("");
  drawDelivery();
  document.getElementById("unsorted").innerHTML = unsorted
    ? unsorted + " takes were marked only <i>accent</i> before. <button id='next'>Go to the next one</button>" : "";
}
document.addEventListener("click", event => {
  if (event.target.id === "next") {
    const box = document.querySelector(".marks.unsorted");
    if (box) { box.scrollIntoView({block: "center"}); box.previousElementSibling?.focus(); }
    return;
  }
  const box = event.target.closest(".marks, .dmarks");
  if (!box || event.target.tagName !== "BUTTON") return;
  const value = event.target.dataset.value, store = box.classList.contains("dmarks") ? dmarks : marks;
  if (store[box.dataset.key] === value) delete store[box.dataset.key]; else store[box.dataset.key] = value;
  save();
});
document.getElementById("clear").onclick = () => { if (confirm("Clear every mark?")) { marks = {}; dmarks = {}; save(); } };
document.getElementById("copy").onclick = () => {
  const table = id => [...document.querySelectorAll(id + " tr")].map(tr => [...tr.children].map(td => td.textContent).join("\t")).join("\n");
  navigator.clipboard.writeText("Accent\n" + table("#tally") + "\n\nDelivery\n" + table("#dtally") + "\n\n"
                                + JSON.stringify({accent: marks, delivery: dmarks}));
};
const original = new Map();
document.getElementById("blind").onchange = event => {
  document.body.classList.toggle("blind", event.target.checked);
  document.querySelectorAll("table:not(#tally) tbody").forEach(body => {
    const rows = [...body.querySelectorAll("tr.variant")];
    if (!original.has(body)) original.set(body, rows);
    const ordered = event.target.checked ? rows.map(row => [Math.random(), row]).sort((a, b) => a[0] - b[0]).map(pair => pair[1])
                                         : original.get(body);
    ordered.forEach(row => body.appendChild(row));
  });
};
draw();
"""


# ---------------------------------------------------------------- run

def worker_engines(config, names, notify=print):
    from epub_tts_narrator.renderer.pool import pool_sampling
    engines = {}
    configured = {worker["name"]: worker for worker in (config.get("render_pool") or {}).get("workers", [])}
    for name in names:
        if name == "local":
            from epub_tts_narrator.renderer.auto_serve import resolve_small_job_engine
            engine = resolve_small_job_engine(config, notify=notify)
        elif name in configured and configured[name].get("type") == "fish_http":
            from epub_tts_narrator.renderer.fish_http import FishHTTPEngine
            engine = FishHTTPEngine(configured[name], sampling=pool_sampling(config))
        else:
            raise ValueError(f"{name!r} is neither 'local' nor a fish_http worker in [[render_pool.workers]]")
        engine.check_continuity()
        engines[name] = engine
    return engines


def reference_of(binding_record):
    return {"kind": "reference", "reference_audio": binding_record["reference_audio"],
            "reference_text": binding_record["reference_text"],
            "reference_sha256": binding_record["reference_sha256"]}


def run(args):
    from functools import partial
    from compare_reference_clips import resolve_voice, voice_name
    from epub_tts_narrator.config import resolve_config_path
    from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
    from epub_tts_narrator.renderer.bundle import load_bundle
    from epub_tts_narrator.renderer.config import SAMPLING_DEFAULTS, load_config
    from epub_tts_narrator.renderer import sent_prompt

    bundle = load_bundle(args.book)
    config = load_config(args.config)
    config["_config_path"] = str(resolve_config_path(args.config).resolve())
    config = resolve_book_config(bundle, config)
    voice_id = resolve_voice(bundle, args.voice)
    name = voice_name(bundle, voice_id)
    work_dir = Path(config["render"]["work_dir"])
    folder = re.sub(r"[^A-Za-z0-9]+", "-", name + (f" {args.run}" if args.run else "")).strip("-") or "voice"
    root = Path(args.output or work_dir / "accent-experiment" / folder)
    store = voice_store(bundle, config)
    names = {voice["id"]: voice_name(bundle, voice["id"]) for voice in bundle["cast"]["voices"]}
    describe = partial(sent_prompt.describe, voice_names=names)

    takes = voice_takes(work_dir, voice_id)
    lines = choose_lines(takes, args.lines, describe, voice_id, args.segments)
    for item in lines:
        item["scene"] = scene_of(bundle["source"]["blocks"], item.get("block_id"))
    if not lines:
        raise ValueError(f"{name} has no accepted take with its accent tag and a delivery tag to experiment on")
    own = store.load(voice_id)
    if own is None:
        raise ValueError(f"{name} has no selected voice recording")
    references = {"own": reference_of(own)}
    variants = [variant for variant in (args.variants or VARIANTS)
                if variant not in OPTIONAL or getattr(args, OPTIONAL[variant])]
    by_segment = {segment: clip for _sequence, segment, clip in takes}

    def history_of(segments):
        turns = []
        for segment in segments:
            if segment not in by_segment:
                raise ValueError(f"No accepted single take of {name} for segment {segment}")
            turns.append((describe(by_segment[segment])["wire"]["text"],
                          read_json(_own_codes(by_segment[segment]))["codes"]))
        return turns

    clip = None
    if {"sample-history", "sample-then-latest"} & set(variants):
        from epub_tts_narrator.renderer.auto_serve import server_absent
        clip = sample_clip(own, args.sample_clip, root, name, config["engine"]["checkpoint"],
                           may_encode=lambda: server_absent(config), encode=not (args.dry_run or args.page_only))
    accented = history_of(args.accented_take) if {"accented-history", "trusted-latest"} & set(variants) else None
    plain = history_of(args.plain_take) if "plain-history" in variants else None
    if "other-reference" in variants:
        other = store.load(args.reference_voice)
        if other is None:
            raise ValueError(f"{args.reference_voice!r} has no selected voice recording in this book's series")
        references["other"] = reference_of(other)
    if any(variant.startswith(SEPARATE) for variant in variants):
        separate = separate_clips(own, root, name, write=not (args.dry_run or args.page_only))
        if separate is None:
            print(f"{name}'s recording is one clip: the separate-references variants are left out.")
            variants = [variant for variant in variants if not variant.startswith(SEPARATE)]
        else:
            references["separate"] = separate
    engine_sampling = {key: config["engine"].get(key, SAMPLING_DEFAULTS[key]) for key in ("temperature", "top_p", "top_k")}
    plan_requests = requests(lines, variants, accented_history=accented, plain_history=plain,
                             engine_sampling=engine_sampling, sample_turn=sample_turns(clip) if clip else None)
    clip_note = ({"number": args.sample_clip, "audio": clip["audio"], "seconds": round(clip["seconds"], 2)}
                 if clip else None)
    differing = [item["segment"] for item in lines
                 if (read_json(Path(item["clip"]) / "accepted.json").get("request") or {})
                 .get("synthesis_identity", {}).get("voice", {}).get("reference_sha256")
                 not in (None, references["own"]["reference_sha256"])]

    print(f"{name} ({voice_id}): {len(lines)} lines, {len(variants)} variants, {args.seeds} seeds, "
          f"workers {', '.join(args.workers)}"
          + (f" sharing {len(plan_requests) * args.seeds} renders" if args.share
             else f": {len(plan_requests) * args.seeds * len(args.workers)} renders"))
    columns = [SHARED] if args.share else list(args.workers)
    if differing:
        print(f"Note: {len(differing)} of these takes were made from an earlier recording of the voice; "
              "the experiment uses the current one.")
    if args.page_only:
        plan = read_json(root / "plan.json")
        # Older plans did not keep the takes each line heard: the lines just chosen again have them.
        heard = {item["segment"]: item["heard"] for item in lines}
        scenes = {item["segment"]: item["scene"] for item in lines}
        plan["lines"] = [{**item, "heard": item.get("heard") or heard.get(item["segment"], []),
                          "scene": item.get("scene") or scenes.get(item["segment"], [])} for item in plan["lines"]]
        if clip_note and clip_note["audio"]:
            plan["sample_clip"] = clip_note
        write_json(root / "plan.json", plan)
        print(f"Open {write_index(root, plan, plan_requests, plan.get('columns') or list(plan['workers']), args.seeds)}")
        return 0
    if args.dry_run:
        for request in plan_requests:
            prefix, tags, rest = split_text(request["text"])
            print(f"line {request['number']} {request['variant']}: "
                  f"{''.join(f'[{tag}]' for tag in tags)} … ({len(WORDS.findall(rest))} words, "
                  f"{len(request['history'])} history turns)")
        print(f"Output: {root}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    plan = {"format": "accent-experiment", "version": VERSION, "book": str(Path(args.book).resolve()),
            "voice_id": voice_id, "name": name, "run": args.run, "variants": variants, "workers": list(args.workers),
            "columns": columns,
            "seeds": args.seeds, **({"sample_clip": clip_note} if clip_note else {}),
            "lines": [{key: value for key, value in item.items() if key != "history"} | {"history_turns": len(item["history"])}
                      for item in lines]}
    write_json(root / "plan.json", plan)
    engines = worker_engines(config, args.workers)
    try:
        if args.share:
            rows = {worker: worker_rows(engine) for worker, engine in engines.items()}
            print("In flight at once: " + ", ".join(f"{worker} {count}" for worker, count in rows.items()))
            render_shared(engines, root, name, plan_requests, references, seeds=args.seeds,
                          seed_base=config["render"]["seed"], rows=rows)
        else:
            render_all(engines, root, name, plan_requests, references, seeds=args.seeds,
                       seed_base=config["render"]["seed"])
    finally:
        for engine in engines.values():
            close = getattr(engine, "close", None)
            if callable(close):
                close()
    page = write_index(root, plan, plan_requests, columns, args.seeds)
    print(f"Open {page}")
    return 0


def _own_codes(clip):
    """The codes file a take generated (its ``engine_metadata.continuity_codes``)."""
    marker = (read_json(Path(clip) / "accepted.json").get("engine_metadata") or {}).get("continuity_codes") or {}
    return Path(clip) / marker["file"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="render the lines under every variant and write index.html")
    run_parser.add_argument("book", help="published book directory")
    run_parser.add_argument("--voice", required=True, help="voice ID, character name or alias")
    run_parser.add_argument("--config", default=None, help="configuration file (default: the usual one)")
    run_parser.add_argument("--lines", type=int, default=8, help="lines to pick when --segments is not given")
    run_parser.add_argument("--segments", nargs="+", help="exact segment IDs to use instead")
    run_parser.add_argument("--seeds", type=int, default=3, help="seeds per line and variant")
    run_parser.add_argument("--workers", nargs="+", default=["local"],
                            help="'local' and/or [[render_pool.workers]] names (default: local)")
    run_parser.add_argument("--share", action="store_true",
                            help="the workers share the renders (each take made once, on whichever is free, "
                                 "as many at once as each batches) instead of every worker making every take")
    run_parser.add_argument("--variants", nargs="+", choices=VARIANTS, help="only these variants")
    run_parser.add_argument("--accented-take", nargs="+", default=[], metavar="SEGMENT",
                            help="segments whose takes clearly have the accent, used as history")
    run_parser.add_argument("--plain-take", nargs="+", default=[], metavar="SEGMENT",
                            help="segments whose takes clearly lack the accent, used as history")
    run_parser.add_argument("--reference-voice", help="another voice ID whose recording to try")
    run_parser.add_argument("--sample-clip", type=int, default=1, metavar="N",
                            help="which of the voice's reference clips the sample-history variants hear (default: 1)")
    run_parser.add_argument("--output", help="output directory")
    run_parser.add_argument("--run", help="name of a follow-up run: its own folder and its own marks in the browser")
    run_parser.add_argument("--dry-run", action="store_true", help="list lines and variant texts; load no model")
    run_parser.add_argument("--page-only", action="store_true",
                            help="rewrite index.html from the saved renders; load no model")
    args = parser.parse_args(argv)
    if args.lines < 1 or args.seeds < 1:
        parser.error("--lines and --seeds must be at least 1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
