"""Crowd murmur: a group's voices talking quietly under a passage (``COLLECTIVE_VOICES.md`` §5.7).

A segment's ``murmur`` (``FORMAT.md``) names a group and the segment its
span ends with. When a person has cast that group's ensemble, the render:

1. makes **murmur takes**: each of the group's voices (at most 8) says a few
   short conversational sentences from a fixed, project-owned set (never book
   text), or, with ``from_line``, the book line many people say. Every take
   passes ordinary text verification (``verified_take``, purpose
   ``reference``: no chapter history);
2. builds one **bed loop** per group and text choice: each voice's takes in a
   row with seeded gaps, voices offset from one another, summed, low-passed
   and levelled. A loop of generic sentences must *fail* recognition: if the
   primary recognizer hears a run of ``MAX_HEARD_RUN`` or more of its words,
   it is filtered harder once and, if still heard, refused (the passage renders
   without it). A ``from_line`` loop says the book's own words, so it is not
   checked;
3. mixes the loop under the span while the chapter is composed: about
   ``LEVEL_DB`` under the span's speech, ducked under every spoken frame, with
   the span's shape (steady, swell, fade). Not a frame of the chapter moves, so
   takes, verification, censorship, history and ``sync.json`` are untouched.

Beds are cached under ``render-work/murmurs/KEY/`` and their keys and hashes
join the chapter identity; a remote chapter service renders without them.
"""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import re

from .common import digest, read_json, write_json

RECIPE_VERSION = 1
MAX_VOICES = 8
LOOP_SECONDS = 20.0
MAX_HEARD_RUN = 3
LEVEL_DB = {"low": -24.0, "medium": -18.0}
DUCK_DB = 5.0
SHAPES = ("steady", "swell", "fade", "swell_fade")
CUTOFFS_HZ = (2800.0, 1800.0)  # the first try, then the harder filter

# Ordinary conversational sentences, written for this project (never book text).
SENTENCES = (
    "Did you see who came in just now?",
    "I told him it would never work.",
    "Keep your voice down, they can hear us.",
    "Over there, by the far door.",
    "Have you heard anything more about it?",
    "She said they would be here by now.",
    "I don't like the look of this at all.",
    "Move a little, I can't see a thing.",
    "Who was that, do you know him?",
    "It was the same last time, remember?",
    "Wait, listen, something is happening.",
    "I thought it would take much longer.",
    "Not now, we can talk about it later.",
    "Well, that is a surprise, isn't it?",
    "Somebody should tell them, really.",
    "Look at that, did you ever see such a thing?",
)
_WORDS = re.compile(r"[\w']+")


def lane_texts(lane, count=4):
    """The sentences lane ``lane`` says (distinct per lane, deterministic)."""
    return [SENTENCES[(lane * count + index) % len(SENTENCES)] for index in range(count)]


def bed_key(voices, texts, sample_rate):
    """The cache key of one bed: its recipe, voices (by recording), texts and rate."""
    return digest({"kind": "murmur_bed", "version": RECIPE_VERSION, "voices": voices, "texts": texts,
                   "sample_rate": sample_rate, "loop_seconds": LOOP_SECONDS})


def plan_spans(rows, cast):
    """``(spans, skipped)`` for one chapter's rows: each murmur with its group's cast voices.

    A span whose group has no ensemble a person cast is skipped (listed, never
    blocking): its voices are not designed yet.
    """
    if not any(isinstance(row.get("murmur"), dict) for row in rows):
        return [], []
    from ..ensembles import ensemble, lanes_of
    characters = {character["id"]: character for character in cast.get("characters", [])}
    voices = {voice["id"]: voice for voice in cast.get("voices", [])}
    by_id = {row["id"]: row for row in rows}
    spans, skipped = [], []
    for row in rows:
        value = row.get("murmur")
        if not isinstance(value, dict):
            continue
        group = characters.get(value.get("group"))
        lead = voices.get((group or {}).get("voice_id"))
        if lead is None or not (ensemble(lead) or {}).get("members"):
            skipped.append({"segment_id": row["id"], "group": (group or {}).get("name", value.get("group"))})
            continue
        line = by_id.get(value.get("from_line")) if value.get("from_line") else None
        spans.append({"start": row["id"], "until": value["until"], "group": group["id"], "name": group["name"],
                      "shape": value.get("shape", "steady"), "level": value.get("level", "low"),
                      "voices": lanes_of(lead)[:MAX_VOICES],
                      "from_line": line["id"] if line else None,
                      "line_text": _spoken(line) if line else None})
    return spans, skipped


def beds_by_voice(bundle):
    """``{group voice ID: [{"span", "passages"}]}``: the distinct murmur beds the book plans, by group voice.

    A group's murmurs of generic talk share one bed; one repeating a book line
    has its own. ``span`` is one to make it from; ``passages`` counts its murmurs.
    """
    voice_of = {character["id"]: character["voice_id"] for character in bundle["cast"]["characters"]}
    beds = {}
    for chapter in bundle.get("chapters", []):
        spans, _ = plan_spans(chapter.get("rows", []), bundle["cast"])
        for span in spans:
            key = (voice_of.get(span["group"]), tuple(span["voices"]), span.get("line_text"))
            beds.setdefault(key, {"span": span, "passages": 0})["passages"] += 1
    grouped = {}
    for (voice_id, _, _), bed in beds.items():
        grouped.setdefault(voice_id, []).append(bed)
    return grouped


def group_beds(bundle, voice_id):
    """The distinct murmur beds the book plans for the group whose voice is ``voice_id`` (``beds_by_voice``)."""
    return beds_by_voice(bundle).get(voice_id, [])


def _spoken(row):
    from ..spoken_text import build_spoken
    return build_spoken(row)[0].strip().strip("\"“”‘’'")


# Bed building -------------------------------------------------------------------

def _samples(path):
    from .lane_mix import from_bytes
    from .stored_audio import open_wave
    with open_wave(path) as stream:
        return from_bytes(stream.readframes(stream.getnframes()))


def _fraction(*parts):
    return int(digest(list(parts))[:12], 16) / float(16 ** 12)


def _lowpass(values, hz, sample_rate):
    from .lane_mix import _lowpass as one_pole
    # Two passes: a gentler slope than one, still deterministic and length preserving.
    return one_pole(one_pole(values, hz, sample_rate), hz, sample_rate)


def build_loop(lanes, key, sample_rate, cutoff):
    """Mix each lane's takes (lists of PCM16 arrays) into one levelled loop of ``LOOP_SECONDS``."""
    frames = int(LOOP_SECONDS * sample_rate)
    total = array("d", bytes(8 * frames))
    for number, takes in enumerate(lanes):
        cursor = int(_fraction(key, "start", number) * 2.0 * sample_rate)
        index = 0
        while cursor < frames and takes:
            take = takes[index % len(takes)]
            for offset, value in enumerate(take):
                if cursor + offset >= frames:
                    break
                total[cursor + offset] += value
            cursor += len(take) + int((0.2 + 0.6 * _fraction(key, "gap", number, index)) * sample_rate)
            index += 1
    filtered = _lowpass(total, cutoff, sample_rate)
    from .lane_mix import gated_rms
    level = gated_rms(filtered, sample_rate) or 1.0
    scale = 3000.0 / level
    return array("h", (max(-32768, min(32767, round(value * scale))) for value in filtered))


def heard_run(transcript_words, texts):
    """The longest run of consecutive words the recognizer heard from the murmur sentences."""
    sentences = [[word.casefold() for word in _WORDS.findall(text)] for text in texts]
    heard = [word.casefold() for word in transcript_words]
    best = 0
    for sentence in sentences:
        for start in range(len(heard)):
            for begin in range(len(sentence)):
                length = 0
                while (start + length < len(heard) and begin + length < len(sentence)
                       and heard[start + length] == sentence[begin + length]):
                    length += 1
                best = max(best, length)
    return best


def _transcript_words(verifier, path):
    result = verifier.transcribe(path)
    text = result.get("text") if isinstance(result, dict) else str(result or "")
    if not text and isinstance(result, dict):
        text = " ".join(segment.get("text", "") for segment in result.get("segments", []))
    return _WORDS.findall(text or "")


BED_RECORD = "bed.json"
ROUND_FILE = "-round.json"
FRESH_ROUNDS = 2  # a murmur line's takes: its current round, then once more with new seeds


def _texts(span):
    return ([[span["line_text"]] for _ in span["voices"]] if span.get("line_text")
            else [lane_texts(number) for number, _ in enumerate(span["voices"])])


def _bed_folder(span, voices, config, work):
    """``(key, folder)`` of ``span``'s bed for these recordings."""
    identity = [voices[voice_id]["asset_hash"] for voice_id in span["voices"]]
    key = bed_key(identity, _texts(span), config["render"]["sample_rate"])
    return key, Path(work) / "murmurs" / key


def cached_bed(span, voices, config, work):
    """The bed a person made in cast for ``span`` (``{"key", "audio_sha256"}``), or None: render makes none."""
    key, folder = _bed_folder(span, voices, config, work)
    record_path = folder / BED_RECORD
    if not record_path.is_file():
        return None
    record = read_json(record_path)
    if record.get("status") != "ok":
        return None
    from .stored_audio import audio_hash
    try:
        if audio_hash(folder / record["audio_file"]) != record["audio_sha256"]:
            return None
    except OSError:
        return None
    return {"key": key, "audio_sha256": record["audio_sha256"]}


def bed_status(span, voices, config, work):
    """What cast shows for ``span``'s bed: ``{"key", "status", "error", "audio_file", "lines", "heard_run"}``.

    ``status``: ``ok`` (made), ``missing`` (not made yet, or its voices'
    recordings changed since), ``failed`` (a line none of whose takes
    passed; ``error`` says why) or ``refused`` (understood even when
    filtered harder). ``lines``: the takes made for each line, ``[{"voice_id",
    "text_sha256", "rounds": [request hashes, oldest first]}]``.
    """
    from .stored_audio import locate
    key, folder = _bed_folder(span, voices, config, work)
    record_path = folder / BED_RECORD
    record = read_json(record_path) if record_path.is_file() else {}
    status = record.get("status") or "missing"
    if status == "ok" and cached_bed(span, voices, config, work) is None:
        status = "missing"
    return {"key": key, "status": status, "error": record.get("error"), "heard_run": record.get("heard_run"),
            "audio_file": locate(folder / record["audio_file"]) if status == "ok" else None,
            "lines": record.get("lines") or []}


def _round_path(request, work):
    return Path(work) / "murmur-takes" / (digest(request) + ROUND_FILE)


def _current_round(request, work):
    path = _round_path(request, work)
    value = read_json(path).get("round") if path.is_file() else 1
    return value if type(value) is int and value >= 1 else 1


def _round_request(request, number):
    """A line's request for round ``number``: the first is the line's own; later ones get new seeds."""
    return request if number == 1 else dict(request, round=number)


def _chosen_round(request, work):
    """The round to use: one whose take a person chose in cast (newest first), else the current round."""
    from .take_selection import current_acceptance
    current = _current_round(request, work)
    for number in range(current, 0, -1):
        hashed = digest(_round_request(request, number))
        if current_acceptance(Path(work) / "murmur-takes" / hashed, hashed) is not None:
            return number
    return current


def _next_round(request, work):
    number = _current_round(request, work) + 1
    path = _round_path(request, work)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"format": "audiobook-renderer-murmur-take-round", "version": 1, "round": number})
    return number


def _failure_words(report):
    """Why a murmur line's last take failed, in plain words with its recorded reason (never book text)."""
    from ..run_shell_model import attempt_cause
    from .diagnostics import safe_error_text
    raw = report.get("provider_error") or report.get("error")
    reasons = [reason for reason in report.get("reasons") or [] if reason != "generation_or_verification_error"]
    detail = safe_error_text(raw) if raw else ", ".join(reasons)
    return f"Its last take {attempt_cause(raw, reasons)}" + (f" ({detail})" if detail else "")


def make_bed(span, voices, engine, verifier, config, work, *, notify=print, fresh=False):
    """Make ``span``'s bed in cast (``{"key", "audio_sha256"}``), or None with its ``bed.json`` saying why.

    Each line is verified like a chapter's, so a take the silence watch stopped
    is kept for verification (``continuity.verified_outside_chapter``). A
    line none of whose takes pass gets one more round with new seeds; if
    that fails too the bed is recorded ``failed`` with the error, for a
    person to look into (its takes stay listed). ``fresh``: every line gets
    a new round first, so a remade bed has new takes. A loop the recognizer
    still understands after the harder filter is ``refused``.
    """
    from .continuity import verified_outside_chapter
    from .workflow import SpeechVerificationFailed, verified_take
    key, folder = _bed_folder(span, voices, config, work)
    record_path = folder / BED_RECORD
    texts = _texts(span)
    notify(f"Recording the murmur of {span['name']} ({len(span['voices'])} voices)")
    lanes, takes_record, lines = [], [], []
    folder.mkdir(parents=True, exist_ok=True)

    def save(record):
        write_json(record_path, {"format": "audiobook-renderer-murmur", "version": RECIPE_VERSION, "key": key,
                                 **record, "lines": lines})

    for voice_id, lane in zip(span["voices"], texts):
        voice = voices[voice_id]
        lane_takes = []
        for text in lane:
            request = {"kind": "murmur_take", "version": RECIPE_VERSION, "engine": engine.identity,
                       "voice_asset_hash": voice["asset_hash"], "text": text, "base_seed": config["render"]["seed"]}
            line = {"voice_id": voice_id, "text_sha256": digest(text), "rounds": []}
            lines.append(line)

            def generate(path, seed, v=voice, t=text):
                with verified_outside_chapter():
                    return engine.synthesize(t, v, path, seed=seed, direction="talking quietly to a neighbour")
            number = _next_round(request, work) if fresh else _chosen_round(request, work)
            taken, error = None, None
            for tried in range(FRESH_ROUNDS):
                if tried:
                    number = _next_round(request, work)
                round_request = _round_request(request, number)
                latest = max(number, _current_round(request, work))
                line["rounds"] = [digest(_round_request(request, n)) for n in range(1, latest + 1)]
                try:
                    taken = verified_take(text, generate, Path(work) / "murmur-takes" / digest(round_request),
                                          round_request, verifier, config, notify=notify, purpose="reference")
                    break
                except SpeechVerificationFailed as exc:
                    error = _failure_words(exc.report or {})
            if taken is None:
                save({"status": "failed", "error": error or "No take passed verification"})
                notify(f"No take of a line of the murmur of {span['name']} passed; see its line takes in cast")
                return None
            wav, accepted = taken
            lane_takes.append(_samples(wav))
            takes_record.append({"voice_id": voice_id, "text_sha256": digest(text),
                                 "audio_sha256": accepted["audio_sha256"]})
        lanes.append(lane_takes)
    flat = [sentence for lane in texts for sentence in lane]
    run = 0
    for attempt, cutoff in enumerate(CUTOFFS_HZ):
        loop = build_loop(lanes, key, config["render"]["sample_rate"], cutoff)
        name = f"murmur-bed-{span['group']}-{key[:12]}-try{attempt + 1}.wav"
        _write(folder / name, loop, config["render"]["sample_rate"])
        run = 0 if span.get("line_text") else heard_run(_transcript_words(verifier, folder / name), flat)
        if run < MAX_HEARD_RUN:
            from .stored_audio import audio_hash, store_quietly
            sha = audio_hash(folder / name)
            save({"status": "ok", "audio_file": name, "audio_sha256": sha, "cutoff_hz": cutoff, "heard_run": run,
                  "takes": takes_record})
            store_quietly(folder / name, expected_sha256=sha)  # kept as its exact FLAC
            return {"key": key, "audio_sha256": sha}
        (folder / name).unlink()  # too intelligible: never used, the next try filters harder
        notify(f"The murmur of {span['name']} was still intelligible ({run} words heard); filtering it harder")
    save({"status": "refused", "heard_run": run, "takes": takes_record,
          "error": f"Still understood after the harder filter ({run} words in a row heard)"})
    notify(f"The murmur of {span['name']} stays intelligible; its passage renders without it")
    return None


def _write(path, samples, sample_rate):
    import wave
    from .lane_mix import to_bytes
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(to_bytes(samples))


def prepare_chapter_murmurs(chapter, voices, config, work, *, notify=print):
    """Attach ``chapter["murmurs"]`` (path-free bed keys) for the chapter's planned spans whose beds cast made.

    Render makes no bed: a span whose bed is not made, failed or was refused
    renders without it, and the log says to make it in cast.
    """
    attached = []
    for span in chapter.get("murmur_spans", []):
        if any(voice_id not in voices for voice_id in span["voices"]):
            continue
        bed = cached_bed(span, voices, config, work)
        if bed is None:
            status = bed_status(span, voices, config, work)["status"]
            why = {"failed": "could not be made", "refused": "stays intelligible"}.get(status, "is not made yet")
            notify(f"The murmur of {span['name']} {why}; its passage renders without it "
                   "(make it in cast: the group's C menu)")
            continue
        attached.append({key: span[key] for key in ("start", "until", "group", "shape", "level")}
                        | {"bed": bed, "recipe_version": RECIPE_VERSION})
    if attached:
        chapter["murmurs"] = attached
    else:
        chapter.pop("murmurs", None)
    return attached


# Mixing under a composed chapter ----------------------------------------------------

def _envelope(position, shape):
    if shape == "swell":
        return 0.3 + 0.7 * min(1.0, position / 0.4)
    if shape == "fade":
        return 1.0 if position < 0.5 else 1.0 - 0.8 * (position - 0.5) / 0.5
    if shape == "swell_fade":
        return min(_envelope(position, "swell"), _envelope(position, "fade"))
    return 1.0


def apply_beds(wav_path, segments, murmurs, work, sample_rate):
    """Mix every attached bed loop under its span of the composed chapter, in place; frames unchanged."""
    import wave
    from .lane_mix import from_bytes, gated_rms, to_bytes
    from .stored_audio import audio_hash
    frames_by_segment = {}
    for segment in segments:
        start, end = segment["chapter_start_frame"], segment["chapter_end_frame"]
        known = frames_by_segment.setdefault(segment["segment_id"], [start, end])
        known[0], known[1] = min(known[0], start), max(known[1], end)
    with wave.open(str(wav_path), "rb") as stream:
        chapter = from_bytes(stream.readframes(stream.getnframes()))
    applied = []
    block = max(1, int(0.05 * sample_rate))
    for murmur in murmurs:
        if murmur["start"] not in frames_by_segment or murmur["until"] not in frames_by_segment:
            continue
        start = frames_by_segment[murmur["start"]][0]
        end = frames_by_segment[murmur["until"]][1]
        if end <= start:
            continue
        folder = Path(work) / "murmurs" / murmur["bed"]["key"]
        record = read_json(folder / "bed.json")
        wav = folder / record["audio_file"]
        if audio_hash(wav) != murmur["bed"]["audio_sha256"]:
            raise ValueError("A murmur bed changed after it was made; render again to rebuild it")
        loop = _samples(wav)
        speech = gated_rms(chapter[start:end], sample_rate) or 3000.0
        gain = speech * 10 ** (LEVEL_DB.get(murmur["level"], LEVEL_DB["low"]) / 20) / 3000.0
        duck = 10 ** (-DUCK_DB / 20)
        edge = int(0.3 * sample_rate)
        length = end - start
        for block_start in range(start, end, block):
            block_end = min(end, block_start + block)
            piece = chapter[block_start:block_end]
            loud = math.sqrt(sum(value * value for value in piece) / len(piece)) if piece else 0.0
            factor = duck if loud >= 328 else 1.0
            for frame in range(block_start, block_end):
                position = (frame - start) / length
                ramp = min(1.0, (frame - start) / edge, (end - frame) / edge) if edge else 1.0
                value = loop[(frame - start) % len(loop)] * gain * factor * _envelope(position, murmur["shape"]) * ramp
                chapter[frame] = max(-32768, min(32767, chapter[frame] + round(value)))
        applied.append({"start": murmur["start"], "until": murmur["until"], "group": murmur["group"],
                        "chapter_start_frame": start, "chapter_end_frame": end})
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(to_bytes(chapter))
    return applied
