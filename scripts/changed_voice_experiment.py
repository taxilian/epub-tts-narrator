#!/usr/bin/env python3
"""Can ZONOS3-Mini change a character's voice (older, hoarse, growling) better than cloning with a direction does?

A changed voice (``derived_from``) is cloned by Drama 3 today from the
character's base recording, with the change as direction tags. ZONOS3-Mini
(Zyphra, https://github.com/Zyphra/ZONOS3-Mini) can instead move a voice along
measured directions (age, pitch, husky, raspy, ...). This makes changed
reference clips with it, and then lets Drama 3 speak the character's own lines
from them, since Drama 3 is what speaks a book.

Five steps, each its own process, so only one speech model is ever loaded:

``plan``     copies each chosen voice's base recording and its accepted clone
             into the output folder and picks the lines to test. No model.
``zonos``    ZONOS3-Mini speaks the clone's own script: ``plain`` (its clone of
             the base recording, unchanged: what its cloning alone loses),
             ``mild`` and ``strong``, ``--seeds`` takes each. Run it with the
             Python of ZONOS3-Mini's own environment, never ``.venv-renderer``.
``measure``  words (Whisper), accent (``accent_check.py``), likeness to the
             base recording (a local WavLM speaker model), pitch, roughness
             and pace of every clip and line so far. Run it after ``zonos``:
             it picks the take of each arm that the next step uses.
``drama3``   Drama 3 speaks the test lines through the local ``serve`` worker:
             ``today`` (from the accepted clone, change tags), ``new-tags``
             (from the new clip, change tags), ``new-alone`` (from the new
             clip, accent tag only: does the clip alone carry the change?) and,
             for a recipe with a pitch, ``shifted`` (from the base recording
             moved by ``renderer/pitch_shift``, change tags).
``page``     ``index.html``: every clip and line to listen to and mark, blind.

A voice is ``BOOK:VOICE_ID:RECIPE``. Recipes (``RECIPES``) are mixtures of the
released bundle's controls, all inside the ranges Zyphra calls safe. Age, pitch
and texture work only through ZONOS3-Mini's speaker embedding, so a clip is
made from the voice's embedding and not from the recording itself: its accent
and manner may be lost, which is what ``plain`` shows.

A model step refuses to start while another speech model is running on this Mac
(``--beside-other-models`` overrides). ``drama3`` starts the usual server when
none runs and stops only the one it started. Books and voices are only read;
everything is written under ``--output``, audio as FLAC. Rerun a step to
resume it. Logs name lines by segment, never by their words.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from epub_tts_narrator.renderer.audio_naming import descriptive_audio_filename
from epub_tts_narrator.renderer.common import digest, read_json, write_json
from epub_tts_narrator.renderer.stored_audio import audio_hash, audio_present, locate, remove_audio, tool_path


VERSION = 1
# Doses of the released studio bundle's directions (assets/steering/studio_bundle_mect60k_x10.json, "safe").
# ``pitch``: semitones for the ``shifted`` arm, today's own way of moving a recording.
RECIPES = {
    "older": {"mild": {"identity.age": 1.0, "texture.deep": 1.5},
              "strong": {"identity.age": 2.0, "texture.deep": 3.0, "pitch.pitch": -1.0}, "pitch": -2},
    "frail": {"mild": {"identity.age": 1.5, "texture.soft": 2.0, "delivery.tempo": -0.4},
              "strong": {"identity.age": 2.0, "texture.soft": 3.0, "texture.husky": 2.0, "delivery.whisper": 0.75,
                         "delivery.tempo": -0.6}},
    "hoarse": {"mild": {"texture.husky": 3.0, "texture.raspy": 1.0},
               "strong": {"texture.husky": 4.0, "texture.raspy": 3.0}},
    "growl": {"mild": {"texture.deep": 3.0, "texture.raspy": 1.5, "pitch.pitch": -1.0},
              "strong": {"texture.deep": 4.0, "texture.raspy": 3.0, "pitch.pitch": -2.0}, "pitch": -4},
    "weak": {"mild": {"texture.soft": 2.0, "delivery.tempo": -0.4, "disfluency.disfluent": 3.0,
                      "expressive.expressive": -3.0},
             "strong": {"texture.soft": 3.5, "texture.husky": 2.0, "delivery.whisper": 0.75, "delivery.tempo": -0.6,
                        "disfluency.disfluent": 6.0}},
}
CLIP_ARMS = ("plain", "mild", "strong")
LINE_ARMS = ("today", "new-tags", "new-alone", "shifted")
LABELS = {"today": "Today's clone", "plain": "ZONOS3-Mini, unchanged voice", "mild": "ZONOS3-Mini, mild change",
          "strong": "ZONOS3-Mini, strong change", "shifted": "Base recording moved in pitch",
          "new-tags": "New clip, change tags", "new-alone": "New clip, accent tag only"}
QUESTIONS = (("person", "Same person?", (("yes", "yes"), ("unsure", "unsure"), ("no", "no"))),
             ("change", "Change heard?", (("clear", "clear"), ("faint", "faint"), ("none", "none"))),
             ("accent", "Accent?", (("kept", "kept"), ("weaker", "weaker"), ("lost", "lost"))),
             ("sound", "Sound?", (("clean", "clean"), ("flawed", "flawed"))))
ATTEMPTS = 3
# A take with more wrong words than this is never the one picked when another has fewer.
MAX_WORD_ERROR = 0.05
LINE_MIN_WORDS, LINE_MAX_WORDS, LINE_TARGET_WORDS = 6, 30, 14
MODEL_PROCESS = re.compile(r"epub_tts_narrator\.renderer\s+(?:serve|render|create-voices)\b|audiobook-render\s+(?:serve|render|create-voices)\b"
                           r"|zonos3_mlx|local_designer_worker|changed_voice_experiment\.py\s+(?:zonos|measure|drama3)\b")


# ---------------------------------------------------------------- one model at a time

def model_processes(listing, own=()):
    """``[(pid, kind)]`` of running programs that hold a speech model, from ``ps -Ao pid=,command=``."""
    found = []
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) in own:
            continue
        # A shell or tmux that merely names such a command holds no model.
        if "python" not in command.split(" ", 1)[0].lower() and "audiobook-render" not in command.split(" ", 1)[0]:
            continue
        match = MODEL_PROCESS.search(command)
        if match:
            found.append((int(pid), " ".join(match.group(0).split())))
    return found


def running_models(own=()):
    listing = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True, check=True).stdout
    return model_processes(listing, {os.getpid(), os.getppid(), *own})


def require_free_mac(args, own=()):
    others = running_models(own)
    if others and not args.beside_other_models:
        raise ValueError("Another speech model is running: " + ", ".join(f"{kind} (pid {pid})" for pid, kind in others)
                         + ". Close it first: two models at once have crashed this Mac.")


# ---------------------------------------------------------------- the plan

def parse_voice(value):
    """``BOOK:VOICE_ID:RECIPE``."""
    parts = value.rsplit(":", 2)
    if len(parts) != 3 or not all(part.strip() for part in parts):
        raise ValueError(f"{value!r} must be BOOK:VOICE_ID:RECIPE")
    if parts[2] not in RECIPES:
        raise ValueError(f"No recipe {parts[2]!r}; there are {', '.join(sorted(RECIPES))}")
    return {"book": parts[0], "voice_id": parts[1], "recipe": parts[2]}


def choose_lines(rows, role_ids, count):
    """``count`` lines one of ``role_ids`` speaks alone, near ``LINE_TARGET_WORDS`` words, in book order."""
    usable = []
    for order, row in enumerate(rows):
        words = len(row["text"].split())
        if row.get("role_id") in role_ids and not row.get("simultaneous_speakers") \
                and LINE_MIN_WORDS <= words <= LINE_MAX_WORDS:
            usable.append((abs(words - LINE_TARGET_WORDS), order, row))
    chosen = sorted(usable, key=lambda item: item[:2])[:count]
    return [{"segment_id": row["id"], "text": row.get("spoken_text") or row["text"]}
            for _distance, _order, row in sorted(chosen, key=lambda item: item[1])]


def accent_part(cue, change):
    """The voice's accent cue without its change: ``line_cues`` writes ``accent; change``."""
    if not change or cue == change:
        return ""
    return cue[:-len(change)].rstrip("; ") if cue.endswith(change) else cue


def arms_of(voice):
    """The line arms a voice has: ``shifted`` only for a recipe that names a pitch."""
    return [arm for arm in LINE_ARMS if arm != "shifted" or RECIPES[voice["recipe"]].get("pitch")]


def copy_clip(source, folder, purpose, owner):
    """A recording copied as FLAC under a name saying what it is; the logical path is returned."""
    from epub_tts_narrator.renderer.stored_audio import copy_audio, store_quietly
    target = Path(folder) / descriptive_audio_filename(purpose, owner, suffix=".wav")
    checksum = audio_hash(source)
    if audio_present(target):
        if audio_hash(target) == checksum:
            return target
        raise ValueError(f"{target} holds another recording; use a new --output")
    target.parent.mkdir(parents=True, exist_ok=True)
    copy_audio(source, target, expected_sha256=checksum, staging=target.parent)
    store_quietly(target, expected_sha256=checksum)  # an older book may still hold a WAV
    return target


def plan(args):
    from compare_reference_clips import voice_name
    from epub_tts_narrator.renderer.book_context import config_for_book, voice_store
    from epub_tts_narrator.renderer.bundle import load_bundle
    from epub_tts_narrator.renderer.config import load_config
    from epub_tts_narrator.renderer.reference_parts import clips
    from epub_tts_narrator.renderer.workflow import derived_direction, line_cues
    root, voices, bundles = Path(args.output), [], {}
    base_config = load_config(args.config)
    for chosen in (parse_voice(value) for value in args.voice):
        book = Path(chosen["book"]).resolve()
        if book not in bundles:
            bundle = load_bundle(book)
            config = config_for_book(base_config, bundle)
            store = voice_store(bundle, config)
            bundles[book] = (bundle, store, line_cues(bundle, config, store=store))
        bundle, store, cues = bundles[book]
        voice_id = chosen["voice_id"]
        profile = next((row for row in bundle["cast"]["voices"] if row["id"] == voice_id), None)
        if profile is None or not isinstance(profile.get("derived_from"), dict):
            raise ValueError(f"{voice_id} is not a changed voice of {book.name}")
        base_id = profile["derived_from"]["voice_id"]
        base, today = store.load(base_id), store.load(voice_id)
        if not base or not today:
            raise ValueError(f"{voice_id}: its {'base voice' if not base else 'clone'} has no accepted recording")
        roles = {row["id"] for row in bundle["cast"]["roles"] if row.get("voice_id") == voice_id}
        rows = [row for chapter in bundle["chapters"] for row in chapter["rows"]]
        lines = choose_lines(rows, roles, args.lines)
        name = f"{voice_name(bundle, base_id)} {chosen['recipe']}"
        folder = root / re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
        made = ((today.get("creation") or {}).get("derived_from") or {}).get("instruction")
        change = derived_direction(profile["derived_from"], made)
        cue = cues.get(voice_id) or change

        def copied(recording, purpose):
            parts = clips(recording)
            return [{"audio": str(copy_clip(part["reference_audio"], folder / "from-the-book",
                                            purpose if len(parts) == 1 else f"{purpose}-clip-{number}-of-{len(parts)}",
                                            name)),
                     "text": part["reference_text"], "sha256": part["reference_sha256"]}
                    for number, part in enumerate(parts, 1)]
        today_clips = copied(today, "todays-clone")
        voices.append({"name": name, "folder": str(folder), "book": book.name, "voice_id": voice_id,
                       "base_voice_id": base_id, "recipe": chosen["recipe"], "kind": profile["derived_from"]["kind"],
                       "change": change, "accent": accent_part(cue, change), "cue": cue,
                       "today_pitch": ((today.get("creation") or {}).get("derived_from") or {}).get("pitch") or 0,
                       "base": copied(base, "base-recording"), "today": today_clips,
                       "script": today_clips[0]["text"], "lines": lines})
        print(f"{name}: {len(voices[-1]['base'])} base clip(s), {len(lines)} line(s), change tags {change!r}")
    if len({voice["folder"] for voice in voices}) != len(voices):
        raise ValueError("Two voices would share a folder; give one another recipe or its own --output")
    document = {"version": VERSION, "voices": voices}
    path = root / "experiment.json"
    if path.is_file() and read_json(path) != document:
        raise ValueError(f"{root} holds another experiment; use a new --output")
    write_json(path, document)
    print(f"Plan saved in {path}")


def load_plan(args):
    path = Path(args.output) / "experiment.json"
    if not path.is_file():
        raise ValueError(f"No plan in {args.output}: run the plan step first")
    return read_json(path)["voices"]


# ---------------------------------------------------------------- ZONOS3-Mini

def clip_path(voice, arm, seed):
    return Path(voice["folder"]) / "zonos3-mini" / descriptive_audio_filename(f"{arm}-seed-{seed}", voice["name"],
                                                                              suffix=".wav")


def zonos_request(voice, arm, seed):
    """The generation request of one clip: the voice's embedding, the recipe's doses, the clone's own script."""
    request = {"text": voice["script"], "language": "en_us", "stream": False, "seed": seed,
               "speaker_mode": "embedding"}
    doses = RECIPES[voice["recipe"]].get(arm)
    if doses:
        request["controls"] = dict(doses)
    return request


def mean_embedding(vectors):
    """One voice from several clips' embeddings: their mean at their mean length (the model reads its length)."""
    import numpy as np
    vectors = [np.asarray(vector, dtype=np.float64) for vector in vectors]
    centre = np.mean([vector / np.linalg.norm(vector) for vector in vectors], axis=0)
    return (centre / np.linalg.norm(centre) * np.mean([np.linalg.norm(vector) for vector in vectors])).astype(np.float32)


def write_flac_kept(samples, rate, path):
    """Mono float samples kept as 16-bit audio in FLAC; the logical WAV's checksum is returned."""
    import soundfile
    from compare_reference_clips import keep_audio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), samples, rate, subtype="PCM_16")
    return keep_audio(path)


def zonos(args):
    voices = load_plan(args)
    wanted = [(voice, arm, args.seed + number) for voice in voices for arm in CLIP_ARMS for number in range(args.seeds)]
    missing = []
    for voice, arm, seed in wanted:
        path, request = clip_path(voice, arm, seed), zonos_request(voice, arm, seed)
        binding = digest({"request": request, "base": [clip["sha256"] for clip in voice["base"]], "version": VERSION})
        record = read_json(path.with_suffix(".json")) if path.with_suffix(".json").is_file() else {}
        if record.get("binding_sha256") == binding and audio_present(path):
            continue
        if audio_present(path):
            raise ValueError(f"{path.name} was made from other inputs; remove it to make it again")
        missing.append((voice, arm, seed, path, request, binding))
    if not missing:
        print("Every ZONOS3-Mini clip is already made.")
        return
    require_free_mac(args)
    import mlx.core as mx
    import torch
    from zonos3.tts.plan import Speaker
    from zonos3_mlx.audio_io import decode_pcm
    from zonos3_mlx.engine import Engine
    from zonos3_mlx.scheduler import Scheduler
    from zonos3.generation import SAMPLE_RATE
    mx.set_cache_limit(1 << 30)
    started = time.monotonic()
    engine = Engine.load(Path(args.models) / "backbone-ptq.gguf")
    print(f"ZONOS3-Mini loaded in {time.monotonic() - started:.1f} s")
    embeddings = {}
    scheduler = Scheduler(engine, batch=1)
    scheduler.start(warmup=False)
    try:
        for voice, arm, seed, path, request, binding in missing:
            if voice["name"] not in embeddings:
                embeddings[voice["name"]] = mean_embedding([
                    scheduler.submit(engine.speaker_encoder.embed,
                                     decode_pcm(tool_path(clip["audio"]).read_bytes())).result()
                    for clip in voice["base"]])
            begun = time.monotonic()
            result = scheduler.synthesize(request, Speaker("embedding", torch.from_numpy(embeddings[voice["name"]])))
            seconds = len(result.pcm) / SAMPLE_RATE
            checksum = write_flac_kept(result.pcm, SAMPLE_RATE, path)
            write_json(path.with_suffix(".json"), {
                "binding_sha256": binding, "audio_sha256": checksum, "arm": arm, "seed": seed,
                "controls": request.get("controls", {}), "duration_seconds": round(seconds, 2),
                "compute_seconds": round(time.monotonic() - begun, 2), "finished": result.eos_frame is not None})
            print(f"{voice['name']} {arm} seed {seed}: {seconds:.1f} s of audio in {time.monotonic() - begun:.1f} s")
    finally:
        scheduler.stop()
        import resource
        memory = {"peak_model_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
                  "peak_process_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)}
        write_json(Path(args.output) / "zonos3-mini-memory.json", memory)
        print(f"Memory: {memory}")


# ---------------------------------------------------------------- measuring

def words_of(text):
    """Lower-case words without punctuation, curly apostrophes made straight."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).replace("\u2019", "'").casefold())


def word_error(expected, heard):
    """Words wrong, missing or added, as a share of the script's words."""
    expected, heard = words_of(expected), words_of(heard)
    if not expected:
        raise ValueError("The script has no words")
    wrong = sum(max(end - start, stop - begin) for tag, start, end, begin, stop in
                difflib.SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes() if tag != "equal")
    return round(wrong / len(expected), 3)


def pick(takes):
    """The take of one arm to listen to and clone from: words right first, then the typical one by likeness.

    Never the one most like the base recording: that would be the take that changed least."""
    fewest = min(take["word_error"] for take in takes)
    usable = [take for take in takes if take["word_error"] <= max(MAX_WORD_ERROR, fewest)]
    return sorted(usable, key=lambda take: take["likeness"])[(len(usable) - 1) // 2]


def acoustics(path):
    """Median pitch (Hz), harmonics-to-noise (dB: lower is rougher or breathier) and length of a recording."""
    import numpy as np
    import parselmouth
    from epub_tts_narrator.renderer.pitch_shift import middle_pitch
    source = str(tool_path(path))
    sound = parselmouth.Sound(source)
    harmonicity = sound.to_harmonicity_cc(minimum_pitch=60).values
    voiced = harmonicity[harmonicity > -200]
    try:
        pitch = round(middle_pitch([source]), 1)
    except ValueError:
        pitch = None  # whispered: too little voiced speech
    return {"pitch_hz": pitch, "harmonics_db": round(float(np.mean(voiced)), 1) if voiced.size else None,
            "seconds": round(sound.duration, 2)}


def recordings(voices, root):
    """Every recording to measure: ``(voice, group, key, path, script)``."""
    found = []
    for voice in voices:
        for group in ("base", "today"):
            found += [(voice, group, f"{group}-{number}", clip["audio"], clip["text"])
                      for number, clip in enumerate(voice[group], 1)]
        for arm in CLIP_ARMS:
            for path in sorted((Path(voice["folder"]) / "zonos3-mini").glob("*.json")):
                record = read_json(path)
                if record["arm"] == arm:
                    found.append((voice, arm, f"{arm}-seed-{record['seed']}", str(path.with_suffix(".wav")),
                                  voice["script"]))
        for path in sorted((Path(voice["folder"]) / "drama3-lines").glob("*.json")):
            record = read_json(path)
            if "failed" not in record:
                found.append((voice, "line:" + record["arm"], record["key"], str(path.with_suffix(".wav")), record["text"]))
    return found


def measure(args):
    require_free_mac(args)
    import mlx_whisper
    from accent_check import FeatureCache, Models, WHISPER_MODEL, load_audio, reference_windows, score
    from compare_reference_clips import centroid, cosine, wavlm_embedder
    root, voices = Path(args.output), load_plan(args)
    models = Models(args.variety_model)
    cache = FeatureCache(root / "measure-cache.json", {**models.identity(), "speaker": str(Path(args.speaker_model).name),
                                                       "measure": VERSION})
    embed = wavlm_embedder(args.speaker_model)
    items = recordings(voices, root)
    windows, centres = {}, {}
    for voice in voices:
        bases = [clip["audio"] for clip in voice["base"]]
        windows[voice["name"]] = cache.get("windows:" + digest([clip["sha256"] for clip in voice["base"]]),
                                           lambda: reference_windows([load_audio(path) for path in bases], models.features))
        centres[voice["name"]] = centroid([embed(path) for path in bases])
    measured = {voice["name"]: [] for voice in voices}
    for voice, group, key, path, script in items:
        def compute():
            heard = mlx_whisper.transcribe(load_audio(path), path_or_hf_repo=WHISPER_MODEL, language="en",
                                           condition_on_previous_text=False)["text"]
            return {**acoustics(path), "heard": heard, "features": models.features(load_audio(path)),
                    "embedding": [float(value) for value in embed(path)]}
        found = cache.get(audio_hash(path), compute)
        seconds = found["seconds"]
        measured[voice["name"]].append({
            "group": group, "key": key, "audio": path, "word_error": word_error(script, found["heard"]),
            "likeness": round(cosine(found["embedding"], centres[voice["name"]]), 3),
            "accent": score(found["features"], windows[voice["name"]])["match"], "pitch_hz": found["pitch_hz"],
            "harmonics_db": found["harmonics_db"], "words_per_second": round(len(words_of(script)) / seconds, 2),
            "seconds": seconds})
        cache.save()
        print(f"{voice['name']} {key}: measured")
    names = list(centres)
    strangers = [cosine(centres[first], centres[second]) for index, first in enumerate(names) for second in names[index + 1:]]
    picks = {name: {arm: pick(takes)["key"] for arm in CLIP_ARMS
                    if (takes := [take for take in found if take["group"] == arm])} for name, found in measured.items()}
    saved = root / "picks.json"
    if saved.is_file():  # lines already cloned from a pick keep it
        picks = {**picks, **read_json(saved)}
    write_json(saved, picks)
    write_json(root / "measurements.json", {"voices": measured,
               "likeness_between_different_characters": [round(value, 3) for value in strangers]})
    print(table(measured, strangers))


def average(values):
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def table(measured, strangers):
    """The measurements averaged per voice and group, as text."""
    fields = ("word_error", "likeness", "accent", "pitch_hz", "harmonics_db", "words_per_second")
    rows = [f"{'voice':<26}{'group':<16}{'n':>3}" + "".join(f"{field.replace('_', ' '):>18}" for field in fields)]
    for name, takes in measured.items():
        for group in dict.fromkeys(take["group"] for take in takes):
            own = [take for take in takes if take["group"] == group]
            means = [average([take[field] for take in own]) for field in fields]
            rows.append(f"{name:<26}{group:<16}{len(own):>3}"
                        + "".join(f"{'-' if mean is None else format(mean, '.2f'):>18}" for mean in means))
    if strangers:
        rows.append(f"Likeness between different characters' base recordings: {min(strangers):.2f} to {max(strangers):.2f}")
    return "\n".join(rows)


# ---------------------------------------------------------------- Drama 3

def new_reference(voice, picks, strength):
    """The picked ZONOS3-Mini clip of ``strength`` as a voice for Drama 3."""
    key = (picks.get(voice["name"]) or {}).get(strength)
    if not key:
        raise ValueError(f"No picked {strength} clip for {voice['name']}: run zonos and measure first")
    path = clip_path(voice, strength, int(key.rsplit("-", 1)[1]))
    return {"kind": "reference", "reference_audio": str(path.resolve()), "reference_text": voice["script"],
            "reference_sha256": audio_hash(path)}


def book_reference(clips):
    """Copied recordings as a voice: one recording, or several clips each sent as its own reference."""
    parts = [{"reference_audio": str(Path(clip["audio"]).resolve()), "reference_file": Path(clip["audio"]).name,
              "reference_sha256": clip["sha256"], "reference_text": clip["text"]} for clip in clips]
    return {"kind": "reference", **({"clips": parts} if len(parts) > 1 else parts[0])}


def line_requests(voice, picks, strength, seeds, seed_base):
    """``(arm, line number, seed, direction)`` of every line to render: the same seed in every arm."""
    directions = {arm: voice["accent"] if arm == "new-alone" else voice["cue"] for arm in LINE_ARMS}
    return [(arm, number, seed_base + number * 1000 + index * ATTEMPTS, directions[arm])
            for number in range(1, len(voice["lines"]) + 1) for index in range(seeds) for arm in arms_of(voice)]


def drama3(args):
    from accent_experiment import NoTake, reference_identity, take_with_retries, worker_engines
    from compare_reference_clips import keep_audio
    from epub_tts_narrator.config import resolve_config_path
    from epub_tts_narrator.renderer.auto_serve import AutoServeError, server_status, stop_server
    from epub_tts_narrator.renderer.config import load_config
    from epub_tts_narrator.renderer.pitch_shift import shifted_reference
    from epub_tts_narrator.renderer.role_sampling import dialogue_overrides
    root, voices = Path(args.output), load_plan(args)
    picks = read_json(root / "picks.json") if (root / "picks.json").is_file() else {}
    config = load_config(args.config)
    config["_config_path"] = str(resolve_config_path(args.config).resolve())
    sampling, jobs = dialogue_overrides(config), []
    for voice in voices:
        new = new_reference(voice, picks, args.strength)
        references = {"today": book_reference(voice["today"]), "new-tags": new, "new-alone": new}
        semitones = RECIPES[voice["recipe"]].get("pitch")
        if semitones:
            references["shifted"] = shifted_reference({**book_reference(voice["base"]), "voice_id": voice["name"]},
                                                      semitones, Path(voice["folder"]) / "shifted-base-recording")
        for arm, number, seed, direction in line_requests(voice, picks, args.strength, args.seeds, args.seed):
            line, key = voice["lines"][number - 1], f"line-{number}-seed-{seed}-{arm}"
            path = Path(voice["folder"]) / "drama3-lines" / descriptive_audio_filename(key, voice["name"], suffix=".wav")
            binding = digest({"text": line["text"], "direction": direction, "seed": seed, "sampling": sampling,
                              "reference": reference_identity(references[arm]), "version": VERSION})
            record = read_json(path.with_suffix(".json")) if path.with_suffix(".json").is_file() else {}
            if record.get("binding_sha256") == binding and (audio_present(path) or "failed" in record):
                continue
            if audio_present(path):
                raise ValueError(f"{path.name} was made from other inputs; remove it to make it again")
            jobs.append((voice, arm, key, line, seed, direction, references[arm], path, binding))
    if not jobs:
        print("Every line is already made.")
        return
    # A server someone else started is theirs: never used, replaced or stopped from here.
    require_free_mac(args)
    if server_status(config)["state"] != "absent":
        raise ValueError("A Drama 3 server is already running; close it first (this step starts and stops its own)")
    try:
        engine = worker_engines(config, ["local"])["local"]
        for number, (voice, arm, key, line, seed, direction, reference, path, binding) in enumerate(jobs, 1):
            path.parent.mkdir(parents=True, exist_ok=True)
            remove_audio(path)
            print(f"{number} of {len(jobs)}: {voice['name']} {key}")
            record = {"binding_sha256": binding, "arm": arm, "key": key, "text": line["text"],
                      "segment_id": line["segment_id"], "direction": direction}
            try:
                metadata, attempt = take_with_retries(
                    lambda attempt_seed: engine.synthesize(line["text"], reference, path, seed=attempt_seed,
                                                           direction=direction or None),
                    path, seed=seed, attempts=ATTEMPTS, sampling=sampling)
            except NoTake as error:
                write_json(path.with_suffix(".json"), {**record, "failed": str(error)})
                continue
            write_json(path.with_suffix(".json"), {**record, "seed": seed + attempt, "audio_sha256": keep_audio(path),
                                                   "duration_seconds": metadata.get("duration_seconds")})
    finally:
        # Nothing answered on the port before this step, so this is the server it started. One that another
        # program has begun to use refuses to stop, and is left to it.
        try:
            stop_server(config, notify=print)
        except AutoServeError as error:
            print(f"The Drama 3 server was left running: {error}")


# ---------------------------------------------------------------- the page

def blind(root, items):
    """``items`` in an order fixed for this folder but not guessable, lettered A, B, C..."""
    ordered = sorted(items, key=lambda item: hashlib.sha256(f"{Path(root).resolve()}|{item['id']}".encode()).digest())
    return [{**item, "letter": chr(ord("A") + index)} for index, item in enumerate(ordered)]


def page_items(voice, picks):
    """The clips and lines of one voice: ``{"clips": [...], "lines": [[...] per line and seed]}``."""
    chosen = picks.get(voice["name"]) or {}
    clips = [{"id": f"{voice['name']}|clip|today", "arm": "today", "audio": voice["today"][0]["audio"]}]
    clips += [{"id": f"{voice['name']}|clip|{arm}", "arm": arm,
               "audio": str(clip_path(voice, arm, int(chosen[arm].rsplit("-", 1)[1])))}
              for arm in CLIP_ARMS if arm in chosen]
    groups = {}
    for path in sorted((Path(voice["folder"]) / "drama3-lines").glob("*.json")):
        record = read_json(path)
        if "failed" in record:
            continue
        take = record["key"][:-len(record["arm"]) - 1]
        groups.setdefault(take, []).append({"id": f"{voice['name']}|{take}|{record['arm']}", "arm": record["arm"],
                                            "audio": str(path.with_suffix(".wav")), "text": record["text"]})
    return {"clips": clips, "lines": [groups[take] for take in sorted(groups)]}


def page(args):
    from accent_experiment import SPEED_BUTTON, SPEED_SCRIPT
    root, voices = Path(args.output), load_plan(args)
    picks = read_json(root / "picks.json") if (root / "picks.json").is_file() else {}
    answers = {}

    def player(path):
        source = quote(os.path.relpath(locate(path).resolve(), root.resolve()))
        return f'<audio controls preload="none" src="{html.escape(source)}"></audio>'

    def choices(items):
        rows = []
        for item in blind(root, items):
            code = hashlib.sha256(item["id"].encode()).hexdigest()[:12]
            answers[code] = {"id": item["id"], "label": LABELS[item["arm"]]}
            asked = "".join(f'<span class="q">{html.escape(title)} ' + "".join(
                f'<button data-key="{code}|{question}" data-value="{value}">{label}</button>' for value, label in options)
                + "</span>" for question, title, options in QUESTIONS)
            rows.append(f'<li><b>{item["letter"]}</b> {player(item["audio"])} <i data-answer="{code}"></i><br>{asked}</li>')
        return "<ul>" + "".join(rows) + "</ul>"

    parts = ["<h1>Changed voices: today's way and ZONOS3-Mini</h1>",
             "<p>Listen to the character's own recording first. Then mark each version: is it still that person, is the "
             "change heard, is the accent kept, is the sound clean? The letters hide which is which; "
             "<b>Show answers</b> names them.</p>"]
    for voice in voices:
        items = page_items(voice, picks)
        parts.append(f"<h2>{html.escape(voice['name'].rsplit(' ', 1)[0])}</h2><p>The change: <b>{html.escape(voice['change'])}</b>"
                     + (f". Accent: <b>{html.escape(voice['accent'])}</b>" if voice["accent"] else "") + ".</p>"
                     + "<p>The character's own recording: " + " ".join(player(clip["audio"]) for clip in voice["base"]) + "</p>"
                     + "<h3>Reference clips, all reading the same script</h3>" + choices(items["clips"]))
        if items["lines"]:
            parts.append("<h3>Lines from the book, spoken by Drama 3</h3>")
        parts += [f"<p>{html.escape(group[0]['text'])}</p>" + choices(group) for group in items["lines"]]
    store = json.dumps("changed-voice-marks:" + digest([voice["folder"] for voice in voices])[:16])
    # "</" would end the script early inside a JSON string.
    script = "const KEY = " + store + ", ANSWERS = " + json.dumps(answers).replace("</", "<\\/") + """;
const marks = JSON.parse(localStorage.getItem(KEY) || "{}");
let shown = false;
function paint() {
  document.querySelectorAll("button[data-key]").forEach(b =>
    b.classList.toggle("on", marks[b.dataset.key] === b.dataset.value));
  document.querySelectorAll("[data-answer]").forEach(e => { e.textContent = shown ? ANSWERS[e.dataset.answer].label : ""; });
  document.getElementById("count").textContent = Object.keys(marks).length + " marks"; }
document.addEventListener("click", e => {
  const b = e.target.closest("button[data-key]"); if (!b) return;
  if (marks[b.dataset.key] === b.dataset.value) delete marks[b.dataset.key]; else marks[b.dataset.key] = b.dataset.value;
  localStorage.setItem(KEY, JSON.stringify(marks)); paint(); });
document.getElementById("show").onclick = () => { shown = !shown; paint(); };
document.getElementById("copy").onclick = () => navigator.clipboard.writeText(JSON.stringify(Object.fromEntries(
  Object.entries(marks).map(([key, value]) => { const [code, question] = key.split("|");
    return [ANSWERS[code].id + "|" + question, value]; }))));
paint();
"""
    text = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Changed voices</title><style>body{{font-family:system-ui;margin:2em auto;max-width:60em;padding:0 1em}}
button.on{{background:#246;color:#fff}} li{{margin:.8em 0;list-style:none}} ul{{padding:0}} .q{{margin-right:1.2em;white-space:nowrap}}
audio{{vertical-align:middle;max-width:100%}} #bar{{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ccc}}</style></head>
<body><div id="bar"><button id="copy">Copy marks</button> <button id="show">Show answers</button> {SPEED_BUTTON} <span id="count"></span></div>
{''.join(parts)}<script>{script}{SPEED_SCRIPT}</script></body></html>"""
    path = root / "index.html"
    path.write_text(text, encoding="utf-8")
    print(f"Listening page: {path}")


# ---------------------------------------------------------------- the command

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)

    def step(name, action, *, model=False):
        command = steps.add_parser(name)
        command.set_defaults(action=action)
        command.add_argument("--output", required=True, help="the experiment's own folder")
        if model:
            command.add_argument("--beside-other-models", action="store_true",
                                 help="start although another speech model is running")
        return command
    command = step("plan", plan)
    command.add_argument("--voice", action="append", required=True, metavar="BOOK:VOICE_ID:RECIPE")
    command.add_argument("--config", default="epub-tts-narrator.toml")
    command.add_argument("--lines", type=int, default=2)
    command = step("zonos", zonos, model=True)
    command.add_argument("--models", required=True, help="folder of backbone-ptq, zac-keep2, spk-encoder and steer .gguf")
    command.add_argument("--seeds", type=int, default=3)
    command.add_argument("--seed", type=int, default=42)
    command = step("measure", measure, model=True)
    command.add_argument("--speaker-model", required=True, help="local folder of microsoft/wavlm-base-plus-sv")
    command.add_argument("--variety-model", default=str(PROJECT_ROOT / "models" / "english-accents-classification"))
    command = step("drama3", drama3, model=True)
    command.add_argument("--config", default="epub-tts-narrator.toml")
    command.add_argument("--strength", choices=("mild", "strong"), default="strong", help="the ZONOS3-Mini clip to clone from")
    command.add_argument("--seeds", type=int, default=2)
    command.add_argument("--seed", type=int, default=42)
    step("page", page)
    args = parser.parse_args(argv)
    try:
        args.action(args)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
