#!/usr/bin/env python3
"""Render one voice's lines in a chapter as history streams, under different ways of choosing takes and starting streams.

A render gives each voice one stream of history per chapter: every take hears
the voice's first take in the chapter (pinned) and its latest. This renders a
run of one voice's consecutive lines (``--chapter``, optionally ``--start`` and
``--count``) again, building each arm's history from that arm's own takes, so
what an arm chooses at one line is what its next line hears. Every arm starts
its first line without history. The arms:

``one-take``    one take per line, one stream through the whole run: what a
                render does now
``best``        ``--candidates`` takes of each line with the same history; the
                local accent check (``accent_check.py``) ranks them and the top
                one is kept. Ranking takes made with the same history is what
                the check does well even where it cannot judge one take alone
``best-split``  as ``best``, but when no candidate passes the check's gate the
                line starts a new stream: candidates without history, which
                the check can judge, the best passing one kept
``split-at``    one take per line; a new stream (no history) starts at each
                ``--split-at`` line. With ``one-take`` beside it, this tests
                whether a listener hears where a stream restarts
``best-restart`` ``best-split`` that also starts a new stream at each ``--split-at``
                line: the whole proposed design

A line heard without history (the first, and every restart) keeps the best
candidate that passes the gate, since there the check can judge a take alone.

The same seeds are used in every arm, so two arms that send the same request
share the take. ``index.html`` plays each arm's run joined with the book's own
takes of every other voice between them, lists each chosen take for marking
(clear / faint / another accent / none), and, for ``split-at``, gives each
restart point as two unlabelled excerpts, one from ``one-take`` and one from
``split-at``, to mark whether a join can be heard.

Renders go to ``--worker`` (``local`` is this Mac's ``serve`` worker, started
if none is running). Nothing is verified or kept by the book: this writes only
under ``--output`` (default ``render-work/stream-experiment/<voice>-<run>``).
Rerun the same command to resume; finished renders are reused. ``--dry-run``
lists the lines and the arms without loading any model. Logs name lines by
segment, never by their words.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from epub_tts_narrator.renderer.audio_naming import descriptive_audio_filename
from epub_tts_narrator.renderer.common import digest, read_json, write_json
from epub_tts_narrator.renderer.stored_audio import audio_hash, audio_present, locate, remove_audio, tool_path
from compare_reference_clips import keep_audio


VERSION = 1
ARMS = ("one-take", "best", "best-split", "split-at", "best-restart")
LABELS = {
    "one-take": "One take per line, one stream (as a render does now)",
    "best": "Best of the candidates, same history",
    "best-split": "Best of the candidates; a new stream when none passes the check",
    "split-at": "One take per line; a new stream at each chosen point",
    "best-restart": "Best of the candidates; a new stream at each chosen point and when none passes",
}
CHECKED = {"best", "best-split", "best-restart"}
RESTARTING = {"split-at", "best-restart"}
ATTEMPTS = 3
# Pauses between takes in the joined run: after a paragraph, and inside one.
PARAGRAPH_PAUSE, LINE_PAUSE = 0.6, 0.25
# A restart excerpt: this long before the restarted line and into it.
BEFORE_SECONDS, AFTER_SECONDS = 12.0, 8.0


# ---------------------------------------------------------------- streams

def history(stream):
    """Fish's first + latest turns of a stream (a list of chosen takes)."""
    if not stream:
        return []
    first, latest = stream[0], stream[-1]
    turns = [latest] if first is latest else [first, latest]
    return [(take["text"], take["codes"]) for take in turns]


def rank(score):
    """Order of takes of one line made with the same history: higher is more like the reference."""
    return score["foreign"] + 2 * score["match"]


def passes(score, gate):
    return score["match"] >= gate["match"] and score["foreign"] >= gate["foreign"]


def choose(scored, gate):
    """Among ``(take, score)`` made without history: the best that passes the gate, else the best."""
    passing = [pair for pair in scored if passes(pair[1], gate)]
    return max(passing or scored, key=lambda pair: rank(pair[1]))


def run_arm(arm, lines, *, render, score, candidates, gate, split_at=frozenset()):
    """Each line's chosen take for ``arm``.

    ``render(line_index, line, history, candidate, fresh)`` returns a take
    (``{"text", "codes", ...}``); ``score(take)`` the check's score of it.
    """
    stream, chosen = [], []
    for index, item in enumerate(lines):
        if arm in RESTARTING and item["key"] in split_at:
            stream = []
        heard = history(stream)
        count = candidates if arm in CHECKED else 1
        takes = [render(index, item, heard, candidate, False) for candidate in range(count)]
        new_stream = not heard
        if arm in CHECKED:
            scored = [(take, score(take)) for take in takes]
            best = choose(scored, gate) if not heard else max(scored, key=lambda pair: rank(pair[1]))
            if arm in ("best-split", "best-restart") and heard and not any(passes(value, gate) for _take, value in scored):
                fresh = [(take, score(take)) for take in
                         (render(index, item, [], candidate, True) for candidate in range(candidates))]
                best = choose(fresh, gate)
                scored += fresh
                new_stream = True
            take = best[0]
            entry = {"candidates": [{"audio": candidate["audio"], "score": value, "fresh": candidate["fresh"]}
                                    for candidate, value in scored],
                     "score": best[1]}
        else:
            take, entry = takes[0], {}
        if new_stream:
            stream = []
        stream.append(take)
        chosen.append({"key": item["key"], "audio": take["audio"], "new_stream": new_stream,
                       **({"history_dropped": True} if take.get("history_dropped") else {}),
                       "history_turns": len(heard) if not take["fresh"] else 0, **entry})
    return chosen


# ---------------------------------------------------------------- the book's takes

def chapter_takes(work_dir, chapter_id):
    """Every accepted take of the chapter in reading order: ``{key, voice_id, clip, break_after, sequence}``."""
    found = []
    for accepted in Path(work_dir, "clips").glob("*/accepted.json"):
        record = read_json(accepted)
        chunk = (record.get("request") or {}).get("chunk") or {}
        segment = chunk.get("segment") or {}
        if segment.get("chapter_id") != chapter_id:
            continue
        start = chunk.get("spoken_start", 0)
        found.append({"key": f"{segment.get('id')}@{start}", "segment": segment.get("id"),
                      "voice_id": segment.get("voice_id"), "clip": str(accepted.parent),
                      "single": not chunk.get("ensemble") and isinstance(
                          (record.get("engine_metadata") or {}).get("continuity_codes"), dict),
                      "break_after": segment.get("break_after"), "sequence": segment.get("sequence", 0),
                      "start": start})
    found.sort(key=lambda item: (item["sequence"], item["start"]))
    # Pieces of one passage: only the last ends with the passage's own break.
    for item, following in zip(found, found[1:]):
        if following["segment"] == item["segment"]:
            item["break_after"] = "none"
    return found


def voice_lines(takes, voice_id, *, start=None, count=None):
    """The voice's single takes from ``start`` (a segment or key), at most ``count`` of them."""
    own = [item for item in takes if item["voice_id"] == voice_id and item["single"]]
    if start is not None:
        index = next((number for number, item in enumerate(own) if start in (item["segment"], item["key"])), None)
        if index is None:
            raise ValueError(f"{start} is not one of this voice's takes in the chapter")
        own = own[index:]
    return own[:count] if count else own


def pause_after(item):
    return PARAGRAPH_PAUSE if item["break_after"] in ("paragraph", "end") else LINE_PAUSE


# ---------------------------------------------------------------- joining and excerpts

def timeline(takes, first, last, chosen):
    """``[(key, audio, pause_after)]`` from ``first`` to ``last`` (keys), the arm's takes in place of the book's."""
    keys = [item["key"] for item in takes]
    begin, end = keys.index(first), keys.index(last)
    return [(item["key"], chosen.get(item["key"], item["audio"]), pause_after(item))
            for item in takes[begin:end + 1] if item.get("audio") or item["key"] in chosen]


def join(parts, output):
    """Write the parts end to end with their pauses; returns each key's start in seconds."""
    from math import gcd
    import numpy as np
    import soundfile
    from scipy.signal import resample_poly
    pieces, starts, rate, position = [], {}, None, 0
    for key, audio_path, pause in parts:
        audio, file_rate = soundfile.read(str(tool_path(audio_path)), dtype="float32")  # a take may be kept as FLAC
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        rate = rate or file_rate
        if file_rate != rate:
            factor = gcd(file_rate, rate)
            audio = resample_poly(audio, rate // factor, file_rate // factor).astype(np.float32)
        starts[key] = position / rate
        pieces += [audio, np.zeros(int(pause * rate), dtype=np.float32)]
        position += len(audio) + int(pause * rate)
    output.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(output), np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32), rate)
    return starts


def excerpt(source, start, output):
    """``BEFORE_SECONDS`` before ``start`` to ``AFTER_SECONDS`` after it."""
    import soundfile
    audio, rate = soundfile.read(str(source), dtype="float32")
    begin, end = max(0, int((start - BEFORE_SECONDS) * rate)), int((start + AFTER_SECONDS) * rate)
    soundfile.write(str(output), audio[begin:end], rate)


def blind_order(root, key):
    """Whether a restart's ``split-at`` excerpt is played first: fixed per folder and line, not guessable from order."""
    return hashlib.sha256(f"{Path(root).resolve()}|{key}".encode()).digest()[0] % 2 == 0


# ---------------------------------------------------------------- rendering

def render_take(engine, root, name, item, heard, *, seed, reference):
    """One take of ``item`` hearing ``heard``; a saved take of the same request is reused."""
    from epub_tts_narrator.renderer.engines import EngineError
    from epub_tts_narrator.renderer.request_sampling import request_sampling
    key = digest({"text": item["text"], "history": digest([[text, codes] for text, codes in heard]),
                  "sampling": item["sampling"], "reference": reference["reference_sha256"], "seed": seed,
                  "version": VERSION})
    folder = Path(root) / "renders"
    output = folder / descriptive_audio_filename(f"{item['key']}-seed-{seed}-{key[:10]}", name, suffix=".wav")
    record_path, codes_path = output.with_suffix(".json"), output.with_suffix(".codes.json")
    if record_path.is_file() and audio_present(output) and codes_path.is_file():
        record = read_json(record_path)
        if record.get("binding_sha256") == key and record.get("audio_sha256") == audio_hash(output):
            return {**record, "audio": str(output), "text": record["text"], "codes": read_json(codes_path)["codes"]}
    remove_audio(output)
    folder.mkdir(parents=True, exist_ok=True)
    failures = []
    for attempt in range(ATTEMPTS):
        try:
            with request_sampling(item["sampling"]) if item["sampling"] else nullcontext():
                metadata = engine.synthesize_fish(item["text"], [{**reference, "speaker": 0}], output,
                                                  seed=(seed + attempt) % 2**32, history=heard)
            break
        except EngineError as exc:
            output.unlink(missing_ok=True)
            failures.append(str(exc))
    else:
        raise RuntimeError(f"{item['key']} seed {seed}: no take after {ATTEMPTS} attempts: {'; '.join(failures)}")
    write_json(codes_path, {"codes": metadata["codes"], "codebook_size": metadata.get("codebook_size")})
    record = {"binding_sha256": key, "audio_sha256": keep_audio(output), "seed": (seed + attempt) % 2**32, "failed_attempts": attempt,
              "text": metadata.get("synthesis_text") or item["text"], "history_turns": len(heard),
              "duration_seconds": metadata.get("duration_seconds"), "finish_reason": metadata.get("finish_reason")}
    write_json(record_path, record)
    return {**record, "audio": str(output), "codes": metadata["codes"]}


class Checker:
    """The local accent check against the voice's own reference, features cached in the output folder."""

    def __init__(self, root, record, *, device="cpu"):
        if device == "cpu":
            # Whisper's language detection on the GPU waited forever beside a
            # running Drama 3 server (2026-12-09); on the CPU it takes seconds.
            import mlx.core as mx
            mx.set_default_device(mx.cpu)
        from accent_check import FeatureCache, Models, load_audio, reference_windows
        from accent_experiment import reference_clips
        self.models, self.load_audio = Models(), load_audio
        self.cache = FeatureCache(Path(root) / "features.json", self.models.identity())
        clips, _rate = reference_clips(record)
        self.windows = self.cache.get(f"reference:{record['reference_sha256']}", lambda: reference_windows(
            [load_audio(record["reference_audio"], start, end) for _text, start, end in clips], self.models.features))
        self.cache.save()

    def __call__(self, take):
        from accent_check import score
        path = take["audio"]
        features = self.cache.get(f"take:{audio_hash(path)}", lambda: self.models.features(self.load_audio(path)))
        self.cache.save()
        return score(features, self.windows)


# ---------------------------------------------------------------- the page

def write_index(root, plan):
    root = Path(root)

    def rel(path):
        # The file that holds it: a logical WAV may be kept as its FLAC.
        return html.escape(quote(os.path.relpath(locate(path).resolve(), root.resolve())))

    def player(path):
        return f'<audio controls preload="none" src="{rel(path)}"></audio>'

    def buttons(key, choices):
        return "".join(f'<button data-key="{html.escape(key)}" data-value="{value}">{label}</button>'
                       for value, label in choices)

    accent = (("clear", "clear"), ("faint", "faint"), ("other", "another accent"), ("no", "none"))
    seam = (("heard", "join heard"), ("maybe", "maybe"), ("none", "no join"))
    parts = [f"<h1>{html.escape(plan['name'])}: {html.escape(plan['chapter'])}, {len(plan['lines'])} lines</h1>"]
    if plan.get("restarts"):
        parts.append("<h2>Restart points: can you hear a join about 12 seconds in? (two versions of each, order hidden)</h2><ol>")
        for restart in plan["restarts"]:
            for label, path in (("X", restart["first"]), ("Y", restart["second"])):
                marks = buttons(f"seam|{restart['key']}|{label}", seam)
                parts.append(f"<li>{label} {player(path)} {marks}</li>")
        parts.append("</ol>")
    for arm in plan["arms"]:
        result = plan["results"][arm]
        parts.append(f"<h2>{html.escape(LABELS[arm])}</h2><p>The whole run: {player(result['joined'])}</p><ol>")
        for line in result["lines"]:
            start = " <b>(new stream)</b>" if line["new_stream"] else ""
            marks = buttons(f"{arm}|{line['key']}", accent)
            parts.append(f"<li>{player(line['audio'])}{start} {marks}</li>")
        parts.append("</ol>")
    store = f"stream-marks:{plan['run_id']}"
    script = """
const KEY = %s;
const marks = JSON.parse(localStorage.getItem(KEY) || "{}");
function paint() {
  document.querySelectorAll("button[data-key]").forEach(b => {
    b.classList.toggle("on", marks[b.dataset.key] === b.dataset.value); });
  const counts = {};
  for (const [key, value] of Object.entries(marks)) {
    const group = key.split("|")[0]; counts[group] = counts[group] || {}; counts[group][value] = (counts[group][value] || 0) + 1; }
  document.getElementById("tally").textContent = Object.entries(counts).map(([g, c]) =>
    g + ": " + Object.entries(c).map(([v, n]) => v + " " + n).join(", ")).join("\\n");
}
document.addEventListener("click", e => {
  const b = e.target.closest("button[data-key]"); if (!b) return;
  if (marks[b.dataset.key] === b.dataset.value) delete marks[b.dataset.key]; else marks[b.dataset.key] = b.dataset.value;
  localStorage.setItem(KEY, JSON.stringify(marks)); paint(); });
document.getElementById("copy").onclick = () => navigator.clipboard.writeText(
  document.getElementById("tally").textContent + "\\n\\n" + JSON.stringify(marks));
paint();
""" % json.dumps(store)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Stream experiment</title>
<style>body{{font-family:system-ui;margin:2em}} button.on{{background:#246;color:#fff}} li{{margin:.3em 0}}
#bar{{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ccc}} pre{{margin:0}}</style></head>
<body><div id="bar"><button id="copy">Copy marks</button><pre id="tally"></pre></div>{''.join(parts)}
<script>{script}</script></body></html>"""
    path = root / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


# ---------------------------------------------------------------- the command

def run(args):
    from accent_experiment import book_audio, line as described_line, worker_engines, reference_of
    from compare_reference_clips import resolve_voice, voice_name
    from functools import partial
    from epub_tts_narrator.config import resolve_config_path
    from epub_tts_narrator.renderer import sent_prompt
    from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
    from epub_tts_narrator.renderer.bundle import load_bundle
    from epub_tts_narrator.renderer.config import load_config

    bundle = load_bundle(args.book)
    config = load_config(args.config)
    config["_config_path"] = str(resolve_config_path(args.config).resolve())
    config = resolve_book_config(bundle, config)
    voice_id = resolve_voice(bundle, args.voice)
    name = voice_name(bundle, voice_id)
    work_dir = Path(config["render"]["work_dir"])
    folder = re.sub(r"[^A-Za-z0-9]+", "-", f"{name} {args.run}").strip("-") or "voice"
    root = Path(args.output or work_dir / "stream-experiment" / folder)
    names = {voice["id"]: voice_name(bundle, voice["id"]) for voice in bundle["cast"]["voices"]}
    describe = partial(sent_prompt.describe, voice_names=names)

    takes = chapter_takes(work_dir, args.chapter)
    for item in takes:
        item["audio"] = book_audio(item["clip"], read_json(Path(item["clip"]) / "accepted.json"))
    own = voice_lines(takes, voice_id, start=args.start, count=args.count)
    if not own:
        raise ValueError(f"{name} has no accepted single take in {args.chapter}")
    lines = []
    for item in own:
        described = described_line(item["segment"], item["clip"], describe, voice_id)
        lines.append({"key": item["key"], "text": described["text"], "sampling": described["sampling"],
                      "book_audio": item["audio"]})
    split_at = set(args.split_at or [])
    keys = {item["key"] for item in lines}
    expanded = set()
    for point in split_at:
        match = [item["key"] for item in lines if point in (item["key"], item["key"].split("@")[0])]
        if not match:
            raise ValueError(f"--split-at {point} is not one of the run's lines")
        expanded.add(match[0])
    arms = list(args.arms)
    if RESTARTING & set(arms) and not expanded:
        raise ValueError("The split-at and best-restart arms need --split-at lines")
    renders = sum(1 if arm in ("one-take", "split-at") else args.candidates for arm in arms) * len(lines)
    print(f"{name} ({voice_id}), {args.chapter}: {len(lines)} lines, from {lines[0]['key']} to {lines[-1]['key']}; "
          f"arms {', '.join(arms)}; about {renders} renders before sharing and splits")
    if args.dry_run:
        for item in lines:
            print(f"  {item['key']}{' (split)' if item['key'] in expanded else ''}")
        print(f"Output: {root}")
        return 0

    record = voice_store(bundle, config).load(voice_id)
    if record is None:
        raise ValueError(f"{name} has no selected voice recording")
    reference = reference_of(record)
    checker = Checker(root, record, device=args.check_on) if CHECKED & set(arms) else None
    engines = worker_engines(config, [args.worker])
    engine = engines[args.worker]
    seed_base = config["render"]["seed"]

    def render(index, item, heard, candidate, fresh):
        seed = (seed_base + index * 1000 + candidate * 100 + (50 if fresh else 0)) % 2**32
        print(f"  {item['key']} candidate {candidate + 1}{' fresh' if fresh else ''}, {len(heard)} history turns",
              flush=True)
        try:
            return {**render_take(engine, root, name, item, heard, seed=seed, reference=reference), "fresh": fresh}
        except RuntimeError:
            if not heard:
                raise
            # As a render's history-echo ladder ends: the line taken without history.
            print(f"  {item['key']} candidate {candidate + 1}: no take with history; taken without it", flush=True)
            return {**render_take(engine, root, name, item, [], seed=seed, reference=reference), "fresh": fresh,
                    "history_dropped": True}

    gate = {"match": args.gate_match, "foreign": args.gate_foreign}
    results = {}
    try:
        for arm in arms:
            print(f"{LABELS[arm]}:")
            results[arm] = {"lines": run_arm(arm, lines, render=render, score=checker, candidates=args.candidates,
                                             gate=gate, split_at=expanded)}
    finally:
        close = getattr(engine, "close", None)
        if callable(close):
            close()
    first, last = lines[0]["key"], lines[-1]["key"]
    starts = {}
    for arm in arms:
        chosen = {line["key"]: line["audio"] for line in results[arm]["lines"]}
        joined = root / "joined" / descriptive_audio_filename(f"{arm}-{args.chapter}-run", name, suffix=".flac")
        starts[arm] = join(timeline(takes, first, last, chosen), joined)
        results[arm]["joined"] = str(joined)
    restarts = []
    if "split-at" in arms and "one-take" in arms:
        for key in sorted(expanded, key=[item["key"] for item in lines].index):
            pair = []
            for arm in ("split-at", "one-take"):
                path = root / "restarts" / descriptive_audio_filename(f"{arm}-{key}-restart", name, suffix=".flac")
                path.parent.mkdir(parents=True, exist_ok=True)
                excerpt(results[arm]["joined"], starts[arm][key], path)
                pair.append(str(path))
            split_first = blind_order(root, key)
            restarts.append({"key": key, "first": pair[0] if split_first else pair[1],
                             "second": pair[1] if split_first else pair[0],
                             "split_at_is": "X" if split_first else "Y"})
    plan = {"format": "stream-experiment", "version": VERSION, "book": str(Path(args.book).resolve()),
            "voice_id": voice_id, "name": name, "chapter": args.chapter, "run": args.run,
            "run_id": f"{Path(args.book).resolve()}|{voice_id}|{args.run}", "arms": arms,
            "candidates": args.candidates, "gate": gate, "split_at": sorted(expanded),
            "lines": [item["key"] for item in lines], "results": results, "restarts": restarts}
    write_json(root / "plan.json", plan)
    print(f"Open {write_index(root, plan)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("book", help="published book directory")
    parser.add_argument("--voice", required=True, help="voice ID, character name or alias")
    parser.add_argument("--chapter", required=True, help="chapter ID, e.g. ch0014")
    parser.add_argument("--start", help="first segment (or segment@start) of the run; default the voice's first")
    parser.add_argument("--count", type=int, help="lines in the run; default all the voice's lines from --start")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["one-take", "best", "best-split"])
    parser.add_argument("--candidates", type=int, default=4, help="takes per line in the checked arms")
    parser.add_argument("--split-at", nargs="+", metavar="SEGMENT", help="lines where the split-at arm restarts")
    parser.add_argument("--gate-match", type=float, default=0.5)
    parser.add_argument("--gate-foreign", type=float, default=0.5)
    parser.add_argument("--check-on", choices=("cpu", "gpu"), default="cpu",
                        help="where the accent check's Whisper runs (default cpu: on the GPU it can wait forever beside Drama 3)")
    parser.add_argument("--worker", default="local", help="'local' or a [[render_pool.workers]] name")
    parser.add_argument("--run", default="streams", help="name of this run: its own folder and marks")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", help="output directory")
    parser.add_argument("--dry-run", action="store_true", help="list the lines; load no model")
    args = parser.parse_args(argv)
    if args.candidates < 1:
        parser.error("--candidates must be at least 1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
