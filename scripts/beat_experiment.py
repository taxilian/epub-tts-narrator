#!/usr/bin/env python3
"""Render a whole chapter again with every voice's history restarting at each beat, beside one stream per chapter.

A render gives each voice one stream of history per chapter: every take hears
the voice's first take in the chapter (pinned) and its latest. This tests
shorter streams. The chapter's paragraphs are grouped into beats
(``beat_starts``), and at each beat every voice starts again: its first take
in the beat is made without history, and its later takes in the beat hear
that take and their latest. A restart is never made inside a paragraph, since
a paragraph's pieces (a line cut by "said Milla") are one utterance.

A new beat starts at a paragraph where:

``chapter start``  the chapter's first paragraph
``heading``        a paragraph that is only a chapter or part heading
``separator``      the paragraph after one made only of separator marks (``* * *``)
``teller``         narration in another narration voice than the narration before
``conversation``   dialogue after narration: the first of at least ``--min-run``
                   consecutive paragraphs with a spoken line, after paragraphs
                   of narration alone (a single paragraph of the other kind
                   stays in the beat it falls in)
``narration``      narration after dialogue: the first of at least ``--min-run``
                   consecutive paragraphs of narration alone
``length``         the beat has reached ``--cap`` seconds (estimated from the
                   text at 15 characters a second): the next paragraph starts one

Two arms are rendered, both from the same seeds, so they share every take
whose request is the same: ``chapter`` (one stream per voice per chapter, as a
render does) and ``beats``. Ensemble takes, and voices whose recording (one file,
or its clips sent as separate references) is not what the book's take was made
from, keep the book's own take in both. ``index.html``
plays each arm's whole chapter as A and B in a hidden order, asks which has
the restarts and how each sounds, and gives each beat start as two
unlabelled excerpts (one from each arm) to mark whether a join is heard.

Renders go to ``--worker`` (``local`` is this Mac's ``serve`` worker, started
if none is running). Nothing is verified or kept by the book: this writes only
under ``--output`` (default ``render-work/beat-experiment/<chapter>-<run>``).
Rerun the same command to resume; finished renders are reused. ``--dry-run``
lists the beats without loading any model. Logs name paragraphs by ID, never
by their words.
"""

from __future__ import annotations

import argparse
import collections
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
from epub_tts_narrator.renderer.chapter_records import checkpoint_path
from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.stored_audio import locate
import accent_experiment
import stream_experiment


VERSION = 1
ARMS = ("chapter", "beats")
CHARS_PER_SECOND = 15.0
SEPARATOR = re.compile(r"^[\s*#~•·⁂◆◇❖✦✧○●□■_=\-–—.]*$")


# ---------------------------------------------------------------- beats

def paragraphs_of(rows):
    """A chapter's script rows grouped by paragraph, in order: ``{block, text, chars, dialogue, narration_voice}``."""
    grouped = collections.OrderedDict()
    for row in rows:
        grouped.setdefault(row["block_id"], []).append(row)
    result = []
    for block, members in grouped.items():
        narration = [row["voice_id"] for row in members if row["kind"] == "narration" and row["text"].strip()]
        result.append({"block": block, "text": "".join(row["text"] for row in members),
                       "chars": sum(len(row["text"].strip()) for row in members),
                       "dialogue": any(row["kind"] != "narration" and row["text"].strip() for row in members),
                       "narration_voice": narration[0] if narration else None})
    return result


def beat_starts(paragraphs, *, min_run=2, cap=90.0, heading=None):
    """``{block: reason}`` for each paragraph that starts a beat (see the module's description)."""
    from epub_tts_narrator.epub import chapter_heading
    heading = heading or chapter_heading
    # ``mode`` is the beat's kind, set by its first run of at least ``min_run``
    # paragraphs of one kind; a later such run of the other kind starts a beat.
    starts, mode, length, teller, after_separator = {}, None, 0.0, None, False
    spoken = [paragraph for paragraph in paragraphs if not SEPARATOR.match(paragraph["text"])]
    kinds = ["dialogue" if paragraph["dialogue"] else "narration" for paragraph in spoken]
    position = -1
    for paragraph in paragraphs:
        if SEPARATOR.match(paragraph["text"]):
            after_separator = True
            continue
        position += 1
        kind = kinds[position]
        run = 0
        while position + run < len(kinds) and kinds[position + run] == kind:
            run += 1
        # Only a run's first paragraph can start a new mode.
        first_of_run = position == 0 or kinds[position - 1] != kind
        reason = None
        if not starts:
            reason = "chapter start"
        elif heading(paragraph["text"]):
            reason = "heading"
        elif after_separator:
            reason = "separator"
        elif paragraph["narration_voice"] and teller and paragraph["narration_voice"] != teller:
            reason = "teller"
        elif first_of_run and run >= min_run and mode is not None and kind != mode:
            reason = "conversation" if kind == "dialogue" else "narration"
        elif cap and length >= cap:
            reason = "length"
        if reason:
            starts[paragraph["block"]] = reason
            length = 0.0
            if reason in ("chapter start", "heading", "separator", "teller"):
                mode = None
        if first_of_run and run >= min_run:
            mode = kind
        length += paragraph["chars"] / CHARS_PER_SECOND
        teller = paragraph["narration_voice"] or teller
        after_separator = False
    return starts


def beat_numbers(paragraphs, starts):
    """``{block: beat number}``, counting from 0."""
    numbers, beat = {}, -1
    for paragraph in paragraphs:
        if paragraph["block"] in starts:
            beat += 1
        numbers[paragraph["block"]] = max(beat, 0)
    return numbers


# ---------------------------------------------------------------- streams

def run_chapter(arm, takes, beat_of, *, render):
    """Each rendered take's choice for ``arm``: ``{key: {"audio", "new_stream", "history_turns", ...}}``.

    ``takes`` are the chapter's takes in reading order with ``render: True``
    on the ones this experiment makes; ``render(take, history)`` returns
    ``{"text", "codes", "audio", ...}``.
    """
    history = stream_experiment.history
    streams, chosen = {}, {}
    for take in takes:
        if not take.get("render"):
            continue
        voice, beat = take["voice_id"], beat_of[take["block"]]
        stream = streams.get(voice)
        if stream is None or (arm == "beats" and stream["beat"] != beat):
            stream = streams[voice] = {"beat": beat, "takes": []}
        heard = history(stream["takes"])
        made = render(take, heard)
        stream["takes"].append(made)
        chosen[take["key"]] = {"audio": made["audio"], "new_stream": not heard,
                               "history_turns": 0 if made.get("history_dropped") else len(heard),
                               **({"history_dropped": True} if made.get("history_dropped") else {})}
    return chosen


# ---------------------------------------------------------------- the book's takes

def current_takes(work_dir, chapter_id, checkpoint):
    """The chapter's published takes, in reading order, from its checkpoint: ``{key, segment, block, voice_id, ...}``."""
    book_audio = accent_experiment.book_audio
    accepted = {entry["chunk_id"] for entry in checkpoint["acceptance"]}
    found = {}
    for clip, record, chunk, segment in accent_experiment.accepted_takes(work_dir, checkpoint["acceptance"]):
        if segment.get("chapter_id") != chapter_id:
            continue
        start = chunk.get("spoken_start", 0)
        found[chunk["chunk_id"]] = {
            "key": f"{segment.get('id')}@{start}", "segment": segment.get("id"), "block": segment.get("block_id"),
            "voice_id": segment.get("voice_id"), "clip": str(clip), "audio": book_audio(clip, record),
            "single": accent_experiment.is_single(record, chunk),
            "voice_identity": _voice_identity(record), "break_after": segment.get("break_after"),
            "sequence": segment.get("sequence", 0), "start": start, "seconds": len(chunk.get("spoken_text", "")) / CHARS_PER_SECOND}
    takes = sorted(found.values(), key=lambda item: (item["sequence"], item["start"]))
    for item, following in zip(takes, takes[1:]):
        if following["segment"] == item["segment"]:
            item["break_after"] = "none"
    missing = set(accepted) - set(found)
    if missing:
        raise ValueError(f"{len(missing)} of the chapter's {len(accepted)} published takes have no accepted clip here")
    return takes


def _voice_identity(record):
    """The voice conditioning a take records (``speech_identity.voice_conditioning_identity``): its one
    recording, or its clips; a several-voice take's first reference."""
    identity = (record.get("request") or {}).get("synthesis_identity") or {}
    voice = identity.get("voice") if isinstance(identity.get("voice"), dict) else \
        next(iter(identity.get("references") or []), None)
    return voice if isinstance(voice, dict) else None


def checkpoint_of(work_dir, manifest, chapter_id):
    numbers = [number for number, script in enumerate(manifest["files"]["scripts"], 1)
               if script["chapter_id"] == chapter_id]
    if not numbers:
        raise ValueError(f"{chapter_id} is not one of the book's chapters")
    path = checkpoint_path(work_dir, numbers[0])
    if not path.is_file():
        raise ValueError(f"{chapter_id} has no completed render ({path.name})")
    return numbers[0], read_json(path)


# ---------------------------------------------------------------- the page

def hidden_first(root, key):
    """Whether the beats arm is played first: fixed per folder and key, not guessable from order."""
    return hashlib.sha256(f"{Path(root).resolve()}|{key}".encode()).digest()[0] % 2 == 0


def write_index(root, plan):
    SPEED_BUTTON, SPEED_SCRIPT = accent_experiment.SPEED_BUTTON, accent_experiment.SPEED_SCRIPT
    root = Path(root)

    def rel(path):
        # The file that holds it: a logical WAV may be kept as its FLAC.
        return html.escape(quote(os.path.relpath(locate(path).resolve(), root.resolve())))

    def player(path):
        return f'<audio controls preload="none" src="{rel(path)}"></audio>'

    def buttons(key, choices):
        return "".join(f'<button data-key="{html.escape(key)}" data-value="{value}">{label}</button>'
                       for value, label in choices)

    whole = (("one", "sounds like one recording"), ("few", "a few joins heard"), ("choppy", "choppy"))
    guess = (("A", "A has the restarts"), ("B", "B has the restarts"), ("cannot", "can't tell"))
    seam = (("heard", "join heard"), ("maybe", "maybe"), ("none", "no join"))
    parts = [f"<h1>{html.escape(plan['title'])}: {html.escape(plan['chapter_title'])}</h1>",
             f"<p>{plan['beat_count']} beats; {plan['rendered']} takes rendered per version, "
             f"{plan['kept']} kept from the book (ensembles and voices not rendered).</p>",
             "<h2>The whole chapter, two versions (order hidden): one restarts every voice at each beat</h2><ul>"]
    for label in ("A", "B"):
        parts.append(f"<li>{label} {player(plan['whole'][label])} {buttons('whole|' + label, whole)}</li>")
    parts.append(f"</ul><p>{buttons('guess|chapter', guess)}</p>")
    parts.append("<h2>Beat starts: can you hear a join about 12 seconds in? (two versions of each, order hidden)</h2><ol>")
    for restart in plan["restarts"]:
        for label in ("X", "Y"):
            parts.append(f"<li>{label} {player(restart[label])} {buttons(f'seam|{restart['key']}|{label}', seam)}</li>")
    parts.append("</ol>")
    reveal = [f"<p>A is {'beats' if plan['whole']['beats_is'] == 'A' else 'one stream per chapter'}.</p><ol>"]
    for beat in plan["beats"]:
        at = f" at {beat['seconds'] // 60:.0f}:{beat['seconds'] % 60:04.1f} in the beats version" if beat.get("seconds") is not None else ""
        reveal.append(f"<li>{html.escape(beat['block'])}: {html.escape(beat['reason'])}{at}</li>")
    reveal.append("</ol><p>Restart excerpts: " + ", ".join(
        f"{html.escape(restart['key'])} beats is {restart['beats_is']}" for restart in plan["restarts"]) + "</p>")
    parts.append(f"<details><summary>Reveal (after marking)</summary>{''.join(reveal)}</details>")
    store = f"beat-marks:{plan['run_id']}"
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
  KEY + "\\n" + document.getElementById("tally").textContent + "\\n\\n" + JSON.stringify(marks));
paint();
""" % json.dumps(store)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Beat experiment</title>
<style>body{{font-family:system-ui;margin:2em}} button.on{{background:#246;color:#fff}} li{{margin:.3em 0}}
#bar{{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ccc}} pre{{margin:0}}</style></head>
<body><div id="bar"><button id="copy">Copy marks</button> {SPEED_BUTTON}<pre id="tally"></pre></div>{''.join(parts)}
<script>{script}{SPEED_SCRIPT}</script></body></html>"""
    path = root / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


# ---------------------------------------------------------------- the command

def run(args):
    from functools import partial
    described_line, reference_of = accent_experiment.line, accent_experiment.reference_of
    worker_engines = accent_experiment.worker_engines
    from compare_reference_clips import voice_name
    excerpt, join, pause_after = stream_experiment.excerpt, stream_experiment.join, stream_experiment.pause_after
    render_take = stream_experiment.render_take
    from epub_tts_narrator.config import resolve_config_path
    from epub_tts_narrator.renderer import sent_prompt
    from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
    from epub_tts_narrator.renderer.bundle import load_bundle
    from epub_tts_narrator.renderer.config import load_config

    bundle = load_bundle(args.book)
    config = load_config(args.config)
    config["_config_path"] = str(resolve_config_path(args.config).resolve())
    config = resolve_book_config(bundle, config)
    work_dir = Path(config["render"]["work_dir"])
    manifest = read_json(Path(args.book) / "manifest.json")
    number, checkpoint = checkpoint_of(work_dir, manifest, args.chapter)
    script = manifest["files"]["scripts"][number - 1]
    rows = [json.loads(line) for line in (Path(args.book) / script["path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    paragraphs = paragraphs_of(rows)
    starts = beat_starts(paragraphs, min_run=args.min_run, cap=args.cap)
    beat_of = beat_numbers(paragraphs, starts)
    root = Path(args.output or work_dir / "beat-experiment" / f"{args.chapter}-{args.run}")
    names = {voice["id"]: voice_name(bundle, voice["id"]) for voice in bundle["cast"]["voices"]}
    store = voice_store(bundle, config)

    takes = current_takes(work_dir, args.chapter, checkpoint)
    from epub_tts_narrator.renderer.speech_identity import voice_conditioning_identity
    references, identities, kept = {}, {}, collections.Counter()
    for take in takes:
        if not take["single"] or take["voice_id"] is None:
            kept["ensemble, several voices or a whole-paragraph take"] += 1
            continue
        voice = take["voice_id"]
        if voice not in references:
            record = store.load(voice)
            references[voice] = reference_of(record) if record else None
            identities[voice] = voice_conditioning_identity(record) if record else None
        # The book's take must have been made from this voice exactly as a render sends it now: the same
        # recording or clips, with the same scripts, sent the same way.
        if references[voice] is None or identities[voice] != take["voice_identity"]:
            kept["voice recording, or how it is sent, not what the book's take used"] += 1
            continue
        take["render"] = True
    rendered = sum(1 for take in takes if take.get("render"))
    print(f"{bundle['book']['title'] if isinstance(bundle.get('book'), dict) else Path(args.book).name}, "
          f"{args.chapter} ({script.get('title')}): {len(paragraphs)} paragraphs, {len(starts)} beats, "
          f"{len(takes)} takes, {rendered} rendered per arm, kept from the book: {dict(kept) or 'none'}")
    reasons = collections.Counter(starts.values())
    print("  beat starts: " + ", ".join(f"{reason} {count}" for reason, count in reasons.items()))
    if args.dry_run:
        for block, reason in starts.items():
            print(f"  {block}: {reason}")
        print(f"Output: {root}")
        return 0

    engine = worker_engines(config, [args.worker])[args.worker]
    describe = partial(sent_prompt.describe, voice_names=names)
    seed_base = config["render"]["seed"]
    order = {take["key"]: index for index, take in enumerate(takes)}
    wire = {}

    def render(take, heard):
        if take["key"] not in wire:
            described = described_line(take["segment"], take["clip"], describe, take["voice_id"])
            wire[take["key"]] = {"key": take["key"], "text": described["text"], "sampling": described["sampling"]}
        item, seed = wire[take["key"]], (seed_base + order[take["key"]] * 1000) % 2**32
        name = names.get(take["voice_id"], "voice")
        print(f"  {take['key']} ({name}), {len(heard)} history turns", flush=True)
        try:
            return render_take(engine, root, name, item, heard, seed=seed, reference=references[take["voice_id"]])
        except RuntimeError:
            if not heard:
                raise
            # As a render's history-echo ladder ends: the line taken without history.
            print(f"  {take['key']}: no take with history; taken without it", flush=True)
            return {**render_take(engine, root, name, item, [], seed=seed, reference=references[take["voice_id"]]),
                    "history_dropped": True}

    results = {}
    try:
        for arm in ARMS:
            print(f"{arm}:")
            results[arm] = run_chapter(arm, takes, beat_of, render=render)
    finally:
        close = getattr(engine, "close", None)
        if callable(close):
            close()

    timeline_of = {}
    for arm in ARMS:
        parts = [(take["key"], results[arm][take["key"]]["audio"] if take["key"] in results[arm] else take["audio"],
                  pause_after(take)) for take in takes if take.get("audio") or take["key"] in results[arm]]
        joined = root / "joined" / descriptive_audio_filename(f"{arm}-{args.chapter}-whole-chapter", "beat-experiment", suffix=".flac")
        timeline_of[arm] = join(parts, joined)
        results[arm] = {"takes": results[arm], "joined": str(joined)}
    beats_first = hidden_first(root, "whole")
    whole = {"A": results["beats" if beats_first else "chapter"]["joined"],
             "B": results["chapter" if beats_first else "beats"]["joined"], "beats_is": "A" if beats_first else "B"}
    beats, restarts = [], []
    for block, reason in starts.items():
        first = next((take for take in takes if take["block"] == block and take["key"] in timeline_of["beats"]), None)
        seconds = timeline_of["beats"][first["key"]] if first else None
        beats.append({"block": block, "reason": reason, "first_take": first["key"] if first else None, "seconds": seconds})
        if reason == "chapter start" or first is None or not first.get("render"):
            continue
        pair = {}
        for arm in ARMS:
            path = root / "restarts" / descriptive_audio_filename(f"{arm}-{first['key']}-beat-start", "beat-experiment", suffix=".flac")
            path.parent.mkdir(parents=True, exist_ok=True)
            excerpt(results[arm]["joined"], timeline_of[arm][first["key"]], path)
            pair[arm] = str(path)
        beats_x = hidden_first(root, first["key"])
        restarts.append({"key": first["key"], "reason": reason, "X": pair["beats" if beats_x else "chapter"],
                         "Y": pair["chapter" if beats_x else "beats"], "beats_is": "X" if beats_x else "Y"})
    title = bundle["book"]["title"] if isinstance(bundle.get("book"), dict) else Path(args.book).name
    plan = {"format": "beat-experiment", "version": VERSION, "book": str(Path(args.book).resolve()),
            "title": title, "chapter": args.chapter, "chapter_title": script.get("title") or args.chapter,
            "run": args.run, "run_id": f"{Path(args.book).resolve()}|{args.chapter}|{args.run}",
            "min_run": args.min_run, "cap": args.cap, "beat_count": len(starts), "rendered": rendered,
            "kept": len(takes) - rendered, "beats": beats, "restarts": restarts, "whole": whole,
            "results": results}
    write_json(root / "plan.json", plan)
    print(f"Open {write_index(root, plan)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("book", help="published book directory")
    parser.add_argument("--chapter", required=True, help="chapter ID, e.g. ch0014")
    parser.add_argument("--min-run", type=int, default=2,
                        help="paragraphs of the other kind (dialogue or narration alone) that start a new beat")
    parser.add_argument("--cap", type=float, default=90.0, help="estimated seconds after which the next paragraph starts a beat (0: none)")
    parser.add_argument("--worker", default="local", help="'local' or a [[render_pool.workers]] name")
    parser.add_argument("--run", default="beats", help="name of this run: its own folder and marks")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", help="output directory")
    parser.add_argument("--dry-run", action="store_true", help="list the beats; load no model")
    args = parser.parse_args(argv)
    if args.min_run < 1:
        parser.error("--min-run must be at least 1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
