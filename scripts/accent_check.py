#!/usr/bin/env python3
"""Check on this Mac whether a voice's takes keep the accent of its own reference recording.

Nothing here knows any accent by name, and nothing is tuned to a book: every
take is compared with the voice's own reference, cut into windows about as
long as the take (``accent_experiment.reference_clips``), using two local models:

``match``    how closely an English-variety classifier
             (``dima806/english_accents_classification``: us, england, indian,
             australia, canada; a wav2vec2 model loaded through transformers)
             puts the take where it puts the reference windows of its length
             (Bhattacharyya overlap of the two class distributions, 0 to 1).
             The class names do not matter: a Scandinavian reference lands
             on "england", its takes without the accent on "canada". Below
             ``--min-match`` (default 0.5) the take is reported ``lost``.
``foreign``  Whisper's language detection (``mlx-community/whisper-large-v3-turbo``,
             the verifier's model): log10 of the probability it gives to any
             language but English, minus the reference windows' median. It
             tells a foreign accent from a native one only weakly.

Measured on one voice so far (DRAMA3_SAMPLING.md, 2026-12-08): ``match``
finds a lost accent well, but does not tell one accent from another, so a
take with another accent passes. The cut-off is provisional until takes of
several voices with different accents are marked.

``score BOOK --voice V`` scores the voice's accepted takes in the book, or,
with ``--experiment DIR``, an ``accent_experiment.py`` folder's renders and the
book takes it shows. ``--marks FILE`` (the page's copied marks) compares the
check with a person's marks. Features are kept per audio file in
``--output`` (default ``render-work/accent-check/<voice>``), so a rerun only
scores new takes. Reports name takes by segment or experiment key, never by
their words.

The variety model is a one-time download into ``models/english-accents-classification``
(``config.json``, ``preprocessor_config.json``, ``model.safetensors`` from the
model's Hugging Face page). Whisper comes from the usual Hugging Face cache.
Load these beside a running Drama 3 only with memory to spare (about 2 GB).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from epub_tts_narrator.renderer.common import digest, file_hash, read_json, write_json
from epub_tts_narrator.renderer.stored_audio import audio_hash, audio_present, tool_path


VERSION = 1
VARIETY_MODEL = PROJECT_ROOT / "models" / "english-accents-classification"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
WINDOW_SECONDS = (1.5, 2, 3, 4, 6, 9)
MIN_MATCH = 0.5
RATE = 16000
MARKS = ("clear", "faint", "other", "no")


# ---------------------------------------------------------------- scores

def overlap(first, second):
    """Bhattacharyya overlap of two class distributions (dicts), 0 to 1."""
    return sum(math.sqrt(max(first.get(label, 0.0), 0.0) * max(second.get(label, 0.0), 0.0))
               for label in set(first) | set(second))


def foreignness(languages):
    """log10 of the probability Whisper gives to languages other than English."""
    return math.log10(max(1.0 - languages.get("en", 0.0), 1e-6))


def nearest_windows(windows, seconds):
    """The reference windows whose length is nearest (on a log scale) to ``seconds``."""
    if not windows:
        raise ValueError("The reference gave no windows to compare with")
    best = min({window["seconds"] for window in windows}, key=lambda length: abs(math.log(length / max(seconds, 0.1))))
    return [window for window in windows if window["seconds"] == best]


def score(features, windows, *, min_match=MIN_MATCH):
    """A take's ``match``, ``foreign`` and ``verdict`` against its reference windows."""
    near = nearest_windows(windows, features["seconds"])
    labels = {label for window in near for label in window["variety"]}
    reference = {label: statistics.fmean(window["variety"].get(label, 0.0) for window in near) for label in labels}
    match = overlap(features["variety"], reference)
    foreign = foreignness(features["languages"]) - statistics.median(foreignness(window["languages"]) for window in near)
    return {"seconds": round(features["seconds"], 2), "match": round(match, 3), "foreign": round(foreign, 2),
            "verdict": "kept" if match >= min_match else "lost"}


def auc(higher, lower):
    """How often a score of ``higher`` exceeds one of ``lower`` (ties count half); None when either is empty."""
    if not higher or not lower:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in higher for b in lower)
    return wins / (len(higher) * len(lower))


def compare_with_marks(scores, marks):
    """How the check agrees with a person's marks: per mark, how many it keeps, and the separations."""
    by_mark = {mark: [scores[key] for key, value in marks.items() if value == mark and key in scores] for mark in MARKS}
    result = {"kept": {mark: [sum(item["verdict"] == "kept" for item in items), len(items)]
                       for mark, items in by_mark.items()}}
    for name in ("match", "foreign"):
        values = {mark: [item[name] for item in items] for mark, items in by_mark.items()}
        result[name] = {"clear over none": auc(values["clear"], values["no"]),
                        "clear or faint over none or other": auc(values["clear"] + values["faint"],
                                                                  values["no"] + values["other"]),
                        "faint over none": auc(values["faint"], values["no"]),
                        "clear over other": auc(values["clear"], values["other"])}
    return result


# ---------------------------------------------------------------- the models

class Models:
    """The two local models, loaded on first use."""

    def __init__(self, variety_model=VARIETY_MODEL, whisper_model=WHISPER_MODEL):
        self.variety_model, self.whisper_model = Path(variety_model), whisper_model
        self._variety = self._whisper = None

    def identity(self):
        weights = self.variety_model / "model.safetensors"
        if not weights.is_file():
            raise ValueError(f"No English-variety model in {self.variety_model}: see this script's description")
        return {"variety": file_hash(weights), "whisper": self.whisper_model, "version": VERSION}

    def features(self, audio):
        """``{"seconds", "variety", "languages"}`` of mono float32 audio at 16 kHz."""
        return {"seconds": len(audio) / RATE, "variety": self.variety(audio), "languages": self.languages(audio)}

    def variety(self, audio):
        import torch
        if self._variety is None:
            from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
            extractor = AutoFeatureExtractor.from_pretrained(str(self.variety_model))
            model = Wav2Vec2ForSequenceClassification.from_pretrained(str(self.variety_model)).eval()
            self._variety = (extractor, model, [model.config.id2label[index] for index in range(len(model.config.id2label))])
        extractor, model, labels = self._variety
        with torch.no_grad():
            inputs = extractor(audio, sampling_rate=RATE, return_tensors="pt")
            probabilities = torch.softmax(model(**inputs).logits[0], -1).tolist()
        return {label: round(value, 5) for label, value in zip(labels, probabilities)}

    def languages(self, audio):
        import mlx.core as mx
        from mlx_whisper.audio import N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import detect_language
        if self._whisper is None:
            from mlx_whisper.load_models import load_model
            self._whisper = load_model(self.whisper_model)
        mel = log_mel_spectrogram(pad_or_trim(mx.array(audio), N_SAMPLES), n_mels=self._whisper.dims.n_mels)
        _tokens, found = detect_language(self._whisper, mel)
        found = found[0] if isinstance(found, list) else found
        return {language: round(float(value), 6) for language, value in found.items() if value >= 1e-6}


def load_audio(path, start=None, end=None):
    """Mono float32 audio at 16 kHz, optionally only frames ``start:end`` of the file."""
    from math import gcd
    import numpy as np
    import soundfile
    from scipy.signal import resample_poly
    audio, rate = soundfile.read(str(tool_path(path)), dtype="float32")  # a take may be kept as its exact FLAC
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if start is not None:
        audio = audio[start:end]
    factor = gcd(rate, RATE)
    return resample_poly(audio, RATE // factor, rate // factor).astype(np.float32)


def reference_windows(clips, features):
    """Features of windows of ``WINDOW_SECONDS`` cut from each reference clip (half-window steps)."""
    windows = []
    for audio in clips:
        for seconds in WINDOW_SECONDS:
            size = int(seconds * RATE)
            if len(audio) < size:
                continue
            for start in range(0, len(audio) - size + 1, size // 2):
                windows.append({**features(audio[start:start + size]), "seconds": seconds})
    return windows


class FeatureCache:
    """Features per audio file, bound to its hash and the models, kept in one JSON file."""

    def __init__(self, path, identity):
        self.path, self.identity = Path(path), digest(identity)
        saved = read_json(self.path) if self.path.is_file() else {}
        self.items = saved.get("items", {}) if saved.get("identity") == self.identity else {}

    def get(self, key, compute):
        if key not in self.items:
            self.items[key] = compute()
        return self.items[key]

    def save(self):
        write_json(self.path, {"identity": self.identity, "items": self.items})


# ---------------------------------------------------------------- what to score

def experiment_takes(folder):
    """``{key: audio path}`` of an accent experiment's renders, book takes and heard takes (keys as its marks)."""
    from accent_experiment import render_path
    folder = Path(folder)
    plan = read_json(folder / "plan.json")
    takes = {}
    for number, item in enumerate(plan["lines"], 1):
        if item.get("book_audio"):
            takes[f"book|book|{number}|1"] = item["book_audio"]
        for turn_number, turn in enumerate(item.get("heard", []), 1):
            if turn.get("audio"):
                takes[f"heard|book|{number}|{turn_number}"] = turn["audio"]
        for variant in plan["variants"]:
            for worker in plan["workers"]:
                for seed in range(1, plan["seeds"] + 1):
                    path = render_path(folder, plan["name"], {"variant": variant, "number": number}, worker, seed)
                    if audio_present(path):
                        takes[f"{variant}|{worker}|{number}|{seed}"] = str(path)
    return plan["voice_id"], takes


def book_takes(work_dir, voice_id):
    """``{segment ID: audio path}`` of every accepted single take of the voice."""
    from accent_experiment import book_audio, voice_takes
    takes = {}
    for _sequence, segment, clip in voice_takes(work_dir, voice_id):
        path = book_audio(clip, read_json(Path(clip) / "accepted.json"))
        if path:
            takes[segment] = path
    return takes


def summary(scores):
    """Per variant (the key's first part; book takes are one group): takes, and how many the check keeps."""
    groups = {}
    for key, item in scores.items():
        group = key.split("|")[0] if "|" in key else "book takes"
        kept, total = groups.get(group, (0, 0))
        groups[group] = (kept + (item["verdict"] == "kept"), total + 1)
    return groups


def run(args):
    from accent_experiment import reference_clips
    from compare_reference_clips import resolve_voice, voice_name
    from epub_tts_narrator.config import resolve_config_path
    from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
    from epub_tts_narrator.renderer.bundle import load_bundle
    from epub_tts_narrator.renderer.config import load_config

    bundle = load_bundle(args.book)
    config = load_config(args.config)
    config["_config_path"] = str(resolve_config_path(args.config).resolve())
    config = resolve_book_config(bundle, config)
    work_dir = Path(config["render"]["work_dir"])
    if args.experiment:
        voice_id, takes = experiment_takes(args.experiment)
    else:
        if not args.voice:
            raise ValueError("Name the voice with --voice, or an experiment folder with --experiment")
        voice_id = resolve_voice(bundle, args.voice)
        takes = book_takes(work_dir, voice_id)
    name = voice_name(bundle, voice_id)
    record = voice_store(bundle, config).load(voice_id)
    if record is None:
        raise ValueError(f"{name} has no selected voice recording")
    root = Path(args.output or work_dir / "accent-check" / voice_id)
    models = Models(args.variety_model, args.whisper_model)
    cache = FeatureCache(root / "features.json", models.identity())
    print(f"{name} ({voice_id}): {len(takes)} takes against its reference")
    try:
        clips, rate = reference_clips(record)
        reference_key = f"reference:{record['reference_sha256']}"
        windows = cache.get(reference_key, lambda: reference_windows(
            [load_audio(record["reference_audio"], start, end) for _text, start, end in clips], models.features))
        scores = {}
        for count, (key, path) in enumerate(sorted(takes.items()), 1):
            features = cache.get(f"take:{audio_hash(path)}", lambda path=path: models.features(load_audio(path)))
            scores[key] = score(features, windows, min_match=args.min_match)
            if count % 50 == 0:
                cache.save()
                print(f"  {count} of {len(takes)}")
    finally:
        cache.save()
    report = {"format": "accent-check", "version": VERSION, "voice_id": voice_id, "min_match": args.min_match,
              "scores": scores}
    print("Kept by the check (match ≥ %.2f):" % args.min_match)
    for group, (kept, total) in sorted(summary(scores).items()):
        print(f"  {group:<22} {kept:>3} of {total}")
    if args.marks:
        marks = read_json(args.marks)
        report["marks"] = compare_with_marks(scores, marks)
        print("Against the marks (kept of marked):",
              ", ".join(f"{mark} {kept}/{total}" for mark, (kept, total) in report["marks"]["kept"].items()))
        for name_, separations in (("match", report["marks"]["match"]), ("foreign", report["marks"]["foreign"])):
            print(f"  {name_}: " + ", ".join(f"{label} {value:.2f}" for label, value in separations.items()
                                            if value is not None))
    write_json(root / "report.json", report)
    print(f"Report: {root / 'report.json'}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    score_parser = commands.add_parser("score", help="score a voice's takes against its reference")
    score_parser.add_argument("book", help="published book directory")
    score_parser.add_argument("--voice", help="voice ID, character name or alias (not needed with --experiment)")
    score_parser.add_argument("--experiment", help="an accent_experiment.py output folder to score instead")
    score_parser.add_argument("--marks", help="JSON of a person's marks (key → clear/faint/other/no) to compare with")
    score_parser.add_argument("--config", default=None, help="configuration file (default: the usual one)")
    score_parser.add_argument("--output", help="output directory")
    score_parser.add_argument("--min-match", type=float, default=MIN_MATCH, help="lowest match a kept take has")
    score_parser.add_argument("--variety-model", default=str(VARIETY_MODEL), help="English-variety model directory")
    score_parser.add_argument("--whisper-model", default=WHISPER_MODEL, help="mlx-whisper model for language detection")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
