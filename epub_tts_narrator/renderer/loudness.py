"""Loudness-matched audition copies; immutable TTS references stay untouched."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

from .assembly import _wave_info
from .audio_naming import descriptive_audio_filename, validate_audio_filename
from .common import digest, file_hash, read_json, write_json
from .interrupts import run_tool
from .stored_audio import StoredAudioError, audio_exists, audio_hash, store_quietly, tool_path


# FFmpeg's EBU R128 scanner. ``loudnorm``'s own first-pass measurement weights
# roughly the last three seconds of its input more than the rest (its dynamic
# look-ahead), so a short clip whose ending is quieter or louder than its start
# is measured more than 1 LU off and the linear second pass misses its target.
# The scanner measures the whole signal; ``framelog=verbose`` keeps its 100 ms
# lines out of the report at FFmpeg's default log level.
METER = "ebur128=peak=true:framelog=verbose"
_SUMMARY = re.compile(
    r"Summary:\s+Integrated loudness:\s+I:\s+(\S+) LUFS\s+Threshold:\s+(\S+) LUFS"
    r"\s+Loudness range:\s+LRA:\s+(\S+) LU.*?True peak:\s+Peak:\s+(\S+) dBFS", re.DOTALL)


def scanner_summary(report):
    """The last ``ebur128`` summary in an FFmpeg report, or ``None`` when it has none."""
    matches = _SUMMARY.findall(report)
    if not matches:
        return None
    integrated, gate, loudness_range, true_peak = (float(value) for value in matches[-1])
    if not all(math.isfinite(value) for value in (integrated, gate, loudness_range)):
        raise ValueError("non-finite loudness")
    return {"i": integrated, "thresh": gate, "lra": loudness_range, "tp": true_peak}


def measuring_filter(loudnorm):
    """First pass: the scanner measures the input, then ``loudnorm`` reports its peak and offset."""
    return f"{METER},{loudnorm}"


def linear_filter(loudnorm, measured, sample_rate):
    """Second pass: gain from the scanner's whole-input loudness, then the scanner on the result.

    The true peak stays ``loudnorm``'s own (4x-oversampled at 192 kHz), since
    it decides whether the gain fits under the peak target or needs its limiter.
    """
    scanned = measured["r128"]
    return (f"{loudnorm}:linear=true"
            f":measured_I={scanned['i']}"
            f":measured_TP={float(measured['input_tp'])}"
            f":measured_LRA={scanned['lra']}"
            f":measured_thresh={scanned['thresh']}"
            f":offset={float(measured['target_offset'])}"
            f",aresample={sample_rate},{METER}")


def loudnorm_report(report):
    """``loudnorm``'s JSON statistics, plus the scanner's summary as ``r128`` when it ran."""
    matches = re.findall(r'\{\s*"input_i"\s*:.*?\}', report, flags=re.DOTALL)
    stats = json.loads(matches[-1])
    for key in ("input_i", "input_tp", "input_lra", "input_thresh",
                "output_i", "output_tp", "target_offset"):
        if not math.isfinite(float(stats[key])):
            raise ValueError("non-finite loudness")
    summary = scanner_summary(report)
    if summary is not None:
        stats["r128"] = summary
    return stats


def run_pass(ffmpeg, source, audio_filter, output, *, sample_rate, timeout, what, error=ValueError):
    """One FFmpeg pass of a two-pass EBU R128 normalization: ``loudnorm``'s statistics with the scanner's ``r128``.

    ``audio_filter`` is ``measuring_filter`` (``output=None``: measure only)
    or ``linear_filter`` (``output``: mono PCM16 at ``sample_rate``, never
    overwriting a file there). Chapters (``chapter_cache._normalize``) and
    voice previews (``SampleNormalizer``) both normalize through it; a run
    that fails, times out or measures nothing raises ``error``, naming
    ``what`` ("chapter", "voice sample").
    """
    command = [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-n",
               "-protocol_whitelist", "file,pipe", "-i", str(tool_path(source)),
               "-map", "0:a:0", "-vn", "-sn", "-dn", "-af", audio_filter]
    if output is None:
        command += ["-f", "null", "-"]
    else:
        command += ["-map_metadata", "-1", "-ac", "1", "-ar", str(sample_rate),
                    "-c:a", "pcm_s16le", "-f", "wav", str(output)]
    result = run_tool(command, timeout=timeout, error=error, action=f"normalize {what}")
    try:
        stats = loudnorm_report(result.stderr.decode("utf-8", errors="replace"))
        if "r128" not in stats:
            raise ValueError("no scanner summary")
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise error(f"{what[:1].upper()}{what[1:]} has no measurable loudness (silent or too short), "
                    "or FFmpeg returned invalid loudness measurements") from exc
    return stats


def check_targets(what, measured, result, settings, *, error=ValueError):
    """Raise ``error`` naming the values when a normalized result misses the loudness (±1 LU) or peak (+0.2 dB) target."""
    if (abs(result["r128"]["i"] - settings["target_lufs"]) > 1.0
            or float(result["output_tp"]) > settings["true_peak_db"] + .2):
        raise error(missed_targets(what, measured, result, settings))


class SampleNormalizer:
    """Cache two-pass EBU R128 previews by source bytes and playback settings.

    ``earlier_dirs``: earlier books' preview caches. A preview is keyed by the
    source's bytes and the settings, so one an earlier book of the series
    already made for the same recording is copied (after the same integrity
    checks) instead of being made again.
    """

    def __init__(self, cache_dir, *, target_lufs=-20.0, true_peak_db=-1.5, ffmpeg="ffmpeg", earlier_dirs=()):
        for value, low, high, name in (
            (target_lufs, -40, -10, "sample loudness"),
            (true_peak_db, -9, 0, "sample true peak"),
        ):
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not low <= value <= high):
                raise ValueError(f"Invalid {name} target")
        self.cache_dir = Path(cache_dir)
        self.earlier_dirs = [Path(directory) for directory in earlier_dirs]
        self.ffmpeg = ffmpeg
        self.settings = {"version": 1, "target_lufs": float(target_lufs),
                         "true_peak_db": float(true_peak_db), "loudness_range": 50,
                         "sample_rate": 44100, "ffmpeg": str(ffmpeg)}

    def _filter(self):
        return (f"loudnorm=I={self.settings['target_lufs']}:"
                f"TP={self.settings['true_peak_db']}:LRA=50:print_format=json")

    def _run(self, source, audio_filter, output):
        return run_pass(self.ffmpeg, source, audio_filter, output, sample_rate=self.settings["sample_rate"],
                        timeout=120, what="voice sample")

    def _cached(self, folder, identity, info):
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Voice preview cache must be a regular directory")
        metadata = folder / "normalization.json"
        if metadata.is_symlink() or not metadata.is_file():
            raise ValueError("Voice preview cache is incomplete; remove this preview directory and retry: " + str(folder))
        record = read_json(metadata)
        if not isinstance(record, dict):
            raise ValueError("Voice preview cache failed integrity checks; remove this preview directory and retry: " + str(folder))
        filename = validate_audio_filename(record.get("audio_file", "sample.wav"), suffix=".wav")
        audio = folder / filename
        if not audio_exists(audio):
            raise ValueError("Voice preview cache is incomplete; remove this preview directory and retry: " + str(folder))
        try:
            checksum = audio_hash(audio)
        except StoredAudioError:
            checksum = None  # A damaged stored FLAC fails like a changed WAV.
        if (record.get("identity") != identity
                or record.get("audio_sha256") != checksum
                or _wave_info(audio, 44100) != info):
            raise ValueError("Voice preview cache failed integrity checks; remove this preview directory and retry: " + str(folder))
        return audio.resolve()

    def _from_earlier(self, folder, identity, info):
        """This preview copied from an earlier book's cache when one passes the integrity checks, else None."""
        for directory in self.earlier_dirs:
            candidate = directory / folder.name
            if directory.is_symlink() or candidate.is_symlink() or not candidate.is_dir():
                continue
            try:
                self._cached(candidate, identity, info)
            except (ValueError, OSError):
                continue  # damaged or from other settings: made here instead
            with tempfile.TemporaryDirectory(prefix=".preview-", dir=self.cache_dir) as temporary:
                staged = Path(temporary) / "ready"
                shutil.copytree(candidate, staged, symlinks=True)
                try:
                    os.rename(staged, folder)
                except OSError:
                    if not folder.exists():
                        raise
            return self._cached(folder, identity, info)
        return None

    def prepare(self, path):
        """Return a ready preview, without loading models or altering a voice."""
        source = Path(path).resolve()
        info = _wave_info(source, 44100)
        identity = {"source_sha256": audio_hash(source), "settings": self.settings}
        # Book path validation protects the work root. Reject symlinks in the
        # preview directory and its work parent, while allowing OS aliases such
        # as macOS /var -> /private/var higher up the absolute path.
        for directory in (self.cache_dir, self.cache_dir.parent):
            if directory.is_symlink():
                raise ValueError("Voice preview cache directories must not be symlinks")
        folder = self.cache_dir / digest(identity)
        if folder.exists() or folder.is_symlink():
            return self._cached(folder, identity, info)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        copied = self._from_earlier(folder, identity, info)
        if copied is not None:
            return copied
        with tempfile.TemporaryDirectory(prefix=".preview-", dir=self.cache_dir) as temporary:
            # A single atomic directory publication prevents interrupted processing
            # from exposing a partial WAV or a mismatched measurement report.
            staged = Path(temporary) / "ready"
            staged.mkdir()
            audio = staged / descriptive_audio_filename("loudness-sample", source.stem, suffix=".wav")
            rate = self.settings["sample_rate"]
            measured = self._run(source, measuring_filter(self._filter()), None)
            result = self._run(source, linear_filter(self._filter(), measured, rate), audio)
            if _wave_info(audio, rate) != info:
                raise ValueError("Voice sample normalization changed the audio length")
            if audio_hash(source) != identity["source_sha256"]:
                raise ValueError("Voice sample changed while preparing its preview")
            check_targets("Voice sample", measured, result, self.settings)
            write_json(staged / "normalization.json", {
                "identity": identity, "audio_file": audio.name, "audio_sha256": file_hash(audio), **info,
                "input_lufs": measured["r128"]["i"],
                "output_lufs": result["r128"]["i"],
                "input_true_peak_db": float(measured["input_tp"]),
                "output_true_peak_db": float(result["output_tp"]),
                "normalization_type": result.get("normalization_type"),
            })
            store_quietly(audio)
            try:
                os.rename(staged, folder)
            except OSError:
                # Another process may have prepared this exact content meanwhile.
                if not folder.exists():
                    raise
                return self._cached(folder, identity, info)
        return self._cached(folder, identity, info)


def missed_targets(what, measured, result, settings):
    """Name the measured and target values when normalization misses them."""
    return (f"{what} normalization could not meet the loudness/peak targets: measured "
            f"{measured['r128']['i']:.1f} LUFS, {float(measured['input_tp']):.1f} dBTP in; "
            f"{result['r128']['i']:.1f} LUFS, {float(result['output_tp']):.1f} dBTP out "
            f"({result.get('normalization_type')}); target {settings['target_lufs']:.1f} LUFS ±1, "
            f"at most {settings['true_peak_db']:.1f} dBTP")
