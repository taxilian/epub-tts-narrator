"""Explicit TOML configuration; no environment-variable settings."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re
import tomllib
from urllib.parse import urlsplit

from epub_tts_narrator.config_warnings import known_settings
from epub_tts_narrator.jev import DEFAULTS as JEV_DEFAULTS, validate_settings as validate_jev_settings
from .drama3_models import DEFAULT_DRAMA3_MODEL, get_drama3_model
from .local_designers import SPECS as LOCAL_DESIGNERS, check_settings as check_local_designer, resolve_paths
from .censorship import DEFAULT_POLICY as CENSORSHIP_DEFAULTS, validate_policy as validate_censorship
from .render_pipeline_config import PIPELINE_RENDER_POOL_DEFAULTS, validate_pipeline_settings


# Shared Drama 3 sampling defaults: Fish's own evaluation and runtime defaults
# (fish_omni/generate.py generate_drama3: temperature 0.7, top_p 0.7, top_k 30).
# config.py owns the user-facing values; pool.py and fish_http.py derive their
# request profiles from this constant.
SAMPLING_DEFAULTS = {
    "experts": "q8", "temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048,
}


# Canonical render contract: defaults, value kinds and bounds, plus scope
# flags. load_config enforces the kinds and ranges below;
# chapter_cache.chapter_settings and chapter_protocol.validate_render_settings
# derive their defaults, limits and the SAFE_RENDER_KEYS wire whitelist from
# this table. Key order preserves each validator's error precedence.
RENDER_CONTRACT = {
    "max_chunk_chars": {"default": 320, "kind": "int", "range": (40, 1000), "remote_safe": True},
    "max_attempts": {"default": 3, "kind": "int", "range": (1, 10), "remote_safe": True},
    "max_paragraph_chars": {"default": 1000, "kind": "int", "range": (320, 1500), "remote_safe": True},
    "seed": {"default": 1729, "kind": "int", "range": (0, 2**32 - 1), "remote_safe": True},
    "sample_rate": {"default": 44100, "kind": "int", "range": (44100, 44100),
                    "chapter": True, "remote_safe": True},
    "allow_review": {"default": False, "kind": "bool"},
    "require_cover": {"default": True, "kind": "bool"},
    "paragraph_synthesis": {"default": True, "kind": "bool", "remote_safe": True},
    "performance_mode": {"default": "legacy", "kind": "enum", "choices": ("legacy", "expressive"),
                         "remote_safe": True},
    "paragraph_pause_ms": {"default": 700, "kind": "int", "range": (0, 5000),
                           "chapter": True, "checked": True, "remote_safe": True},
    "blank_pause_ms": {"default": 1200, "kind": "int", "range": (0, 5000),
                       "chapter": True, "checked": True, "remote_safe": True},
    "bracket_pause_ms": {"default": 200, "kind": "int", "range": (0, 5000),
                         "chapter": True, "checked": True, "remote_safe": True},
    "sentence_pause_ms": {"default": 500, "kind": "int", "range": (0, 5000),
                          "chapter": True, "checked": True, "remote_safe": True},
    "clause_pause_ms": {"default": 250, "kind": "int", "range": (0, 5000),
                        "chapter": True, "checked": True, "remote_safe": True},
    "normalize_loudness": {"default": True, "kind": "bool",
                           "chapter": True, "checked": True, "remote_safe": True},
    "normalize_pauses": {"default": True, "kind": "bool",
                         "chapter": True, "checked": True, "remote_safe": True},
    "normalize_take_pauses": {"default": True, "kind": "bool",
                              "chapter": True, "checked": True, "remote_safe": True},
    # Bring each take toward the chapter's speech level, keeping contrast
    # within this many dB and directed soft/loud lines (take_levels).
    "level_takes": {"default": True, "kind": "bool", "chapter": True, "checked": True, "remote_safe": True},
    "take_level_tolerance_db": {"default": 3.0, "kind": "float", "range": (0, 12),
                                "chapter": True, "checked": True, "remote_safe": True},
    "keep_intermediate_audio": {"default": False, "kind": "bool"},
    # Local only: a remote chapter service applies its own configuration.
    "history_reuse": {"default": "tolerant", "kind": "enum", "choices": ("tolerant", "strict")},
    "target_lufs": {"default": -20.0, "kind": "float", "range": (-40, -10),
                    "chapter": True, "checked": True, "remote_safe": True},
    "true_peak_db": {"default": -1.5, "kind": "float", "range": (-9, 0),
                     "chapter": True, "checked": True, "remote_safe": True},
    "aac_bitrate": {"default": "128k", "kind": "bitrate", "chapter": True, "remote_safe": True},
    "mp3_bitrate": {"default": "128k", "kind": "bitrate", "chapter": True, "remote_safe": True},
    "chapter_format": {"default": "m4a", "kind": "enum", "choices": ("m4a", "mp3"),
                       "chapter": True, "checked": True, "remote_safe": True},
    "ffmpeg": {"default": "ffmpeg", "kind": "text", "chapter": True},
    "ffprobe": {"default": "ffprobe", "kind": "text", "chapter": True},
    # The spoken ending after the last chapter (spoken_ending.py): local and
    # worker-pool renders only, so none of these reach a chapter service.
    "ending": {"default": True, "kind": "bool"},
    "ending_title": {"default": "End Credits", "kind": "phrase"},
    "ending_text": {"default": "This has been {title} by {authors}. Thank you for listening!",
                    "kind": "phrase"},
    "ending_text_without_authors": {"default": "This has been {title}. Thank you for listening!",
                                    "kind": "phrase"},
    # The spoken opening before the first chapter, alike.
    "opening": {"default": True, "kind": "bool"},
    "opening_title": {"default": "Opening Credits", "kind": "phrase"},
    "opening_text": {"default": "You are listening to {title}, by {authors}.", "kind": "phrase"},
    "opening_text_without_authors": {"default": "You are listening to {title}.", "kind": "phrase"},
}


def default_multi_speaker(protocol):
    """Wire default for worker multi_speaker: SGLang serves one reference voice."""
    return protocol != "fish_sglang_drama3"


# Single source of the default serve port (config template, serve CLI, auto-serve fallback).
DEFAULT_SERVE_PORT = 8080

DEFAULTS = {
    "censorship": deepcopy(CENSORSHIP_DEFAULTS),
    "engine": {
        "type": "drama3_mlx", "model": DEFAULT_DRAMA3_MODEL, "checkpoint": None,
        "cache_model_alias": None, "options": {},
        **SAMPLING_DEFAULTS,
    },
    "verification": {
        "type": "mlx_whisper", "model": None, "language": "en",
        "reference_model": None,
        "phonetic_fallback": "analysis",
        # Who judges a nonexact transcript that passed the coverage check (renderer/transcript_judge.py).
        "text_judge": "analysis",
        "recurring_resolution": "analysis", "recurrence_threshold": 3,
        "heard_variants": "learn",
        # Local phoneme recognizer that checks person-chosen pronunciations by
        # sound (renderer/name_phonemes.py); unset, the check does not run.
        "name_phoneme_model": None,
        "max_resolution_attempts": 12, "max_resolution_rounds": 2,
        "device": "cpu", "compute_type": "int8", "cpu_threads": 4,
    },
    "voice_design": {
        "type": "auto", "checkpoint": None, "language": "English",
        "temperature": 0.7, "max_tokens": 2048, "options": {},
    },
    "gemini": {
        "api_key": None, "model": "gemini-3.8-flash-tts",
        "language_code": "en-US", "timeout_seconds": 180.0,
    },
    "elevenlabs": {
        "api_key": None, "model": "eleven_ttv_v4", "timeout_seconds": 180.0,
        "guidance_scale": 5.0, "loudness": 0.0,
    },
    # The two models that can make a changed voice's clips (zonos_voice.py), each with its own Python
    # environment; cast says so when one is not there. scripts/setup_zonos3_mini.py makes the first's folder.
    "zonos3_mini": {"directory": "models/zonos3-mini"},
    "zonos3_small": {"directory": "models/zonos3-small-nvfp4", "environment": "models/zonos3-small-env"},
    # Voice designers that run on this Mac (local_designers.py), each in its own section.
    **{name: spec.settings for name, spec in LOCAL_DESIGNERS.items()},
    "jev": deepcopy(JEV_DEFAULTS),
    # Character speech (dialogue, thought, letter segments) may use its own
    # Drama 3 sampling; unset values use the [engine] ones (role_sampling.py).
    "dialogue_sampling": {"temperature": None, "top_p": None},
    # Narration draws each main token with the open rule (main_token.py);
    # recorded per take, never part of a request's identity.
    "narration_sampling": {"open_main_token": True},
    "huggingface": {"api_key": ""},
    "render_pool": {
        "workers": [],
        "max_inflight": 0,
        "model_revision": get_drama3_model(DEFAULT_DRAMA3_MODEL).revision,
        **PIPELINE_RENDER_POOL_DEFAULTS,
    },
    "server": {
        # Bind-everything default for explicit `serve` (an api_key is then
        # required); auto-serve always spawns and probes loopback instead.
        "host": "0.0.0.0", "port": DEFAULT_SERVE_PORT, "api_key": "",
        "max_request_bytes": 100 * 1024 * 1024,
        "max_pending_requests": 4, "request_timeout_seconds": 300.0,
        # Requests decoded together per step by a batching engine (serve only).
        "batch_rows": 1,
        # serve exits after this many idle seconds (0 = keep running until
        # interrupted); small jobs may start serve themselves (auto_serve).
        "idle_timeout_seconds": 0.0,
        # A model is loaded when it is first asked for and unloaded once unused this
        # long, while serve goes on running (0 = kept until another model is asked for).
        "model_idle_seconds": 60.0,
        "auto_start": True,
    },
    "remote_chapters": {
        "url": "", "api_key": "", "timeout_seconds": 60.0,
        "poll_seconds": 2.0, "websocket": True,
    },
    "chapter_server": {
        "data_dir": "./chapter-server-data", "host": "127.0.0.1", "port": 8081,
        "api_key": "", "idle_timeout_seconds": 600.0, "assembly_workers": 2,
        "max_pending_jobs": 256, "max_request_bytes": 100 * 1024 * 1024,
        "request_timeout_seconds": 60.0, "idle_action": "none",
        "persistent_data": False, "runpod_pod_id": "", "runpod_api_key": "",
    },
    # The web interface (``audiobook-render web``, WEB_DESIGN.md): loopback only. ``library``
    # lists book roots and ``state_dir`` its own state (it holds book text), both relative to
    # the config file.
    "web": {"port": 8765, "library": ["runs"], "state_dir": ".web-state", "idle_render_minutes": 10},
    "chapter_storage": {
        "bucket": "", "endpoint_url": "", "region": "", "access_key_id": "",
        "secret_access_key": "", "prefix": "epub-tts-narrator",
        "download_expiry_seconds": 3600,
    },
    # ``shared_directory``: the shared voices, copied out of one book for any other to use
    # (shared_voices.py), relative to the config file and outside every book.
    "voices": {
        "directory": None, "series_id": None, "shared_directory": "shared-voices",
        "reference_text": (
            "The morning light fell across the quiet room. "
            "I opened the door and listened to the wind in the trees. "
            "There was still time to decide what to do next."
        ),
    },
    "casting": {
        "player": ["/usr/bin/afplay"], "normalize_samples": True,
        "sample_loudness_lufs": -20.0, "sample_true_peak_db": -1.5,
        "gemini_concurrency": 4, "elevenlabs_concurrency": 4, "reference_clips": 3, "assign_accents": True,
    },
    "render": {
        "work_dir": None, "output_dir": None, "chapter_numbers": [], "epub": None,
        "performance_plan": None,
        **{key: spec["default"] for key, spec in RENDER_CONTRACT.items()},
    },
    # Close transcripts (accent and name mishearings) are accepted by default.
    "quality": {"max_close_mismatch_fraction": 0.25},
}


def _credential(value, label):
    if not isinstance(value, str) or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{label} must be a string without whitespace or control characters")


def _http_url(value, label, *, optional=False):
    if optional and value == "":
        return
    try:
        parsed = urlsplit(value) if isinstance(value, str) else None
        valid = (parsed is not None and parsed.scheme in {"http", "https"}
                 and bool(parsed.hostname) and not parsed.username and not parsed.password
                 and not parsed.query and not parsed.fragment
                 and not any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value))
        if parsed is not None:
            parsed.port
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{label} must be an HTTP(S) URL without credentials, query or fragment")


def validate_chapter_settings(config):
    """Validate chapter jobs without reading environment settings or model files."""
    remote, server, storage = (config[key] for key in
                               ("remote_chapters", "chapter_server", "chapter_storage"))
    _http_url(remote["url"], "remote_chapters.url", optional=True)
    _credential(remote["api_key"], "remote_chapters.api_key")
    if type(remote["websocket"]) is not bool:
        raise ValueError("remote_chapters.websocket must be boolean")
    for table, key, low, high in (
        ("remote_chapters", "timeout_seconds", 1, 3600),
        ("remote_chapters", "poll_seconds", 0.1, 60),
        ("chapter_server", "request_timeout_seconds", 1, 3600),
        ("chapter_server", "idle_timeout_seconds", 1, 86400),
    ):
        value = config[table][key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{table}.{key} must be from {low} through {high}")
    for key, low, high in (("port", 1, 65535), ("assembly_workers", 1, 16),
                          ("max_pending_jobs", 1, 10000),
                          ("max_request_bytes", 1024, 512 * 1024 * 1024)):
        if type(server[key]) is not int or not low <= server[key] <= high:
            raise ValueError(f"chapter_server.{key} must be an integer from {low} through {high}")
    for key in ("data_dir", "host"):
        if (not isinstance(server[key], str) or not server[key].strip()
                or any(ord(char) < 32 or ord(char) == 127 for char in server[key])):
            raise ValueError(f"chapter_server.{key} must be a nonempty string without control characters")
    if any(char.isspace() for char in server["host"]):
        raise ValueError("chapter_server.host must be a hostname or IP address")
    for key in ("api_key", "runpod_api_key", "runpod_pod_id"):
        _credential(server[key], f"chapter_server.{key}")
    if server["idle_action"] not in ("none", "runpod_stop"):
        raise ValueError("chapter_server.idle_action must be none or runpod_stop")
    if type(server["persistent_data"]) is not bool:
        raise ValueError("chapter_server.persistent_data must be boolean")
    _http_url(storage["endpoint_url"], "chapter_storage.endpoint_url", optional=True)
    for key in ("bucket", "region", "access_key_id", "secret_access_key", "prefix"):
        _credential(storage[key], f"chapter_storage.{key}")
    if (type(storage["download_expiry_seconds"]) is not int
            or not 60 <= storage["download_expiry_seconds"] <= 604800):
        raise ValueError("chapter_storage.download_expiry_seconds must be from 60 through 604800")
    if server["idle_action"] == "runpod_stop" and not (
            server["persistent_data"] and storage["bucket"]
            and server["runpod_pod_id"] and server["runpod_api_key"]):
        raise ValueError("Runpod idle shutdown requires persistent_data, a chapter_storage.bucket, "
                         "runpod_pod_id and runpod_api_key")


# Work a render_pool fish_http worker may take: generation and/or speech recognition.
WORKER_ROLES = ("tts", "recognition")


def without_local_renderer(config):
    """``render --no-local``: the render starts with its local worker turned off; this Mac loads no TTS engine.

    The local worker stays in the pool, switched off from the start (named in
    the run-only ``config["_start_off"]``; the file is unchanged): no take
    goes to it, its server is not started and its model is not loaded until a
    person turns it on (the run shell's ``o``). Recognition and verification
    still run where they are configured. A configured chapter service
    (``[remote_chapters].url``) is already remote and is left as it is.
    """
    if (config.get("remote_chapters") or {}).get("url"):
        return config
    workers = config["render_pool"]["workers"]
    if not any(worker["type"] != "local" and "tts" in worker.get("roles", ["tts"]) for worker in workers):
        raise ValueError("--no-local needs a remote TTS worker: add a [[render_pool.workers]] entry with "
                         "type = \"fish_http\" (or use --remote for the chapter service)")
    config["_start_off"] = [worker["name"] for worker in workers if worker["type"] == "local"]
    validate_distributed_settings(config)
    return config


def starts_off(config, worker):
    """Whether this run starts ``worker`` (a ``[render_pool].workers`` entry) turned off (``--no-local``)."""
    return worker.get("name") in (config.get("_start_off") or ())


def validate_distributed_settings(config):
    """Validate file-only worker/server settings without importing model packages."""
    pool = config["render_pool"]
    max_inflight = pool.get("max_inflight", 0)
    if type(max_inflight) is not int or not 0 <= max_inflight <= 256:
        raise ValueError("render_pool.max_inflight must be 0 (automatic) or an integer from 1 through 256")
    selected_model = config["engine"].get("model", DEFAULT_DRAMA3_MODEL)
    if not isinstance(pool["model_revision"], str) or not pool["model_revision"].strip():
        raise ValueError("render_pool.model_revision must be a nonempty string")
    workers = pool["workers"]
    if not isinstance(workers, list) or len(workers) > 16:
        raise ValueError("render_pool.workers must be an array of at most 16 worker tables")
    names, normalized = set(), []
    for index, supplied in enumerate(workers, 1):
        label = f"render_pool.workers[{index}]"
        if not isinstance(supplied, dict):
            raise ValueError(f"{label} must be a table")
        name, kind = supplied.get("name"), supplied.get("type")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
            raise ValueError(f"{label}.name must be a short name containing letters, numbers, dots, dashes or underscores")
        if name in names:
            raise ValueError("Renderer worker names must be unique")
        names.add(name)
        if not isinstance(kind, str) or kind not in {"local", "fish_http"}:
            raise ValueError(f"{label}.type must be local or fish_http")
        allowed = {"name", "type", "concurrency"}
        if kind == "fish_http":
            allowed |= {"url", "api_key", "model", "timeout_seconds", "multi_speaker", "protocol",
                        "roles", "recognition_concurrency"}
        supplied = known_settings(supplied, allowed, section=label)
        worker = {"concurrency": 1, **supplied}
        concurrency = worker["concurrency"]
        if type(concurrency) is not int or not 1 <= concurrency <= 16:
            raise ValueError(f"{label}.concurrency must be an integer from 1 to 16")
        if kind == "fish_http":
            # The controlling machine always recognizes; a serve worker adds
            # recognition slots only when its roles say so.
            roles = worker.setdefault("roles", ["tts"])
            if (not isinstance(roles, list) or not roles or len(set(map(str, roles))) != len(roles)
                    or not all(isinstance(role, str) and role in WORKER_ROLES for role in roles)):
                raise ValueError(f"{label}.roles must be a nonempty list of distinct roles: tts, recognition")
            worker["roles"] = [role for role in WORKER_ROLES if role in roles]
            recognition = worker.setdefault("recognition_concurrency", 1)
            if type(recognition) is not int or not 1 <= recognition <= 8:
                raise ValueError(f"{label}.recognition_concurrency must be an integer from 1 to 8")
            if "recognition" in roles and worker.get("protocol", "fish_inline") != "fish_inline":
                raise ValueError(f"{label}: recognition requires an audiobook-render serve worker (protocol fish_inline)")
        if kind == "local":
            if any(item["type"] == "local" for item in normalized):
                raise ValueError("Use at most one local renderer")
            # A local Drama 3 MLX renderer with concurrency above 1 decodes
            # that many passages together (batched decoding, mlx_drama3_batch).
            if concurrency != 1 and config["engine"].get("type", "drama3_mlx") != "drama3_mlx":
                raise ValueError(f"{label}.concurrency above 1 needs engine.type = 'drama3_mlx' (batched decoding)")
        else:
            default_model = "drama-3" if selected_model == DEFAULT_DRAMA3_MODEL else selected_model
            worker = {"api_key": "", "model": default_model, "timeout_seconds": 300.0,
                      "multi_speaker": default_multi_speaker(worker.get("protocol")),
                      "protocol": "fish_inline", **worker}
            if (not isinstance(worker["protocol"], str)
                    or worker["protocol"] not in {"fish_inline", "fish_native_drama3", "fish_sglang_drama3"}):
                raise ValueError(f"{label}.protocol must be fish_inline, fish_native_drama3 or fish_sglang_drama3")
            if worker["protocol"] == "fish_native_drama3" and concurrency != 1:
                raise ValueError(f"{label}: fish_native_drama3 requires concurrency = 1")
            if worker["protocol"] == "fish_sglang_drama3" and worker["multi_speaker"]:
                raise ValueError(f"{label}: fish_sglang_drama3 requires multi_speaker = false")
            _credential(worker["api_key"], f"{label}.api_key")
            url = worker.get("url")
            try:
                parsed = urlsplit(url) if isinstance(url, str) else None
                valid = (parsed is not None and parsed.scheme in {"http", "https"}
                         and bool(parsed.hostname) and not parsed.username and not parsed.password
                         and not parsed.query and not parsed.fragment and bool(parsed.path.strip("/"))
                         and not any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url))
                if parsed is not None:
                    parsed.port  # Validate malformed/out-of-range ports without exposing the URL.
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"{label}.url must be a full HTTP(S) TTS URL without credentials, query or fragment")
            compatible_models = ({"drama-3", DEFAULT_DRAMA3_MODEL}
                                 if selected_model == DEFAULT_DRAMA3_MODEL else {selected_model})
            if not isinstance(worker["model"], str) or worker["model"] not in compatible_models:
                raise ValueError(f"{label}.model must match the selected engine.model")
            timeout = worker["timeout_seconds"]
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 1 <= timeout <= 3600:
                raise ValueError(f"{label}.timeout_seconds must be from 1 through 3600")
            if type(worker["multi_speaker"]) is not bool:
                raise ValueError(f"{label}.multi_speaker must be boolean")
        normalized.append(worker)
    if normalized and not any("tts" in worker.get("roles", ["tts"]) for worker in normalized):
        raise ValueError("render_pool.workers needs at least one TTS worker (a local worker or roles including tts)")
    capacity = sum(worker["concurrency"] for worker in normalized if "tts" in worker.get("roles", ["tts"]))
    if capacity > 32:
        raise ValueError("Renderer worker concurrency must total at most 32")
    if max_inflight and max_inflight < capacity:
        raise ValueError("render_pool.max_inflight must be at least the total worker concurrency")
    validate_pipeline_settings(pool, capacity)
    if normalized and config["engine"]["type"] != "drama3_mlx":
        raise ValueError("The render pool currently requires engine.type = drama3_mlx")
    if normalized:
        # Remote-only workers do not instantiate the local adapter, so validate
        # its shared sampling contract here before any generation/API calls.
        engine = config["engine"]
        for key, maximum in (("temperature", 2), ("top_p", 1)):
            value = engine[key]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f"engine.{key} must be positive and at most {maximum} for the render pool")
        for key, maximum in (("top_k", 1000), ("max_new_tokens", 2048)):
            if type(engine[key]) is not int or not 1 <= engine[key] <= maximum:
                raise ValueError(f"engine.{key} must be an integer from 1 through {maximum} for the render pool")
        if not isinstance(engine["experts"], str) or engine["experts"] not in {"q8", "q4", "fp8", "bf16"}:
            raise ValueError("engine.experts must be q8, q4, fp8, or bf16")
        if engine["options"]:
            raise ValueError("Drama 3 settings belong directly in the engine table")
        if any(worker.get("protocol") == "fish_native_drama3" for worker in normalized):
            if engine["top_k"] != 30:
                raise ValueError("engine.top_k must be 30 for fish_native_drama3; the native server fixes this value")
            for key in ("temperature", "top_p"):
                if not 0.1 <= engine[key] <= 1:
                    raise ValueError(f"engine.{key} must be from 0.1 through 1 for fish_native_drama3")
        if any(worker.get("protocol") == "fish_sglang_drama3" for worker in normalized):
            if engine["top_k"] != 30:
                raise ValueError("engine.top_k must be 30 for fish_sglang_drama3 residual codebooks; main tokens use the stock uncapped profile")
    pool["workers"] = normalized
    server = config["server"]
    if (not isinstance(server["host"], str) or not server["host"].strip()
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in server["host"])):
        raise ValueError("server.host must be a hostname or IP address")
    _credential(server["api_key"], "server.api_key")
    for key, low, high in (("port", 1, 65535), ("max_request_bytes", 1024, 512 * 1024 * 1024),
                           ("max_pending_requests", 1, 32), ("batch_rows", 1, 32)):
        if type(server[key]) is not int or not low <= server[key] <= high:
            raise ValueError(f"server.{key} must be an integer from {low} through {high}")
    timeout = server["request_timeout_seconds"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 1 <= timeout <= 3600:
        raise ValueError("server.request_timeout_seconds must be from 1 through 3600")
    idle = server["idle_timeout_seconds"]
    if type(idle) not in (int, float) or not math.isfinite(idle) or not (idle == 0 or 1 <= idle <= 86400):
        raise ValueError("server.idle_timeout_seconds must be 0 (disabled) or from 1 through 86400")
    idle = server["model_idle_seconds"]
    if type(idle) not in (int, float) or not math.isfinite(idle) or not (idle == 0 or 1 <= idle <= 86400):
        raise ValueError("server.model_idle_seconds must be 0 (keep the model) or from 1 through 86400")
    if type(server["auto_start"]) is not bool:
        raise ValueError("server.auto_start must be boolean")


def load_config(path=None, *, require_verifier=True, require_engine=True):
    from .quality import QUALITY_DEFAULTS, validate_policy
    from epub_tts_narrator.config import (
        DEFAULTS as ANALYZER_DEFAULTS, resolve_config_path, validate_huggingface_settings,
    )
    path = resolve_config_path(path).resolve()
    try:
        with path.open("rb") as stream:
            supplied = tomllib.load(stream)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        raise ValueError("Invalid TOML configuration.") from None
    result = deepcopy(DEFAULTS)
    for section, values in supplied.items():
        if section == "voices" and isinstance(values, dict) and "aliases" in values:
            raise ValueError("voices.aliases is book-specific and cannot be in global configuration; "
                             "use audiobook-render voice-aliases BOOK --set SOURCE TARGET")
        if section in ANALYZER_DEFAULTS and section not in DEFAULTS:
            if not isinstance(values, dict):
                raise ValueError("Invalid analyzer configuration section; expected a table")
            known = known_settings(values, ANALYZER_DEFAULTS[section], section=section)
            if section == "provider":
                from epub_tts_narrator.config import _validate
                for key, value in known.items():
                    _validate(section, key, value)
                result[section] = {**ANALYZER_DEFAULTS[section], **known}
            continue
        if section not in result or not isinstance(values, dict):
            raise ValueError("Unknown configuration section or invalid table")
        allowed = QUALITY_DEFAULTS if section == "quality" else result[section]
        result[section].update(known_settings(values, allowed, section=section))
    alias = result["engine"]["cache_model_alias"]
    if alias is not None:
        if (not isinstance(alias, str) or not alias.strip()
                or any(ord(char) < 32 or ord(char) == 127 for char in alias)):
            raise ValueError("engine.cache_model_alias must be a nonempty string without control characters")
        if result["engine"]["type"] != "drama3_mlx":
            raise ValueError("engine.cache_model_alias requires engine.type = drama3_mlx")
        result["engine"]["cache_model_alias"] = alias.strip()
    if result["engine"]["type"] == "drama3_mlx":
        selected = get_drama3_model(result["engine"]["model"])
        if "model_revision" not in supplied.get("render_pool", {}):
            result["render_pool"]["model_revision"] = selected.revision
    # Preserve explicit legacy shared-library configurations. New configurations
    # leave book locations unset until the input bundle is known.
    if result["voices"]["series_id"] is not None:
        for section, key, default in (("voices", "directory", "./voices"),
                                      ("render", "work_dir", "./render-work"),
                                      ("render", "output_dir", "./audiobook")):
            if result[section][key] is None:
                result[section][key] = default
    result["quality"] = validate_policy(result["quality"])
    result["censorship"] = validate_censorship(result["censorship"])
    result["jev"] = validate_jev_settings(result["jev"])
    from .role_sampling import validate as validate_dialogue_sampling
    validate_dialogue_sampling(result["dialogue_sampling"], result["engine"]["type"])
    if type(result["narration_sampling"]["open_main_token"]) is not bool:
        raise ValueError("narration_sampling.open_main_token must be true or false")
    if (not isinstance(result["verification"]["phonetic_fallback"], str)
            or result["verification"]["phonetic_fallback"] not in {"analysis", "off"}):
        raise ValueError("verification.phonetic_fallback must be analysis or off")
    if (not isinstance(result["verification"]["text_judge"], str)
            or result["verification"]["text_judge"] not in {"analysis", "jev", "off"}):
        raise ValueError("verification.text_judge must be analysis, jev or off")
    verification = result["verification"]
    if (not isinstance(verification["recurring_resolution"], str)
            or verification["recurring_resolution"] not in {"analysis", "off"}):
        raise ValueError("verification.recurring_resolution must be analysis or off")
    if not isinstance(verification["heard_variants"], str) or verification["heard_variants"] not in {"learn", "off"}:
        raise ValueError("verification.heard_variants must be learn or off")
    if verification["name_phoneme_model"] is not None and not isinstance(verification["name_phoneme_model"], str):
        raise ValueError("verification.name_phoneme_model must be a model directory path")
    for key, low, high in (("recurrence_threshold", 2, 10),
                          ("max_resolution_attempts", 3, 30),
                          ("max_resolution_rounds", 1, 5)):
        value = verification[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"verification.{key} must be an integer from {low} through {high}")
    if verification["max_resolution_attempts"] < verification["recurrence_threshold"]:
        raise ValueError("verification.max_resolution_attempts must be at least recurrence_threshold")
    result["huggingface"] = validate_huggingface_settings(result["huggingface"])
    validate_distributed_settings(result)
    validate_chapter_settings(result)
    remote_chapters = bool(result["remote_chapters"]["url"])
    for section, keys in {
        "engine": ("type", "experts"),
        "verification": ("type", "model", "language"),
        "voice_design": ("type", "language"),
        "gemini": ("model", "language_code"),
        "elevenlabs": ("model",),
        "voices": ("reference_text",),
        "render": ("chapter_format", "ffmpeg", "ffprobe"),
        "zonos3_mini": ("directory",), "zonos3_small": ("directory", "environment"),
    }.items():
        for key in keys:
            value = result[section][key]
            if (section == "verification" and key == "model" and value is None
                    and (not require_verifier or remote_chapters)):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{section}.{key} must be a nonempty string")
    for section, key in (("voices", "directory"), ("voices", "series_id"), ("voices", "shared_directory"),
                         ("render", "work_dir"), ("render", "output_dir")):
        value = result[section][key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{section}.{key} must be a nonempty string when configured")
    render = result["render"]
    for key, spec in RENDER_CONTRACT.items():
        if spec["kind"] != "int":
            continue
        low, high = spec["range"]
        value = render[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid render.{key}")
    for key, spec in RENDER_CONTRACT.items():
        if spec["kind"] != "bool":
            continue
        if type(render[key]) is not bool:
            raise ValueError(f"render.{key} must be boolean")
    for key, spec in RENDER_CONTRACT.items():
        if spec["kind"] != "float":
            continue
        low, high = spec["range"]
        value = render[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not low <= value <= high):
            raise ValueError(f"render.{key} must be a finite number from {low} to {high}")
    for key, spec in RENDER_CONTRACT.items():
        if spec["kind"] != "bitrate":
            continue
        if not isinstance(render[key], str) or not re.fullmatch(r"[1-9][0-9]{0,2}k", render[key]):
            raise ValueError(f"render.{key} must be a positive bitrate such as 128k")
    numbers = render["chapter_numbers"]
    if not isinstance(numbers, list) or any(type(n) is not int or n < 1 for n in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("render.chapter_numbers must contain distinct positive integers")
    if render["chapter_format"] not in RENDER_CONTRACT["chapter_format"]["choices"]:
        raise ValueError("render.chapter_format must be m4a or mp3")
    if render["performance_mode"] not in {"legacy", "expressive"}:
        raise ValueError("render.performance_mode must be legacy or expressive")
    if render["history_reuse"] not in RENDER_CONTRACT["history_reuse"]["choices"]:
        raise ValueError("render.history_reuse must be tolerant or strict")
    from .spoken_ending import validate_settings as validate_ending
    validate_ending(render)
    if result["verification"]["type"] not in {"mlx_whisper", "faster_whisper"}:
        raise ValueError("Unsupported verifier type")
    verification = result["verification"]
    if verification["device"] not in {"cpu", "cuda"}:
        raise ValueError("verification.device must be cpu or cuda")
    if verification["compute_type"] not in {"default", "auto", "int8", "int8_float16", "int8_float32", "float16", "float32", "bfloat16", "int8_bfloat16"}:
        raise ValueError("Unsupported verification.compute_type")
    if type(verification["cpu_threads"]) is not int or not 1 <= verification["cpu_threads"] <= 128:
        raise ValueError("verification.cpu_threads must be an integer from 1 through 128")
    reference_model = result["verification"]["reference_model"]
    if reference_model is not None and (
            not isinstance(reference_model, str) or not reference_model.strip()):
        raise ValueError("verification.reference_model must be a nonempty local model path")
    if not isinstance(result["engine"]["options"], dict):
        raise ValueError("engine.options must be a table")
    design = result["voice_design"]
    for provider in ("gemini", "elevenlabs"):
        remote = result[provider]
        if remote["api_key"] is not None and (
                not isinstance(remote["api_key"], str)
                or any(ord(char) < 32 or ord(char) == 127 for char in remote["api_key"])):
            raise ValueError(f"{provider}.api_key must be a string without control characters")
        timeout = remote["timeout_seconds"]
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or not 1 <= timeout <= 600):
            raise ValueError(f"{provider}.timeout_seconds must be a finite number from 1 to 600")
    for key, low, high in (("guidance_scale", 0, 100), ("loudness", -1, 1)):
        value = result["elevenlabs"][key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not low <= value <= high):
            raise ValueError(f"elevenlabs.{key} must be a finite number from {low} to {high}")
    from .elevenlabs_voice_design import MODEL_WORDS, MODELS, check_settings
    if result["elevenlabs"]["model"] not in MODELS:
        raise ValueError("elevenlabs.model must be " + MODEL_WORDS)
    problem = check_settings(result["elevenlabs"]["model"], result["elevenlabs"]["guidance_scale"],
                             result["elevenlabs"]["loudness"])
    if problem:
        raise ValueError(problem)
    if not isinstance(design["options"], dict):
        raise ValueError("voice_design.options must be a table")
    if (isinstance(design["temperature"], bool)
            or not isinstance(design["temperature"], (int, float))
            or not 0 < design["temperature"] <= 2):
        raise ValueError("voice_design.temperature must be positive and at most 2")
    if type(design["max_tokens"]) is not int or not 128 <= design["max_tokens"] <= 4096:
        raise ValueError("voice_design.max_tokens must be an integer from 128 through 4096")
    for name in LOCAL_DESIGNERS:
        check_local_designer(name, result[name])
    # Only those a person chose or placed: a default folder nobody uses never refuses a configuration.
    chosen_models = [(name, key) for name, spec in LOCAL_DESIGNERS.items() for key in (part.setting for part in spec.parts)
                     if design["type"] == name or result[name][key] != spec.settings[key]]
    for name in LOCAL_DESIGNERS:
        result[name] = resolve_paths(name, result[name], path.parent)
    if design["type"] == "qwen3_mlx" and not design["checkpoint"]:
        raise ValueError("voice_design.checkpoint is required for Qwen3 voice design")
    player = result["casting"]["player"]
    if (not isinstance(player, list) or not player or
            any(not isinstance(item, str) or not item.strip() or "\0" in item for item in player)):
        raise ValueError("casting.player must be a nonempty array of executable and argument strings")
    if type(result["casting"]["normalize_samples"]) is not bool:
        raise ValueError("casting.normalize_samples must be boolean")
    for designer in ("gemini", "elevenlabs"):
        concurrency = result["casting"][f"{designer}_concurrency"]
        if type(concurrency) is not int or not 1 <= concurrency <= 8:
            raise ValueError(f"casting.{designer}_concurrency must be an integer from 1 through 8")
    clips = result["casting"]["reference_clips"]
    if type(clips) is not int or not 1 <= clips <= 3:
        raise ValueError("casting.reference_clips must be an integer from 1 through 3")
    if type(result["casting"]["assign_accents"]) is not bool:
        raise ValueError("casting.assign_accents must be boolean")
    for key, low, high in (("sample_loudness_lufs", -40, -10), ("sample_true_peak_db", -9, 0)):
        value = result["casting"][key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"casting.{key} must be a finite number from {low} to {high}")
    workers = result["render_pool"]["workers"]
    needs_local_engine = not remote_chapters and (not workers or any(worker["type"] == "local" for worker in workers))
    if (require_engine and result["engine"]["type"] == "drama3_mlx" and needs_local_engine
            and not result["engine"]["checkpoint"]):
        raise ValueError("engine.checkpoint is required for Drama 3")
    for section, key in (
        ("engine", "checkpoint"), ("verification", "model"), ("verification", "reference_model"),
        ("verification", "name_phoneme_model"), ("voice_design", "checkpoint"), ("zonos3_mini", "directory"),
        ("zonos3_small", "directory"), ("zonos3_small", "environment"),
        ("voices", "directory"),
        ("voices", "shared_directory"), ("render", "work_dir"), ("render", "output_dir"), ("render", "epub"),
        ("render", "performance_plan"), ("chapter_server", "data_dir"),
    ):
        value = result[section][key]
        if value is not None:
            if not isinstance(value, str) or not value:
                raise ValueError(f"Invalid {section}.{key}")
            result[section][key] = str((path.parent / Path(value).expanduser()).resolve())
    model_paths = [Path(result[s][k]) for s, k in
                   (("engine", "checkpoint"), ("verification", "model"),
                    ("verification", "reference_model"), ("voice_design", "checkpoint"))
                   if result[s][k] is not None]
    stores = [Path(result[s][k]) for s, k in
              (("voices", "directory"), ("render", "work_dir"), ("render", "output_dir"),
               ("chapter_server", "data_dir"))
              if result[s][k] is not None]
    protected = model_paths + stores
    if len(set(protected)) != len(protected):
        raise ValueError("Model, voice, work, output, and chapter server data directories must be distinct")
    # Work directories must not contain other writable stores (or vice versa).
    if any(a in b.parents or b in a.parents for i, a in enumerate(stores) for b in stores[i + 1:]):
        raise ValueError("Voice, work, output, and chapter server data directories must not be nested")
    model_paths += [Path(result[name][key]) for name, key in chosen_models]
    if any(a == b or a in b.parents or b in a.parents for a in model_paths for b in stores):
        raise ValueError("Model directories must not overlap voice, work, output, or chapter server data stores")
    return result


#: What a person can choose for one generation (cast ``G``, ``--voice-designer``); "local" is Drama 3 itself.
VOICE_DESIGNERS = ("local", "gemini", "elevenlabs", *LOCAL_DESIGNERS)


def designer_records_several_clips(config):
    """Whether new voices can record several clips: every designer but Drama 3 keeps one voice across scripts."""
    try:
        return resolve_voice_design(config)["type"] != "engine"
    except ValueError:
        return False


def extra_reference_clips(config):
    """Clips beyond the first that a new voice records by default."""
    return (config.get("casting") or {}).get("reference_clips", 3) - 1 if designer_records_several_clips(config) else 0


def resolve_voice_design(config):
    """Prefer configured Gemini for creation; never change the speech engine.

    Auto selection is local configuration inspection, not an API probe. A
    provider error stays an error instead of silently creating a different voice.
    """
    settings = deepcopy(config.get("voice_design", {"type": "auto"}))
    kind = settings.get("type", "auto")
    gemini = {**DEFAULTS["gemini"], **config.get("gemini", {})}
    if kind == "auto":
        key = gemini["api_key"]
        if not isinstance(key, str) or not key.strip():
            return {"type": "engine"}
        return {"type": "gemini", **gemini}
    if kind in {"gemini", "elevenlabs"}:
        # Explicit per-action settings already include credentials. A persisted
        # provider choice instead reads them from its global provider table.
        provider = {**DEFAULTS[kind], **config.get(kind, {})}
        resolved = {"type": kind, **provider,
                    **{key: settings[key] for key in provider if key in settings}}
        if kind == "elevenlabs" and (
                not isinstance(resolved["api_key"], str) or not resolved["api_key"].strip()):
            raise ValueError("ElevenLabs casting requires elevenlabs.api_key in your global TOML configuration")
        return resolved
    if kind in LOCAL_DESIGNERS and "python" not in settings:  # else already resolved
        return {"type": kind, **LOCAL_DESIGNERS[kind].settings, **config.get(kind, {})}
    return settings


def select_voice_designer(config, choice):
    """Apply a cast-only override without changing the saved global settings."""
    result = deepcopy(config)
    if choice is None:
        return result
    if choice == "local":
        result["voice_design"] = {"type": "engine"}
    elif choice in {"gemini", "elevenlabs"}:
        settings = {**DEFAULTS[choice], **result.get(choice, {})}
        key = settings["api_key"]
        if not isinstance(key, str) or not key.strip():
            name = {"gemini": "Gemini", "elevenlabs": "ElevenLabs"}[choice]
            raise ValueError(f"{name} casting requires {choice}.api_key in your global TOML configuration")
        result["voice_design"] = {"type": choice, **settings}
    elif choice in LOCAL_DESIGNERS:
        result["voice_design"] = {"type": choice, **LOCAL_DESIGNERS[choice].settings, **result.get(choice, {})}
    else:
        raise ValueError("Voice designer must be " + ", ".join(VOICE_DESIGNERS[:-1]) + f", or {VOICE_DESIGNERS[-1]}")
    return result
