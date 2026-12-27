"""A bounded rendering endpoint for chapter-history Drama 3 requests (protocol v2).

Clients send the composed request: tagged text, speaker-tagged references and
the chapter's history turns with their codec tokens. The response is one
MessagePack object with the WAV, the generated codes and the history used.

With a ``[verification]`` model configured the server is also a recognition
worker: ``POST /v1/recognize`` transcribes one WAV on its own model thread,
beside synthesis, and ``/health`` reports the recognizers' identity so the
controller can require exactly its own models before using them.

The server owns the speech models of its machine: nothing is loaded before it is
asked for, one is loaded at a time, and it is unloaded once unused for
``server.model_idle_seconds`` or when asked (``model_seat``). Voice designers are
asked for as jobs (``server_models``); those not on this Mac yet are downloaded
in the background (``model_downloads``). On a rented GPU (``fish_speech_cuda``) the
one model is loaded before the first request and kept.
"""

from __future__ import annotations

import base64
import binascii
from copy import deepcopy
from datetime import datetime
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import socket
import tempfile
import threading
import time

from .audio_naming import descriptive_audio_filename
from .chapter_protocol import require_hash
from .config import DEFAULT_SERVE_PORT
from .engines import EngineError, _text, create_engine
from .drama3_models import DEFAULT_DRAMA3_MODEL, get_drama3_model
from .fish_http import (
    MAX_AUDIO_BYTES, MAX_REFERENCES_PER_SPEAKER, PROTOCOL, SPEAKER_TAG, inspect_wav, redact, validate_wire_text,
)
from .local_runtime import LocalRuntime, requires_mlx
from .model_downloads import Downloads
from .model_seat import AskerGone, ModelSeat, SeatClosed, SeatModel
from .recognition_workers import (
    RECOGNITION_CALLS, RECOGNITION_PROTOCOL, build_recognizers, identity_digest, plain_transcript,
    recognition_identity,
)
from .reference_cache import UNKNOWN_REFERENCE_MESSAGE, ReferenceCache
from .server_models import JobRoutes, Models, HEARTBEAT_SECONDS, client_gone


_FINISH_REASONS = {
    "silence": "the take went silent and the silence watch stopped it",
    "length": "the take hit its frame budget without ending",
}
_KNOWN_FAILURES = (
    ("prompt is too long", "the prompt is too long even without chapter history"),
    ("no audio frames", "the take produced no audio frames"),
    ("exactly one audio segment", "the take produced no audio frames"),
    ("implausibly short", "the take's audio is empty or too short"),
    ("non-finite", "the model produced non-finite values"),
    ("Could not encode reference audio", "a reference recording could not be encoded"),
    ("Could not read reference audio", "a reference recording could not be read"),
    ("checksum does not match", "a reference recording does not match its checksum"),
    ("generation failed", "generation failed inside the model"),
    ("invalid generated codec tokens", "the model returned invalid codec tokens"),
    ("metadata for different text", "the model returned a take for different text"),
    ("Could not save generated audio", "the generated audio could not be saved"),
    ("Audio output already exists", "the output file already exists"),
    ("Could not load", "the model could not be loaded"),
)


def failure_summary(exc):
    """``Type: reason`` for a failed request's log line, never quoting its text.

    Logs never contain book passages, and error messages may quote the text
    being spoken (or anything else), so known failures get a fixed
    explanation and anything else only its type and its cause's type. The
    full message still goes to the client, which records it.
    """
    message = str(exc)
    name = type(exc).__name__
    if name == "RequestCancelled":
        return f"{name}: the client went away, so its batched decode was stopped"
    finished = re.search(r"did not finish the text: '([a-z_]+)'", message)
    if finished:
        reason = finished.group(1)
        return f"{name}: {_FINISH_REASONS.get(reason, 'the take did not finish (' + reason + ')')}"
    cause = exc.__cause__ or exc.__context__
    suffix = f" (caused by {type(cause).__name__})" if cause is not None else ""
    for marker, reason in _KNOWN_FAILURES:
        if marker in message:
            return f"{name}: {reason}{suffix}"
    return f"{name}{suffix}: details were returned to the client"


def batch_summary(batch):
    """``; batch: ...`` for a batched take's log line (numbers only), else empty."""
    if not isinstance(batch, dict) or "steps" not in batch:
        return ""
    cached = batch.get("cached_rows", 0)
    return (f"; batch: joined {batch.get('joined_active', 0)} running of {batch.get('rows', '?')} rows "
            f"after {batch.get('waited_seconds', 0):.2f}s, {batch.get('mean_rows', 0):.1f} rows on average "
            f"(peak {batch.get('peak_rows', 0)}) over {batch['steps']} steps, prompt {batch.get('prompt_rows', '?')} rows"
            + (f" ({cached} cached)" if cached else "")
            + f", prefill {batch.get('prefill_seconds', 0):.2f}s")

MAX_BESIDE_QUEUE = 48   # connections handled without a place in the queue: jobs, their recordings, status checks


class RequestError(ValueError):
    pass


def _print_activity(message):
    print(message, flush=True)


def _parse_request(data, content_type, references_cache=None):
    try:
        if content_type == "application/msgpack":
            try:
                import msgpack
            except ImportError as exc:
                raise RequestError("MessagePack support requires installing renderer.requirements.txt") from exc
            body = msgpack.unpackb(data, raw=False, strict_map_key=True)
        elif content_type == "application/json":
            body = json.loads(data)
        else:
            raise RequestError("Use Content-Type application/msgpack or application/json")
    except (ValueError, TypeError, UnicodeError) as exc:
        raise RequestError(f"Invalid request body: {exc}") from exc
    if not isinstance(body, dict):
        raise RequestError("Request body must be an object")
    allowed = {"text", "references", "history", "format", "normalize", "temperature", "top_p", "max_new_tokens",
               "layout", "main_token"}
    unsupported = set(body) - allowed
    if unsupported:
        raise RequestError("Unsupported Fish request option(s): " + ", ".join(sorted(map(str, unsupported))))
    if body.get("format", "wav") != "wav":
        raise RequestError("This server supports format='wav' only")
    if body.get("normalize", False) is not False:
        raise RequestError("This server requires normalize=false to preserve audiobook wording")
    if body.get("layout", "directing") not in {"directing", "streaming"}:
        raise RequestError("layout must be directing or streaming")
    references = body.get("references")
    # Zero references is the deployment smoke probe's unconditioned voice.
    if not isinstance(references, list) or not 0 <= len(references) <= 16:
        raise RequestError("Provide at most 16 inline audio references; remote audio paths are unsupported")
    normalized = []
    for index, reference in enumerate(references):
        if (not isinstance(reference, dict)
                or set(reference) - {"audio", "text", "speaker", "reference_id"}):
            raise RequestError(f"references[{index}] must contain inline audio or a registered "
                               f"reference_id, with text and optional speaker")
        reference_id = reference.get("reference_id")
        if reference_id is not None:
            try:
                require_hash(reference_id, "reference_id")
            except ValueError as exc:
                raise RequestError(f"references[{index}].{exc}") from exc
        audio = reference.get("audio")
        cache_hit = False
        if audio is None:
            if reference_id is None:
                raise RequestError(f"references[{index}].audio must contain inline audio bytes")
            audio = references_cache.load(reference_id) if references_cache else None
            if audio is None:
                raise RequestError(f"references[{index}] {UNKNOWN_REFERENCE_MESSAGE}")
            cache_hit = True
        if content_type == "application/json" and isinstance(audio, str):
            try:
                audio = base64.b64decode(audio, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise RequestError(f"references[{index}].audio must be base64 audio") from exc
        if not isinstance(audio, bytes) or not audio or len(audio) > MAX_AUDIO_BYTES:
            raise RequestError(f"references[{index}].audio must contain inline audio bytes")
        if not cache_hit and reference_id is not None and hashlib.sha256(audio).hexdigest() != reference_id:
            raise RequestError(f"references[{index}].reference_id does not match its inline audio")
        text = reference.get("text")
        if not isinstance(text, str):
            raise RequestError(f"references[{index}].text must be an exact transcript")
        speaker = reference.get("speaker")
        if speaker is not None and (type(speaker) is not int or not 0 <= speaker <= 15):
            raise RequestError("reference speaker must be an integer from 0 through 15")
        match = SPEAKER_TAG.match(text.lstrip())
        if match:
            tagged = text.lstrip()
            tagged_speaker = int(match.group(1))
            if speaker is not None and speaker != tagged_speaker:
                raise RequestError("reference speaker conflicts with its transcript speaker tag")
            speaker = tagged_speaker
            if speaker > 15:
                raise RequestError("reference speaker must be from 0 through 15")
            # Drama 3's speaker token separator is one space, not transcript text.
            text = tagged[match.end():]
            if text.startswith(" "):
                text = text[1:]
        _text(text, f"references[{index}].text")
        entry = {"audio": audio, "text": text, "speaker": speaker}
        if cache_hit:
            # Bytes from the reference cache already passed inspection when
            # they were registered; inline bytes are validated by the caller.
            entry["cache_hit"] = True
        if reference_id is not None:
            entry["reference_id"] = reference_id
        normalized.append(entry)
    speakers = [reference["speaker"] for reference in normalized]
    if len(speakers) > 1 and None in speakers:
        raise RequestError("Multiple references must each have an explicit speaker tag or speaker ID")
    # One voice may be given as several clips: up to MAX_REFERENCES_PER_SPEAKER references with its speaker,
    # each its own [Reference N] block in the prompt, in the order sent.
    if any(speakers.count(speaker) > MAX_REFERENCES_PER_SPEAKER for speaker in set(speakers)):
        raise RequestError(f"A speaker may have at most {MAX_REFERENCES_PER_SPEAKER} references")
    if any(speaker is not None for speaker in speakers):
        text = body.get("text")
        if not isinstance(text, str) or not SPEAKER_TAG.match(text.lstrip()):
            raise RequestError("Text using tagged references must begin with a matching speaker tag")
    speaker_ids = {reference["speaker"] for reference in normalized}
    validate_wire_text(body.get("text"), speaker_ids)
    history = body.get("history", [])
    if not isinstance(history, list) or len(history) > 2:
        raise RequestError("history must list at most two prior turns")
    from .continuity_codes import validate_codes
    turns = []
    for index, turn in enumerate(history):
        if not isinstance(turn, dict) or set(turn) != {"text", "codes"}:
            raise RequestError(f"history[{index}] must contain text and codes")
        if not isinstance(turn["text"], str) or not SPEAKER_TAG.match(turn["text"]):
            raise RequestError(f"history[{index}].text must begin with a speaker tag")
        try:
            validate_wire_text(turn["text"], speaker_ids)
            # Codebook bounds are checked against the loaded model by the engine.
            validate_codes(turn["codes"], 65536)
        except (EngineError, ValueError) as exc:
            raise RequestError(f"history[{index}]: {exc}") from exc
        turns.append((turn["text"], turn["codes"]))
    return body, normalized, turns


def _sampling(body, headers):
    """The controlling client's sampling and seed; the worker's own config never applies.

    Every history request must carry temperature, top_p and max_new_tokens in
    the body and the seed and top-k as headers. The response echoes the values
    actually applied so the client can prove the take used its settings.
    """
    settings = {}
    for key in ("temperature", "top_p"):
        if key not in body:
            raise RequestError(f"{key} is required; the controlling client owns sampling")
        value = body[key]
        upper = 2 if key == "temperature" else 1
        if type(value) not in (int, float) or not math.isfinite(value) or not 0.000001 <= value <= upper:
            raise RequestError(f"{key} must be between 0.000001 and {upper}")
        settings[key] = float(value)
    value = body.get("max_new_tokens")
    if type(value) is not int or not 1 <= value <= 2048:
        raise RequestError("max_new_tokens is required as an integer between 1 and 2048")
    settings["max_new_tokens"] = value
    try:
        seed = int(headers["X-Audiobook-Seed"])
        top_k = int(headers["X-Audiobook-Top-K"])
        if not 0 <= seed <= 0xFFFFFFFF or not 1 <= top_k <= 1000:
            raise ValueError()
    except (KeyError, TypeError, ValueError) as exc:
        raise RequestError("X-Audiobook-Seed (uint32) and X-Audiobook-Top-K (1–1000) are required") from exc
    settings["top_k"] = top_k
    return seed, settings


class _RenderServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64  # connections not yet accepted: renders and waiting designers may all come at once
    daemon_threads = False

    def __init__(self, address, config, engine, *, recognizers=None, notify=_print_activity):
        self.settings = config["server"]
        # Wall-clock start: /health reports it, and code changed after it is older code.
        self.started_at = time.time()
        self.engine = engine
        # (primary, reference-or-None) speech recognizers, or None for TTS only.
        self.recognizers = recognizers
        self.recognition = (recognition_identity(*recognizers) if recognizers is not None else None)
        self.recognition_digest = identity_digest(self.recognition) if self.recognition is not None else None
        # Recognition has its own model thread so it never waits behind synthesis.
        self.recognition_runtime = LocalRuntime(name="recognition-inference")
        self.notify = notify
        self.references = ReferenceCache()
        self._activity_lock = threading.Lock()
        self._last_activity = time.monotonic()
        self._inflight_requests = 0
        self._outside_queue = 0         # connections that hold no place in the queue
        self._beside_queue = set()      # those accepted while the queue was full, until their thread starts
        self._job_connections = 0
        self._request_sequence = 0
        self.model_id = get_drama3_model(
            config["engine"].get("model", DEFAULT_DRAMA3_MODEL)).repo
        self.accepted_models = ({"drama-3", DEFAULT_DRAMA3_MODEL}
                                if self.model_id == DEFAULT_DRAMA3_MODEL else {self.model_id})
        self.inference_runtime = LocalRuntime(name="drama3-inference")
        # A rented GPU runs this one model and is itself stopped when idle.
        self.keeps_model = config["engine"].get("type") == "fish_speech_cuda"
        idle = 0 if self.keeps_model else self.settings.get("model_idle_seconds", 60.0)
        self.seat = ModelSeat(idle_seconds=idle, notify=self._model_activity)
        self.drama3 = SeatModel("drama-3", "Drama 3", self._load_drama3, self._unload_drama3, shared=True)
        # The recognizer is small and runs beside a speech model, so it has a seat of its own.
        self.recognition_seat = ModelSeat(idle_seconds=idle, notify=self._model_activity)
        self.recognition_model = SeatModel("recognition", "The speech recognizer", lambda: None,
                                           self._unload_recognizers, shared=True)
        self.models = Models(config)
        self.downloads = Downloads(config, notify=self._model_activity, finished=self.models.look_again)
        self.jobs = {}
        self._handling = threading.local()
        self._inference_closed = False
        self._close_lock = threading.Lock()
        self.admission = threading.BoundedSemaphore(
            self.settings.get("max_pending_requests", 4) + getattr(engine, "concurrent_requests", 1))
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        try:
            super().__init__(address, _Handler)
        except BaseException:
            self.server_close()
            raise

    def work_status(self, asking=0):
        """Numbers only: requests in progress here and, when batching, rows decoding/prefilling/waiting.

        ``asking`` leaves out the requests asking for this (the health check itself).
        """
        from .drama3_batch_scheduler import engine_batch_status
        with self._activity_lock:
            requests = max(0, self._inflight_requests - asking)
        return {"requests": requests, **(engine_batch_status(self.engine) or {})}

    def next_request_id(self):
        with self._activity_lock:
            self._request_sequence += 1
            return f"request-{self._request_sequence:06d}"

    def activity(self, request_id, message):
        # Callers supply only metadata and fixed status messages. In particular,
        # exception text can contain book/reference text and is not logged here.
        with self._activity_lock:
            self._last_activity = time.monotonic()
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            try:
                self.notify(f"[{timestamp}] {request_id}: {message}")
            except (OSError, ValueError):
                # A closed terminal/pipe must not fail synthesis or prevent the
                # request handler from releasing its admission slot.
                pass

    def _model_activity(self, message):
        """A model loaded or unloaded; it does not count as the server being used."""
        try:
            self.notify(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}")
        except (OSError, ValueError):
            pass

    def _load_drama3(self):
        self.inference_runtime.run(self._warmup, initialize_mlx=requires_mlx(self.engine))

    def _unload_drama3(self):
        close = getattr(self.engine, "close", None)
        if close:
            self.inference_runtime.run(close)

    def _unload_recognizers(self):
        for recognizer in self.recognizers or ():
            release = getattr(recognizer, "release_model", None) or getattr(recognizer, "close", None)
            if callable(release):
                self.recognition_runtime.run(release)

    def model_status(self):
        """``/health`` ``models``: what is loaded, whether it is in use, what waits (``ModelSeat.status``).

        Its presence is how a client knows this server switches models at all.
        """
        return {**self.seat.status(), "available": ["drama-3", *self.models.installed()],
                "idle_seconds": self.seat.idle_seconds}

    def note_activity(self):
        """Mark the server as used right now (the idle watchdog's reset point)."""
        with self._activity_lock:
            self._last_activity = time.monotonic()

    def idle_seconds(self):
        """Seconds since the last activity while no request is in flight, else 0."""
        with self._activity_lock:
            if self._inflight_requests > 0:
                return 0.0
            return max(0.0, time.monotonic() - self._last_activity)

    def _infer(self, text, voices, history, output, seed, sampling, request_id=None, queued_at=None,
               layout="directing"):
        if request_id:
            self.activity(request_id, f"inference started (queued {time.monotonic() - queued_at:.2f}s)")
        previous = {key: getattr(self.engine, key) for key in sampling}
        try:
            for key, value in sampling.items():
                setattr(self.engine, key, value)
            options = {"layout": layout} if layout != "directing" else {}
            return self.engine.synthesize_fish(text, voices, output, seed=seed, history=history, **options)
        finally:
            for key, value in previous.items():
                setattr(self.engine, key, value)

    def _infer_concurrent(self, text, voices, history, output, seed, sampling, request_id=None,
                          queued_at=None, layout="directing", connection=None):
        """A batching engine decodes many requests at once; sampling travels per request.

        While it decodes, the client's connection is watched: once the client
        has gone (a restarted controller, a timeout), the request's cancel
        signal frees its batch row instead of finishing audio nobody receives.
        """
        from .request_sampling import current_sampling, request_cancellation, request_sampling
        if request_id:
            self.activity(request_id, f"inference started (queued {time.monotonic() - queued_at:.2f}s)")
        options = {"layout": layout} if layout != "directing" else {}
        cancel, finished = threading.Event(), threading.Event()
        watcher = None
        if connection is not None:
            watcher = threading.Thread(target=self._watch_client, args=(connection, cancel, finished, request_id),
                                       name="serve-client-watch", daemon=True)
            watcher.start()
        try:
            outer = current_sampling() or {}
            values = {**sampling, **({"main_token": outer["main_token"]} if "main_token" in outer else {})}
            with request_sampling(values), request_cancellation(cancel):
                return self.engine.synthesize_fish(text, voices, output, seed=seed, history=history, **options)
        finally:
            finished.set()
            if watcher is not None:
                watcher.join(2)

    def _watch_client(self, connection, cancel, finished, request_id, interval=0.5):
        """Set ``cancel`` once the client closes its connection (it sends nothing while it waits)."""
        while not finished.is_set():
            try:
                readable, _, _ = select.select([connection], [], [], interval)
                if not readable:
                    continue
                if connection.recv(1, socket.MSG_PEEK) != b"":
                    finished.wait(interval)  # unexpected bytes: keep watching for a close
                    continue
            except (OSError, ValueError):
                pass  # the socket is unusable: the client cannot receive the result either
            if not finished.is_set():
                cancel.set()
                if request_id:
                    self.activity(request_id, "client disconnected; its batched decode was stopped")
            return

    def _drama3(self, request_id, connection):
        """Drama 3, loaded and kept for one request; it waits its turn while a designer makes a voice.

        Meanwhile the client is sent ``100 Continue`` now and then, which every HTTP client reads past: its time
        limit is for its take, not for the wait, and giving up would cost it its place."""
        said = time.monotonic()

        def gone():
            nonlocal said
            if client_gone(connection):
                return True
            if time.monotonic() - said >= HEARTBEAT_SECONDS:
                said = time.monotonic()
                try:
                    connection.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
                except OSError:
                    return True
            return False
        def tell(words):
            if request_id:
                self.activity(request_id, words)
        return self.seat.use(self.drama3, tell=tell,
                             gone=gone if connection is not None else None)

    def synthesize(self, *args, request_id=None, connection=None, **options):
        with self._drama3(request_id, connection):
            return self._synthesize(*args, request_id=request_id, connection=connection, **options)

    def _synthesize(self, text, voices, output, seed, sampling, *, history=(), layout="directing",
                    request_id=None, queued_at=None, connection=None, main_token=None):
        if main_token is not None:
            # The engine reads the rule from request_sampling (main_token.requested);
            # the inference thread runs in a copy of this context.
            from .request_sampling import request_sampling
            with request_sampling({"main_token": main_token}):
                return self._synthesize(text, voices, output, seed, sampling, history=history, layout=layout,
                                         request_id=request_id, queued_at=queued_at, connection=connection)
        if getattr(self.engine, "concurrent_requests", 1) > 1:
            return self._infer_concurrent(text, voices, list(history), output, seed, sampling,
                                          request_id, queued_at, layout, connection=connection)
        return self.inference_runtime.run(
            self._infer, text, voices, list(history), output, seed, sampling, request_id, queued_at, layout,
            initialize_mlx=requires_mlx(self.engine),
        )

    @property
    def designs_voices(self):
        """Whether this worker's engine designs a voice from a description (Drama 3 on MLX)."""
        return bool(getattr(self.engine, "capabilities", {}).get("voice_design"))

    def engine_identities(self):
        """The engine's own identities, so a client designing here records what an in-process engine would."""
        engine = self.engine
        identity = deepcopy(engine.identity)
        return {"identity": identity,
                "voice_design_identity": deepcopy(getattr(engine, "voice_design_identity", identity)),
                "voice_binding_identity": deepcopy(getattr(engine, "voice_binding_identity", identity)),
                "capabilities": dict(getattr(engine, "capabilities", {}))}

    def design(self, description, text, output, seed, *, request_id=None, queued_at=None, connection=None):
        """Design a voice from ``description`` saying ``text`` (``engine.create_voice``), on the model's thread.

        Unbatched, it waits its turn on the inference thread like a take; a
        batching engine runs its own MLX work on its own thread.
        """
        def run():
            if request_id:
                self.activity(request_id, f"voice design started (queued {time.monotonic() - queued_at:.2f}s)")
            return self.engine.create_voice(description, text, output, seed=seed)
        with self._drama3(request_id, connection):
            if getattr(self.engine, "concurrent_requests", 1) > 1:
                return run()
            return self.inference_runtime.run(run, initialize_mlx=requires_mlx(self.engine))

    def recognize(self, call, path, *, request_id=None):
        part, method = RECOGNITION_CALLS[call]
        recognizer = self.recognizers[0] if part == "primary" else self.recognizers[1]
        if recognizer is None:
            raise RequestError("This server has no reference recognizer; set verification.reference_model")
        if request_id:
            self.activity(request_id, f"recognition started ({call})")
        with self.recognition_seat.use(self.recognition_model):
            result = self.recognition_runtime.run(getattr(recognizer, method), path,
                                                  initialize_mlx=requires_mlx(recognizer))
        return plain_transcript(result)

    def _warmup(self):
        warmup = getattr(self.engine, "warmup", None)
        if warmup:
            warmup()

    def warmup(self):
        """Load Drama 3 now rather than with the first request."""
        with self.seat.use(self.drama3):
            pass

    def free_admission(self, most):
        """This request is a job, which needs no place in the queue; False when ``most`` jobs are open or waiting."""
        with self._activity_lock:
            if self._job_connections >= most:
                return False
            self._job_connections += 1
            self._handling.job = True
            if self._handling.outside:
                return True
            self._outside_queue += 1
            self._handling.outside = True
        self.admission.release()
        return True

    @property
    def queue_was_full(self):
        """Whether this request was accepted without a place in the queue: speech and recognition are turned away."""
        return self._handling.outside

    def get_request(self):
        request, address = super().get_request()
        request.settimeout(self.settings.get("request_timeout_seconds", 300))
        return request, address

    def process_request(self, request, client_address):
        # The queue is for speech and recognition. What a request wants is known only once it is read, so with the
        # queue full some are still let in: a status check, or the next recording of the voice being made.
        beside = not self.admission.acquire(blocking=False)
        if beside:
            with self._activity_lock:
                refused = self._outside_queue >= MAX_BESIDE_QUEUE
                if not refused:
                    self._outside_queue += 1
                    self._beside_queue.add(request)
        if beside and refused:
            self.activity(self.next_request_id(), "rejected: renderer queue is full (HTTP 503)")
            data = b'{"error":{"message":"Renderer queue is full; retry later"}}'
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                                b"Connection: close\r\nRetry-After: 2\r\nContent-Length: "
                                + str(len(data)).encode() + b"\r\n\r\n" + data)
                # An early response must not reset a client still uploading its
                # request body, or the client may never see the rejection.
                request.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + 1.0
                remaining = self.settings.get("max_request_bytes", MAX_AUDIO_BYTES) + 65536
                while remaining > 0:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0:
                        break
                    request.settimeout(timeout)
                    chunk = request.recv(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            with self._activity_lock:
                self._inflight_requests += 1
            super().process_request(request, client_address)
        except BaseException:
            with self._activity_lock:
                self._inflight_requests -= 1
                self._outside_queue -= beside
                self._beside_queue.discard(request)
            if not beside:
                self.admission.release()
            raise

    def process_request_thread(self, request, client_address):
        with self._activity_lock:
            self._handling.outside, self._handling.job = request in self._beside_queue, False
            self._beside_queue.discard(request)
        try:
            super().process_request_thread(request, client_address)
        finally:
            if not self._handling.outside:
                self.admission.release()
            with self._activity_lock:
                self._inflight_requests -= 1
                self._outside_queue -= self._handling.outside
                self._job_connections -= self._handling.job

    def server_close(self):
        self.downloads.stop()
        # Jobs end and nothing more is loaded; requests that have their model still finish.
        self.seat.stop()
        try:
            if hasattr(self, "socket"):
                # Non-daemon HTTP threads finish their submitted inference
                # before the model is released or its executor is stopped.
                super().server_close()
        finally:
            with self._close_lock:
                if not self._inference_closed:
                    self._inference_closed = True
                    try:
                        try:
                            self.seat.close()
                        finally:
                            self._unload_drama3()
                    finally:
                        try:
                            self.inference_runtime.close()
                        finally:
                            for recognizer in self.recognizers or ():
                                close = getattr(recognizer, "close", None)
                                if callable(close):
                                    self.recognition_runtime.run(close)
                            self.recognition_runtime.close()


class _Handler(JobRoutes, BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Book text, reference transcripts, and credentials never enter access logs.
        pass

    def _json(self, status, body, headers=None):
        if 400 <= status < 500 and getattr(self, "request_id", None):
            self.server.activity(self.request_id, f"rejected (HTTP {status})")
        payload = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.close_connection = True
        self.wfile.write(payload)

    def _authorized(self):
        key = self.server.settings.get("api_key", "")
        if key and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {key}".encode()):
            self._json(401, {"error": {"message": "Missing or invalid bearer API key"}})
            return False
        return True

    def do_GET(self):
        if not self._authorized():
            return
        if self.path == "/v1/engine":
            # The engine's identities, for a client that designs voices here (renderer/served_design.py).
            try:
                self._json(200, self.server.engine_identities())
            except Exception as exc:
                self._json(500, {"error": {"message": redact(f"{type(exc).__name__}: {exc}",
                                                             self.server.settings.get("api_key", ""))}})
            return
        if self.path != "/health":
            self._json(404, {"error": {"message": "Use GET /health, GET /v1/engine, POST /v1/tts, "
                                                  "POST /v1/design or POST /v1/recognize"}})
            return
        model = "drama-3" if self.server.model_id == DEFAULT_DRAMA3_MODEL else self.server.model_id
        health = {"status": "ready", "model": model, "protocol": PROTOCOL, "reference_reuse": True,
                  "history_layouts": sorted(getattr(self.server.engine, "history_layouts", {"directing"})),
                  # Main-token rules (main_token.py) a request may ask this worker to draw with.
                  "main_token_rules": sorted(getattr(self.server.engine, "main_token_rules", ())),
                  # References one speaker may have in a request (separate clips of one voice).
                  "references_per_speaker": MAX_REFERENCES_PER_SPEAKER,
                  "roles": ["tts"] + (["recognition"] if self.server.recognizers is not None else []),
                  # POST /v1/design: the cast tool designs new voices on this worker's model.
                  "voice_design": self.server.designs_voices,
                  # Requests this worker decodes at once (server.batch_rows on a
                  # batching engine); a controller's worker concurrency should match.
                  "concurrent_requests": getattr(self.server.engine, "concurrent_requests", 1),
                  # What this worker is doing now (all clients): requests it has
                  # accepted, and for a batching engine its rows' live state.
                  "work": self.server.work_status(asking=1),
                  # The speech model in memory now, whether it is in use, and what this server can load.
                  "models": self.server.model_status(),
                  # Models of this configuration being downloaded, waiting for it, or that failed.
                  "downloads": self.server.downloads.status(),
                  # Which process this is and whether its code is still the checkout's:
                  # renderer source files it loaded that changed on disk after it started.
                  "pid": os.getpid(),
                  "started_at": datetime.fromtimestamp(self.server.started_at).astimezone().isoformat(timespec="seconds"),
                  "code_changed": _changed_code(self.server.started_at),
                  "idle_seconds": round(self.server.idle_seconds(), 1)}
        if self.server.recognizers is not None:
            health.update(recognition_protocol=RECOGNITION_PROTOCOL, recognition=self.server.recognition)
        self._json(200, health)

    def _shutdown(self):
        """Stop this server (``audiobook-render local-server stop``): refused while it is working unless forced.

        Requests already accepted still finish (``server_close`` joins their
        threads); new connections are refused once it stops listening.
        """
        force = self.headers.get("X-Audiobook-Force") == "1"
        work = self.server.work_status(asking=1)
        if work["requests"] and not force:
            self._json(409, {"error": {"message": f"The server is working on {work['requests']} request(s)"},
                             "work": work})
            return
        self.server.activity(self.request_id, "stop requested" + (" (forced while working)" if work["requests"] else ""))
        self._json(200, {"status": "stopping", "pid": os.getpid()})
        threading.Thread(target=self.server.shutdown, name="serve-stop", daemon=True).start()

    def do_POST(self):
        self.request_id = self.server.next_request_id()
        self.request_started = time.monotonic()
        try:
            self._post()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.server.activity(self.request_id, "client disconnected or timed out; response not delivered")
            self.close_connection = True

    def _post(self):
        if not self._authorized():
            return
        if self.path in ("/v1/tts", "/v1/design", "/v1/recognize") and self.server.queue_was_full:
            self._turn_away()
            return
        if self.path == "/v1/recognize":
            self._recognize()
            return
        if self.path == "/v1/shutdown":
            self._shutdown()
            return
        if self.path == "/v1/design":
            self._design()
            return
        if self.path == "/v1/jobs":
            self._open_job()
            return
        if self.path.startswith("/v1/jobs/"):
            self._job_request(self.path[len("/v1/jobs/"):])
            return
        if self.path == "/v1/models/unload":
            self._unload()
            return
        if self.path != "/v1/tts":
            self._json(404, {"error": {"message": "Use POST /v1/tts, POST /v1/design, POST /v1/recognize, "
                                                  "POST /v1/jobs, POST /v1/models/unload or POST /v1/shutdown"}})
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                raise RequestError("Chunked request bodies are unsupported; send Content-Length")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isdigit():
                raise RequestError("Provide one numeric Content-Length")
            length = int(lengths[0])
            if not 0 < length <= self.server.settings.get("max_request_bytes", MAX_AUDIO_BYTES):
                self._json(413, {"error": {"message": "Request body exceeds the configured size limit"}})
                return
            if self.headers.get("model", self.server.model_id) not in self.server.accepted_models:
                raise RequestError(f"This server provides model {self.server.model_id} only")
            data = self.rfile.read(length)
            if len(data) != length:
                raise RequestError("Incomplete request body")
            body, references, history = _parse_request(data, self.headers.get_content_type(),
                                                       self.server.references)
            seed, sampling = _sampling(body, self.headers)
            layout = body.get("layout", "directing")
            if layout not in getattr(self.server.engine, "history_layouts", {"directing"}):
                raise RequestError(f"This server's engine does not build the {layout!r} history layout")
            main_token = body.get("main_token")
            if main_token is not None and main_token not in getattr(self.server.engine, "main_token_rules", ()):
                raise RequestError(f"This server's engine does not draw the {main_token!r} main-token rule")
        except (RequestError, EngineError) as exc:
            self._json(400, {"error": {"message": str(exc)}})
            return
        try:
            with tempfile.TemporaryDirectory(prefix="audiobook-tts-") as directory:
                root = Path(directory)
                voices = []
                speakers = [reference.get("speaker") for reference in references]
                clips = {}
                for index, reference in enumerate(references):
                    speaker = reference.get("speaker")
                    owner = f"speaker-{speaker}" if speaker is not None else f"index-{index}"
                    if speaker is not None and speakers.count(speaker) > 1:
                        # One voice sent as several clips: each clip its own file.
                        clips[speaker] = clips.get(speaker, 0) + 1
                        owner += f"-clip-{clips[speaker]}"
                    path = root / descriptive_audio_filename("reference", self.request_id, owner,
                                                             suffix=".wav")
                    path.write_bytes(reference["audio"])
                    if not reference.get("cache_hit"):
                        try:
                            inspect_wav(path)
                        except EngineError as exc:
                            self._json(400, {"error": {"message": f"Invalid reference {index}: {exc}"}})
                            return
                        self.server.references.store(reference["audio"],
                                                     reference.get("reference_id"))
                    voices.append({"kind": "reference", "reference_audio": str(path),
                                   "reference_text": reference["text"], "speaker": reference["speaker"],
                                   "reference_sha256": hashlib.sha256(reference["audio"]).hexdigest()})
                output = root / descriptive_audio_filename("synthesis-take", self.request_id,
                                                           suffix=".wav")
                reused = sum(1 for reference in references if reference.get("cache_hit"))
                suffix = f", {reused} reused" if reused else ""
                queued_at = time.monotonic()
                self.server.activity(self.request_id, f"queued: {len(body['text'])} characters, "
                                                     f"{len(voices)} reference(s), {len(history)} history turn(s){suffix}")
                generated = self.server.synthesize(body["text"], voices, output, seed, sampling, history=history,
                                                   layout=layout, request_id=self.request_id, queued_at=queued_at,
                                                   connection=self.connection, main_token=main_token)
                audio = inspect_wav(output)
                if output.stat().st_size > MAX_AUDIO_BYTES:
                    raise EngineError("Generated WAV exceeds the 100 MiB response limit")
                import msgpack
                payload = msgpack.packb({
                    "audio": output.read_bytes(), "codes": generated["codes"],
                    "codebook_size": generated["codebook_size"],
                    "history_turns": generated["history_turns"],
                    "history_sha256": generated["history_sha256"],
                    "history_layout": generated.get("history_layout", "directing"),
                    # "silence": the take went silent before ending and was cut
                    # after its last speech; the client verifies it.
                    "finish_reason": generated.get("finish_reason", "eos"),
                    "sampling": sampling, "seed": seed,
                    # The main-token rule the engine drew with (None: the vendored draw).
                    "main_token": generated.get("main_token")}, use_bin_type=True)
                size = len(payload)
                self.send_response(200)
                self.send_header("Content-Type", "application/msgpack")
                self.send_header("Content-Length", str(size))
                self.send_header("X-Audiobook-Seed-Applied", str(seed))
                self.send_header("X-Audiobook-Reference-Reuse", "sha256-v1")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(payload)
                self.wfile.flush()
                self.server.activity(
                    self.request_id,
                    f"completed in {time.monotonic() - self.request_started:.2f}s: "
                    f"{audio['duration_seconds']:.2f}s audio, {audio['sample_rate']} Hz, {size} bytes"
                    + ("; the take went silent and was cut after its last speech"
                       if generated.get("finish_reason") == "silence" else "")
                    + batch_summary(generated.get("batch")),
                )
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            raise
        except AskerGone:
            raise BrokenPipeError() from None  # it stopped waiting for the model
        except SeatClosed as exc:
            self._json(503, {"error": {"message": str(exc)}})
        except Exception as exc:
            self.server.activity(self.request_id, f"failed ({failure_summary(exc)}); returning HTTP 500")
            self._json(500, {"error": {"message": redact(f"{type(exc).__name__}: {exc}", self.server.settings.get("api_key", ""))}})


    def _design(self):
        """``POST /v1/design``: a new voice from a description, as the cast tool's local Drama 3 designs it.

        JSON ``{description, text, seed}``; answers MessagePack ``{audio, metadata}``
        with the engine's own ``create_voice`` metadata. The description and text are
        never logged.
        """
        if not self.server.designs_voices:
            self._json(404, {"error": {"message": "This server's engine does not design voices"}})
            return
        try:
            data = self._body()
            if data is None:
                self._json(413, {"error": {"message": "Request body exceeds the configured size limit"}})
                return
            if self.headers.get("model", self.server.model_id) not in self.server.accepted_models:
                raise RequestError(f"This server provides model {self.server.model_id} only")
            if self.headers.get_content_type() != "application/json":
                raise RequestError("Voice design requests must be JSON")
            try:
                body = json.loads(data)
            except (ValueError, UnicodeDecodeError) as exc:
                raise RequestError("Invalid JSON body") from exc
            if (not isinstance(body, dict) or set(body) != {"description", "text", "seed"}
                    or not isinstance(body["description"], str) or not isinstance(body["text"], str)
                    or type(body["seed"]) is not int):
                raise RequestError("Send {description, text, seed}: two strings and a whole-number seed")
        except RequestError as exc:
            self._json(400, {"error": {"message": str(exc)}})
            return
        try:
            with tempfile.TemporaryDirectory(prefix="audiobook-design-") as directory:
                output = Path(directory) / descriptive_audio_filename("designed-voice-sample", self.request_id,
                                                                      suffix=".wav")
                queued_at = time.monotonic()
                self.server.activity(self.request_id, f"voice design queued: {len(body['text'])} characters")
                metadata = self.server.design(body["description"], body["text"], output, body["seed"],
                                              request_id=self.request_id, queued_at=queued_at,
                                              connection=self.connection)
                audio = inspect_wav(output)
                if output.stat().st_size > MAX_AUDIO_BYTES:
                    raise EngineError("Designed WAV exceeds the 100 MiB response limit")
                import msgpack
                payload = msgpack.packb({"audio": output.read_bytes(), "metadata": metadata}, use_bin_type=True)
                self.send_response(200)
                self.send_header("Content-Type", "application/msgpack")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(payload)
                self.wfile.flush()
                self.server.activity(self.request_id, f"voice design completed in "
                                     f"{time.monotonic() - self.request_started:.2f}s: "
                                     f"{audio['duration_seconds']:.2f}s audio")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            raise
        except AskerGone:
            raise BrokenPipeError() from None  # it stopped waiting for the model
        except SeatClosed as exc:
            self._json(503, {"error": {"message": str(exc)}})
        except Exception as exc:
            self.server.activity(self.request_id, f"voice design failed ({failure_summary(exc)}); returning HTTP 500")
            self._json(500, {"error": {"message": redact(f"{type(exc).__name__}: {exc}",
                                                         self.server.settings.get("api_key", ""))}})

    def _turn_away(self):
        self.server.activity(self.request_id, "rejected: renderer queue is full (HTTP 503)")
        # Read what was sent first, or a client still uploading never sees the answer.
        length = self.headers.get("Content-Length", "")
        left = min(int(length) if length.isdigit() else 0,
                   self.server.settings.get("max_request_bytes", MAX_AUDIO_BYTES) + 65536)
        while left > 0:
            chunk = self.rfile.read(min(65536, left))
            if not chunk:
                break
            left -= len(chunk)
        self._json(503, {"error": {"message": "Renderer queue is full; retry later"}}, {"Retry-After": "2"})

    def _body(self):
        if self.headers.get("Transfer-Encoding"):
            raise RequestError("Chunked request bodies are unsupported; send Content-Length")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isdigit():
            raise RequestError("Provide one numeric Content-Length")
        length = int(lengths[0])
        if not 0 < length <= self.server.settings.get("max_request_bytes", MAX_AUDIO_BYTES):
            return None
        data = self.rfile.read(length)
        if len(data) != length:
            raise RequestError("Incomplete request body")
        return data

    def _recognize(self):
        if self.server.recognizers is None:
            self._json(404, {"error": {"message": "This server does not offer recognition; set its [verification] model"}})
            return
        try:
            data = self._body()
            if data is None:
                self._json(413, {"error": {"message": "Request body exceeds the configured size limit"}})
                return
            if self.headers.get_content_type() != "application/msgpack":
                raise RequestError("Recognition requests must be MessagePack")
            import msgpack
            try:
                body = msgpack.unpackb(data, raw=False, strict_map_key=True)
            except (ValueError, TypeError) as exc:
                raise RequestError("Invalid MessagePack body") from exc
            if (not isinstance(body, dict) or set(body) != {"call", "audio"}
                    or body["call"] not in RECOGNITION_CALLS or not isinstance(body["audio"], bytes)
                    or not body["audio"]):
                raise RequestError("Send {call, audio} with call transcribe, transcribe_reference or corroborate_reference")
        except RequestError as exc:
            self._json(400, {"error": {"message": str(exc)}})
            return
        try:
            with tempfile.TemporaryDirectory(prefix="audiobook-asr-") as directory:
                path = Path(directory) / descriptive_audio_filename(
                    "recognition-input", self.request_id, body["call"], suffix=".wav")
                path.write_bytes(body["audio"])
                try:
                    inspect_wav(path)
                except EngineError as exc:
                    self._json(400, {"error": {"message": f"Invalid recognition audio: {exc}"}})
                    return
                self.server.activity(self.request_id, f"recognition queued ({body['call']})")
                transcript = self.server.recognize(body["call"], path, request_id=self.request_id)
            import msgpack
            payload = msgpack.packb({"call": body["call"], "transcript": transcript,
                                     "identity_sha256": self.server.recognition_digest}, use_bin_type=True)
            self.send_response(200)
            self.send_header("Content-Type", "application/msgpack")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(payload)
            self.wfile.flush()
            self.server.activity(self.request_id, f"recognition completed in {time.monotonic() - self.request_started:.2f}s")
        except RequestError as exc:
            self._json(400, {"error": {"message": str(exc)}})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            raise
        except AskerGone:
            raise BrokenPipeError() from None  # it stopped waiting for the model
        except SeatClosed as exc:
            self._json(503, {"error": {"message": str(exc)}})
        except Exception as exc:
            # Recognizer errors may quote audio-derived text; log only the type.
            self.server.activity(self.request_id, f"recognition failed ({failure_summary(exc)}); returning HTTP 500")
            self._json(500, {"error": {"message": redact(f"{type(exc).__name__}: {exc}", self.server.settings.get("api_key", ""))}})


def make_server(config, engine=None, *, recognizers=None, notify=_print_activity):
    """Bind an endpoint; an injected engine enables hardware-free integration tests."""
    settings = config["server"]
    host = settings.get("host", "127.0.0.1")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.casefold() == "localhost"
    if not loopback and not settings.get("api_key"):
        raise EngineError("Set server.api_key before listening beyond localhost")
    if engine is None:
        if config["engine"].get("type", "drama3_mlx") not in {"drama3_mlx", "fish_speech_cuda"}:
            raise EngineError("The renderer server requires engine.type='drama3_mlx' or 'fish_speech_cuda'")
        engine = create_engine(config["engine"])
    rows = settings.get("batch_rows", 1)
    if rows > 1:
        if not callable(getattr(engine, "set_batch_rows", None)):
            raise EngineError("server.batch_rows above 1 requires an engine that decodes batches (drama3_mlx or fish_speech_cuda)")
        engine.set_batch_rows(rows)
    if recognizers is None:
        # A configured [verification] model makes this a recognition worker too.
        # An unusable one leaves it TTS-only; controllers that ask this worker
        # for recognition are then refused at their startup check.
        try:
            recognizers = build_recognizers(config.get("verification"))
        except (ValueError, OSError, EngineError, ImportError) as exc:
            recognizers = None
            notify(f"Speech recognition is not offered: {exc}")
    return _RenderServer((host, settings.get("port", DEFAULT_SERVE_PORT)), config, engine,
                         recognizers=recognizers, notify=notify)


def _changed_code(started):
    from .code_freshness import changed_since
    return changed_since(started)


def _idle_watchdog(server, timeout, notify):
    """Exit ``serve_forever`` once the server has been idle past ``timeout``; not while it downloads a model.

    Runs as a daemon thread: an interrupted main thread never waits for it,
    and ``shutdown()`` is documented to be called from another thread. A
    request admitted between the idle check and ``shutdown()`` still finishes:
    ``server_close()`` joins non-daemon handler threads before the model is
    released.
    """
    poll = min(5.0, max(0.01, timeout / 10))
    while True:
        time.sleep(poll)
        if server.idle_seconds() < timeout or server.downloads.working:
            continue
        notify(f"No requests for {timeout:g}s; stopping the renderer server (server.idle_timeout_seconds).")
        server.shutdown()
        return


def serve(config, notify=_print_activity):
    server = make_server(config, notify=notify)
    host, port = server.server_address[:2]
    rendered_host = f"[{host}]" if ":" in host else host
    idle_timeout = (config.get("server") or {}).get("idle_timeout_seconds", 0.0) or 0.0
    watchdog = None
    try:
        if server.keeps_model:
            notify("Loading Drama 3 before accepting rendering requests…")
            server.warmup()
        if idle_timeout > 0:
            # Warmup (the model load) counts as activity, not idle time.
            server.note_activity()
            watchdog = threading.Thread(target=_idle_watchdog, args=(server, idle_timeout, notify),
                                        name="serve-idle-watch", daemon=True)
            watchdog.start()
            notify(f"Idle exit enabled: the server stops after {idle_timeout:g}s without a request.")
        notify(f"Drama 3 renderer listening at http://{rendered_host}:{port}/v1/tts")
        if not server.keeps_model:
            kept = server.seat.idle_seconds
            notify("No speech model is loaded until one is asked for; one is loaded at a time"
                   + (f", and unloaded after {kept:g}s without use." if kept else "."))
            server.downloads.start()
        if server.recognizers is not None:
            notify(f"Speech recognition offered at http://{rendered_host}:{port}/v1/recognize, "
                   "on its own model thread beside synthesis.")
        server.serve_forever()
    except KeyboardInterrupt:
        notify("Stopping renderer server.")
    finally:
        server.server_close()
