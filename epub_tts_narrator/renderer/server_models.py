"""``serve``'s models beside Drama 3: the installed voice designers, asked for as *jobs*.

One voice is several recordings with checks between them, so its model must stay
for the whole of it. A job is one HTTP connection that says so::

    POST /v1/jobs   {"model": "qwen3", "options": {"temperature": 0.7}}

answers one JSON object a line for as long as the job lasts:
``{"state": "waiting", "words": …}`` while another model is in use or this one
loads, ``{"state": "ready", "job": ID, "identity": …}`` once it is loaded,
``{"state": "open"}`` now and then, or ``{"state": "failed", "error": …}``. The
job ends when the client closes the connection, or is gone: nothing else has to
be said, and a client that gives up waiting does the same.

While it is open::

    POST /v1/jobs/ID   MessagePack {"op", "values", "audio": {name: bytes}}

makes one recording and answers MessagePack ``{"audio", "metadata"}``. The
designers' operations are ``design`` (``description``, ``text``, ``seed``) and
``continue`` (also ``first_text`` and the audio ``first``): the same voice
speaking another script. ZONOS3-Mini has only ``change`` (``tuning``, ``text``,
``seed`` and the voice's clips as audio, sent with every recording): that voice,
changed. Descriptions and texts are never logged.

A model says which options a client may choose; where its files are is this
server's own configuration, so a second Mac runs what is installed there.
"""

from __future__ import annotations

import json
from pathlib import Path
import secrets
import select
import socket
import tempfile
import threading
import time

from .audio_naming import descriptive_audio_filename
from .engines import EngineError
from .model_seat import AskerGone, SeatModel

HEARTBEAT_SECONDS = 5.0     # a line this often, which also notices a client whose machine is gone
WATCH_SECONDS = 0.25
INSTALLED_SECONDS = 30.0    # how long an answer to "what is installed" is good for
SETTLE_SECONDS = 20         # an unloaded model's memory may take this long to show as free
MAX_JOBS = 16


def client_gone(connection):
    """Whether the client has closed its side; one that waits for an answer sends nothing."""
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return bool(readable) and connection.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


class DesignerModel(SeatModel):
    """A local voice designer, or ZONOS3-Mini, in a process of its own (``local_designers.LocalDesigner``)."""

    def __init__(self, name, settings, key):
        from .local_designers import LocalDesigner
        self.designer = LocalDesigner(name, settings, settle=SETTLE_SECONDS)
        super().__init__(name, self.designer.spec.label, self.designer.load, self.designer.release_model, key=key)

    @property
    def identity(self):
        return self.designer.identity

    def run(self, op, values, audio, output):
        from .local_designers import CHANGERS
        if self.name in CHANGERS:
            from .zonos_voice import MINI, valid_tuning
            if (op != "change" or set(values) != {"tuning", "text", "seed"} or not audio
                    or not valid_tuning(values["tuning"]) or values["tuning"]["engine"] != MINI):
                raise ValueError("This model takes change {tuning, text, seed} with the voice's recordings as audio")
            return self.designer.change(values["tuning"], [audio[name] for name in sorted(audio)], values["text"],
                                        output, seed=values["seed"])
        fields = {"design": {"description", "text", "seed"},
                  "continue": {"description", "text", "seed", "first_text"}}.get(op)
        if fields is None or set(values) != fields or set(audio) != ({"first"} if op == "continue" else set()):
            raise ValueError("This model takes design {description, text, seed} or continue "
                             "{description, text, seed, first_text} with the audio 'first'")
        if op == "design":
            return self.designer.create_voice(values["description"], values["text"], output, seed=values["seed"])
        return self.designer.speak_clip(values["description"], values["text"], output, seed=values["seed"],
                                        first={"audio": audio["first"], "text": values["first_text"]})


class Models:
    """What this server can run besides Drama 3, each made once."""

    def __init__(self, config, clock=time.monotonic):
        self._config, self._clock = config, clock
        self._made, self._lock = {}, threading.Lock()
        self._installed = None

    def look_again(self):
        """A model was installed just now."""
        self._installed = None

    def installed(self):
        """The models installed here; reading the folders again at most every ``INSTALLED_SECONDS``."""
        from .local_designers import CHANGERS, SPECS, not_installed, settings_of
        if self._installed is None or self._clock() - self._installed[0] > INSTALLED_SECONDS:
            self._installed = (self._clock(), [name for name in (*SPECS, *CHANGERS) if name in self._config
                                               and not not_installed(name, settings_of(name, self._config))])
        return list(self._installed[1])

    def get(self, name, options):
        """The model a job asks for; ``EngineError`` (``DesignerUnavailable`` when it is not installed) if none."""
        from .local_designers import CHANGERS, SPECS, check_settings, not_installed, settings_of
        from .workflow import DesignerUnavailable
        spec = SPECS.get(name) or CHANGERS.get(name)
        if spec is None or name not in self._config:
            raise EngineError("This server has no such model")
        if not isinstance(options, dict) or set(options) - set(spec.options):
            raise EngineError(f"{spec.label} has no such options")
        placed = settings_of(name, self._config)
        words = not_installed(name, placed)
        if words:
            raise DesignerUnavailable(words)
        settings = {**placed, **options}
        check_settings(name, settings)
        key = json.dumps([name, {option: settings[option] for option in spec.options}], sort_keys=True)
        with self._lock:
            if key not in self._made:
                self._made[key] = DesignerModel(name, settings, key)
            return self._made[key]


class Job:
    def __init__(self, model):
        self.id, self.model = secrets.token_hex(8), model
        self.ended = threading.Event()
        self.lock = threading.Lock()     # one recording at a time


class JobRoutes:
    """The two routes, for ``server._Handler``."""

    def _open_job(self):
        from .server import RequestError, failure_summary
        from .workflow import DesignerUnavailable
        server = self.server
        try:
            data = self._body()
            try:
                body = json.loads(data or b"")
            except (ValueError, UnicodeDecodeError) as exc:
                raise RequestError("Invalid JSON body") from exc
            if not isinstance(body, dict) or set(body) != {"model", "options"} or not isinstance(body["model"], str):
                raise RequestError("Send {model, options}")
            model = server.models.get(body["model"], body["options"])
        except (RequestError, EngineError, ValueError) as exc:
            self._json(400, {"error": {"message": str(exc), "unavailable": isinstance(exc, DesignerUnavailable)}})
            return
        # A job may last or wait for minutes, so it takes no place in the queue for speech requests.
        if not server.free_admission(MAX_JOBS):
            self._json(503, {"error": {"message": "Too many voices are being made on this server; try again later"}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        said = time.monotonic()

        def say(**line):
            nonlocal said
            said = time.monotonic()
            self.wfile.write(json.dumps(line, ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()

        def gone():
            if client_gone(self.connection):
                return True
            if time.monotonic() - said >= HEARTBEAT_SECONDS:
                try:
                    say(state="waiting" if job is None else "open")
                except OSError:
                    return True
            return False
        job = None
        server.activity(self.request_id, f"job asked for: {model.label}")
        from .interrupts import scoped_stop_condition
        try:
            with (scoped_stop_condition(gone, AskerGone),
                  server.seat.use(model, job=True, gone=gone, tell=lambda words: say(state="waiting", words=words))):
                job = Job(model)
                server.jobs[job.id] = job
                try:
                    say(state="ready", job=job.id, identity=model.identity)
                    while not gone() and not server.seat.closed:
                        job.ended.wait(WATCH_SECONDS)
                finally:
                    job.ended.set()
                    with job.lock:              # the recording under way has stopped before the model is let go
                        server.jobs.pop(job.id, None)
            if server.seat.closed:
                say(state="failed", error="The speech server is stopping", unavailable=True)
            server.activity(self.request_id, f"job ended: {model.label}")
        except (AskerGone, OSError):
            server.activity(self.request_id, f"job ended: {model.label} (its client is gone)")
        except Exception as exc:
            server.activity(self.request_id, f"job failed: {model.label} ({failure_summary(exc)})")
            try:
                say(state="failed", error=self._shown(exc), unavailable=isinstance(exc, DesignerUnavailable))
            except OSError:
                pass

    def _job_request(self, job_id):
        from .server import RequestError, failure_summary
        import msgpack
        job = self.server.jobs.get(job_id)
        try:
            data = self._body()
            if data is None:
                self._json(413, {"error": {"message": "Request body exceeds the configured size limit"}})
                return
            try:
                body = msgpack.unpackb(data, raw=False, strict_map_key=True)
            except (ValueError, TypeError) as exc:
                raise RequestError("Invalid MessagePack body") from exc
            if (not isinstance(body, dict) or set(body) != {"op", "values", "audio"} or not isinstance(body["op"], str)
                    or not isinstance(body["values"], dict) or not isinstance(body["audio"], dict)
                    or not all(isinstance(value, bytes) and value for value in body["audio"].values())):
                raise RequestError("Send {op, values, audio}")
        except RequestError as exc:
            self._json(400, {"error": {"message": str(exc)}})
            return
        if job is None:
            self._json(404, {"error": {"message": "This job has ended"}})
            return
        from .fish_http import FishHTTPError, inspect_wav
        from .interrupts import scoped_stop_condition
        try:
            with tempfile.TemporaryDirectory(prefix="audiobook-voice-job-") as directory, job.lock:
                if job.ended.is_set():
                    raise AskerGone()
                audio = {}
                for index, (name, value) in enumerate(sorted(body["audio"].items()), 1):
                    audio[name] = Path(directory) / descriptive_audio_filename(
                        "voice-recording", self.request_id, f"clip-{index}", suffix=".wav")
                    audio[name].write_bytes(value)
                    try:
                        inspect_wav(audio[name])
                    except (EngineError, FishHTTPError) as exc:
                        self._json(400, {"error": {"message": f"Invalid recording: {exc}"}})
                        return
                output = Path(directory) / descriptive_audio_filename("voice-sample", self.request_id, suffix=".wav")
                self.server.activity(self.request_id, f"{job.model.label} started a recording")
                with scoped_stop_condition(lambda: job.ended.is_set() or client_gone(self.connection), AskerGone):
                    metadata = job.model.run(body["op"], body["values"], audio, output)
                inspect_wav(output)
                payload = msgpack.packb({"audio": output.read_bytes(), "metadata": metadata}, use_bin_type=True)
            self.send_response(200)
            self.send_header("Content-Type", "application/msgpack")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(payload)
            self.wfile.flush()
            self.server.activity(self.request_id, f"{job.model.label} finished a recording in "
                                                  f"{time.monotonic() - self.request_started:.2f}s")
        except AskerGone:
            self.server.activity(self.request_id, f"{job.model.label} was stopped: its client is gone")
            self.close_connection = True
        except OSError as exc:
            if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError)):
                raise
            self._json(500, {"error": {"message": self._shown(exc)}})
        except ValueError as exc:
            self._json(400, {"error": {"message": self._shown(exc)}})
        except Exception as exc:
            self.server.activity(self.request_id, f"{job.model.label} failed ({failure_summary(exc)})")
            self._json(500, {"error": {"message": self._shown(exc)}})

    def _unload(self):
        """``POST /v1/models/unload``: free the memory now; 409, with the reason, while something uses it."""
        from .model_seat import InUse
        try:
            unloaded = [label for label in (self.server.seat.unload(), self.server.recognition_seat.unload()) if label]
        except InUse as exc:
            self._json(409, {"error": {"message": str(exc)}})
            return
        self._json(200, {"unloaded": unloaded})

    def _shown(self, exc):
        from .fish_http import redact
        words = str(exc) if isinstance(exc, (EngineError, ValueError)) else f"{type(exc).__name__}: {exc}"
        return redact(words, self.server.settings.get("api_key", ""))
