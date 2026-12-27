"""Cast's side of ``serve``'s jobs: a local voice designer that runs on the speech server.

The server owns the models of its machine and switches them only when the loaded
one is not in use (``model_seat``), so casting asks it for a designer instead of
starting one (``local_designers.LocalDesigner``, still used where a program
loads its models itself). ``ServedDesigner`` has the same contract: the job
opens with a voice's first recording and ends with ``release_model``, once all
of that voice's clips are made, so its model is not switched away in between.

While another model is in use the job waits: what is in the way is said once, in
the log and with the cast's job, which a person can cancel. In a terminal
command Ctrl-C does it. Nothing has been changed by then.

A local server too old to switch models is recognised by its ``/health`` and
replaced once nothing uses it (``auto_serve.switching_server``); until then this
waits in the same way.
"""

from __future__ import annotations

from copy import deepcopy
import http.client
import json
import math
import os
from pathlib import Path
import queue
import socket
import threading
import time
from urllib.parse import urlsplit

from epub_tts_narrator.tui_jobs import waiting_for

from .engines import EngineError, _seed

SILENT_SECONDS = 120        # the server writes a line every few seconds; a load beside it may delay one
MAX_RESPONSE_BYTES = 101 * 1024 * 1024


def uses_speech_server(config):
    """Whether this program's local models run on the shared speech server."""
    from .served_design import uses_served_engine
    return uses_served_engine(config or {})


class ModelJob:
    """One open job on a server: its model stays loaded until ``close``."""

    def __init__(self, url, api_key, model, options, *, notify=None):
        self._address, self._key = urlsplit(url), api_key
        self._label = model
        self._lines = queue.Queue()
        self._dead = threading.Event()
        self._notify = notify or (lambda message: None)
        self.identity = None
        self._socket = None
        connection = self._connection(SILENT_SECONDS)
        try:
            connection.request("POST", "/v1/jobs", json.dumps({"model": model, "options": options}).encode(),
                               self._headers("application/json"))
            self._socket = connection.sock
            response = connection.getresponse()
            if response.status != 200:
                raise _refusal(response)
        except (OSError, http.client.HTTPException) as exc:
            self._end()
            raise _unavailable(f"The speech server gave no answer: {exc}") from None
        except BaseException:
            self._end()
            raise
        threading.Thread(target=self._read, args=(response,), daemon=True, name="speech-server-job").start()
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _connection(self, timeout):
        kind = http.client.HTTPSConnection if self._address.scheme == "https" else http.client.HTTPConnection
        return kind(self._address.hostname, self._address.port, timeout=timeout)

    def _headers(self, content_type):
        return {"Content-Type": content_type, **({"Authorization": f"Bearer {self._key}"} if self._key else {})}

    def _read(self, response):
        try:
            with response:
                for line in response:
                    self._lines.put(json.loads(line))
        except (OSError, ValueError, http.client.HTTPException):
            pass
        self._dead.set()
        self._lines.put(None)

    def _wait_ready(self):
        """Until the model is loaded; says what it waits for, and stops when a person asks."""
        from .interrupts import stop_if_requested
        words = None
        try:
            while True:
                stop_if_requested()
                waiting_for(words)      # raises when the person cancelled this job
                try:
                    line = self._lines.get(timeout=0.25)
                except queue.Empty:
                    continue
                if not isinstance(line, dict):
                    raise _unavailable("The speech server stopped before the voice designer was loaded")
                if line.get("state") == "ready":
                    if words is not None:
                        waiting_for(words)
                    self.id, self.identity = line.get("job"), line.get("identity")
                    return
                if line.get("state") == "failed":
                    message = str(line.get("error") or "unknown error")
                    raise _unavailable(message) if line.get("unavailable") else EngineError(message)
                if isinstance(line.get("words"), str) and line["words"] != words:
                    words = line["words"]
                    self._notify(words)
        finally:
            waiting_for(None)

    def ask(self, op, values, audio, seconds):
        """One recording: ``(wav bytes, metadata)``. Stopping here ends the job, and the server its work."""
        import msgpack
        from .interrupts import stop_if_requested
        data = msgpack.packb({"op": op, "values": values, "audio": audio}, use_bin_type=True)
        answers = queue.Queue()

        def post():
            connection = self._connection(seconds)
            try:
                connection.request("POST", f"/v1/jobs/{self.id}", data, self._headers("application/msgpack"))
                response = connection.getresponse()
                answers.put(_refusal(response) if response.status != 200 else response.read(MAX_RESPONSE_BYTES + 1))
            except (OSError, http.client.HTTPException) as exc:
                answers.put(EngineError(f"The speech server gave no answer: {type(exc).__name__}: {exc}"))
            finally:
                connection.close()
        threading.Thread(target=post, daemon=True, name="speech-server-recording").start()
        try:
            while True:
                stop_if_requested()
                try:
                    answer = answers.get(timeout=0.25)
                    break
                except queue.Empty:
                    continue
        except BaseException:
            self.close()
            raise
        if isinstance(answer, Exception):
            raise answer
        try:
            reply = msgpack.unpackb(answer, raw=False, strict_map_key=True)
        except (ValueError, TypeError):
            reply = None
        if (len(answer) > MAX_RESPONSE_BYTES or not isinstance(reply, dict) or not isinstance(reply.get("audio"), bytes)
                or not isinstance(reply.get("metadata"), dict)):
            raise EngineError("The speech server returned an unreadable recording")
        return reply["audio"], reply["metadata"]

    @property
    def open(self):
        return not self._dead.is_set()

    def _end(self):
        connection, self._socket = self._socket, None
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)   # the server sees the job end; the reading thread too
            except OSError:
                pass

    def close(self):
        self._end()
        self._dead.set()


def _refusal(response):
    try:
        error = json.loads(response.read(64 * 1024))["error"]
        message, unavailable = str(error["message"]), error.get("unavailable") is True
    except (ValueError, KeyError, TypeError, AttributeError):
        message, unavailable = f"The speech server refused (HTTP {response.status})", False
    return _unavailable(message) if unavailable or response.status in (401, 503) else EngineError(message)


def _unavailable(message):
    from .workflow import DesignerUnavailable
    return DesignerUnavailable(message)


class ServedDesigner:
    """One local model as a voice designer, run by the speech server."""

    capabilities = {"voice_design": True}

    def __init__(self, name, settings, config, *, notify=None, resolve=None):
        from .local_designers import LocalDesigner
        # What it is and whether it is installed; it never starts a model here.
        self._local = LocalDesigner(name, settings)
        self.spec, self.settings = self._local.spec, self._local.settings
        self._config, self._notify, self._resolve = config, notify, resolve
        self._job = None

    @property
    def identity(self):
        return self._local.identity

    def check(self):
        """Refuse before anything is changed when it is not installed. A model in use is waited for, not refused."""
        from .local_designers import not_installed
        words = not_installed(self.spec.name, self.settings)
        if words:
            raise _unavailable(words)

    def create_voice(self, description, text, output_path, *, seed):
        return self._speak("design", {"description": description, "text": text, "seed": seed}, {}, output_path)

    def speak_clip(self, description, text, output_path, *, seed, first):
        if not isinstance(first, dict) or not first.get("audio") or not first.get("text"):
            raise EngineError("The first reference clip's recording is needed for this voice's other clips")
        from .stored_audio import materialize
        with materialize(first["audio"]) as recording:
            audio = Path(recording).read_bytes()
        return self._speak("continue", {"description": description, "text": text, "seed": seed,
                                        "first_text": first["text"]}, {"first": audio}, output_path)

    def change(self, tuning, clips, text, output_path, *, seed):
        """The voice of the recordings ``clips``, changed as ``tuning`` says, saying ``text`` (``CHANGERS``).

        The clips go with every recording, so the job needs no state of its own on the server.
        """
        from .stored_audio import materialize
        audio = {}
        for index, clip in enumerate(clips, 1):
            with materialize(clip) as recording:
                audio[f"clip-{index:02d}"] = Path(recording).read_bytes()
        return self._speak("change", {"tuning": tuning, "text": text, "seed": seed}, audio, output_path)

    def _speak(self, op, values, audio, output_path):
        from .fish_http import FishHTTPError, inspect_wav
        from .local_designers import MAX_DESCRIPTION, MAX_TEXT, REQUEST_SECONDS, _check_words
        if "description" in values:
            _check_words(values["description"], "Voice description", MAX_DESCRIPTION)
        _check_words(values["text"], "Sample text", MAX_TEXT)
        _seed(values["seed"])
        output_path = Path(output_path)
        if output_path.exists():
            raise EngineError(f"Audio output already exists: {output_path}")
        recording, metadata = self._opened().ask(op, values, audio, REQUEST_SECONDS)
        rate, count = metadata.get("sample_rate"), metadata.get("sample_count")
        if type(rate) is not int or rate <= 0 or type(count) is not int or count < math.ceil(rate * 0.1):
            raise EngineError(f"{self.spec.label} returned empty or malformed audio")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        staged = output_path.with_name(f".{output_path.stem}-receiving{output_path.suffix}")
        try:
            staged.write_bytes(recording)
            inspect_wav(staged)
            os.link(staged, output_path)    # never overwrites
        except FishHTTPError as exc:
            raise EngineError(str(exc)) from None
        except FileExistsError:
            raise EngineError(f"Audio output already exists: {output_path}") from None
        finally:
            staged.unlink(missing_ok=True)
        return {**metadata, "designer": self.identity}

    def _opened(self):
        if self._job is not None and not self._job.open:
            self._job = None        # the server ended it (stopped, restarted): ask again
        if self._job is None:
            from .auto_serve import AutoServeError, switching_server
            resolve = self._resolve or switching_server
            try:
                url, key = resolve(self._config, notify=self._notify)
            except AutoServeError as exc:
                raise _unavailable(str(exc)) from None
            job = ModelJob(url, key, self.spec.name, {name: self.settings[name] for name in self.spec.options},
                           notify=self._notify)
            if job.identity != json.loads(json.dumps(self.identity)):
                job.close()
                raise _unavailable(f"The local speech server has a different {self.spec.label} than this "
                                   "configuration: its model files or their folder differ")
            self._job = job
        return self._job

    def release_model(self):
        """This voice is made: the server may give the memory to another model."""
        job, self._job = self._job, None
        if job is not None:
            job.close()

    close = release_model


def model_words(config):
    """What the local speech server has loaded, in plain words for a screen; ``None`` when none is running."""
    from .auto_serve import AutoServeError, server_status
    try:
        status = server_status(config)
    except AutoServeError:
        return None
    if status["state"] == "absent":
        return None
    health = status.get("health") or {}
    if status["state"] == "ready" and isinstance(health.get("models"), dict):
        return str(health["models"].get("words"))
    return "the speech server is starting" if status["state"] != "ready" else (
        "the speech server runs older code and cannot switch models")


class ModelWatch:
    """Keeps ``model_words`` current for a screen, on its own thread; ``changed()`` runs when they change."""

    def __init__(self, config, changed, *, seconds=3.0):
        self.words = None
        self._config, self._changed, self._seconds = deepcopy(config), changed, seconds
        self._stopped = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name="speech-model-watch").start()

    def _watch(self):
        while True:
            words = model_words(self._config)
            if words != self.words:
                self.words = words
                self._changed()
            if self._stopped.wait(self._seconds):
                return

    def stop(self):
        self._stopped.set()
