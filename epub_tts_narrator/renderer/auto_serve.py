"""Discover or spawn a local ``serve`` worker for small interactive jobs.

Pronunciation previews and ``pronounce-name`` auditions synthesize a few short
clips. Loading a private Drama 3 MLX engine per process can exhaust memory
while a render is already running, so with ``server.auto_start`` these jobs
reuse a running local ``serve`` worker on ``server.port`` and, when none is
running, start one as a detached loopback child (``--host 127.0.0.1``, so a
config whose ``server.host`` is broader never widens the auto-spawned bind)
that exits itself after ``server.idle_timeout_seconds`` (see
``server._idle_watchdog``). It starts with nothing loaded: each model loads when
it is first asked for (``model_seat``). ``switching_server`` finds or starts it
for a job on another model than Drama 3.

Caveat: ``/health`` advertises the wire protocol and the model family but not
the full engine identity, so protocol + model is the accepted compatibility
check here. A port owned by any other process fails closed; nothing is ever
killed. A server whose loaded renderer code changed on disk after it started
(``/health`` ``code_changed``) is asked to stop (``POST /v1/shutdown``) and
started fresh when it has been idle for ``REPLACE_IDLE_SECONDS``; a busy one
is used as it is. ``server_status``/``stop_server`` back
``audiobook-render local-server``.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .engines import EngineError


SPAWN_READY_SECONDS = 300.0  # its imports and, on an older server, a cold model load
STOP_WAIT_SECONDS = 120.0  # requests already accepted finish before the process exits
# A server idle this long is not between two requests of a running render, so
# it can be replaced when it runs older code.
REPLACE_IDLE_SECONDS = 60.0
SPAWN_POLL_SECONDS = 1.0
_PROBE_TIMEOUT_SECONDS = 5.0
_MAX_HEALTH_BYTES = 1024 * 1024
LOG_TAIL_CHARACTERS = 2000


class _NoRedirects(HTTPRedirectHandler):
    """Never follow a health redirect; the probe must not forward its key."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_PROBE_OPENER = build_opener(_NoRedirects())

# Probe outcomes for a port without a usable health answer.
_ABSENT = "absent"    # nothing is listening (connection refused)
_WARMING = "warming"  # something accepts connections but not health yet (model loading)


class AutoServeError(EngineError):
    """The local auto-serve worker could not be resolved; fail closed."""


def _cache_root():
    return Path.home() / ".cache" / "epub-tts-narrator"


def _probe(port, *, api_key="", timeout=_PROBE_TIMEOUT_SECONDS):
    """One ``GET /health`` probe: a health dict, ``_ABSENT`` or ``_WARMING``.

    Any HTTP answer that is not our health object raises: the port belongs to
    a foreign process and spawning would be wrong.
    """
    request = Request(f"http://127.0.0.1:{port}/health")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with _PROBE_OPENER.open(request, timeout=timeout) as response:
            body = response.read(_MAX_HEALTH_BYTES)
    except HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 401:
            raise AutoServeError(f"A renderer serve worker on port {port} uses a different server.api_key; "
                                 "run this command with the server's config, or free the port or change server.port") from None
        raise AutoServeError(f"Port {port} answers but is not a renderer serve worker (HTTP {code}); "
                             "free the port or change server.port") from None
    except URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, TimeoutError):
            return _WARMING
        if isinstance(reason, OSError):
            return _ABSENT
        raise AutoServeError(f"Port {port} could not be probed ({type(reason).__name__})") from exc
    except TimeoutError:
        return _WARMING
    except OSError:
        return _ABSENT
    try:
        health = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise AutoServeError(f"Port {port} answers but did not return a health object; "
                             "free the port or change server.port") from None
    if not isinstance(health, dict):
        raise AutoServeError(f"Port {port} answers but did not return a health object; "
                             "free the port or change server.port")
    return health


def _expected_models(config):
    """The /health model values this configuration's engine accepts."""
    from .drama3_models import DEFAULT_DRAMA3_MODEL, get_drama3_model
    selected = (config.get("engine") or {}).get("model", DEFAULT_DRAMA3_MODEL)
    repo = get_drama3_model(selected).repo
    return ({"drama-3", DEFAULT_DRAMA3_MODEL} if repo == DEFAULT_DRAMA3_MODEL else {repo})


def _client_model(config):
    from .drama3_models import DEFAULT_DRAMA3_MODEL
    selected = (config.get("engine") or {}).get("model", DEFAULT_DRAMA3_MODEL)
    return "drama-3" if selected == DEFAULT_DRAMA3_MODEL else selected


def _client_sampling(config):
    from .config import SAMPLING_DEFAULTS
    engine = config.get("engine") or {}
    return {key: engine.get(key, value) for key, value in SAMPLING_DEFAULTS.items()}


def _verified_client(config, port, health, *, api_key=""):
    """Build the pool-style client after the health body proves compatibility."""
    from .fish_http import PROTOCOL, FishHTTPEngine
    if health.get("protocol") != PROTOCOL:
        raise AutoServeError(f"Port {port} answers but is not a renderer serve worker "
                             f"(protocol {health.get('protocol')!r}); free the port or change server.port")
    expected = _expected_models(config)
    if health.get("model") not in expected:
        raise AutoServeError(f"The serve worker on port {port} provides model {health.get('model')!r} but this "
                             f"configuration uses {sorted(expected)}; change server.port or the worker's engine.model")
    return FishHTTPEngine(_client_settings(config, port, api_key), sampling=_client_sampling(config))


def _client_settings(config, port, api_key=""):
    return {"url": f"http://127.0.0.1:{port}/v1/tts", "protocol": "fish_inline", "name": "local-serve",
            "model": _client_model(config), "api_key": api_key,
            "timeout_seconds": (config.get("server") or {}).get("request_timeout_seconds", 600)}


@contextmanager
def _exclusive_spawn_lock(port):
    """Serialize discover-or-spawn across processes; the lock file is never deleted."""
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    handle = open(root / f"auto-serve-{port}.lock", "a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        handle.close()


def _wait_ready(port, budget, *, child=None, api_key=""):
    """Poll /health until a serve worker answers, the budget ends, or a spawned child exits."""
    deadline = time.monotonic() + budget
    while True:
        health = _probe(port, api_key=api_key)
        if isinstance(health, dict):
            return health
        if child is not None and child.poll() is not None:
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(SPAWN_POLL_SECONDS)


def _log_tail(log_path, limit=LOG_TAIL_CHARACTERS):
    try:
        data = Path(log_path).read_bytes()[-limit:]
    except OSError:
        return "(the log could not be read)"
    return data.decode("utf-8", errors="replace").strip() or "(the log is empty)"


def _write_state_note(root, port, pid):
    note = {"pid": pid, "port": port,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    path = root / f"auto-serve-{port}.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _check_model_available(config):
    checkpoint = (config.get("engine") or {}).get("checkpoint")
    if not checkpoint or not Path(str(checkpoint)).exists():
        raise AutoServeError("server.auto_start needs the local Drama 3 model: set engine.checkpoint to the "
                             "downloaded model directory (audiobook-render doctor checks it)")


def _spawn_and_connect(config, port, notify=None):
    config_path = config.get("_config_path")
    if not config_path:
        raise AutoServeError("server.auto_start did not record the configuration file path; start the server "
                             "manually with audiobook-render serve")
    _check_model_available(config)
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / f"serve-{port}.log"
    from .server_config import ensure_server_api_key
    try:
        # The spawned serve generates and saves a key when missing (the serve
        # CLI does this unconditionally); ensure it here so the readiness
        # probes and this client speak the same key the child will use.
        api_key, _ = ensure_server_api_key(Path(config_path))
    except (OSError, ValueError) as exc:
        raise AutoServeError(f"Could not prepare server.api_key for the local serve worker "
                             f"({type(exc).__name__}); start the server manually with audiobook-render serve") from exc
    rows = max([config["server"].get("batch_rows", 1)]
               + [worker.get("concurrency", 1) for worker in config.get("render_pool", {}).get("workers", [])
                  if worker["type"] == "local"])
    command = [sys.executable, "-m", "epub_tts_narrator.renderer", "serve",
               "--config", str(config_path), "--host", "127.0.0.1", "--port", str(port),
               "--batch-rows", str(rows),
               "--idle-timeout", str(config["server"].get("idle_timeout_seconds") or 600)]
    if notify is not None:
        notify(f"No local serve worker on port {port}; starting one on loopback (log: {log_path}).")
    try:
        with open(log_path, "ab") as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     start_new_session=True)
    except OSError as exc:
        raise AutoServeError(f"Could not start the local serve worker on port {port} "
                             f"({type(exc).__name__}); its log is {log_path}") from exc
    _write_state_note(root, port, child.pid)
    health = _wait_ready(port, SPAWN_READY_SECONDS, child=child, api_key=api_key)
    if isinstance(health, dict):
        if notify is not None:
            notify(f"Local serve worker on port {port} is ready.")
        return _verified_client(config, port, health, api_key=api_key)
    raise AutoServeError(f"The local serve worker on port {port} did not become ready within "
                         f"{SPAWN_READY_SECONDS:g}s; check its log {log_path}. Last lines:\n{_log_tail(log_path)}")


def _port_and_key(config):
    server = config.get("server") or {}
    from .config import DEFAULT_SERVE_PORT
    port = int(server.get("port", DEFAULT_SERVE_PORT))
    api_key = server.get("api_key", "")
    if not api_key and config.get("_config_path"):
        import tomllib
        with open(config["_config_path"], "rb") as source:
            api_key = (tomllib.load(source).get("server") or {}).get("api_key", "")
    return port, api_key


def older_code(health):
    """Whether our ready serve worker runs older code than this checkout (one too old to say counts too).

    A foreign answer on the port is never "older": the compatibility check refuses it instead.
    """
    from .fish_http import PROTOCOL
    if health.get("protocol") != PROTOCOL:
        return False
    changed = health.get("code_changed")
    return not isinstance(changed, list) or bool(changed)


def server_status(config):
    """Read-only facts about the local auto-start server; never starts or stops anything."""
    port, api_key = _port_and_key(config)
    root = _cache_root()
    status = {"port": port, "log": str(root / f"serve-{port}.log"),
              "idle_timeout_seconds": (config.get("server") or {}).get("idle_timeout_seconds") or 600}
    health = _probe(port, api_key=api_key)
    if isinstance(health, dict):
        status.update(state="ready", health=health)
    else:
        status["state"] = "loading" if health == _WARMING else "absent"
    try:
        status["spawned"] = json.loads((root / f"auto-serve-{port}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return status


def stop_server(config, *, force=False, wait=STOP_WAIT_SECONDS, notify=None):
    """Ask the local server to stop and wait until its port is free; returns False when nothing was running.

    A server that is working refuses unless ``force`` (its accepted requests
    still finish). Nothing is killed: a server too old to accept a stop says so.
    """
    port, api_key = _port_and_key(config)
    if not isinstance(_probe(port, api_key=api_key), dict):
        if _probe(port, api_key=api_key) == _ABSENT:
            return False
        raise AutoServeError(f"The server on port {port} is still loading; stop it once it is ready")
    request = Request(f"http://127.0.0.1:{port}/v1/shutdown", data=b"", method="POST")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    if force:
        request.add_header("X-Audiobook-Force", "1")
    try:
        with _PROBE_OPENER.open(request, timeout=_PROBE_TIMEOUT_SECONDS) as response:
            response.read(_MAX_HEALTH_BYTES)
    except HTTPError as exc:
        code = exc.code
        try:
            body = json.loads(exc.read(_MAX_HEALTH_BYTES).decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            body = {}
        finally:
            exc.close()
        if code == 409:
            requests = (body.get("work") or {}).get("requests", "some")
            raise AutoServeError(f"The local speech server is working on {requests} request(s) (a render or "
                                 "preview is using it); --force stops it anyway, and a render starts it again") from None
        if code == 404:
            raise AutoServeError("This local speech server is older than the stop command. Stop it with: "
                                 f"pkill -f 'epub_tts_narrator.renderer serve .*--port {port}'") from None
        raise AutoServeError(f"The local speech server refused to stop (HTTP {code})") from None
    except (URLError, OSError) as exc:
        raise AutoServeError(f"Could not reach the local speech server on port {port} ({type(exc).__name__})") from None
    if notify is not None:
        notify(f"Stopping the local speech server on port {port}…")
    deadline = time.monotonic() + wait
    while _probe(port, api_key=api_key) != _ABSENT:
        if time.monotonic() >= deadline:
            raise AutoServeError(f"The local speech server on port {port} has not stopped after {wait:g}s; "
                                 f"its log is {_cache_root() / f'serve-{port}.log'}")
        time.sleep(SPAWN_POLL_SECONDS)
    return True


def unload_models(config):
    """Have the local server free its models' memory while it goes on running; what it unloaded, by name.

    ``AutoServeError`` says why not: something uses the model, or the server is too old. None running: nothing.
    """
    port, api_key = _port_and_key(config)
    health = _probe(port, api_key=api_key)
    if health == _ABSENT:
        return []
    if not isinstance(health, dict):
        raise AutoServeError(f"The server on port {port} is still starting")
    if not isinstance(health.get("models"), dict):
        raise AutoServeError("The local speech server runs older code that cannot unload its model; it is replaced "
                             "when a render, cast or preview next needs it and nothing has used it for a minute")
    request = Request(f"http://127.0.0.1:{port}/v1/models/unload", data=b"", method="POST")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with _PROBE_OPENER.open(request, timeout=STOP_WAIT_SECONDS) as response:
            return list(json.loads(response.read(_MAX_HEALTH_BYTES)).get("unloaded") or [])
    except HTTPError as exc:
        try:
            words = str(json.loads(exc.read(_MAX_HEALTH_BYTES))["error"]["message"])
        except (OSError, ValueError, KeyError, TypeError):
            words = f"HTTP {exc.code}"
        finally:
            exc.close()
        raise AutoServeError("Not unloaded: " + words if exc.code == 409 else
                             f"The local speech server could not unload its model: {words}") from None
    except (OSError, ValueError) as exc:
        raise AutoServeError(f"The local speech server gave no answer ({type(exc).__name__})") from None


def _replace_if_older(config, port, health, api_key, notify):
    """Stop an idle server running older code; True when it was stopped (the caller starts a fresh one)."""
    if not older_code(health):
        return False
    idle = health.get("idle_seconds")
    working = (health.get("work") or {}).get("requests", 0)
    if working or (isinstance(idle, (int, float)) and idle < REPLACE_IDLE_SECONDS):
        if notify is not None:
            notify(f"The local speech server on port {port} runs older code but is in use; it is replaced once "
                   "idle (just server restart replaces it now).")
        return False
    if notify is not None:
        notify(f"The local speech server on port {port} runs older code; starting a fresh one.")
    try:
        return stop_server(config, notify=None)
    except AutoServeError as exc:
        if notify is not None:
            notify(f"Could not replace it: {exc}")
        return False


def server_absent(config):
    """Whether nothing listens on the auto-start port (the server is gone, not merely busy or loading)."""
    port, api_key = _port_and_key(config)
    return _probe(port, api_key=api_key) == _ABSENT


def resolve_small_job_engine(config, notify=None):
    """Return a client engine for the local serve worker, starting one if needed.

    Probes ``http://127.0.0.1:{server.port}/health``; a compatible worker
    becomes a ``FishHTTPEngine`` client. Otherwise, under an exclusive lock,
    the port is re-probed (another client may have spawned a worker), a
    warming worker is waited for, and only a truly absent port spawns a
    detached ``audiobook-render serve`` child from ``config["_config_path"]``.
    Raises ``AutoServeError`` with the serve log path when spawning or
    readiness fails, and never kills or reconfigures a foreign process.
    """
    if (config.get("engine") or {}).get("type", "drama3_mlx") != "drama3_mlx":
        raise AutoServeError("server.auto_start reuses the local Drama 3 serve worker, so it requires "
                             "engine.type = drama3_mlx")
    port, api_key = _port_and_key(config)
    health = _probe(port, api_key=api_key)
    if isinstance(health, dict) and not older_code(health):
        return _verified_client(config, port, health, api_key=api_key)
    with _exclusive_spawn_lock(port):
        health = _probe(port, api_key=api_key)
        if isinstance(health, dict) and _replace_if_older(config, port, health, api_key, notify):
            health = _probe(port, api_key=api_key)
        if isinstance(health, dict):
            return _verified_client(config, port, health, api_key=api_key)
        if health == _WARMING:
            # Another client (or an operator) started a worker that is still
            # loading its model; wait for it instead of spawning a second one.
            health = _wait_ready(port, SPAWN_READY_SECONDS, api_key=api_key)
            if isinstance(health, dict):
                return _verified_client(config, port, health, api_key=api_key)
            raise AutoServeError(f"The serve worker on port {port} did not become ready within "
                                 f"{SPAWN_READY_SECONDS:g}s; start it manually with audiobook-render serve "
                                 "to see its startup error")
        return _spawn_and_connect(config, port, notify=notify)


def _say_waiting(words):
    """One step of waiting: ``words`` shown with the cast's job, which a person can cancel; Ctrl-C stops it too."""
    from epub_tts_narrator.tui_jobs import waiting_for
    from .interrupts import stop_if_requested
    stop_if_requested()
    waiting_for(words)


OLD_SERVER_WORDS = (f"The local speech server runs older code that cannot switch models, and it is in use. It is "
                    f"replaced by itself once nothing has used it for {REPLACE_IDLE_SECONDS:g} seconds.")


def switching_server(config, notify=None):
    """``(url, api_key)`` of the local server that loads any installed speech model, started if none runs.

    One too old to switch models says nothing of ``models`` in ``/health``. It is
    replaced once nothing has used it for ``REPLACE_IDLE_SECONDS``, and waited
    for until then: never used, and never stopped while it works.
    """
    from .fish_http import PROTOCOL
    port, api_key = _port_and_key(config)
    told = False
    try:
        while True:
            health = _probe(port, api_key=api_key)
            if not isinstance(health, dict):
                engine = resolve_small_job_engine(config, notify=notify)
                return engine.url.rsplit("/v1/", 1)[0], engine.api_key
            if health.get("protocol") != PROTOCOL:
                raise AutoServeError(f"Port {port} answers but is not a renderer serve worker "
                                     f"(protocol {health.get('protocol')!r}); free the port or change server.port")
            if isinstance(health.get("models"), dict):
                return f"http://127.0.0.1:{port}", api_key
            idle = health.get("idle_seconds")
            if not (health.get("work") or {}).get("requests") and not (
                    isinstance(idle, (int, float)) and idle < REPLACE_IDLE_SECONDS):
                if notify is not None:
                    notify(f"The local speech server on port {port} runs older code; starting a fresh one.")
                with _exclusive_spawn_lock(port):
                    if "models" not in (_probe(port, api_key=api_key) or {}):
                        stop_server(config)
                continue
            if notify is not None and not told:
                notify(OLD_SERVER_WORDS)
                told = True
            _say_waiting(OLD_SERVER_WORDS)
            time.sleep(SPAWN_POLL_SECONDS)
    finally:
        if told:
            from epub_tts_narrator.tui_jobs import waiting_for
            waiting_for(None)


def shared_worker_config(config):
    """Route configured local slots to the same server interactive clients use."""
    workers = config.get("render_pool", {}).get("workers", [])
    if (not config.get("_config_path") or not config.get("server", {}).get("auto_start", True)
            or config.get("engine", {}).get("type") != "drama3_mlx"
            or not any(worker["type"] == "local" for worker in workers)):
        return config
    settings = {**config, "server": dict(config["server"])}
    settings["server"]["batch_rows"] = max(worker.get("concurrency", 1) for worker in workers
                                           if worker["type"] == "local")
    from .config import starts_off
    if all(starts_off(config, worker) for worker in workers if worker["type"] == "local"):
        # Turned off from the start (--no-local): route to the server without starting it; the pool
        # starts it when a person turns the worker on.
        port, api_key = _port_and_key(settings)
        client = _client_settings(settings, port, api_key)
    else:
        engine = resolve_small_job_engine(settings)
        client = {"url": engine.url, "api_key": engine.api_key, "protocol": engine.protocol,
                  "model": engine.model, "timeout_seconds": engine.timeout}
    routed = []
    for worker in workers:
        if worker["type"] == "local":
            # auto_serve: the pool starts this server again if it disappears mid-render.
            routed.append({**worker, "type": "fish_http", "url": client["url"],
                           "api_key": client["api_key"], "protocol": client["protocol"],
                           "model": client["model"], "multi_speaker": True,
                           "timeout_seconds": client["timeout_seconds"], "auto_serve": True})
        else:
            routed.append(worker)
    return {**config, "_auto_serve": settings,
            "render_pool": {**config["render_pool"], "workers": routed}}
