"""The cast tool's Drama 3 on the shared local ``serve`` worker instead of a second copy in its own process.

Rendering and pronunciation already send their takes to the loopback worker
``auto_serve`` starts or finds (``server.auto_start``). Casting also designs
new voices from a description, which a reference-cloning client cannot do, so
``ServedDrama3`` adds ``serve``'s ``POST /v1/design`` (``engine.create_voice``
run on the worker's model) to the ordinary ``FishHTTPEngine`` client.

Casting also builds its engine only for identities (a hosted designer makes the
voice, the engine only binds it), so nothing reaches the worker until audio is
made: identities come from the configured engine, which loads no weights
before it generates. On first use the worker's own engine (``GET /v1/engine``)
must be the same model and weights; a worker that is not is refused, never
used under another identity.
"""

from __future__ import annotations

from copy import deepcopy
import http.client
import json
import os
from pathlib import Path
import socket
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from .engines import EngineError

QUEUE_FULL_RETRY_SECONDS = 2
# A design decodes one sample line; the worker may first finish takes queued before it.
DESIGN_TIMEOUT_SECONDS = 900
MAX_RESPONSE_BYTES = 101 * 1024 * 1024
# What must agree between the configured engine and the worker's.
SAME_ENGINE = ("engine", "model", "checkpoint_files_sha256")

OLDER_SERVER = ("The local speech server runs older code that cannot design voices, and it is in use. It is replaced "
                "by itself once nothing has used it for a minute; cast again then")


class ServedDrama3:
    """The configured Drama 3 engine's identities, with its audio made on the shared ``serve`` worker."""

    def __init__(self, local, config, notify=None, *, resolve=None):
        self.local = local          # the configured engine: identities only, never asked to generate
        self.config = config
        self.notify = notify
        self._resolve = resolve
        self._client = None
        self._lock = threading.Lock()

    @property
    def identity(self):
        return self.local.identity

    @property
    def voice_design_identity(self):
        return deepcopy(getattr(self.local, "voice_design_identity", self.local.identity))

    @property
    def voice_binding_identity(self):
        return deepcopy(getattr(self.local, "voice_binding_identity", self.local.identity))

    @property
    def capabilities(self):
        return self.local.capabilities

    def client(self):
        """The worker's client, found or started on first use and checked to run this engine."""
        with self._lock:
            if self._client is None:
                resolve = self._resolve
                if resolve is None:
                    from .auto_serve import resolve_small_job_engine as resolve
                client = resolve(self.config, notify=self.notify)
                from .fish_http import FishHTTPError
                try:
                    details = client._get_json(client.url.rsplit("/v1/", 1)[0] + "/v1/engine")
                except FishHTTPError as exc:
                    if exc.status == 404:
                        raise EngineError(OLDER_SERVER) from None
                    raise
                served, own = details.get("identity"), self.local.identity
                if not isinstance(served, dict) or not isinstance(details.get("capabilities"), dict):
                    raise EngineError("The local Drama 3 server did not describe its engine")
                if any(served.get(key) != own.get(key) for key in SAME_ENGINE):
                    raise EngineError("The local Drama 3 server runs a different model or weights than this "
                                      "configuration; restart it (just server restart) when it is idle")
                self._client = (client, details["capabilities"])
            return self._client

    def synthesize(self, *args, **kwargs):
        """Clone a saved voice (derived voices, group previews): an ordinary take on the worker."""
        return self.client()[0].synthesize(*args, **kwargs)

    def create_voice(self, description, text, output_path, *, seed):
        """Design ``text`` in a voice described by ``description`` on the worker; same contract as Drama 3's."""
        import msgpack
        from .fish_http import FishHTTPError, _NoRedirect, inspect_wav, redact
        output_path = Path(output_path)
        if output_path.exists():
            raise EngineError(f"Audio output already exists: {output_path}")
        data = json.dumps({"description": description, "text": text, "seed": seed},
                          ensure_ascii=False).encode()
        client, capabilities = self.client()
        if not capabilities.get("voice_design"):
            raise EngineError("The local server's engine does not design voices")
        url = client.url.rsplit("/v1/", 1)[0] + "/v1/design"
        deadline = time.monotonic() + DESIGN_TIMEOUT_SECONDS
        while True:
            request = Request(url, data=data, method="POST",
                              headers=client._headers("application/json"))
            try:
                with build_opener(_NoRedirect()).open(request, timeout=DESIGN_TIMEOUT_SECONDS) as response:
                    body = response.read(MAX_RESPONSE_BYTES + 1)
                break
            except HTTPError as exc:
                detail = _error_message(exc)
                exc.close()
                if exc.code == 503 and time.monotonic() + QUEUE_FULL_RETRY_SECONDS < deadline:
                    time.sleep(QUEUE_FULL_RETRY_SECONDS)  # the worker's queue is full: nothing was generated
                    continue
                if exc.code == 404:
                    raise EngineError(OLDER_SERVER) from None
                raise EngineError(redact(f"Voice design on the local server failed (HTTP {exc.code}): {detail}",
                                         client.api_key)) from None
            except (URLError, TimeoutError, socket.timeout, http.client.HTTPException, OSError) as exc:
                raise EngineError(redact(f"Voice design on the local server got no answer: {exc}",
                                         client.api_key)) from None
        if len(body) > MAX_RESPONSE_BYTES:
            raise EngineError("The local server's voice design answer is too large")
        try:
            reply = msgpack.unpackb(body, raw=False, strict_map_key=True)
        except (ValueError, TypeError):
            reply = None
        if (not isinstance(reply, dict) or not isinstance(reply.get("audio"), bytes) or not reply["audio"]
                or not isinstance(reply.get("metadata"), dict)):
            raise EngineError("The local server returned an invalid voice design answer")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        staged = output_path.with_name(f".{output_path.stem}-receiving{output_path.suffix}")
        try:
            staged.write_bytes(reply["audio"])
            inspect_wav(staged)
            os.link(staged, output_path)  # never overwrite: the same exclusive publication as Drama 3's
        except FishHTTPError as exc:
            raise EngineError(str(exc)) from None
        except FileExistsError:
            raise EngineError(f"Audio output already exists: {output_path}") from None
        finally:
            staged.unlink(missing_ok=True)
        return reply["metadata"]

    def close(self):
        """Release the configured engine (it loaded nothing); the worker is shared and outlives the cast tool."""
        close = getattr(self.local, "close", None)
        if callable(close):
            close()


def _error_message(exc):
    try:
        body = json.loads(exc.read(64 * 1024))
        return str(body["error"]["message"])
    except (ValueError, KeyError, TypeError, OSError):
        return "no details"


def served_engine(config, notify=None):
    """The cast tool's engine: the configured one for identities, its audio made on the shared worker."""
    from .engines import create_engine
    return ServedDrama3(create_engine(deepcopy(config["engine"])), config, notify)


def uses_served_engine(config):
    """Whether the cast tool's Drama 3 should be the shared local worker rather than its own copy."""
    return bool(config.get("_config_path") and (config.get("server") or {}).get("auto_start", True)
                and (config.get("engine") or {}).get("type", "drama3_mlx") == "drama3_mlx")
