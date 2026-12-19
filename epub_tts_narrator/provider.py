"""Small client with opt-in bounded retries for transient request failures.

With ``connection_wait`` a lost connection (no network, DNS, refused, reset,
unreachable, timed out or stalled) pauses every request the client makes until
the API answers again, instead of failing the run; see ``_ConnectionWait``.
"""

from __future__ import annotations

import ipaddress
import errno
import json
import logging
import math
import random
import socket
import ssl
import threading
import time
import uuid
from email.utils import parsedate_to_datetime
from http.client import HTTPException, IncompleteRead, RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_ERROR_BYTES = 64 * 1024
_MAX_STREAM_LINE_BYTES = 1024 * 1024
_TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_CONNECTION_ERRNOS = {
    errno.ETIMEDOUT, errno.ECONNRESET, errno.ECONNREFUSED,
    errno.ECONNABORTED, errno.EPIPE,
}
# What a machine whose network went away reports, besides the above.
_LOST_NETWORK_ERRNOS = _TRANSIENT_CONNECTION_ERRNOS | {
    errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EHOSTDOWN,
    errno.EADDRNOTAVAIL, errno.ENETRESET,
}
_NONRETRYABLE_CODES = {
    "insufficient_quota", "quota_exceeded", "billing_hard_limit_reached",
    "credits_exhausted", "invalid_api_key", "authentication_error",
    "permission_denied", "model_not_found", "context_length_exceeded",
}
_SAFE_ERROR_CODES = _NONRETRYABLE_CODES | {
    "concurrent_budget_exceeded", "tpm_uncached_exceeded", "rate_limit_exceeded",
    "rate_limit_error", "concurrency_limit_exceeded", "tpm_limit_exceeded",
    "tokens_per_minute_exceeded", "uncached_tpm_limit_exceeded", "server_error",
    "internal_server_error", "service_unavailable", "overloaded",
}
_RATE_LIMIT_HEADERS = {
    "X-TPM-Limit-Tokens": "tpm_tokens",
    "X-TPM-Limit-Max": "tpm_max",
    "X-Concurrent-Limit-Active": "concurrent_active",
    "X-Concurrent-Limit-Max": "concurrent_max",
}
_RATE_LIMIT_CODES = {
    "concurrent_budget_exceeded", "tpm_uncached_exceeded", "rate_limit_exceeded", "rate_limit_error",
    "concurrency_limit_exceeded", "tpm_limit_exceeded", "tokens_per_minute_exceeded",
    "uncached_tpm_limit_exceeded",
}
RESUME_SPACING_SECONDS = 5.0  # after a rate-limit pause, requests start again this far apart
UNATTENDED_CONNECTION_WAIT_SECONDS = 30 * 60.0  # without a terminal, one outage is waited for this long
STILL_WAITING_SECONDS = 300.0  # while the connection is lost, say so again this often
_PROBE_TIMEOUT_SECONDS = 10.0
_STOP_CHECK_SECONDS = 0.5
_LOGGER = logging.getLogger(__name__)
_DEFAULT_STREAM_OBSERVER = None
_JSON_INSTRUCTION = (
    "Return a single JSON object only, without Markdown code fences or "
    "surrounding commentary."
)


def _rate_limited(failure) -> bool:
    """A failure that says the account sent too much (a shared limit), not that this request failed."""
    return failure.status_code == 429 or failure.code in _RATE_LIMIT_CODES


class _RateLimitPause:
    """One pause shared by every request a client makes, so parallel workers back off together.

    When any request is told it is over a rate limit, every request waits out
    the same pause before it is sent (or sent again), instead of each retrying
    on its own timer and colliding with the others. Afterwards requests start
    again ``RESUME_SPACING_SECONDS`` apart until one succeeds, so the limit is
    not hit again at once by all of them. Without a rate limit nothing waits.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._resume_at = 0.0
        self._next_start = 0.0
        self._recovering = False

    def pause(self, delay: float) -> float:
        """Record a pause of ``delay`` seconds from now; return how long the caller must wait."""
        with self._lock:
            now = time.monotonic()
            self._recovering = True
            if now + delay >= self._resume_at:
                self._resume_at = self._next_start = now + delay
                return delay
            return self._resume_at - now  # another request already paused for longer

    def wait(self, waited_until: float = 0.0) -> float:
        """Wait, before sending, for a pause in effect; return when the request may be sent.

        ``waited_until`` is when the caller's own pause (already slept) ended.
        """
        with self._lock:
            now = max(time.monotonic(), waited_until)
            if not self._recovering and now >= self._resume_at:
                return now
            start = max(now, self._resume_at, self._next_start)
            if self._recovering:
                self._next_start = start + RESUME_SPACING_SECONDS
        if start > now:
            time.sleep(start - now)
        return start

    def succeeded(self, sent_at: float) -> None:
        """A request sent at ``sent_at`` succeeded; one sent after the pause ends the slow restart."""
        with self._lock:
            if sent_at >= self._resume_at:
                self._recovering = False


_waits_stopped = threading.Event()
_STOPPED_WORDS = "Stopped while waiting for the connection to the API."
_stopped_because = [_STOPPED_WORDS]
_reached_lock = threading.Lock()
_reached = set()   # API base URLs this process has had an answer from


def stop_connection_waits() -> None:
    """End every wait for a lost connection at once (a person stopped the run).

    Waiting requests fail with a ``ProviderError``; the interrupted command
    keeps its cached requests and checkpoints, so rerunning it continues.
    """
    _stopped_because[0] = _STOPPED_WORDS
    _waits_stopped.set()


def _give_up(message: str) -> None:
    """An unattended outage lasted too long: later lost connections in this command fail at once too."""
    _stopped_because[0] = message
    _waits_stopped.set()


def allow_connection_waits() -> None:
    """A new command starts: lost connections are waited for again."""
    _waits_stopped.clear()


def _mark_reached(base_url: str) -> None:
    with _reached_lock:
        _reached.add(base_url)


def _has_reached(base_url: str) -> bool:
    with _reached_lock:
        return base_url in _reached


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


class _ConnectionWait:
    """One wait for a lost connection, shared by every request a client makes.

    A request whose connection failed asks whether the API still answers at
    all (``probe``: any HTTP answer counts). When it does not, the connection
    is lost: every request of the client, new ones included, waits; one of
    them asks again after ``initial`` seconds, then twice as long each time up
    to ``maximum``, until the API answers (or a request succeeds). Then they
    are all sent again. Waiting never spends a retry or a repair attempt.
    ``limit`` seconds (``None``: as long as it takes) bound one outage; a
    person stops a wait with ``stop_connection_waits``.
    """

    def __init__(self, probe, *, limit, initial, maximum, notice, host):
        self._probe = probe
        self._limit = limit
        self._initial, self._maximum = initial, maximum
        self._notice = notice
        self._host = host
        self._cond = threading.Condition()
        self._down_since = None
        self._probing = False
        self._next_probe = 0.0
        self._probes = 0
        self._told = 0.0

    def lost(self) -> bool:
        """After a failed connection: True once a lost connection is back; False if the API answers."""
        with self._cond:
            down = self._down_since is not None
        if not down:
            if self._probe():
                return False
            with self._cond:
                if self._down_since is None:
                    now = time.monotonic()
                    self._down_since, self._probes, self._told = now, 0, now
                    self._next_probe = now + self._initial
                    self._say(self._lost_words())
        self.wait()
        return True

    def wait(self) -> None:
        """Before sending: wait while the connection is known to be lost."""
        while True:
            with self._cond:
                while True:
                    if self._down_since is None:
                        return
                    self._raise_if_stopped()
                    now = time.monotonic()
                    if self._limit is not None and now - self._down_since >= self._limit:
                        _give_up(f"The connection to the API was lost for {_clock(now - self._down_since)}, longer "
                                 "than a run without a terminal waits for it. Completed requests are saved; rerun "
                                 "when the connection is back to continue.")
                        self._raise_if_stopped()
                    if not self._probing:
                        self._probing = True
                        delay = max(0.0, self._next_probe - now)
                        if self._limit is not None:
                            delay = min(delay, max(0.0, self._down_since + self._limit - now))
                        break
                    self._cond.wait(_STOP_CHECK_SECONDS)
            back = asked = False
            try:
                if self._sleep(delay):
                    asked = True
                    back = self._probe()
            finally:
                with self._cond:
                    self._probing = False
                    if back:
                        if self._down_since is not None:
                            self._back_locked()
                    elif asked:
                        self._probes += 1
                        now = time.monotonic()
                        self._next_probe = now + self._delay()
                        if self._down_since is not None and now - self._told >= STILL_WAITING_SECONDS:
                            self._told = now
                            self._say(f"Still waiting for the connection to the API (lost {_clock(now - self._down_since)} "
                                      f"ago); trying again every {self._delay():g}s.")
                    self._cond.notify_all()

    def succeeded(self) -> None:
        """A request got through: the connection is there."""
        with self._cond:
            if self._down_since is not None:
                self._back_locked()
                self._cond.notify_all()

    def _back_locked(self):
        self._say(f"The connection to the API is back after {_clock(time.monotonic() - self._down_since)}; continuing.")
        self._down_since = None

    def _delay(self):
        return min(self._maximum, self._initial * 2 ** min(self._probes, 16))

    def _lost_words(self):
        how_long = ("for as long as it takes" if self._limit is None
                    else f"for up to {_clock(self._limit)}, as a run without a terminal does")
        return (f"Lost the connection to the API ({self._host}). Every request waits and tries again by itself "
                f"{how_long}: first in {self._initial:g}s, then up to every {self._maximum:g}s. Nothing done so far "
                "is lost; Ctrl-C stops, and completed requests stay saved for the rerun. "
                "(Check the internet connection, and provider.base_url if it never comes back.)")

    def _sleep(self, seconds):
        """Sleep before asking again; False when a request got through meanwhile (nothing to ask)."""
        end = time.monotonic() + seconds
        while True:
            self._raise_if_stopped()
            with self._cond:
                if self._down_since is None:
                    return False
            left = end - time.monotonic()
            if left <= 0:
                return True
            time.sleep(min(_STOP_CHECK_SECONDS, left))

    @staticmethod
    def _stopped():
        return _waits_stopped.is_set()

    def _raise_if_stopped(self):
        if self._stopped():
            raise ProviderError(_stopped_because[0])

    def _say(self, message):
        try:
            if self._notice is not None:
                self._notice(message)
            else:
                _LOGGER.warning("%s", message)
        except Exception:
            # Telling the person must never change request success or caching.
            return


class ProviderError(Exception):
    """An invalid configuration, transport failure, or unusable model response.

    ``connection`` marks a failure of the connection itself (no answer, reset,
    stalled), as opposed to an answer the API gave.
    """

    def __init__(self, message: str, *, status_code: int | None = None,
                 code: str | None = None, retryable: bool = False,
                 retry_after_seconds: float | None = None,
                 rate_limits: dict[str, int | float] | None = None,
                 connection: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.code = code if isinstance(code, str) and code in _SAFE_ERROR_CODES else None
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.rate_limits = dict(rate_limits or {})
        self.connection = connection


def set_default_stream_observer(observer):
    """Set the process-wide stream observer used by newly created clients."""
    global _DEFAULT_STREAM_OBSERVER
    if observer is not None and not callable(observer):
        raise ProviderError("The stream observer must be callable or None.")
    previous = _DEFAULT_STREAM_OBSERVER
    _DEFAULT_STREAM_OBSERVER = observer
    return previous


class OutputTruncatedError(ProviderError):
    """The provider exhausted its output budget, not a transport outage."""


class ResponseCapacityError(ProviderError):
    """The provider response exceeded a fixed transport capacity bound."""


def provider_failure_summary(error: BaseException) -> str:
    """Safe actionable classification without provider messages or source data."""
    labels = []
    if isinstance(error, OutputTruncatedError):
        labels.append("output token limit")
    elif isinstance(error, ResponseCapacityError):
        labels.append("response size limit")
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        labels.append(f"HTTP {status}")
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        labels.append(f"code {code}")
    limits = getattr(error, "rate_limits", None)
    if isinstance(limits, dict) and limits:
        labels.append("rate limits " + ", ".join(f"{key}={value}" for key, value in sorted(limits.items())))
    retry_after = getattr(error, "retry_after_seconds", None)
    if isinstance(retry_after, (int, float)):
        labels.append(f"retry after {retry_after:g}s")
    if getattr(error, "retryable", False):
        labels.append("retryable")
    return "; ".join(labels) or "unspecified provider failure"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward credentials (or book text) to a redirect destination.
        if fp is not None:
            fp.close()
        raise ProviderError("API redirect refused. Configure the final API base URL.")


def _base_url(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProviderError("The API base URL must be a nonempty HTTP or HTTPS URL.")
    if any(ord(char) < 33 or ord(char) == 127 for char in value) or "\\" in value:
        raise ProviderError("The API base URL contains invalid characters.")
    if "?" in value or "#" in value:
        raise ProviderError("The API base URL must not contain a query or fragment.")
    try:
        parts = urlsplit(value)
        hostname = parts.hostname
        port = parts.port  # Validate malformed and out-of-range ports, too.
    except ValueError:
        raise ProviderError("The API base URL is invalid.") from None
    if parts.scheme not in {"http", "https"} or not hostname:
        raise ProviderError("The API base URL must be an absolute HTTP or HTTPS URL.")
    if parts.username is not None or parts.password is not None:
        raise ProviderError("The API base URL must not contain embedded credentials.")
    if port == 0 or "%" in hostname:
        raise ProviderError("The API base URL has an invalid host or port.")
    if parts.scheme == "http":
        local = hostname.lower() == "localhost"
        if not local:
            try:
                local = ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                pass
        if not local:
            raise ProviderError("HTTP is allowed only for localhost or loopback addresses.")
    return value.rstrip("/")


def _reject_nonfinite(value: str):
    raise ValueError("Non-finite JSON number")


def _json_object(value: str, description: str) -> dict:
    try:
        parsed = json.loads(value, parse_constant=_reject_nonfinite)
    except (ValueError, RecursionError):
        raise ProviderError(f"{description} is not valid JSON.") from None
    if not isinstance(parsed, dict):
        raise ProviderError(f"{description} must be a JSON object.")
    return parsed


def _transient_transport(error: BaseException) -> bool:
    """Classify typed failures only; exception text may contain private data."""
    # urllib wraps socket failures in URLError.reason. Never interpret strings
    # as error codes, or recursively follow an unbounded/cyclic wrapper chain.
    for _ in range(5):
        if not isinstance(error, URLError):
            break
        error = error.reason
    if isinstance(error, (ValueError, ssl.SSLError)):
        return False
    if isinstance(error, (TimeoutError, RemoteDisconnected, IncompleteRead,
                          ConnectionResetError, ConnectionRefusedError,
                          ConnectionAbortedError, BrokenPipeError)):
        return True
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    return isinstance(error, OSError) and error.errno in _LOST_NETWORK_ERRNOS


def _lost_connection(error: BaseException) -> bool:
    """A failure that says the connection itself failed: what a lost internet connection looks like.

    Typed failures only, never exception text. Name lookups fail outright on a
    machine that is offline, so every lookup failure counts; certificate
    failures never do.
    """
    for _ in range(5):
        if not isinstance(error, URLError):
            break
        error = error.reason
    if isinstance(error, (ssl.SSLEOFError, ssl.SSLZeroReturnError)):
        return True
    if isinstance(error, (ValueError, ssl.SSLError)):
        return False
    if isinstance(error, (TimeoutError, socket.gaierror, RemoteDisconnected, IncompleteRead, ConnectionError)):
        return True
    return isinstance(error, OSError) and error.errno in _LOST_NETWORK_ERRNOS


class OpenAICompatibleClient:
    """Send completions with bounded request retries; callers cache and resume work.

    Requests stream (server-sent events) so a stalled connection is detected
    within ``stall_timeout`` instead of waiting out the full request timeout,
    while ``identity`` — and therefore every request-cache key — stays
    unchanged. Credentials are deliberately excluded from ``identity``. An
    omitted key is supported for local inference servers. This module does not
    read environment variables or choose a default model.

    ``connection_wait``: 0 (the default) fails a lost connection like any
    transport failure; ``None`` waits for it to come back for as long as it
    takes; a number of seconds waits that long per outage. Waiting starts only
    once this process has had an answer from the API, so a wrong address or a
    machine that was offline from the start still fails at once.
    ``connection_notice(message)`` tells the person (default: a log warning).
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 120.0,
        json_mode: bool = True,
        max_output_tokens: int | None = None,
        token_limit_field: str = "max_completion_tokens",
        reasoning_effort: str | None = None,
        max_retries: int = 0,
        retry_initial_delay: float = 5.0,
        retry_max_delay: float = 60.0,
        stall_timeout: float = 120.0,
        progress_callback=None,
        stream_observer=None,
        include_usage: bool = False,
        usage_observer=None,
        connection_wait: float | None = 0.0,
        connection_notice=None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ProviderError("A nonempty model name is required.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ProviderError("The API timeout must be a positive, finite number.")
        try:
            valid_timeout = math.isfinite(timeout) and timeout > 0
        except OverflowError:
            valid_timeout = False
        if not valid_timeout:
            raise ProviderError("The API timeout must be a positive, finite number.")
        if not isinstance(json_mode, bool):
            raise ProviderError("JSON mode must be true or false.")
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0
        ):
            raise ProviderError("The output token limit must be a positive integer.")
        if not isinstance(token_limit_field, str) or token_limit_field not in {"max_completion_tokens", "max_tokens"}:
            raise ProviderError("The token limit field must be max_completion_tokens or max_tokens.")
        if reasoning_effort is not None and (not isinstance(reasoning_effort, str) or reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}):
            raise ProviderError("The reasoning effort is not a supported level.")
        if type(max_retries) is not int or not 0 <= max_retries <= 10:
            raise ProviderError("The API retry count must be an integer from 0 to 10.")
        for delay in (retry_initial_delay, retry_max_delay):
            if type(delay) not in {int, float} or not 1 <= delay <= 60:
                raise ProviderError("API retry delays must be numbers from 1 to 60 seconds.")
        if retry_initial_delay > retry_max_delay:
            raise ProviderError("The initial API retry delay must not exceed the maximum delay.")
        if isinstance(stall_timeout, bool) or not isinstance(stall_timeout, (int, float)):
            raise ProviderError("The API stall timeout must be a positive, finite number.")
        try:
            valid_stall = math.isfinite(stall_timeout) and stall_timeout > 0
        except OverflowError:
            valid_stall = False
        if not valid_stall:
            raise ProviderError("The API stall timeout must be a positive, finite number.")
        if progress_callback is not None and not callable(progress_callback):
            raise ProviderError("The stream progress callback must be callable or None.")
        if stream_observer is not None and not callable(stream_observer):
            raise ProviderError("The stream observer must be callable or None.")
        if not isinstance(include_usage, bool):
            raise ProviderError("include_usage must be true or false.")
        if usage_observer is not None and not callable(usage_observer):
            raise ProviderError("The usage observer must be callable or None.")
        if connection_wait is not None and (
                type(connection_wait) not in {int, float} or not math.isfinite(connection_wait) or connection_wait < 0):
            raise ProviderError("The connection wait must be None or a finite number of seconds, at least 0.")
        if connection_notice is not None and not callable(connection_notice):
            raise ProviderError("The connection notice must be callable or None.")
        if api_key is not None:
            if not isinstance(api_key, str) or any(
                ord(char) < 32 or ord(char) > 126 for char in api_key
            ):
                raise ProviderError("The API key contains invalid header characters.")

        self.model = model.strip()
        self.base_url = _base_url(base_url)
        self.timeout = float(timeout)
        self.json_mode = json_mode
        self.max_output_tokens = max_output_tokens
        self.token_limit_field = token_limit_field
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self._rate_limit_pause = _RateLimitPause()
        self.retry_initial_delay = float(retry_initial_delay)
        self.retry_max_delay = float(retry_max_delay)
        self.stall_timeout = float(stall_timeout)
        self.progress_callback = progress_callback
        # Transport-only accounting: never part of identity or cache keys.
        self.include_usage = include_usage
        self.usage_observer = usage_observer
        self.stream_observer = (
            _DEFAULT_STREAM_OBSERVER if stream_observer is None else stream_observer)
        # Reasoning models may pause minutes before the first stream byte, so
        # initial silence gets a longer allowance than inter-chunk gaps, and
        # never beyond the overall request timeout.
        self.first_byte_timeout = min(self.timeout, self.stall_timeout * 5.0)
        self._api_key = api_key
        self._opener = build_opener(_NoRedirect())
        # Transport-only: never part of identity or cache keys.
        self._connection = None if connection_wait == 0 else _ConnectionWait(
            self._api_answers, limit=None if connection_wait is None else float(connection_wait),
            initial=self.retry_initial_delay, maximum=self.retry_max_delay, notice=connection_notice,
            host=urlsplit(self.base_url).hostname or "the API host")

    @property
    def identity(self) -> dict:
        """Return cache-relevant provider configuration without credentials."""
        identity = {
            "model": self.model,
            "base_url": self.base_url,
            "json_mode": self.json_mode,
            "max_output_tokens": self.max_output_tokens,
            "token_limit_field": self.token_limit_field,
        }
        if self.reasoning_effort is not None:
            identity["reasoning_effort"] = self.reasoning_effort
        return identity

    def complete(self, system: str, payload: dict) -> dict:
        if not isinstance(system, str) or not isinstance(payload, dict):
            raise ProviderError("Completion inputs must be a system string and a payload object.")
        try:
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": f"{system}\n\n{_JSON_INSTRUCTION}"},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                    },
                ],
            }
            if self.json_mode:
                body["response_format"] = {"type": "json_object"}
            if self.max_output_tokens is not None:
                body[self.token_limit_field] = self.max_output_tokens
            if self.reasoning_effort is not None:
                body["reasoning_effort"] = self.reasoning_effort
            # Streaming changes only the wire transport; identity and the
            # request-cache inputs never see it.
            body["stream"] = True
            if self.include_usage:
                body["stream_options"] = {"include_usage": True}
            encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (ValueError, TypeError, OverflowError, RecursionError):
            raise ProviderError("The completion payload cannot be encoded as JSON.") from None

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        started = time.monotonic()
        raw = self._request(encoded, headers)
        elapsed = time.monotonic() - started

        if len(raw) > MAX_RESPONSE_BYTES:
            raise ResponseCapacityError("The API response exceeds the 16 MiB limit.")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ProviderError("The API response is not valid UTF-8 JSON.") from None
        result = _json_object(text, "The API response")
        self._report_usage(result.get("usage"), elapsed, len(encoded), len(raw))

        if result.get("error") is not None:
            details = result["error"] if isinstance(result["error"], dict) else {}
            raise ProviderError("The API returned an error response.", code=self._safe_error_code(details.get("code")))
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError("The API response has no valid completion choice.")
        choice = choices[0]
        reason = choice.get("finish_reason")
        if reason == "length":
            raise OutputTruncatedError("The model output was truncated. Increase the output token limit or reduce the input.")
        if reason == "content_filter":
            raise ProviderError("The model output was blocked by the provider's content filter.")
        if reason != "stop":
            raise ProviderError("The API did not return a completed text response.")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ProviderError("The API response has no valid completion message.")
        if message.get("role", "assistant") != "assistant":
            raise ProviderError("The API response has an invalid completion role.")
        if message.get("refusal") not in (None, ""):
            raise ProviderError("The model refused the request.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("The API response has no text content.")
        return _json_object(content, "The model output")

    def _report_usage(self, usage, elapsed, request_bytes, response_bytes) -> None:
        """Report numeric token counts only; never text, keys, or URLs."""
        if self.usage_observer is None:
            return
        def count(container, key):
            value = container.get(key) if isinstance(container, dict) else None
            return value if type(value) is int and value >= 0 else None
        usage = usage if isinstance(usage, dict) else {}
        record = {"model": self.model, "reasoning_effort": self.reasoning_effort,
                  "elapsed_seconds": round(elapsed, 3), "request_bytes": request_bytes,
                  "response_bytes": response_bytes,
                  "prompt_tokens": count(usage, "prompt_tokens"),
                  "completion_tokens": count(usage, "completion_tokens"),
                  "cached_tokens": count(usage.get("prompt_tokens_details"), "cached_tokens"),
                  "reasoning_tokens": count(usage.get("completion_tokens_details"), "reasoning_tokens")}
        try:
            self.usage_observer(record)
        except Exception:
            # Accounting must never change request success or caching.
            return

    def _request(self, encoded: bytes, headers: dict) -> bytes:
        # Retry synchronously inside the caller's worker. Never create additional
        # workers or change the serialized request/cache identity between attempts.
        request_id = uuid.uuid4().hex
        self._stream_event(request_id, phase="started")
        try:
            paused_until = 0.0
            attempt = 0
            # The first failed connection of a request is sent again once for
            # free (a blip); a lost connection is waited for, also for free.
            free_resend = True
            while True:
                failure = None
                if self._connection is not None:
                    self._connection.wait()
                sent_at = self._rate_limit_pause.wait(paused_until)
                try:
                    request = Request(
                        f"{self.base_url}/chat/completions", data=encoded, headers=headers, method="POST"
                    )
                    with self._opener.open(request, timeout=self.timeout) as response:
                        _mark_reached(self.base_url)
                        if not 200 <= response.status < 300:
                            failure = self._http_failure(response.status, getattr(response, "headers", {}), response)
                        else:
                            raw = self._read_response(response, request_id)
                            self._rate_limit_pause.succeeded(sent_at)
                            if self._connection is not None:
                                self._connection.succeeded()
                            self._stream_event(request_id, phase="completed")
                            return raw
                except HTTPError as error:
                    _mark_reached(self.base_url)
                    try:
                        failure = self._http_failure(error.code, error.headers, error)
                    finally:
                        error.close()
                except ProviderError as error:
                    # Streamed reads classify their own failures (stall and early
                    # end are retryable; malformed bodies are not), so they share
                    # the same bounded retry budget as transport failures.
                    failure = error
                except (TimeoutError, URLError, OSError, HTTPException, ValueError) as error:
                    # Only typed transient failures may retry. Never surface raw
                    # reasons, URLs, partial response bodies, or TLS diagnostics.
                    failure = ProviderError(
                        "The API request failed or timed out. Check the connection and API configuration.",
                        retryable=_transient_transport(error), connection=_lost_connection(error),
                    )
                if (self._connection is not None and failure.connection and failure.status_code is None
                        and _has_reached(self.base_url) and not _waits_stopped.is_set()):
                    self._stream_event(request_id, phase="connection", state="checking")
                    if self._connection.lost():
                        # It was lost and is back: send the same request again.
                        self._stream_event(request_id, phase="connection", state="back")
                        continue
                    if free_resend:
                        free_resend = False
                        _LOGGER.warning("API connection failed while the API still answers; sending the request again.")
                        self._stream_event(request_id, phase="retry", attempt=0, delay=0.0)
                        continue
                if not failure.retryable or attempt == self.max_retries:
                    raise failure from None
                delay = min(self.retry_max_delay, self.retry_initial_delay * 2 ** attempt)
                delay = min(self.retry_max_delay, delay + random.uniform(0, delay / 4))
                if failure.retry_after_seconds is not None:
                    # Never ignore a longer server cooldown by clipping it to our
                    # bound. Stop and leave cached work available for a later resume.
                    if failure.retry_after_seconds > self.retry_max_delay:
                        raise failure from None
                    delay = max(delay, failure.retry_after_seconds)
                shared = _rate_limited(failure)
                if shared:
                    # Every request of this client waits out the same pause.
                    delay = self._rate_limit_pause.pause(delay)
                if failure.status_code is None:
                    _LOGGER.warning("API transient transport failure; retry %d/%d in %.1f seconds.",
                                    attempt + 1, self.max_retries, delay)
                else:
                    limit_summary = ", ".join(f"{key}={value}" for key, value in failure.rate_limits.items())
                    _LOGGER.warning("API HTTP %s%s%s; retry %d/%d in %.1f seconds%s.",
                                    failure.status_code, f" ({failure.code})" if failure.code else "",
                                    f" [{limit_summary}]" if limit_summary else "",
                                    attempt + 1, self.max_retries, delay,
                                    " (every request waits, then they start again one at a time)" if shared else "")
                attempt += 1
                self._stream_event(request_id, phase="retry", attempt=attempt, delay=delay)
                paused_until = time.monotonic() + delay if shared else 0.0
                time.sleep(delay)
        except BaseException:
            self._stream_event(request_id, phase="failed")
            raise

    def _api_answers(self) -> bool:
        """Whether the API host answers at all: any HTTP answer, even an error, means the connection is there.

        A short GET of ``/models`` without credentials, through the same
        redirect-refusing opener; nothing about the book is sent.
        """
        request = Request(f"{self.base_url}/models", headers={"Accept": "application/json"}, method="GET")
        try:
            with self._opener.open(request, timeout=min(self.timeout, _PROBE_TIMEOUT_SECONDS)) as response:
                response.read(MAX_ERROR_BYTES)
        except HTTPError as error:
            error.close()
        except ProviderError:
            pass   # a refused redirect: something answered
        except (TimeoutError, URLError, OSError, HTTPException, ValueError) as error:
            if _lost_connection(error):
                return False
        return True

    def _read_response(self, response, request_id=None) -> bytes:
        """Return one 200 response body as raw completion-envelope bytes.

        Bodies are either a server-sent event stream or a legacy JSON object
        from a server that ignored ``stream``; bytes are bounded by
        MAX_RESPONSE_BYTES on both paths.
        """
        sock = self._stream_socket(response)
        if sock is not None:
            sock.settimeout(self.first_byte_timeout)
        first = self._guarded_readline(response)
        if first.lstrip().startswith((b"data:", b"event:", b"id:", b"retry:", b":")):
            return self._read_stream(response, first, sock, request_id)
        body = first + response.read(MAX_RESPONSE_BYTES + 1)
        self._progress(len(body))
        self._stream_event(request_id, phase="streaming", kind="content",
                           received=len(body), events=1, content_chars=len(body),
                           reasoning_chars=0)
        return body

    def _read_stream(self, response, first: bytes, sock, request_id=None) -> bytes:
        """Assemble a completion SSE stream into the raw completion-envelope bytes."""
        content_parts: list[str] = []
        role = None
        refusal = None
        finish_reason = None
        usage = None
        data_lines: list[str] = []
        received = 0
        event_count = reasoning_chars = content_chars = 0
        saw_done = False
        raw = first
        while raw:
            received += len(raw)
            if received > MAX_RESPONSE_BYTES:
                raise ResponseCapacityError("The API response exceeds the 16 MiB limit.")
            self._progress(received)
            self._stream_event(request_id, phase="streaming", kind="bytes",
                               received=received, events=event_count,
                               reasoning_chars=reasoning_chars,
                               content_chars=content_chars)
            if sock is not None:
                # Bytes are flowing; silence from here on is an inter-chunk
                # stall, bounded by the overall request timeout.
                sock.settimeout(min(self.stall_timeout, self.timeout))
                sock = None
            try:
                line = raw.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError:
                raise ProviderError("The API response stream is not valid UTF-8.") from None
            if line:
                if line.startswith(":"):
                    pass
                else:
                    field, sep, value = line.partition(":")
                    if field == "data" and sep:
                        data_lines.append(value[1:] if value.startswith(" ") else value)
                    elif field in {"event", "id", "retry"} and sep:
                        pass
                    else:
                        raise ProviderError("The API response stream is not a valid server-sent event stream.")
            elif data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                if payload.strip() == "[DONE]":
                    saw_done = True
                    break
                if not payload.strip():
                    continue
                chunk = _json_object(payload, "The API response stream")
                if chunk.get("error") is not None:
                    raise self._stream_error(chunk["error"])
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    event_count += 1
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    stream_delta = choice.get("delta")
                    if isinstance(stream_delta, dict):
                        reasoning_piece = "".join(
                            value for key in ("reasoning_content", "reasoning")
                            if isinstance((value := stream_delta.get(key)), str))
                        if reasoning_piece:
                            reasoning_chars += len(reasoning_piece)
                        piece = stream_delta.get("content")
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)
                            content_chars += len(piece)
                        piece = stream_delta.get("role")
                        if isinstance(piece, str) and piece:
                            role = piece
                        piece = stream_delta.get("refusal")
                        if isinstance(piece, str) and piece:
                            refusal = piece
                        self._stream_event(
                            request_id, phase="streaming",
                            kind="reasoning" if reasoning_piece else "content",
                            text=reasoning_piece or None, received=received,
                            events=event_count, reasoning_chars=reasoning_chars,
                            content_chars=content_chars,
                        )
            raw = self._guarded_readline(response)
        if not saw_done:
            raise ProviderError("The API response stream ended before the model finished.", retryable=True,
                                connection=True)
        message = {"role": role or "assistant", "content": "".join(content_parts)}
        if refusal is not None:
            message["refusal"] = refusal
        envelope = {"choices": [{"message": message, "finish_reason": finish_reason}]}
        if usage is not None:
            envelope["usage"] = usage
        return json.dumps(envelope, ensure_ascii=False, allow_nan=False).encode("utf-8")

    def _guarded_readline(self, response) -> bytes:
        try:
            return response.readline(_MAX_STREAM_LINE_BYTES)
        except TimeoutError:
            # The per-read socket timeout is the stall detector: bytes stopped
            # arriving. This is a retryable transport failure, never a partial
            # success.
            raise ProviderError("The API stream stalled and stopped delivering data.", retryable=True,
                                connection=True) from None

    @staticmethod
    def _stream_socket(response):
        # urllib keeps the per-read socket timeout chosen at open() time; reach
        # the socket to tighten it for stream reads. This is the http.client
        # layout; other response types keep the original timeout as backstop.
        sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
        return sock if isinstance(sock, socket.socket) else None

    def _safe_error_code(self, raw_code) -> str | None:
        if isinstance(raw_code, str) and raw_code in _SAFE_ERROR_CODES:
            return raw_code
        host = urlsplit(self.base_url).hostname or ""
        if (host == "z.ai" or host.endswith(".z.ai")) and (
                raw_code == "1261" or (type(raw_code) is int and raw_code == 1261)):
            return "context_length_exceeded"
        return None

    def _stream_error(self, details) -> ProviderError:
        # Mid-stream error chunks classify like HTTP error envelopes: only
        # known safe codes are exposed, and an explicit nonretryable verdict
        # from the provider always wins.
        details = details if isinstance(details, dict) else {}
        raw_code = details.get("code")
        code = self._safe_error_code(raw_code)
        retryable = details.get("retryable") is not False and code not in _NONRETRYABLE_CODES
        return ProviderError("The API returned an error response.", code=code, retryable=retryable)

    def _progress(self, received: int) -> None:
        if self.progress_callback is not None:
            self.progress_callback(received)

    def _stream_event(self, request_id, **event) -> None:
        if self.stream_observer is None or not isinstance(request_id, str):
            return
        try:
            self.stream_observer({"request_id": request_id, **event})
        except Exception:
            # Terminal rendering must never change request success or caching.
            return

    def _http_failure(self, status: int, headers, response) -> ProviderError:
        retryable = status in _TRANSIENT_HTTP_STATUSES
        code = None
        if retryable or status in {400, 413}:
            # Read only a small bounded error envelope, and expose only known
            # codes. Providers sometimes echo credentials or input in messages.
            # Nonretryable 400/413 responses expose only the capacity code;
            # their generic failures remain nonretryable and fully redacted.
            try:
                raw = response.read(MAX_ERROR_BYTES + 1)
                value = json.loads(raw) if isinstance(raw, bytes) and len(raw) <= MAX_ERROR_BYTES else None
            except (ValueError, TypeError, RecursionError, OSError, HTTPException):
                value = None
            details = value.get("error") if isinstance(value, dict) else None
            if not isinstance(details, dict):
                details = value if isinstance(value, dict) else {}
            raw_code = details.get("code")
            classified = self._safe_error_code(raw_code)
            code = classified if retryable or classified == "context_length_exceeded" else None
            # A provider's explicit nonretryable verdict always wins. Do not
            # turn billing/quota exhaustion into repeated paid model requests.
            if details.get("retryable") is False or (isinstance(value, dict) and value.get("retryable") is False):
                retryable = False
            diagnostic = " ".join(str(details.get(key, "")) for key in ("code", "type", "message")).lower()
            if code in _NONRETRYABLE_CODES or any(term in diagnostic for term in (
                "quota", "billing", "credit", "payment", "daily limit", "monthly limit",
                "authentication", "invalid api key", "permission denied",
            )):
                retryable = False
        retry_after = self._retry_after(headers)
        rate_limits = self._rate_limits(headers)
        message = self._http_error_message(status)
        if code is not None:
            message += f" Provider code: {code}."
        if rate_limits:
            message += " Rate limits: " + ", ".join(f"{key}={value}" for key, value in rate_limits.items()) + "."
        return ProviderError(message, status_code=status, code=code, retryable=retryable,
                             retry_after_seconds=retry_after, rate_limits=rate_limits)

    @staticmethod
    def _rate_limits(headers) -> dict[str, int | float]:
        # Only documented numeric headers are diagnostic output. Never include
        # arbitrary header names/values, dimensions, or server message text.
        result = {}
        for header, key in _RATE_LIMIT_HEADERS.items():
            raw = headers.get(header) if headers is not None else None
            if not isinstance(raw, str) or len(raw) > 128:
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value) and value >= 0:
                result[key] = int(value) if value.is_integer() else value
        return result

    @staticmethod
    def _retry_after(headers) -> float | None:
        value = headers.get("Retry-After") if headers is not None else None
        if not isinstance(value, str):
            return None
        try:
            delay = float(value)
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    return None
                delay = max(0.0, date.timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                return None
        return delay if math.isfinite(delay) and delay >= 0 else None

    @staticmethod
    def _http_error_message(status: int) -> str:
        if 300 <= status < 400:
            return "API redirect refused. Configure the final API base URL."
        if status in {401, 403}:
            return f"API request failed (HTTP {status}). Check the API key and permissions."
        if status == 429:
            return "API request failed (HTTP 429). Check quota and rate limits before rerunning."
        return f"API request failed (HTTP {status})."
