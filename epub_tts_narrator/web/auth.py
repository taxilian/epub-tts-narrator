"""Login and request checks for the loopback web server (stdlib; WEB_DESIGN.md §8).

The launch URL carries this run's login token. ``/login?token=…`` exchanges it for a cookie and
redirects (303), so the token leaves the address bar and history. The cookie holds an expiry
signed with a secret that lives only in this server process (its *epoch*), so it is useless to
any other localhost server that receives it and dies with the server.

Every request must name this server exactly in ``Host`` (DNS rebinding). Every request that can
change something must come from this page: ``Origin`` exactly this server, and
``Sec-Fetch-Site`` (when the browser sends it) ``same-origin`` or ``none``.

``web --share`` adds one public address (``share``): the same login, whoever opens the link. There the token
stays in the page's address on purpose (``/BOOK/cast?login=…``), so a link copied from any page opens that page
for whoever gets it.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time

COOKIE = "ettn_session"
SESSION_SECONDS = 7 * 24 * 3600
SAFE_METHODS = frozenset({"GET", "HEAD"})


class Guard:
    def __init__(self, port: int, *, dev_origins=(), clock=time.time):
        self.port = port
        self.epoch = secrets.token_hex(8)
        self._secret = secrets.token_bytes(32)
        self._login_token = secrets.token_urlsafe(32)
        self._clock = clock
        self.hosts = frozenset({f"127.0.0.1:{port}", f"localhost:{port}"})
        self.origins = frozenset({f"http://{host}" for host in self.hosts} | set(dev_origins))
        # With --dev, Vite's own dev server (another loopback port) proxies to this one.
        self.dev_hosts = frozenset(origin.split("://", 1)[1] for origin in dev_origins)
        self.shared_host = None

    @property
    def login_token(self) -> str:
        return self._login_token

    def login_url(self, base: str | None = None) -> str:
        return f"{base or f'http://127.0.0.1:{self.port}'}/login?token={self._login_token}"

    def share(self, url: str) -> str:
        """Answer at this public ``https://`` address too (``web --share``); returns its login link."""
        self.shared_host = url.removeprefix("https://")
        self.origins |= {url}
        return url + self.shared_page()

    def shared_page(self, path: str = "/") -> str:
        """A page's path at the shared address, which logs in whoever opens it."""
        return f"{path}?login={self._login_token}"

    def is_shared(self, host) -> bool:
        return self.shared_host is not None and host == self.shared_host

    def secrets(self):
        """Values never echoed into logs, errors or events."""
        return (self._login_token, self._secret.hex())

    def _sign(self, expiry: int) -> str:
        return hmac.new(self._secret, f"session:{self.epoch}:{expiry}".encode(), hashlib.sha256).hexdigest()

    def exchange(self, token: str):
        """A cookie value for the launch token (it stays valid for this server's life), else None."""
        if not isinstance(token, str) or not hmac.compare_digest(token, self._login_token):
            return None
        expiry = int(self._clock()) + SESSION_SECONDS
        return f"{expiry}.{self._sign(expiry)}"

    def session_ok(self, cookie) -> bool:
        if not isinstance(cookie, str) or "." not in cookie:
            return False
        expiry, _, signature = cookie.partition(".")
        if not expiry.isdigit() or int(expiry) < self._clock():
            return False
        return hmac.compare_digest(signature, self._sign(int(expiry)))

    def host_ok(self, host) -> bool:
        return host in self.hosts or host in self.dev_hosts or self.is_shared(host)

    def origin_ok(self, method: str, origin, fetch_site) -> bool:
        """A request that can change something must come from this page."""
        if fetch_site is not None and fetch_site not in ("same-origin", "none"):
            return False
        if method.upper() in SAFE_METHODS:
            return True
        if fetch_site is not None and fetch_site not in ("same-origin", "none"):
            return False
        return origin in self.origins
