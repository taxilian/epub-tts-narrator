"""The web server's routes (FastAPI, imported only when the server starts; WEB_DESIGN.md §5).

``WebServer`` holds everything a request may reach: the settings, the loaded config, the login
guard and the open surfaces. ``create_app(server)`` builds the FastAPI application over it. Every
route is a sync function on FastAPI's thread pool; a surface serializes its own calls.
"""

# No ``from __future__ import annotations``: FastAPI reads the routes' annotations (``Request``, imported
# inside ``create_app``) at runtime.
from pathlib import Path

from . import library
from .auth import COOKIE, SESSION_SECONDS, Guard
from .frontend import STATIC
from .surfaces import SurfaceRegistry

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; media-src 'self'; "
                               "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}
SURFACE_KINDS = ("review",)


class WebServer:
    def __init__(self, settings, config, *, guard=None, static=STATIC, dev_origins=(), surface_limit=8,
                 review_opener=None):
        self.settings = settings
        self.config = config
        self.guard = guard or Guard(settings.port, dev_origins=dev_origins)
        self.static = Path(static)
        self.surfaces = SurfaceRegistry(self.guard.epoch, limit=surface_limit)
        self._review_opener = review_opener

    @property
    def roots(self):
        return self.settings.roots

    def secrets(self):
        from ..renderer.diagnostics import configured_secrets
        return {*configured_secrets(self.config), *self.guard.secrets()}

    def safe(self, error) -> str:
        from ..renderer.diagnostics import safe_error_text
        return safe_error_text(error, self.secrets())

    def book_path(self, book_id) -> Path:
        return library.resolve_book(self.roots, book_id)

    def open_surface(self, kind, book_id):
        if kind not in SURFACE_KINDS:
            raise ValueError("Unknown view: " + str(kind)[:40])
        directory = self.book_path(book_id)
        if kind == "review":
            if not (directory / "manifest.json").is_file():
                raise ValueError("This book's analysis has not finished; it can be read once it is saved")
            from .review_surface import ReviewSurface
            return self.surfaces.open(kind, book_id, lambda surface_id, epoch: ReviewSurface(
                surface_id, epoch, book_id=book_id, directory=directory, render_config=self.config,
                opener=self._review_opener))
        raise ValueError("Unknown view")


def create_app(server: WebServer):
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    guard = server.guard

    def error(status, message):
        return JSONResponse({"error": message}, status_code=status, headers={"Cache-Control": "no-store"})

    @app.middleware("http")
    async def checks(request: Request, call_next):
        host = request.headers.get("host")
        if not guard.host_ok(host):
            return error(421, "This server answers only at its own loopback address")
        path = request.url.path
        if path.startswith("/api/"):
            if not guard.origin_ok(request.method, request.headers.get("origin"),
                                   request.headers.get("sec-fetch-site")):
                return error(403, "Requests must come from this page")
            if not guard.session_ok(request.cookies.get(COOKIE)):
                return error(401, "Open the web interface from the link the server printed")
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(LookupError)
    async def not_found(_request, exc):
        return error(404, server.safe(exc))

    @app.exception_handler(ValueError)
    async def refused(_request, exc):
        return error(400, server.safe(exc))

    @app.exception_handler(Exception)
    async def failed(_request, exc):
        from ..renderer.diagnostics import format_fatal
        return error(500, format_fatal(exc, server.secrets()))

    @app.get("/login")
    def login(token: str = ""):
        cookie = guard.exchange(token)
        if cookie is None:
            return error(403, "This login link is not valid; use the one the server printed")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, cookie, max_age=SESSION_SECONDS, httponly=True, samesite="strict", path="/")
        return response

    @app.get("/api/library")
    def get_library():
        return library.scan(server.roots)

    @app.post("/api/surfaces")
    async def open_surface(request: Request):
        body = await _json_object(request)
        kind, book_id = body.get("kind"), body.get("book")
        if not isinstance(kind, str) or not isinstance(book_id, str):
            raise ValueError("Give kind and book")
        surface = await _in_thread(server.open_surface, kind, book_id)
        return {"surface_id": surface.surface_id, "kind": surface.kind, "version": surface.version()}

    @app.get("/api/surfaces/{surface_id}/book")
    def book_view(surface_id: str, show_ignored: bool = False, voice: str | None = None):
        return server.surfaces.get(surface_id).book_view(show_ignored=show_ignored, voice=voice)

    @app.get("/api/surfaces/{surface_id}/chapters/{chapter}")
    def chapter_page(surface_id: str, chapter: int, show_ignored: bool = False, voice: str | None = None,
                     q: str = ""):
        return server.surfaces.get(surface_id).chapter_page(chapter, show_ignored=show_ignored, voice=voice,
                                                            query=q[:200])

    @app.get("/api/surfaces/{surface_id}/search")
    def search(surface_id: str, q: str = "", show_ignored: bool = False, voice: str | None = None):
        return server.surfaces.get(surface_id).search(q[:200], show_ignored=show_ignored, voice=voice)

    index = server.static / "index.html"

    @app.get("/{path:path}")
    def page(path: str):
        target = (server.static / path).resolve() if path else index
        static_root = server.static.resolve()
        if path and target.is_file() and target.is_relative_to(static_root) and not path.startswith("."):
            return FileResponse(target)
        if path.startswith("api/"):
            return error(404, "No such request")
        if index.is_file():
            # Every page of the app is the one page; its own routes pick what to show.
            return FileResponse(index, headers={"Cache-Control": "no-store"})
        return Response("The web page is not built.", status_code=503, media_type="text/plain")

    return app


async def _json_object(request):
    import json
    raw = await request.body()
    if len(raw) > 1024 * 1024:
        raise ValueError("Request is too large")
    try:
        value = json.loads(raw or b"{}")
    except ValueError:
        raise ValueError("Request body must be JSON") from None
    if not isinstance(value, dict):
        raise ValueError("Request body must be a JSON object")
    return value


async def _in_thread(function, *args):
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(function, *args)
