"""The web server's routes (FastAPI, imported only when the server starts; WEB_DESIGN.md §5).

``WebServer`` holds everything a request may reach: the settings, the loaded config, the login
guard and the open surfaces. ``create_app(server)`` builds the FastAPI application over it. Every
route is a sync function on FastAPI's thread pool; a surface serializes its own calls.
"""

# No ``from __future__ import annotations``: FastAPI reads the routes' annotations (``Request``, imported
# inside ``create_app``) at runtime.
import time
from pathlib import Path
from urllib.parse import quote

from . import library
from .audio import AudioTokens
from .auth import COOKIE, SESSION_SECONDS, Guard
from .events import EventHub, format_event
from .flows import FlowSessions, Lanes, Refresh
from .frontend import STATIC
from .surfaces import SurfaceRegistry
from .watch import ChangeWatch

KEEPALIVE_SECONDS = 15
RETRY_MS = 2000
#: At the shared address every event ends its response (``events`` below), so the page asks again at once.
SHARED_RETRY_MS = 200

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; media-src 'self'; "
                               "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    # The shared voices' recorder uses the microphone, on this page alone; nothing here uses the others.
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=(), display-capture=()",
}
SURFACE_KINDS = ("review", "render", "words")


class WebServer:
    def __init__(self, settings, config, *, guard=None, static=STATIC, dev_origins=(), surface_limit=8,
                 review_opener=None, spawn=None):
        self.settings = settings
        self.config = config
        self.guard = guard or Guard(settings.port, dev_origins=dev_origins)
        self.static = Path(static)
        self.hub = EventHub()
        self.audio = AudioTokens()
        self.lanes = Lanes()
        self.surfaces = SurfaceRegistry(self.guard.epoch, limit=surface_limit, on_change=self._surface_changed,
                                        lanes=self.lanes, safe=self.safe)
        self.flows = FlowSessions(self.hub, self.audio, self.surfaces)
        self.watch = ChangeWatch(self.surfaces)
        self._review_opener = review_opener
        from .jobs import Jobs
        self.jobs = Jobs(hub=self.hub, settings=settings, safe=self.safe, spawn=spawn, audio=self.audio)

    def _surface_changed(self, surface):
        self.hub.publish("surface_changed", {"surface_id": surface.surface_id, "version": surface.version()})

    def busy(self) -> list[str]:
        """What still runs (said before the server stops)."""
        return [*self.lanes.busy(), *self.jobs.busy()]

    def shutdown(self, *, now=False):
        self.watch.stop()
        self.jobs.shutdown(now=now)
        self.lanes.shutdown()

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
                review_opener=self._review_opener, state_dir=self.settings.state_dir, audio=self.audio,
                surfaces=self.surfaces))
        if not (directory / "manifest.json").is_file():
            raise ValueError("This book's analysis has not finished; it can be "
                             + ("rendered" if kind == "render" else "given pronunciations") + " once it is saved")
        if kind == "words":
            from .words_surface import WordsSurface

            def pronounce(word):
                return self.jobs.start("renderer:pronounce", {"bundle": book_id, **({"name": word} if word else {})})
            return self.surfaces.open(kind, book_id, lambda surface_id, epoch: WordsSurface(
                surface_id, epoch, directory=directory, start=pronounce,
                older=lambda: self.jobs.start("renderer:pronunciations", {"bundle": book_id})))
        from .render_surface import RenderSurface
        return self.surfaces.open(kind, book_id, lambda surface_id, epoch: RenderSurface(
            surface_id, epoch, book_id=book_id, directory=directory, config=self.config, audio=self.audio,
            surfaces=self.surfaces, shown=self.jobs.shown,
            start=lambda: self.jobs.start("renderer:render", {"bundle": [book_id]})))

    def run_surface(self, surface_id):
        """A render's run view: its job's, or the saved render the server itself shows."""
        if surface_id in self.jobs.surfaces:
            return None
        surface = self.surfaces.get(surface_id)
        if surface.kind != "render":
            raise LookupError("No such render view")
        return surface


def create_app(server: WebServer):
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    guard = server.guard

    def error(status, message, blocker=None):
        return JSONResponse({"error": message, "blocker": blocker}, status_code=status,
                            headers={"Cache-Control": "no-store"})

    @app.middleware("http")
    async def checks(request: Request, call_next):
        host = request.headers.get("host")
        if not guard.host_ok(host):
            return error(421, "This server answers only at its own address")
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
        # Another job in the way: 409 with the one, so the page can lead there.
        blocker = getattr(exc, "blocker", None)
        return error(409 if blocker else 400, server.safe(exc), blocker)

    @app.exception_handler(Exception)
    async def failed(_request, exc):
        from ..renderer.diagnostics import format_fatal
        return error(500, format_fatal(exc, server.secrets()))

    def with_session(response, cookie, *, shared):
        # At the shared address a page is reached by links from anywhere; a link without the token gets it back
        # (``page``) only when the browser sends the cookie with it. Changes are checked by Origin either way.
        response.set_cookie(COOKIE, cookie, max_age=SESSION_SECONDS, httponly=True, path="/",
                            samesite="lax" if shared else "strict", secure=shared)
        return response

    def let_in(request, token, path):
        """The login token exchanged for the cookie, then ``path``: one of this server's, never another address."""
        cookie = guard.exchange(token)
        if cookie is None:
            return error(403, "This login link is not valid; use the one the server printed")
        shared = guard.is_shared(request.headers.get("host"))
        return with_session(RedirectResponse(guard.shared_page(path) if shared else path, status_code=303), cookie,
                            shared=shared)

    @app.get("/login")
    def login(request: Request, token: str = ""):
        return let_in(request, token, "/")

    @app.get("/api/link")
    def link(request: Request):
        """What a link needs to let someone else in: this address and the login token, for the page to put in it."""
        origin = (f"https://{guard.shared_host}" if guard.shared_host
                  else f"http://{request.headers.get('host')}")
        return {"origin": origin, "login": guard.login_token, "shared": guard.shared_host is not None}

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

    @app.get("/api/surfaces/{surface_id}/flows")
    def flow_list(surface_id: str, segment_id: str | None = None, chapter: int | None = None):
        surface = server.surfaces.get(surface_id)
        target = {"segment_id": segment_id} if segment_id else {"chapter": chapter} if chapter is not None else None
        return {"flows": surface.flow_list(target)}

    @app.get("/api/surfaces/{surface_id}/takes")
    def takes_view(surface_id: str):
        if surface_id in server.jobs.surfaces:
            # A render job's takes view, served by its worker.
            remote = server.jobs.surface(surface_id)
            if remote.kind != "takes":
                raise LookupError("No such takes view")
            return remote.snapshot()
        surface = server.surfaces.get(surface_id)
        if surface.kind != "takes":
            raise LookupError("No such takes view")
        return surface.snapshot()

    @app.get("/api/surfaces/{surface_id}/words")
    def words_view(surface_id: str):
        surface = server.surfaces.get(surface_id)
        if surface.kind != "words":
            raise LookupError("No such pronunciations view")
        return surface.snapshot()

    @app.get("/api/surfaces/{surface_id}/chapters/{chapter}/listen")
    def listen(surface_id: str, chapter: int, start: str | None = None):
        return server.surfaces.get(surface_id).chapter_takes(chapter, start)

    @app.post("/api/surfaces/{surface_id}/rerender")
    async def rerender(surface_id: str, request: Request):
        """The Re-render bar: one job renders the changed chapters again, then the book is packaged."""
        body = await _json_object(request)
        surface = server.surfaces.get(surface_id)
        if surface.kind != "review":
            raise LookupError("No such book view")
        (key, fields), then = surface.rerender_job()
        numbers = [int(number) for number in fields["chapters"].split(",")]
        summary = await _in_thread(lambda: server.jobs.start(key, fields, _request_id(body), then=then))
        surface.rerender_started(numbers)
        return summary

    @app.post("/api/surfaces/{surface_id}/reload")
    def reload(surface_id: str):
        surface = server.surfaces.get(surface_id)
        dropped = surface.reload()
        surface.changed()
        return {"dropped": len(dropped)}

    @app.post("/api/surfaces/{surface_id}/journal")
    async def journal(surface_id: str, request: Request):
        body = await _json_object(request)
        surface = server.surfaces.get(surface_id)
        if body.get("action") == "restore":
            return {"notice": await _in_thread(surface.restore_journal)}
        if body.get("action") == "drop":
            await _in_thread(surface.drop_journal)
            return {"notice": "The kept edits were dropped"}
        raise ValueError("Give action restore or drop")

    @app.post("/api/surfaces/{surface_id}/flows")
    async def start_flow(surface_id: str, request: Request):
        body = await _json_object(request)
        flow_id, target = body.get("flow"), body.get("target")
        if not isinstance(flow_id, str) or (target is not None and not isinstance(target, dict)):
            raise ValueError("Give flow and target")
        if surface_id in server.jobs.surfaces:
            remote = server.jobs.surface(surface_id)
            try:
                return await _in_thread(lambda: remote.call("start", flow=flow_id, target=target,
                                                            version=body.get("version"),
                                                            request_id=_request_id(body)))
            except Refresh:
                return JSONResponse({"refresh": True, "error": "This changed since you opened it; nothing was "
                                     "changed. Look again."}, status_code=409)
        surface = server.surfaces.get(surface_id)
        try:
            return await _in_thread(server.flows.start, surface, flow_id, target, body.get("version"),
                                    _request_id(body))
        except Refresh:
            return _refresh(surface)

    @app.post("/api/flows/{flow_id}")
    async def answer_flow(flow_id: str, request: Request):
        body = await _json_object(request)
        remote = server.jobs.flow_surface(flow_id)
        try:
            if remote is not None:
                return await _in_thread(lambda: remote.call("answer", flow_id=flow_id, ask_id=body.get("ask_id"),
                                                            answer=body.get("answer"), request_id=_request_id(body)))
            return await _in_thread(server.flows.answer, flow_id, body.get("ask_id"), body.get("answer"),
                                    _request_id(body))
        except Refresh:
            return JSONResponse({"refresh": True, "error": "This changed while you were answering; nothing was "
                                 "saved. Open it again."}, status_code=409)

    @app.delete("/api/flows/{flow_id}")
    def cancel_flow(flow_id: str):
        remote = server.jobs.flow_surface(flow_id)
        if remote is not None:
            return remote.call("cancel", flow_id=flow_id)
        return server.flows.cancel(flow_id)

    # Commands as jobs -----------------------------------------------------------------------

    @app.get("/api/catalog")
    def get_catalog():
        return {"commands": server.jobs.commands()}

    @app.post("/api/uploads")
    async def upload(request: Request, name: str = ""):
        return await receive_file(request, name)

    async def receive_file(request, name, limit=None):
        """Put a request's body in a private file of the server's own, as it arrives (``jobs.Uploads.save``)."""
        import asyncio
        import queue as queues
        chunks: queues.Queue = queues.Queue(maxsize=64)
        done = object()

        def receive():
            def iterate():
                while (chunk := chunks.get()) is not done:
                    yield chunk
            return server.jobs.uploads.save(name, iterate(), limit=limit)
        saving = asyncio.ensure_future(_in_thread(receive))
        whole = False
        try:
            async for chunk in request.stream():
                if saving.done():
                    break
                while True:
                    try:
                        chunks.put_nowait(chunk)
                        break
                    except queues.Full:
                        if saving.done():
                            break
                        await asyncio.sleep(0.01)
            whole = True
        finally:
            while not saving.done():
                try:
                    chunks.put_nowait(done)
                    break
                except queues.Full:
                    await asyncio.sleep(0.01)
            if not whole:  # the page went away meanwhile: no half a file is left
                saving.add_done_callback(lambda saved: saved.exception() or server.jobs.uploads.remove(
                    saved.result()["upload_id"]))
        return await saving

    @app.post("/api/jobs")
    async def start_job(request: Request):
        body = await _json_object(request)
        key, fields = body.get("key"), body.get("fields") or {}
        if not isinstance(key, str) or not isinstance(fields, dict):
            raise ValueError("Give the command and its fields")
        return await _in_thread(server.jobs.start, key, fields, _request_id(body))

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": server.jobs.list()}

    @app.post("/api/views")
    async def open_view(request: Request):
        """A book's cast, accents or notes: the open one, else it opens now (its job's summary)."""
        body = await _json_object(request)
        view, book = body.get("view"), body.get("book")
        if not isinstance(view, str) or not isinstance(book, str):
            raise ValueError("Give view and book")
        return await _in_thread(server.jobs.open_view, view, book)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, after: int = 0):
        job = server.jobs.get(job_id)
        job.seen = time.monotonic()
        return job.snapshot(after)

    @app.post("/api/jobs/{job_id}/again")
    async def run_again(job_id: str, request: Request):
        body = await _json_object(request)
        return await _in_thread(server.jobs.again, job_id, _request_id(body))

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: str):
        return server.jobs.stop(job_id)

    @app.post("/api/jobs/{job_id}/stop_now")
    def stop_job_now(job_id: str):
        return server.jobs.stop(job_id, now=True)

    @app.post("/api/jobs/{job_id}/questions/{question_id}")
    async def answer_job(job_id: str, question_id: str, request: Request):
        body = await _json_object(request)
        return await _in_thread(server.jobs.answer, job_id, question_id, body.get("answer"), _request_id(body))

    @app.get("/api/jobs/{job_id}/outputs/{name}")
    def job_output(job_id: str, name: str):
        path = server.jobs.output(job_id, name)
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    @app.get("/api/job-surfaces/{surface_id}")
    def job_surface(surface_id: str):
        own = server.run_surface(surface_id)
        return own.snapshot() if own else server.jobs.surface(surface_id).snapshot()

    @app.get("/api/job-surfaces/{surface_id}/failures/{failure_id}")
    def job_failure(surface_id: str, failure_id: int):
        own = server.run_surface(surface_id)
        if own:
            return own.failure(failure_id)
        return server.jobs.surface(surface_id).call("failure", id=failure_id)

    @app.get("/api/job-surfaces/{surface_id}/chapter")
    def job_chapter(surface_id: str, key: str):
        own = server.run_surface(surface_id)
        if own:
            return own.chapter(key)
        return server.jobs.surface(surface_id).call("chapter", key=key)

    @app.post("/api/job-surfaces/{surface_id}/expand")
    async def job_expand(surface_id: str, request: Request):
        body = await _json_object(request)
        own = server.run_surface(surface_id)
        if own:
            await _in_thread(own.expand, bool(body.get("expanded")))
            return {}
        await _in_thread(lambda: server.jobs.surface(surface_id).call("expand", expanded=bool(body.get("expanded"))))
        return {}

    @app.get("/api/job-surfaces/{surface_id}/voice")
    def job_voice(surface_id: str, voice: str):
        """One cast voice's details and takes (``cast_surface.CastSurface.voice``)."""
        return server.jobs.surface(surface_id).call("voice", voice_id=voice)

    @app.post("/api/job-surfaces/{surface_id}/view")
    async def job_view(surface_id: str, request: Request):
        """A list setting of a hosted screen (filter, sort, show all): nothing is saved."""
        body = await _json_object(request)
        await _in_thread(lambda: server.jobs.surface(surface_id).call("view", change=body))
        return {}

    @app.post("/api/job-surfaces/{surface_id}/accents")
    async def job_accents(surface_id: str):
        """The accent plan beside an open cast (``Worker.accents_beside``): opened, or the one already open."""
        return await _in_thread(lambda: server.jobs.surface(surface_id).call("accents"))

    @app.get("/api/job-surfaces/{surface_id}/group")
    async def job_group(surface_id: str, group: str = ""):
        """One group of a book's accent plan, with its characters (``accent_surface``)."""
        return await _in_thread(lambda: server.jobs.surface(surface_id).call("group", group=group or None))

    @app.post("/api/job-surfaces/{surface_id}/editor")
    async def job_editor(surface_id: str, request: Request):
        """A change to an editor a cast flow opened (``editor_surfaces``): its draft, or a listen."""
        body = await _json_object(request)
        action, values = body.get("action"), body.get("values") or {}
        if not isinstance(action, str) or not isinstance(values, dict):
            raise ValueError("Send an action and its values")
        return await _in_thread(lambda: server.jobs.surface(surface_id).call("editor", action=action, values=values))

    @app.post("/api/job-surfaces/{surface_id}/recording")
    async def job_recording(surface_id: str, request: Request, position: int):
        """One clip of a voice being recorded (``editor_surfaces.RecordingEditor``): the audio itself is the body. It is
        kept in a file of the server's own until the clip is made from it."""
        surface = server.jobs.surface(surface_id)
        if surface.kind != "recording":
            raise LookupError("Nothing is being recorded there")
        from ..renderer.recorded_voices import MAX_FILE_BYTES
        sent = await receive_file(request, f"voice-recording-clip-{position + 1}-as-sent", MAX_FILE_BYTES)
        try:
            path = server.jobs.uploads.path(sent["upload_id"])
            return await _in_thread(lambda: surface.call("recording", position=position, path=str(path)))
        finally:
            await _in_thread(server.jobs.uploads.remove, sent["upload_id"])

    @app.get("/api/job-surfaces/{surface_id}/note")
    async def job_note(surface_id: str, note: str = ""):
        """One series note in full, with its actions as they read for it (``notes_surface``)."""
        return await _in_thread(lambda: server.jobs.surface(surface_id).call("note", note_id=note or None))

    @app.post("/api/job-surfaces/{surface_id}/pronounce")
    async def job_pronounce(surface_id: str, request: Request):
        """pronounce or the listening queue (``pronounce_surface``): what an action needs, the action itself, an
        entry's detail, or the page's player ending a word (``played``) or a key interrupting (``interrupt``)."""
        body = await _json_object(request)
        action = body.get("action")
        if action not in {"needs", "act", "detail", "played", "interrupt"}:
            raise ValueError("No such pronounce action")
        values = body.get("values") if isinstance(body.get("values"), dict) else {}
        return await _in_thread(lambda: server.jobs.surface(surface_id).call("pronounce", action=action,
                                                                              values=values)) or {}

    @app.post("/api/job-surfaces/{surface_id}/close")
    async def job_close(surface_id: str, request: Request):
        """Close a hosted screen (cast, accents); refused while its work runs unless ``now``."""
        body = await _json_object(request)
        return await _in_thread(lambda: server.jobs.surface(surface_id).call("close_screen",
                                                                              now=bool(body.get("now"))))

    @app.get("/api/live")
    def book_live(book: str, job: str | None = None, after: int = 0):
        """A web render of this book: its chapter states, the passages being made, and the takes accepted so far
        (or nothing); ``job`` and ``after`` leave out the takes the page already has."""
        return {"live": server.jobs.live_for(server.book_path(book), job_id=job, after=after)}

    @app.get("/api/job-surfaces/{surface_id}/findings/{index}")
    def job_finding(surface_id: str, index: int):
        return server.jobs.surface(surface_id).call("finding", index=index)

    @app.get("/api/audio/{token}")
    def audio(token: str, download: bool = False):
        path, media_type = server.audio.get(token)
        # A take's name, never its folder: the file name is descriptive, the path is not shown.
        # ``?download`` keeps it (the audiobook) under its own name.
        return FileResponse(path, media_type=media_type, filename=path.name if download else None,
                            headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/events")
    async def events(request: Request):
        import asyncio
        from fastapi.responses import StreamingResponse
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=2000)

        def listener(event_id, kind, data):
            def put():
                if queue.full():
                    queue.get_nowait()
                    queue.put_nowait((event_id, "resync", {}))
                queue.put_nowait((event_id, kind, data))
            loop.call_soon_threadsafe(put)
        last = request.headers.get("last-event-id")
        missed = server.hub.subscribe(listener, int(last) if last and last.isdigit() else None)
        # Cloudflare's Quick Tunnels deliver an event stream only once it ends (``web --share``). There, each
        # response ends with its first events, or after a quiet while; the browser asks again by itself with the
        # last ID it saw, and gets what it missed.
        shared = guard.is_shared(request.headers.get("host"))
        start = server.hub.last_id

        async def stream():
            try:
                yield f"retry: {SHARED_RETRY_MS if shared else RETRY_MS}\n\n"
                if shared and not last:
                    yield f"id: {start}\n\n"  # an ID alone: the next request has one even if nothing happens now
                for event in missed:
                    yield format_event(*event)
                if shared and missed:
                    return
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(queue.get(), KEEPALIVE_SECONDS)
                    except asyncio.TimeoutError:
                        if shared:
                            return
                        yield ": keepalive\n\n"
                        continue
                    yield format_event(*event)
                    if shared:
                        while not queue.empty():
                            yield format_event(*queue.get_nowait())
                        return
            finally:
                server.hub.unsubscribe(listener)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    index = server.static / "index.html"

    @app.get("/{path:path}")
    def page(request: Request, path: str, login: str = "", token: str = ""):
        shared = guard.is_shared(request.headers.get("host"))
        here = "/" + quote(path.lstrip("/\\"), safe="/:~")  # a path of this server, whatever was typed
        target = (server.static / path).resolve() if path else index
        static_root = server.static.resolve()
        if path and target.is_file() and target.is_relative_to(static_root) and not path.startswith("."):
            return FileResponse(target)
        if path.startswith("api/"):
            return error(404, "No such request")
        if index.is_file():
            # Every page of the app is the one page; its own routes pick what to show.
            shown = FileResponse(index, headers={"Cache-Control": "no-store"})
            if not shared:
                # A link to one page that also lets its reader in (``/book/cast?login=TOKEN``): the same exchange
                # as /login, then that page's own address without the token.
                return let_in(request, login, here) if login else shown
            # The token stays in the address there, so a link copied from any page works for anyone.
            cookie = guard.exchange(login)
            if cookie is not None:
                return with_session(shown, cookie, shared=True)
            if guard.exchange(token) is not None or guard.session_ok(request.cookies.get(COOKIE)):
                return RedirectResponse(guard.shared_page(here), status_code=303)
            return Response("This link has ended or is incomplete: the web interface was started again since, or "
                            "the end of the link is missing. Ask for a new link.", status_code=403,
                            media_type="text/plain")
        return Response("The web page is not built.", status_code=503, media_type="text/plain")

    return app


def _request_id(body):
    value = body.get("request_id")
    return value[:80] if isinstance(value, str) and value else None


def _refresh(surface):
    from fastapi.responses import JSONResponse
    return JSONResponse({"refresh": True, "version": surface.version(),
                         "error": "This changed since you opened it; nothing was changed. Look again."},
                        status_code=409)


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
