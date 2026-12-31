"""A render running in a terminal, followed by the web interface on the same machine (stdlib only).

The terminal's side: ``offer`` (from ``run_shell.run_in_shell``) opens a
private socket in ``directory()``. Each web server that connects gets a
``_Viewer``: the render's run view, takes, messages and live book view, as a
web job's worker serves them (``hosting.SurfaceHost``). It shows the
terminal's own ``RunModel`` through a ``RunModelView``, so what is done in
either place shows in both, and a page opened late has everything at once.

The server's side: ``running`` and ``connect``, used by ``jobs.Jobs.follow_renders``.

The render never depends on this. Its threads only add a line to a list; all
else runs on the viewer's own threads, nothing waits for the other side (one
that stops reading is cut off), and any fault here ends the view, never the
render. The terminal stays in charge: closing the page or the web server
changes nothing.

Whether a render runs is told by the lock it holds on ``ID.lock``, never by a
file being there; what a killed one left is removed by whoever looks next.
"""

from __future__ import annotations

import fcntl
import os
import secrets as tokens
import socket
import threading
import time
from pathlib import Path

from .hosting import SurfaceHost
from .wire import Connection

PROTOCOL = 1             # what the two sides say to each other; a render started by another version is not shown
VIEWER_QUEUE = 200       # messages a viewer may fall behind by before it is cut off
LOG_LINES = 3000         # of the render's earlier messages, how many a new viewer gets
PAID = ("This render uses the paid remote service, so the web page does not run it again; do that in its terminal.")


def directory():
    from ..renderer.auto_serve import _cache_root
    return _cache_root() / "live"


# Both sides: which renders there are ---------------------------------------------------------------

def _hold(path):
    """The lock file at ``path``, locked by this process, or None while another holds it."""
    while True:
        handle = open(path, "a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return None
        try:
            if os.fstat(handle.fileno()).st_ino == os.stat(path).st_ino:
                return handle
        except FileNotFoundError:
            pass
        handle.close()  # another process removed this file between opening and locking it: take the new one


def _remove(folder, link_id):
    for suffix in (".sock", ".new", ".lock"):
        (folder / f"{link_id}{suffix}").unlink(missing_ok=True)


def running():
    """The IDs of the renders that can be followed now; what ended ones left behind is removed."""
    folder, found = directory(), []
    try:
        names = sorted(path.stem for path in folder.iterdir() if path.suffix in {".sock", ".lock"})
    except OSError:
        return []
    for link_id in dict.fromkeys(names):
        try:
            held = _hold(folder / f"{link_id}.lock")
            if held is None:
                if (folder / f"{link_id}.sock").exists():
                    found.append(link_id)
                continue
            with held:
                _remove(folder, link_id)
        except OSError:
            continue
    return found


def connect(link_id, *, seconds=3.0):
    """``(connection, hello)`` with a running render, or None when it does not answer or is another version's."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(seconds)
    try:
        sock.connect(str(directory() / f"{link_id}.sock"))
    except OSError:
        sock.close()
        return None
    conn = Connection(sock)
    hello = conn.receive()
    if not hello or hello.get("type") != "hello" or hello.get("protocol") != PROTOCOL:
        conn.close(flush_seconds=0)
        return None
    sock.settimeout(None)
    return conn, hello


# The terminal's side ----------------------------------------------------------------------------------

def offer(model, bus, **options):
    """Let the web interface follow this render; the open ``RenderLink``, or None (said in the log) when it cannot."""
    link = None
    try:
        link = RenderLink(model, bus, **options)
        link.open()
        return link
    except Exception as error:  # noqa: BLE001 - the render goes on whatever happens here
        if link is not None:
            link.close(None)
        bus.log(f"The web interface cannot show this render ({type(error).__name__}: {error}). The render itself is "
                "not affected.", severity="warning")
        return None


class RenderLink:
    """One terminal render's open door (``offer``).

    ``resumable()`` says whether the run may be run again, ``resume(books)`` does it, and ``stop()`` gives the
    running command's stop request (None when nothing runs): the terminal's own, so both places do the same.
    """

    def __init__(self, model, bus, *, books=(), remote=False, config=None, resumable=lambda: True, resume=None,
                 stop=lambda: None, exit_words=lambda status: "finished" if status == 0 else "ended"):
        self.model, self.bus = model, bus
        self.books = [os.path.abspath(book) for book in books]
        self.remote = remote
        self.config = config
        self.resumable, self.resume, self.stop, self.exit_words = resumable, resume, stop, exit_words
        self.id = f"{os.getpid()}-{tokens.token_hex(3)}"
        self.secrets = set()
        self.viewers = []
        self.lock = threading.Lock()
        self.closed = self.said = False
        self.held = self.listener = None

    def open(self):
        # Loaded now, not when a page first looks: a render can outlive an update of these files.
        from .. import run_controller, run_flows, run_views, take_flows  # noqa: F401
        from ..config import resolve_config_path
        from ..renderer import diagnostics, node_activity  # noqa: F401
        from . import flows, run_surface, takes_surface  # noqa: F401
        self.secrets = SurfaceHost.secrets_of(resolve_config_path(self.config))
        folder = directory()
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(folder, 0o700)
        running()
        while (held := _hold(folder / f"{self.id}.lock")) is None:
            time.sleep(0.01)         # another process is looking at it, for a moment
        self.held = held
        path, waiting = folder / f"{self.id}.sock", folder / f"{self.id}.new"
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(waiting))
        os.chmod(waiting, 0o600)
        self.listener.listen(8)
        self.listener.settimeout(1.0)
        os.rename(waiting, path)     # seen only once it answers
        threading.Thread(target=self._accept, name="web-render-link", daemon=True).start()

    def _accept(self):
        while not self.closed:
            try:
                sock, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            sock.settimeout(None)
            threading.Thread(target=self._serve, args=(sock,), name="web-render-viewer", daemon=True).start()

    def _serve(self, sock):
        viewer = None
        try:
            viewer = _Viewer(self, sock)
            with self.lock:
                self.viewers.append(viewer)
            viewer.run()
        except Exception as error:  # noqa: BLE001 - this page's view ends; the render and other pages go on
            self.trouble(error)
        finally:
            if viewer is None:
                sock.close()
            else:
                with self.lock:
                    if viewer in self.viewers:
                        self.viewers.remove(viewer)
                viewer.end()

    def trouble(self, error):
        if not self.closed and not self.said:
            self.said = True
            self.bus.log(f"The web page stopped following this render ({type(error).__name__}: {error}). The render "
                         "itself is not affected.", severity="warning")

    def close(self, status):
        """The terminal's screen has closed: say how the run ended, for at most a second, and take the socket away."""
        self.closed = True
        try:
            with self.lock:
                viewers, self.viewers = self.viewers, []
            for viewer in viewers:
                viewer.say_result(status)
            until = time.monotonic() + 1.0
            for viewer in viewers:
                viewer.conn.close(flush_seconds=max(0.0, until - time.monotonic()))
            if self.listener is not None:
                self.listener.close()
            if self.held is not None:
                with self.held:
                    _remove(directory(), self.id)
        except Exception:  # noqa: BLE001 - the command's own result matters; whoever looks next removes the rest
            pass


class _Viewer(SurfaceHost):
    """One web server following the render."""

    def __init__(self, link, sock):
        from ..run_shell_model import WEB_KEYS, RunModelView
        super().__init__(Connection(sock, limit=VIEWER_QUEUE, wait=False), link.id, link.secrets)
        self.link = link
        self.model = RunModelView(link.model, keys={**WEB_KEYS, "close": "q in its terminal"})
        self.library = []                 # the library's other books, for "Add books" (the server sends them)

    def run(self):
        from ..run_controller import RunController, RunPolicy
        link, model = self.link, self.model
        self.send({"type": "hello", "protocol": PROTOCOL, "pid": os.getpid(), "title": model.title,
                   "books": link.books, "started": time.time() - max(0.0, model._clock() - model.started)})
        policy = RunPolicy(no_resume=PAID) if link.remote else RunPolicy()
        ctl = RunController(model, link.bus, say=self.notice, policy=policy, resume=self._resume, stop=self._request,
                            resumable=lambda: not link.remote and bool(link.resumable()))
        self.open_run(ctl, lambda: self.library)
        with self.lock:
            earlier = [event for event in link.bus.subscribe(self._on_event) if event.kind == "log"][-LOG_LINES:]
            self.logs = [self._line(event) for event in earlier]
        threading.Thread(target=self._follow, name="web-render-view", daemon=True).start()
        while (message := self.conn.receive()) is not None:
            kind = message.get("type")
            if kind == "call":
                threading.Thread(target=self._call, args=(message,), daemon=True).start()
            elif kind == "books":
                self.library = [tuple(item) for item in message.get("books") or []]
            elif kind == "stop" and not model.stopping:
                ctl.stop()
            elif kind == "stop_now":
                if not model.stopping:
                    ctl.stop()
                ctl.stop()

    def _on_event(self, event):
        """On the render's own thread: one line kept, sent by ``_follow``."""
        if event.kind == "log":
            with self.lock:
                self.logs.append(self._line(event))

    def _follow(self):
        try:
            self._tick()
        except Exception as error:  # noqa: BLE001 - said once in the render's log; the page connects again
            self.link.trouble(error)
            self.conn.cut()

    def _request(self):
        """The command's stop request, naming in the terminal who asked."""
        request, first = self.link.stop(), not self.model.stopping
        if request is None:
            return None

        def ask():
            self.link.bus.log("Asked on the web page to stop" + (" at safe boundaries" if first else " at once"),
                              severity="warning")
            request()
        return ask

    def _resume(self, books):
        self.link.bus.log("Asked on the web page to run this again", severity="warning")
        self.link.resume(books)

    def say_result(self, status):
        self._flush()
        if status is not None:
            self.send({"type": "result", "status": status, "words": self.link.exit_words(status),
                       "closing": self.model.closing_lines(), "resumable": False})

    def end(self):
        self.link.bus.unsubscribe(self._on_event)
        self.model.close()
        self.conn.close(flush_seconds=0.2)
        for surface in list(self.surfaces.values()):
            surface.lanes.shutdown()      # work already under way (a take being used) finishes
