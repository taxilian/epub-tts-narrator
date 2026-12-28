"""A web job's own process: one command under ``RunHost``, talking to the server over a socket (stdlib).

Started by the server as ``python -m epub_tts_narrator.web.worker --fd N``
over one end of a ``socket.socketpair()``; the command's argv and settings
arrive as the first message (``start``), never on the command line. The
command runs exactly as in the run shell (``main(argv, in_shell=True)``):
its output, boards and progress go to the bus, which this worker forwards
as log batches and view snapshots; its questions (``question_channel``) go
to the server and wait for the person's answer. verify-attribution's
findings are a surface hosted here, driven by the page through flow calls.

Jobs end with the server: when the socket closes, a waiting question raises
``HostGone`` (an interrupt, never an answer) and a render stops at safe
boundaries; the command resumes on its next run.
"""

from __future__ import annotations

import os
import secrets as tokens
import socket
import sys
import threading
import time

from ..question_channel import HostGone
from ..ui_flows import button_names, name_actions
from .wire import Connection

VIEW_SECONDS = 0.5
LOG_BATCH = 200


class _Hub:
    """``EventHub.publish`` for a hosted surface's flows: their events go to the server."""

    def __init__(self, worker):
        self.worker = worker

    def publish(self, kind, data):
        self.worker.send({"type": "event", "kind": kind, "data": data})


class _Surfaces:
    """The worker's hosted sub-surfaces as ``FlowSessions`` drops them (a takes view closing)."""

    def __init__(self, worker=None):
        self.worker = worker

    def drop(self, surface_id):
        if self.worker is not None:
            self.worker._drop_surface(surface_id)


AUDIO = "audio-file:"   # a hosted surface's audio, as the server turns it into a token (never a path on the page)


class _AudioRefs:
    @staticmethod
    def url(path):
        return AUDIO + str(path)


class _PagePlayback:
    """One file the command plays (``audition.AudioPlayer``), played by the job's page: a ``listen`` question the
    page answers with how it ended. No audio ever plays on the machine this worker runs on."""

    def __init__(self, worker, path):
        self.worker = worker
        self.question_id, self.waiting = worker.pose("listen", {"audio": _AudioRefs.url(path)})

    def poll(self):
        if not self.waiting["event"].is_set():
            return None
        return self.worker.answered(self.question_id, self.waiting)

    def stop(self):
        self.worker.withdraw(self.question_id)


class Worker:
    def __init__(self, conn, start):
        self.conn = conn
        self.start = start
        self.job_id = str(start.get("job_id", ""))
        self.secrets = self._secrets(start.get("config"))
        self.lock = threading.Lock()
        self.questions = {}               # id -> {"event", "answer", "gone"}
        self.request = None               # the interrupt scope's stop request
        self.stopping = False
        self.gone = False
        self.surfaces = {}
        self.flow_sessions = None
        self.host = None
        self.logs = []
        self.log_seq = 0
        self.screens = []                 # interactive commands' screens open here (cast, accents)
        self.accents = None               # the accent plan beside the open cast (``accents_beside``), once shown
        self.accents_lock = threading.Lock()
        self.ctl = None                   # a render's RunController (the run surface's decisions)
        self.run_surface = None
        self.wake = threading.Event()     # a held render: resume asked, stop asked, or the server gone
        self.resume_books = None
        self.end_hold = False
        self.last_used = time.monotonic()
        self.take_seq = 0                 # live takes already sent
        self.working = []                 # the passages being made, as last sent
        self.has_model = False            # the server let this screen's command load a speech model
        self.claims = {}                  # id -> {"event", "reply"}: asked, not answered yet

    # Text leaving the process -----------------------------------------------------------------

    @staticmethod
    def _secrets(config):
        from ..renderer.diagnostics import configured_secrets
        found = set()
        if config:
            import tomllib
            from pathlib import Path
            for path in (Path(config), Path(config).with_name("runpod.local.toml")):
                try:
                    found |= configured_secrets(tomllib.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass
        return found

    def safe(self, value):
        from ..renderer.diagnostics import safe_error_text
        if isinstance(value, str):
            return safe_error_text(value, self.secrets)
        if isinstance(value, dict):
            return {key: self.safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.safe(item) for item in value]
        return value

    def send(self, message):
        return self.conn.send(self.safe(message))

    # Questions --------------------------------------------------------------------------------

    def ask(self, question):
        """The person's answer to one of the command's questions (``question_channel`` host)."""
        if question.kind == "findings":
            return self._findings(question)
        question_id, waiting = self.pose(question.kind, question.view)
        waiting["event"].wait()
        return self.answered(question_id, waiting)

    def pose(self, kind, view):
        """Send a question to the page; ``(its ID, what waits for the answer)``."""
        question_id = tokens.token_urlsafe(8)
        waiting = {"event": threading.Event(), "answer": None}
        with self.lock:
            if self.gone:
                raise HostGone("the web server has gone")
            self.questions[question_id] = waiting
        self.send({"type": "question", "id": question_id, "kind": kind, "view": view})
        return question_id, waiting

    def answered(self, question_id, waiting):
        with self.lock:
            self.questions.pop(question_id, None)
        if waiting.get("gone"):
            raise HostGone("the web server has gone")
        return waiting["answer"]

    def withdraw(self, question_id):
        """A question the command no longer asks (playback it stopped itself)."""
        with self.lock:
            asked = self.questions.pop(question_id, None)
        if asked is not None:
            self.send({"type": "question_withdrawn", "id": question_id})

    def claim_model(self):
        """Before a hosted screen's work loads a speech model (``tui_support.model_host``), or a held render runs
        again: the server answers whether another job uses one (or changes the series). Refused, the work fails with that reason before anything is spent."""
        with self.lock:
            if self.has_model:
                return
            if self.gone:
                raise HostGone("the web server has gone")
            claim_id = tokens.token_urlsafe(8)
            waiting = self.claims[claim_id] = {"event": threading.Event(), "reply": None}
        self.send({"type": "claim", "id": claim_id})
        waiting["event"].wait()
        reply = waiting["reply"]
        if reply is None:
            raise HostGone("the web server has gone")
        if not reply.get("ok"):
            raise ValueError(reply.get("error") or "Another command is using the speech models")
        self.has_model = True

    def _findings(self, question):
        """verify-attribution's findings, hosted here until the person saves or leaves."""
        from .findings_surface import FindingsSurface
        surface_id = f"job-{self.job_id}-findings"
        ended = {"event": threading.Event(), "value": None}

        def decided(value):
            ended["value"] = value
            ended["event"].set()
        surface = FindingsSurface(surface_id, f"job-{self.job_id}", question.live, book=question.view.get("book", ""),
                                  on_decided=decided)
        self._sessions()
        self.host_surface(surface, "findings")
        while not ended["event"].wait(0.2):
            if self.gone:
                raise HostGone("the web server has gone")
        self.surfaces.pop(surface_id, None)
        self.send({"type": "surface_closed", "surface_id": surface_id})
        surface.lanes.shutdown()
        return ended["value"]

    def _sessions(self):
        from .flows import FlowSessions
        if self.flow_sessions is None:
            self.flow_sessions = FlowSessions(_Hub(self), _AudioRefs(), _Surfaces(self))
        return self.flow_sessions

    def host_surface(self, surface, kind, *, parent=None):
        """Serve ``surface`` from this worker: its snapshots go to the server as it changes. One opened from
        another (``parent``) is dropped with it."""
        from .flows import Lanes
        surface.parent = parent
        surface.lanes = surface.lanes or Lanes()
        surface.safe = self.safe
        surface.listeners.append(lambda changed: self.send({"type": "surface", "surface_id": changed.surface_id,
                                                            "kind": kind, "snapshot": changed.snapshot()}))
        self.surfaces[surface.surface_id] = surface
        self.send({"type": "surface", "surface_id": surface.surface_id, "kind": kind, "snapshot": surface.snapshot()})
        return surface

    def _open_takes(self, ask, sessions, web_flow):
        """A passage's takes, opened by the run view's ``takes`` flow, served from here."""
        from .takes_surface import TakesSurface
        surface_id = f"job-{self.job_id}-takes-{tokens.token_hex(4)}"
        surface = TakesSurface(surface_id, f"job-{self.job_id}", review=ask.args["review"],
                               retired=ask.args["retired"], title=ask.title, audio=_AudioRefs(), safe=self.safe,
                               opener=(sessions, web_flow))
        return self.host_surface(surface, "takes")

    def _show_screen(self, kind, controller, *, title="", **options):
        """An interactive command's own screen (``tui_support.surface_host``), served until the person closes it
        (Close on the page, Stop on the job) or the server goes."""
        surface = self._screen_surface(kind, controller, title=title, **options)
        tool = None
        if kind in {"pronounce", "queue"}:
            # The listening loop runs on its own thread; this one serves its screen until it ends.
            tool = threading.Thread(target=surface.run, name=f"web-{kind}", daemon=True)
        self.screens.append(surface)
        dirty = threading.Event()
        previous = None
        if tool is None:
            # Every log line and job step reports a change: the page is drawn again at most every 0.2 s.
            previous = getattr(controller, "_on_change", None)
            controller._on_change = dirty.set
            surface.opening()
        self._sessions()
        self.host_surface(surface, kind)
        if tool is not None:
            tool.start()
        outside = getattr(surface, "outside", None)
        looked = time.monotonic()
        try:
            while not surface.closed.wait(0.2):
                if self.gone:
                    break
                if outside is not None and time.monotonic() - looked > 1:
                    looked = time.monotonic()
                    if outside():
                        dirty.set()
                if dirty.is_set():
                    dirty.clear()
                    surface.refreshed()
                    self._accents_stale()
        finally:
            if tool is not None:
                surface.end_input()
                tool.join(timeout=5)
            else:
                controller._on_change = previous
            self.screens.remove(surface)
            self._drop_accents(surface)
            self._drop_surface(surface.surface_id)
            surface.lanes.shutdown()
        if tool is not None:
            if surface.raised is not None:
                raise surface.raised
            return surface.result
        return None

    # The accent plan beside the open cast ------------------------------------------------------

    def accents_beside(self, surface_id):
        """The accent plan of the cast screen ``surface_id``: opened on the first visit, then the same one, read
        again when a voice changed and nothing in it is unsaved."""
        from .accent_surface import AccentSurface, name_buttons
        cast = next((item for item in self.screens if item.surface_id == surface_id and item.kind == "cast"), None)
        if cast is None:
            raise LookupError("The cast is not open")
        with self.accents_lock:
            if self.accents is None or self.accents.beside is not cast:
                name_buttons()
                controller = cast.accent_controller()
                surface = AccentSurface(f"job-{self.job_id}-accents-{tokens.token_hex(4)}", f"job-{self.job_id}",
                                        controller, title=cast.title, beside=cast, on_saved=cast.accents_saved,
                                        open_sub=lambda sub: self.host_surface(sub, sub.kind, parent=self.accents.surface_id))
                controller._on_change = surface.redraw
                cast.ctl.accents_unsaved = surface.has_unsaved
                # The cast page says when the plan has unsaved changes, and stops saying it.
                unsaved = [False]

                def changed(_surface):
                    if unsaved[0] != surface.has_unsaved():
                        unsaved[0] = surface.has_unsaved()
                        cast.redraw()
                surface.listeners.append(changed)
                self.accents = self.host_surface(surface, "accents")
        self._accents_stale()
        return {"surface_id": self.accents.surface_id}

    def _accents_stale(self):
        surface = self.accents
        if surface is None:
            return
        in_use = any(flow.surface is surface for flow in self.flow_sessions.open_flows())
        with self.accents_lock:
            try:
                surface.reread_if_stale(in_use=in_use)
            except (ValueError, OSError) as error:
                surface.controller.log(f"Could not read the accent plan again: {self.safe(str(error))}", "error")

    def _drop_accents(self, cast):
        with self.accents_lock:
            surface, self.accents = self.accents, None
        if surface is not None and surface.beside is cast:
            self._drop_surface(surface.surface_id)
            surface.controller.close()
            surface.lanes.shutdown()

    def _screen_surface(self, kind, controller, *, title="", **options):
        surface_id = f"job-{self.job_id}-{kind}-{tokens.token_hex(4)}"
        if kind == "cast":
            from .cast_surface import BUTTONS, CastSurface
            name_actions(button_names(controller.flows, BUTTONS))
            return CastSurface(surface_id, f"job-{self.job_id}", controller, title=title, audio_ref=_AudioRefs.url,
                               open_sub=self._open_editor)
        if kind in {"pronounce", "queue"}:
            from .pronounce_surface import PronounceSurface
            return PronounceSurface(surface_id, f"job-{self.job_id}", controller, title=title,
                                    queue_mode=kind == "queue", audio_ref=_AudioRefs.url)
        if kind == "notes":
            from ..notes_flows import FLOWS
            from .notes_surface import NotesSurface
            name_actions(button_names(FLOWS), "notes")
            return NotesSurface(surface_id, f"job-{self.job_id}", controller, title=title)
        if kind == "accents":
            from .accent_surface import AccentSurface, name_buttons
            name_buttons()
            return AccentSurface(surface_id, f"job-{self.job_id}", controller, title=title,
                                 instructions=options.get("instructions"),
                                 open_sub=lambda sub: self.host_surface(sub, sub.kind, parent=surface_id))
        raise ValueError(f"No web screen for {kind}")

    def _open_editor(self, ask, sessions, web_flow):
        """An editor a cast flow opens (``Open(what)``), served from here as a sub-surface."""
        from .editor_surfaces import editor_surface
        surface_id = f"job-{self.job_id}-{ask.what}-{tokens.token_hex(4)}"
        surface = editor_surface(ask, surface_id, f"job-{self.job_id}", audio_ref=_AudioRefs.url,
                                 opener=(sessions, web_flow), host=self)
        return self.host_surface(surface, surface.kind, parent=web_flow.surface.surface_id)

    def _drop_surface(self, surface_id):
        for opened in [item for item in list(self.surfaces.values()) if item.parent == surface_id]:
            self._drop_surface(opened.surface_id)
        surface = self.surfaces.pop(surface_id, None)
        if surface is not None:
            dispose = getattr(surface, "dispose", None)
            if dispose is not None:
                try:
                    dispose()  # an editor's own work (an accent plan's model jobs, a pronounce run) ends with it
                except Exception as error:  # noqa: BLE001 - the page has gone on; said in the job's log
                    print(f"Closing {surface.kind}: {self.safe(error)}")
            self.send({"type": "surface_closed", "surface_id": surface_id})

    def close_screen(self, surface_id, *, now=False):
        """Close a hosted screen (Close on the page): refused while its work runs, unless ``now``."""
        surface = next((item for item in self.screens if item.surface_id == surface_id), None)
        if surface is None:
            # A screen opened from another (pronounce from the cast) closes the same way.
            surface = self.surfaces.get(surface_id)
        if surface is None or not hasattr(surface, "request_close"):
            raise LookupError("That screen is not open")
        shown = [surface, *([self.accents] if self.accents is not None and self.accents.beside is surface else [])]
        running = [label for item in shown for label in item.close()]
        # The accent plan closes with its cast: its unsaved changes are asked about first.
        unsaved = ["the accent plan's changes"] if len(shown) > 1 and shown[1].has_unsaved() else []
        if (running or unsaved) and not now:
            return {"closed": False, "running": running, "unsaved": unsaved}
        surface.request_close(now=now)
        return {"closed": True, "running": running, "unsaved": unsaved}

    def standing(self):
        """What the open screens are doing: running work, and what closing them would lose."""
        shown = [*self.screens, *([self.accents] if self.accents is not None else [])]
        running = [label for surface in shown for label in surface.close()]
        unsaved = [surface.title or surface.kind for surface in shown if surface.has_unsaved()]
        # A dialog or an editor someone has open (a description being typed) would be lost too.
        editing = [surface for surface in list(self.surfaces.values()) if surface not in shown]
        flows = self.flow_sessions.open_flows() if self.flow_sessions is not None else []
        return {"running": running, "unsaved": bool(unsaved or editing or flows), "open": bool(self.screens)}

    def close_idle(self):
        """Close the command's screens when nothing runs and nothing would be lost; else say what is there."""
        standing = self.standing()
        closed = not standing["running"] and not standing["unsaved"] and standing["open"]
        if closed:
            for surface in list(self.screens):
                surface.request_close(now=True)
        return {**standing, "closed": closed}

    def _call(self, message):
        """A flow call on a hosted surface, answered with the flow protocol's response."""
        from .flows import Refresh
        self.last_used = time.monotonic()
        operation = message.get("operation")
        try:
            if operation == "start":
                surface = self.surfaces[message["surface_id"]]
                result = self.flow_sessions.start(surface, message["flow"], message.get("target") or {},
                                                  message.get("version"), message.get("request_id"))
            elif operation == "answer":
                result = self.flow_sessions.answer(message["flow_id"], message.get("ask_id"), message.get("answer"),
                                                   message.get("request_id"))
            elif operation == "cancel":
                result = self.flow_sessions.cancel(message["flow_id"])
            elif operation == "snapshot":
                result = self.surfaces[message["surface_id"]].snapshot()
            elif operation == "finding":
                result = self.surfaces[message["surface_id"]].finding(message.get("index"))
            elif operation == "failure":
                result = self.surfaces[message["surface_id"]].failure(message.get("id"))
            elif operation == "chapter":
                result = self.surfaces[message["surface_id"]].chapter(str(message.get("key")))
            elif operation == "voice":
                result = self.surfaces[message["surface_id"]].voice(str(message.get("voice_id")))
            elif operation == "view":
                result = self.surfaces[message["surface_id"]].view(dict(message.get("change") or {}))
            elif operation == "note":
                result = self.surfaces[message["surface_id"]].note(message.get("note_id"))
            elif operation == "accents":
                result = self.accents_beside(message["surface_id"])
            elif operation == "group":
                group = message.get("group")
                result = self.surfaces[message["surface_id"]].group(None if group is None else str(group))
            elif operation == "editor":
                result = self.surfaces[message["surface_id"]].edit(str(message.get("action")),
                                                                   dict(message.get("values") or {}))
            elif operation == "recording":    # only the upload route sends it, with the server's own file
                result = self.surfaces[message["surface_id"]].put(message.get("position"), message["path"])
            elif operation == "pronounce":
                surface = self.surfaces[message["surface_id"]]
                action, values = message.get("action"), dict(message.get("values") or {})
                number = values.get("number")
                number = int(number) if isinstance(number, (int, float, str)) and str(number).isdigit() else None
                if action == "needs":
                    result = surface.needs(str(values.get("key", "")), number)
                elif action == "act":
                    result = surface.act(str(values.get("key", "")), values.get("value"), number)
                elif action == "detail":
                    result = surface.detail(number)
                elif action == "played":
                    result = surface.played(str(values.get("id", "")), str(values.get("how", "")))
                elif action == "interrupt":
                    result = surface.interrupt()
                else:
                    raise ValueError("No such pronounce action")
            elif operation == "close_screen":
                result = self.close_screen(message["surface_id"], now=bool(message.get("now")))
            elif operation == "standing":
                result = self.standing()
            elif operation == "close_idle":
                result = self.close_idle()
            elif operation == "expand":
                result = self.surfaces[message["surface_id"]].expand(bool(message.get("expanded")))
            else:
                raise LookupError("Unknown call")
            reply = {"ok": True, "result": result}
        except Refresh:
            reply = {"ok": False, "refresh": True, "error": "This view changed; it was read again."}
        except LookupError as error:
            reply = {"ok": False, "status": 404, "error": str(error) or "Not found"}
        except ValueError as error:
            reply = {"ok": False, "status": 400, "error": str(error)}
        self.send({"type": "reply", "call": message.get("call"), **reply})

    # Messages from the server -----------------------------------------------------------------

    def listen(self):
        while True:
            message = self.conn.receive()
            if message is None:
                self._lost()
                return
            kind = message.get("type")
            if kind == "answer":
                with self.lock:
                    waiting = self.questions.get(message.get("id"))
                if waiting is not None and not waiting["event"].is_set():
                    waiting["answer"] = message.get("answer")
                    waiting["event"].set()
            elif kind == "claimed":
                with self.lock:
                    waiting = self.claims.pop(message.get("id"), None)
                if waiting is not None:
                    waiting["reply"] = message
                    waiting["event"].set()
            elif kind == "stop":
                self.stop()
            elif kind == "stop_now":
                self.stop(now=True)
            elif kind == "call":
                threading.Thread(target=self._call, args=(message,), daemon=True).start()

    def _lost(self):
        """The server has gone: questions end as interrupts, and the command stops at safe boundaries."""
        with self.lock:
            self.gone = True
            waiting = [*self.questions.values(), *self.claims.values()]
        if self.host is not None:
            self.host.channel.end()
        for item in waiting:
            item["gone"] = True
            item["event"].set()
        self.stop()

    def stop(self, *, now=False):
        if now:
            self._exit(130)
        if self.screens:
            # Stop closes the open screen; the command then ends as it does when its screen closes.
            for surface in list(self.screens):
                surface.request_close(now=True)
            return
        if self.ctl is not None:
            if self.request is None:
                # A held render (it ended, waiting on the person): Stop closes it.
                self.end_hold = True
                self.wake.set()
                return
            if self.ctl.model.stopping and not self.gone:
                return  # already stopping: a second stop is only "stop now", asked for on its own
            self.ctl.stop()
            return
        request = self.request
        if request is None or self.stopping:
            return
        self.stopping = True
        request()

    def _resume(self, books):
        """The run view asked to run the command again (``RunController.resume``)."""
        self.resume_books = {"books": books}
        self.wake.set()

    def notice(self, text, severity="information", timeout=None):
        self.send({"type": "notice", "text": text, "severity": "warning" if severity == "warning" else
                   "error" if severity == "error" else "info"})

    def _exit(self, code):
        """Stop at once: the result is said first, then the process ends (``interrupts.hard_exit``)."""
        self._send_result(code, forced=True)
        self.conn.close(flush_seconds=2.0)
        os._exit(code)

    # Running the command ----------------------------------------------------------------------

    def _module(self):
        if self.start.get("cli") == "renderer":
            from ..renderer import cli
        else:
            from .. import cli
        return cli

    def run(self):
        from .. import tui_support
        from ..run_host import RunHost, raise_interrupts
        tui_support.HEADLESS = True
        module = self._module()
        argv = list(self.start["argv"])
        args = module.parser().parse_args(argv)
        spec = module.shell_spec(args, argv)
        from ..run_shell_model import WEB_KEYS
        host = self.host = RunHost(spec, ask=self.ask, keys=WEB_KEYS)
        host.bus.subscribe(self._on_event)
        scope = raise_interrupts
        if spec.graceful_render_stop:
            scope = self._render_scope()
        if spec.layout == "render":
            self._open_run(spec)
        ticker = threading.Thread(target=self._tick, name="web-worker-view", daemon=True)
        ticker.start()
        threading.Thread(target=self.listen, name="web-worker-listen", daemon=True).start()
        self.send({"type": "hello", "pid": os.getpid(), "title": spec.title, "layout": spec.layout,
                   "run_surface": getattr(self.run_surface, "surface_id", None)})
        command = (lambda: module.main(argv, in_shell=True))
        from ..tui_support import model_host, playback_host, surface_host
        # A command that is not a screen was allowed its model when it started (``Jobs._check_beside``).
        claim = self.claim_model if spec.layout == "surface" else None
        with (host.active(ask=self.ask, stdin=True, capture=True), surface_host(self._show_screen), model_host(claim),
              playback_host(lambda path: _PagePlayback(self, path))):
            while True:
                result, raised = host.run(command, interrupt_scope=scope, started=self._started)
                if self.ctl is None:
                    status = host.finish(result, raised)
                    break
                status, again = self._render_ended(result, raised)
                if again is None:
                    break
                command = self._restart(spec, again["books"])
        self._flush()
        self.send({"type": "view", "view": self.view()})
        self._send_result(status)
        return status

    def _open_run(self, spec):
        """A render's run view: the run shell's controller and flows, served to the page."""
        from ..run_controller import RunController, RunPolicy
        from .run_surface import RunSurface, new_surface_id
        policy = RunPolicy(auto_resume=not spec.remote, idle_finish_minutes=self.start.get("idle_minutes", 10))
        self.ctl = RunController(self.host.model, self.host.bus, say=self.notice, resumable=spec.resumable,
                                 policy=policy, resume=self._resume, stop=lambda: self.request)
        books = [tuple(item) for item in self.start.get("library_books") or []]
        self.run_surface = self.host_surface(RunSurface(new_surface_id(self.job_id), f"job-{self.job_id}", self.ctl,
                                                        books=books, open_takes=self._open_takes), "run")
        self._sessions()

    def _render_ended(self, result, raised):
        """``(status, again)``: the render ended; ``again`` ({"books"}) runs it again, None ends the job."""
        model = self.host.model
        outcome = self.ctl.command_done(result, raised)
        status = model.exit_code if isinstance(model.exit_code, int) else 1
        if outcome["notice"]:
            text, severity, _ = outcome["notice"]
            self.notice(text, severity)
        if outcome["resume"] is not False:
            return status, {"books": outcome["resume"]}
        if not outcome["hold"] or self.gone:
            return status, None
        # Held: failures to repair or rejected takes to judge. The person resumes, or Stop closes it; a
        # while with nothing asked of it ends it (``RunPolicy.idle_finish_minutes``).
        self.wake.clear()
        self.resume_books, self.end_hold = None, False
        self.last_used = time.monotonic()
        idle = (self.ctl.policy.idle_finish_minutes or 0) * 60
        while not (self.gone or self.end_hold):
            if self.resume_books is not None:
                self.has_model = False
                try:
                    # Held, it kept neither the model nor the series from others: ask for both again.
                    self.claim_model()
                    break
                except ValueError as error:
                    self.resume_books = None
                    self.notice(str(error), "warning")
            self.wake.wait(1.0)
            self.wake.clear()
            if idle and time.monotonic() - self.last_used > idle:
                self.notice("Closed after a while with nothing to do; Run again resumes it.", "warning")
                break
        if self.resume_books is not None and not self.gone:
            return status, self.resume_books
        return status, None

    def _restart(self, spec, books):
        """The same command again (only ``books`` of a queue), as the run shell's R does."""
        model = self.host.model
        command = spec.resume_command()(model, books) if spec.resume_command() is not None else None
        model.restart()
        self.host.bus.log(f"Resuming: attempt {model.attempt}" + (f" ({', '.join(books)})" if books else ""),
                          severity="warning")
        if command is None:
            argv = list(self.start["argv"])
            module = self._module()
            command = (lambda: module.main(argv, in_shell=True))
        self.stopping = False
        if self.run_surface is not None:
            self.run_surface.changed()
        return command

    def _started(self, request):
        self.request = request

    def _render_scope(self):
        from contextlib import contextmanager

        @contextmanager
        def scope():
            from ..renderer.interrupts import keyboard_interrupts
            with keyboard_interrupts(lambda message: print(message, file=sys.stderr),
                                     force_exit=self._exit) as controller:
                yield controller.request
        return scope

    def _send_result(self, status, *, forced=False):
        host = self.host
        words = host.spec.exit_words(status) if host is not None else "failed"
        closing = host.model.closing_lines() if host is not None else []
        again = None
        if host is not None and status != 0 and host.spec.resumable and host.spec.resume_argv is not None:
            try:
                again = host.spec.resume_argv(host.model, None)
            except Exception:  # noqa: BLE001 - running the same argv again is the fallback
                again = None
        self.send({"type": "result", "status": status, "words": words, "closing": closing, "forced": forced,
                   "again": again, "resumable": bool(host is None or host.spec.resumable)})

    # Forwarding what the command does ---------------------------------------------------------

    def _on_event(self, event):
        if event.kind != "log":
            return
        with self.lock:
            self.log_seq += 1
            self.logs.append({"seq": self.log_seq, "text": event.text, "severity": event.severity,
                              "book": event.scope.get("book"), "chapter": event.scope.get("chapter")})
            full = len(self.logs) >= LOG_BATCH
        if full:
            self._flush()

    def _flush(self):
        with self.lock:
            items, self.logs = self.logs, []
        if items:
            self.send({"type": "logs", "items": items})

    def view(self):
        model = self.host.model
        glance = [{"name": name, "value": value, "detail": detail, "level": level}
                  for name, (value, detail, level) in model.task_glance().items()]
        return {"state": model.state, "running": model.running, "summary": model.summary(), "glance": glance,
                "failures": [{"id": failure.get("id"), "text": str(failure.get("error") or failure.get("kind") or "")}
                             for failure in model.current_failures()]}

    def live(self):
        """What the live book view needs since it was last sent: new takes, the passages being made now, and every
        book's chapter states and failed passages."""
        model = self.host.model
        with model._lock:
            takes = []
            for work, passages in model.taken.items():
                for segment_id, take in passages.items():
                    if take["seq"] > self.take_seq:
                        takes.append({"work": work, "segment_id": segment_id, "chapter": take["chapter"],
                                      "audio": _AudioRefs.url(take["audio"]) if take.get("audio") else None,
                                      "seq": take["seq"]})
            books = {}
            for book, state in model.book_states.items():
                plan = model.chapter_plans.get(book) or {}
                books[str(book)] = {"key": state.get("key"), "state": state.get("state"),
                                    "chapters": {str(number): entry["state"] for number, entry in plan.items()},
                                    "failed": model.failed_passages(book)}
        if takes:
            self.take_seq = max(item["seq"] for item in takes)
        return {"takes": takes, "books": books, "working": self.working}

    def _tick(self):
        while not self.conn.closed.is_set():
            time.sleep(VIEW_SECONDS)
            self._flush()
            host = self.host
            if host is None:
                continue
            # A passage goes from being spoken to being checked without the run's own rows changing.
            working = [] if self.run_surface is None else host.model.working_passages(
                self.run_surface.ctl.node_status()[0])
            moved, self.working = working != self.working, working
            changed = host.model.changed.is_set()
            if changed:
                host.model.changed.clear()
                self.send({"type": "view", "view": self.view()})
            if self.run_surface is not None and (changed or moved):
                self.send({"type": "live", **self.live()})
            if self.run_surface is not None and changed:
                self.run_surface.redraw()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    fd = int(argv[argv.index("--fd") + 1])
    conn = Connection(socket.socket(fileno=fd))
    start = conn.receive()
    if not start or start.get("type") != "start":
        conn.close()
        return 2
    worker = Worker(conn, start)
    try:
        status = worker.run()
    except BaseException as error:  # noqa: BLE001 - said to the server, never lost
        worker.send({"type": "result", "status": 1, "words": "failed", "forced": False,
                     "closing": [f"{type(error).__name__}: {error}"]})
        status = 1
    conn.close()
    # Threads a command left behind (model clients, pools) must not keep the job alive.
    os._exit(status if isinstance(status, int) else 1)


if __name__ == "__main__":
    main()
