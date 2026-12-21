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
        if self.worker is not None and self.worker.surfaces.pop(surface_id, None) is not None:
            self.worker.send({"type": "surface_closed", "surface_id": surface_id})


AUDIO = "audio-file:"   # a hosted surface's audio, as the server turns it into a token (never a path on the page)


class _AudioRefs:
    @staticmethod
    def url(path):
        return AUDIO + str(path)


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
        self.ctl = None                   # a render's RunController (the run surface's decisions)
        self.run_surface = None
        self.wake = threading.Event()     # a held render: resume asked, stop asked, or the server gone
        self.resume_books = None
        self.end_hold = False
        self.last_used = time.monotonic()
        self.take_seq = 0                 # live takes already sent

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
        question_id = tokens.token_urlsafe(8)
        waiting = {"event": threading.Event(), "answer": None}
        with self.lock:
            if self.gone:
                raise HostGone("the web server has gone")
            self.questions[question_id] = waiting
        self.send({"type": "question", "id": question_id, "kind": question.kind, "view": question.view})
        waiting["event"].wait()
        with self.lock:
            self.questions.pop(question_id, None)
        if waiting.get("gone"):
            raise HostGone("the web server has gone")
        return waiting["answer"]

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

    def host_surface(self, surface, kind):
        """Serve ``surface`` from this worker: its snapshots go to the server as it changes."""
        from .flows import Lanes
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
            waiting = list(self.questions.values())
        if self.host is not None:
            self.host.channel.end()
        for item in waiting:
            item["gone"] = True
            item["event"].set()
        self.stop()

    def stop(self, *, now=False):
        if now:
            self._exit(130)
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
        with host.active(ask=self.ask, stdin=True, capture=True):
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
        while not (self.gone or self.end_hold or self.resume_books is not None):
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
        """What the live book view needs since it was last sent: new takes and every book's chapter states."""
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
                                    "chapters": {str(number): entry["state"] for number, entry in plan.items()}}
        if takes:
            self.take_seq = max(item["seq"] for item in takes)
        return {"takes": takes, "books": books}

    def _tick(self):
        while not self.conn.closed.is_set():
            time.sleep(VIEW_SECONDS)
            self._flush()
            host = self.host
            if host is not None and host.model.changed.is_set():
                host.model.changed.clear()
                self.send({"type": "view", "view": self.view()})
                if self.run_surface is not None:
                    self.send({"type": "live", **self.live()})
                    self.run_surface.changed()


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
