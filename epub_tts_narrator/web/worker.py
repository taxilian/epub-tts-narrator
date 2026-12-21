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
    def drop(self, surface_id):
        pass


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
        from .flows import FlowSessions, Lanes
        surface_id = f"job-{self.job_id}-findings"
        ended = {"event": threading.Event(), "value": None}

        def decided(value):
            ended["value"] = value
            ended["event"].set()
        surface = FindingsSurface(surface_id, f"job-{self.job_id}", question.live, book=question.view.get("book", ""),
                                  on_decided=decided)
        surface.lanes = Lanes()
        surface.safe = self.safe
        surface.listeners.append(lambda changed: self.send({"type": "surface", "surface_id": surface_id,
                                                            "snapshot": changed.snapshot()}))
        if self.flow_sessions is None:
            self.flow_sessions = FlowSessions(_Hub(self), None, _Surfaces())
        self.surfaces[surface_id] = surface
        self.send({"type": "surface", "surface_id": surface_id, "kind": "findings", "snapshot": surface.snapshot()})
        while not ended["event"].wait(0.2):
            if self.gone:
                raise HostGone("the web server has gone")
        self.surfaces.pop(surface_id, None)
        self.send({"type": "surface_closed", "surface_id": surface_id})
        surface.lanes.shutdown()
        return ended["value"]

    def _call(self, message):
        """A flow call on a hosted surface, answered with the flow protocol's response."""
        from .flows import Refresh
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
        request = self.request
        if now:
            self._exit(130)
        if request is None or self.stopping:
            return
        self.stopping = True
        request()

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
        ticker = threading.Thread(target=self._tick, name="web-worker-view", daemon=True)
        ticker.start()
        threading.Thread(target=self.listen, name="web-worker-listen", daemon=True).start()
        self.send({"type": "hello", "pid": os.getpid(), "title": spec.title, "layout": spec.layout})
        with host.active(ask=self.ask, stdin=True, capture=True):
            result, raised = host.run(lambda: module.main(argv, in_shell=True), interrupt_scope=scope,
                                      started=self._started)
            status = host.finish(result, raised)
        self._flush()
        self.send({"type": "view", "view": self.view()})
        self._send_result(status)
        return status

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
            self.logs.append({"seq": self.log_seq, "text": event.text, "severity": event.severity})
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

    def _tick(self):
        while not self.conn.closed.is_set():
            time.sleep(VIEW_SECONDS)
            self._flush()
            host = self.host
            if host is not None and host.model.changed.is_set():
                host.model.changed.clear()
                self.send({"type": "view", "view": self.view()})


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
