"""What serves a command's surfaces to the web from its own process: a job's worker, a render in a terminal (stdlib).

``SurfaceHost`` talks to the server over a ``wire.Connection``: hosted
surfaces with their flows and takes, a render's run view (``open_run``), its
messages in batches, the task view and the live book view twice a second.
``worker.Worker`` is one for a command the server started;
``render_link._Viewer`` is one for a render a person started in a terminal.
"""

from __future__ import annotations

import os
import secrets as tokens
import threading
import time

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
        return AUDIO + os.path.abspath(path)


class SurfaceHost:
    """One connection's surfaces and what they show; ``model`` is the run (``run_shell_model.RunModel``) shown."""

    model = None

    def __init__(self, conn, job_id, secrets=()):
        self.conn = conn
        self.job_id = str(job_id)
        self.secrets = set(secrets)
        self.lock = threading.Lock()
        self.surfaces = {}
        self.flow_sessions = None
        self.logs = []
        self.log_seq = 0
        self.ctl = None                   # a render's RunController (the run surface's decisions)
        self.run_surface = None
        self.take_seq = 0                 # live takes already sent
        self.working = []                 # the passages being made, as last sent

    # Text leaving the process -----------------------------------------------------------------

    @staticmethod
    def secrets_of(config):
        """The credentials in the settings file ``config``, never shown in any words sent."""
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

    # Hosted surfaces --------------------------------------------------------------------------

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

    def open_run(self, ctl, books):
        """A render's run view: the run shell's controller and flows, served to the page."""
        from .run_surface import RunSurface, new_surface_id
        self.ctl = ctl
        self.run_surface = self.host_surface(RunSurface(new_surface_id(self.job_id), f"job-{self.job_id}", ctl,
                                                        books=books, open_takes=self._open_takes), "run")
        self._sessions()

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

    def _operation(self, operation, message):
        """What a call on a hosted surface answers with."""
        if operation == "start":
            surface = self.surfaces[message["surface_id"]]
            return self.flow_sessions.start(surface, message["flow"], message.get("target") or {},
                                            message.get("version"), message.get("request_id"))
        if operation == "answer":
            return self.flow_sessions.answer(message["flow_id"], message.get("ask_id"), message.get("answer"),
                                             message.get("request_id"))
        if operation == "cancel":
            return self.flow_sessions.cancel(message["flow_id"])
        if operation == "snapshot":
            return self.surfaces[message["surface_id"]].snapshot()
        if operation == "finding":
            return self.surfaces[message["surface_id"]].finding(message.get("index"))
        if operation == "failure":
            return self.surfaces[message["surface_id"]].failure(message.get("id"))
        if operation == "chapter":
            return self.surfaces[message["surface_id"]].chapter(str(message.get("key")))
        if operation == "voice":
            return self.surfaces[message["surface_id"]].voice(str(message.get("voice_id")))
        if operation == "view":
            return self.surfaces[message["surface_id"]].view(dict(message.get("change") or {}))
        if operation == "note":
            return self.surfaces[message["surface_id"]].note(message.get("note_id"))
        if operation == "group":
            group = message.get("group")
            return self.surfaces[message["surface_id"]].group(None if group is None else str(group))
        if operation == "editor":
            return self.surfaces[message["surface_id"]].edit(str(message.get("action")),
                                                           dict(message.get("values") or {}))
        if operation == "expand":
            return self.surfaces[message["surface_id"]].expand(bool(message.get("expanded")))
        raise LookupError("Unknown call")

    def _call(self, message):
        """A flow call on a hosted surface, answered with the flow protocol's response."""
        from .flows import Refresh
        try:
            reply = {"ok": True, "result": self._operation(message.get("operation"), message)}
        except Refresh:
            reply = {"ok": False, "refresh": True, "error": "This view changed; it was read again."}
        except LookupError as error:
            reply = {"ok": False, "status": 404, "error": str(error) or "Not found"}
        except ValueError as error:
            reply = {"ok": False, "status": 400, "error": str(error)}
        self.send({"type": "reply", "call": message.get("call"), **reply})

    def notice(self, text, severity="information", timeout=None):
        self.send({"type": "notice", "text": text, "severity": "warning" if severity == "warning" else
                   "error" if severity == "error" else "info"})

    # Forwarding what the command does ---------------------------------------------------------

    def _on_event(self, event):
        if event.kind != "log":
            return
        with self.lock:
            self.logs.append(self._line(event))
            full = len(self.logs) >= LOG_BATCH
        if full:
            self._flush()

    def _line(self, event):
        """One message as the page gets it (call holding the lock)."""
        self.log_seq += 1
        return {"seq": self.log_seq, "text": event.text, "severity": event.severity,
                "book": event.scope.get("book"), "chapter": event.scope.get("chapter")}

    def _flush(self):
        with self.lock:
            items, self.logs = self.logs, []
        if items:
            self.send({"type": "logs", "items": items})

    def view(self):
        model = self.model
        glance = [{"name": name, "value": value, "detail": detail, "level": level}
                  for name, (value, detail, level) in model.task_glance().items()]
        return {"state": model.state, "running": model.running, "stopping": model.stopping,
                "summary": model.summary(), "glance": glance,
                "failures": [{"id": failure.get("id"), "text": str(failure.get("error") or failure.get("kind") or "")}
                             for failure in model.current_failures()]}

    def live(self):
        """What the live book view needs since it was last sent: new takes, the passages being made now, and every
        book's chapter states and failed passages."""
        model = self.model
        with model._lock:
            takes = []
            for work, passages in model.taken.items():
                for segment_id, take in passages.items():
                    if take["seq"] > self.take_seq:
                        takes.append({"work": os.path.abspath(work), "segment_id": segment_id, "chapter": take["chapter"],
                                      "audio": _AudioRefs.url(take["audio"]) if take.get("audio") else None,
                                      "seq": take["seq"]})
            books = {}
            for book, state in model.book_states.items():
                plan = model.chapter_plans.get(book) or {}
                books[str(book)] = {"key": os.path.abspath(state["key"]) if state.get("key") else None, "state": state.get("state"),
                                    "chapters": {str(number): entry["state"] for number, entry in plan.items()},
                                    "failed": model.failed_passages(book)}
        if takes:
            self.take_seq = max(item["seq"] for item in takes)
        return {"takes": takes, "books": books,
                "working": [{**item, "work": os.path.abspath(item["work"])} for item in self.working]}

    def _tick(self):
        while not self.conn.closed.is_set():
            time.sleep(VIEW_SECONDS)
            self._flush()
            model = self.model
            if model is None:
                continue
            # A passage goes from being spoken to being checked without the run's own rows changing.
            working = [] if self.run_surface is None else model.working_passages(
                self.run_surface.ctl.node_status()[0])
            moved, self.working = working != self.working, working
            changed = model.changed.is_set()
            if changed:
                model.changed.clear()
                self.send({"type": "view", "view": self.view()})
            if self.run_surface is not None and (changed or moved):
                self.send({"type": "live", **self.live()})
            if self.run_surface is not None and changed:
                self.run_surface.redraw()
