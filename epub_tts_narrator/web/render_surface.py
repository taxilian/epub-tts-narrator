"""A book's Render page while no render runs: what is saved, its failures and takes, the audiobook (stdlib).

``run_surface.RunSurface`` over ``run_saved.SavedRunModel``, hosted by the server itself: nothing is started and
no model loaded by looking at it. It is read again when a file it came from changes. Rendering starts a job,
whose own run view then takes the page's place.
"""

from __future__ import annotations

import os
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from .. import run_saved
from ..run_controller import RunController, RunPolicy
from ..ui_flows import FlowSpec, registry
from .library import in_use
from .run_surface import RunSurface
from .watch import signature

# Of the run's actions, those that mean something without a run.
KEPT = ("takes", "edit_direction")


class _Bus:
    """The controller's log lines have no log here: each action's own words reach the person as its notice."""

    def log(self, *_values, **_named):
        return None


def _newest(folder):
    try:
        return max((entry.stat().st_mtime for entry in os.scandir(folder) if entry.name.endswith(".json")), default=0.0)
    except OSError:
        return 0.0


class RenderSurface(RunSurface):
    kind = "render"

    def __init__(self, surface_id, epoch, *, book_id, directory, config, start, audio, surfaces, shown=lambda value: value,
                 clock=time.time):
        super().__init__(surface_id, epoch, None)
        self.book_id, self.directory, self.config = book_id, Path(directory), config
        self._start = start                # start(): the render's job
        self.audio, self.surfaces, self.shown, self.clock = audio, surfaces, shown, clock
        self._files = self._work = self._output = None
        self._said = []
        self._stale = False               # a file it came from changed since it was read
        self.ctl = None
        kept = {name: self.flows[name] for name in KEPT}
        self.flows = registry(FlowSpec("resume", "Render", run_saved.start_flow, scope="run",
                                       help="Render what is not rendered yet or changed, then put the audiobook together"),
                              *kept.values())
        self.read()

    # Reading ------------------------------------------------------------------------------------

    def _signature(self):
        """Every file the saved state comes from: the book's own, its render work's records, its voices."""
        paths = [self.directory]
        try:
            paths += [entry.path for entry in os.scandir(self.directory)]
        except OSError:
            pass
        work = self._work or self.directory / "render-work"
        paths += [work / "status.json", work / "completed-chapters", work / "take-feedback.json",
                  self.directory / "voices"]
        if self._output:
            paths += [self._output / "audio-manifest.json"]
        return signature(sorted(map(str, paths))), "rendering" in in_use(self.directory)

    def read(self):
        """Read the saved state again; the failures get new numbers only when it changed."""
        from ..renderer.common import read_json
        from ..renderer.saved_render import saved_render
        with self.lock:
            saved = saved_render(self.directory, self.config)
            self._work, self._output = saved["work"], saved["output"]
            self._files = self._signature()
            book = saved["audiobook"]
            if book is not None:
                book["older"] = _newest(self._work / "completed-chapters") > book["made"] + 1
            title = (read_json(self.directory / "manifest.json").get("book") or {}).get("title") or self.directory.name
            model = run_saved.SavedRunModel(str(title), saved, elsewhere=self._files[1], review=self._review)
            self.ctl = RunController(model, _Bus(), say=self._say, policy=RunPolicy(auto_resume=False),
                                     resume=lambda _books: self._start())

    def _review(self, request_hash):
        from ..renderer.take_review import TakeReview
        from ..review_tui import no_render_running
        work = self._work
        return TakeReview(work, {"casting": {}}, None, request_hash, book=self.directory,
                          guard=lambda: no_render_running(work))

    def _say(self, text, severity="information", timeout=None):
        self._said.append(str(text))

    def check_files(self):
        """The change watch: only noted, and read again when somebody looks."""
        if not self._stale and self._signature() != self._files:
            self.changed()

    def changed(self):
        self._stale = True
        super().changed()

    def _fresh(self):
        if self._stale:
            self._stale = False
            self.read()

    @contextmanager
    def focused(self, target):
        with self.lock:
            self._fresh()
            yield self.ctl

    # Actions ------------------------------------------------------------------------------------

    def result(self, flow_id, ending, value):
        found = super().result(flow_id, ending, value)
        said, self._said = self._said, []
        return {**found, "notice": self.shown(" ".join(said))} if said else found

    def open_sub(self, ask, sessions, web_flow):
        from .takes_surface import TakesSurface
        if ask.what != "takes":
            raise ValueError("This view cannot open " + ask.what)
        opener = sessions, web_flow
        return self.surfaces.open("takes", secrets.token_hex(8), lambda surface_id, epoch: TakesSurface(
            surface_id, epoch, review=ask.args["review"], retired=ask.args["retired"], title=ask.title,
            audio=self.audio, safe=self.safe, opener=opener))

    # What the page draws ------------------------------------------------------------------------

    def _audiobook(self):
        book = self.ctl.model.saved["audiobook"]
        if book is None:
            return None
        try:
            url = self.audio.url(book["path"])
        except ValueError:
            return None
        return {"name": book["name"], "audio": url, "made": book["made"], "megabytes": round(book["bytes"] / 1e6, 1),
                "older": book["older"]}

    def snapshot(self):
        with self.lock:
            self._fresh()
            return self.shown({**super().snapshot(),
                               "saved": {"audiobook": self._audiobook(), "notes": self.ctl.model.notes(),
                                         "to_render": self.ctl.model.to_render(), "elsewhere": self.ctl.model.elsewhere}})

    def failure(self, failure_id):
        return self.shown(super().failure(failure_id))
