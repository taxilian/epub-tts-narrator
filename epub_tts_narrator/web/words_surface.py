"""A book's Pronunciations page: the readings chosen for its words, hosted by the server itself (stdlib).

``renderer/saved_words`` says what is saved and does every action; looking loads and starts nothing. Listening
to a word starts the ``pronounce`` job, whose own screen (``pronounce_surface``) then takes the page's place.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from ..ui_flows import Run
from .surfaces import Surface
from .watch import signature


class WordsSurface(Surface):
    kind = "words"

    def __init__(self, surface_id, epoch, *, directory, start, older):
        from ..renderer.saved_words import FLOWS
        super().__init__(surface_id, epoch)
        self.directory, self._start, self._older = Path(directory), start, older
        self.flows = FLOWS
        self._books = [self.directory]
        self._stale = False
        self.read()

    def _signature(self):
        return signature([book / name for book in self._books for name in
                          ("manifest.json", "name-pronunciations.json", "pronunciations.json")])

    def read(self):
        from ..analysis_directory import continuation_directories
        from ..renderer.bundle import load_bundle
        from ..renderer.saved_words import SavedWords
        with self.lock:
            self._books = [self.directory, *continuation_directories(self.directory)]
            self._files = self._signature()
            self.words = SavedWords(self.directory, load_bundle(self.directory)["source"], start=self._start,
                                    older=self._older)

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
            yield self.words

    def flow_arguments(self, spec, model, target):
        return (model, {"word": (target or {}).get("word")})

    def result(self, flow_id, ending, value):
        # What an action starts is a job: the page shows its screen once it is there.
        return super().result(flow_id, ending, None if isinstance(ending, Run) and isinstance(value, dict) else value)

    def snapshot(self):
        from ..renderer import saved_words
        with self.lock:
            self._fresh()
            found = []
            for row in self.words.rows:
                target = {"scope": "word", "word": row["word"]}
                found.append({"word": row["word"], "reading": row["reading"], "parts": row["parts"],
                              "origin": Path(row["origin"]).name if row["inherited"] else None,
                              "uses": row["uses"], "status": saved_words.status_words(row), "ready": row["ready"],
                              "flows": self.flow_rows(self.words, scope="word", target=target)})
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "words": found,
                    "empty": "" if found else saved_words.EMPTY, "older": self.words.older,
                    "flows": self.flow_rows(self.words, scope="book")}
