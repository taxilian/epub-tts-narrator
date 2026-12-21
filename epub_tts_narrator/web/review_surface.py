"""The review of one book for the web: ``ReviewApp`` with its focus set per call (stdlib).

Every call sets the focus and view settings it needs on the one ``ReviewApp`` and reads or acts
under the surface lock, so tabs and requests never see each other's focus. The rows and their
wording are ``ReviewApp``'s and ``review_tui_model``'s; the actions are ``review_flows``. This
module only shapes them as ``web/schema.py`` says, keeps unsaved edits in a journal
(``web/journal``), and follows the book's files (``check_files``, driven by ``web/watch``).
"""

from __future__ import annotations

import secrets
from contextlib import contextmanager
from pathlib import Path

from .. import ui_flows
from ..review_flows import FLOWS
from ..review_tui_model import JOINER, UNASSIGNED, web_palette
from . import journal
from .flows import ending_result
from .surfaces import Surface
from .watch import signature

# Sidecars beside the book that the review reads (a change reloads it).
BOOK_FILES = ("manifest.json", "chapter-ignores.json", "line-ignores.json")


class BrowserPlayback:
    """The review's player on the server: audio plays in the browser, never on this machine."""

    def start(self, *_args, **_kwargs):
        raise ValueError("Audio plays in the browser on the web page")

    def poll(self, *_args, **_kwargs):
        return None

    def stop(self, *_args, **_kwargs):
        return None


def _render_mark(state="none"):
    return {"state": state, "attempt": None, "duration": None, "request_hash": None, "basis": None}


class ReviewSurface(Surface):
    kind = "review"
    flows = FLOWS

    def __init__(self, surface_id, epoch, *, book_id, directory, render_config=None, review_opener=None,
                 state_dir=None, audio=None, surfaces=None):
        super().__init__(surface_id, epoch)
        from ..review_tui import open_review
        self.book_id = book_id
        self.directory = Path(directory)
        self.state_dir, self.audio, self.surfaces = state_dir, audio, surfaces
        self.app = (review_opener or open_review)(directory, player=BrowserPlayback(), render_config=render_config)
        self.app.rerender_hint = "The Re-render bar above the book renders the changed chapters again."
        self.stale = False                 # the book changed on disk while edits were unsaved
        self.journal = None                # unsaved edits journaled before a restart, offered back
        self._spans = None
        self._book_files = self._render_files = None
        self._load_journal()
        self.rebaseline()

    def has_unsaved(self):
        return bool(self.app.unsaved_count())

    # Focus ---------------------------------------------------------------------------------------

    @contextmanager
    def _view(self, *, chapter=None, show_ignored=False, voice=None, query=None):
        """The app as one request sees it; its own view settings are put back afterwards."""
        app = self.app
        with self.lock:
            kept = (app.chapter_index, app.show_ignored, app.voice_filter, app.info_segment_id, app.notice,
                    app.search_query)
            try:
                app.show_ignored = bool(show_ignored)
                app.voice_filter = voice
                app.search_query = query.strip() if isinstance(query, str) and query.strip() else None
                if chapter is not None:
                    app.chapter_index = chapter
                yield app
            finally:
                (app.chapter_index, app.show_ignored, app.voice_filter, app.info_segment_id, app.notice,
                 app.search_query) = kept

    def _chapter_spans(self):
        """``(chapter count, {segment ID: chapter index})`` of the saved book (cached per document)."""
        if self._spans is None or self._spans[0] is not self.app.document:
            from ..review_tui_model import _chapter_spans
            spans = _chapter_spans(self.app.document)
            found = {segment["id"]: index for index, (_, _, segments) in enumerate(spans) for segment in segments}
            self._spans = (self.app.document, len(spans), found)
        return self._spans[1], self._spans[2]

    @contextmanager
    def focused(self, target):
        """The app focused on a flow's target (``{"segment_id"}``, ``{"chapter"}`` or the book), under the lock."""
        target = target or {}
        with self._view(show_ignored=True) as app:
            app.notice = ""
            count, chapters = self._chapter_spans()
            if "segment_id" in target:
                if target["segment_id"] not in chapters:
                    raise LookupError("No such passage in this book")
                app.chapter_index = chapters[target["segment_id"]]
                app.info_segment_id = target["segment_id"]
            elif "chapter" in target:
                chapter = target["chapter"]
                if type(chapter) is not int or not 0 <= chapter < count:
                    raise LookupError("No such chapter in this book")
                app.chapter_index = chapter
            yield app

    # Flows --------------------------------------------------------------------------------------

    def flow_list(self, target=None) -> list[dict]:
        """The actions offered for a target, with their labels as they read now."""
        scope = ("passage" if target and "segment_id" in target else "chapter" if target and "chapter" in target
                 else "book")
        with self.focused(target) as app:
            return self.flow_rows(app, scope)

    def result(self, flow_id, ending, value):
        notice = self.app.notice if isinstance(ending, ui_flows.Run) else ""
        return ending_result(ending, value, notice=notice or "")

    def open_sub(self, ask, sessions, web_flow):
        if ask.what != "takes":
            raise ValueError("This screen cannot open " + ask.what)
        from .takes_surface import TakesSurface
        opener = sessions, web_flow
        return self.surfaces.open("takes", secrets.token_hex(8), lambda surface_id, epoch: TakesSurface(
            surface_id, epoch, review=ask.args["review"], retired=ask.args["retired"], title=ask.title,
            audio=self.audio, safe=self.safe, opener=opener))

    def changed(self):
        """After every change: the journal follows the unsaved edits, and our own writes become the baseline."""
        with self.lock:
            if self.stale and not self.app.unsaved_count():
                # The edits that held a changed book back are saved or gone: read it as it now is.
                self.reload()
            self._keep_journal()
            self.rebaseline()
        super().changed()

    # Unsaved edits kept across a restart -------------------------------------------------------

    def _edits(self):
        app = self.app
        return {"pending": app.pending, "new_characters": app.new_characters, "taken": app.taken}

    def _keep_journal(self):
        if self.state_dir is not None:
            journal.save(self.state_dir, self.book_id, self.app.canonical_manifest_hash, self._edits())

    def _load_journal(self):
        if self.state_dir is None:
            return
        found = journal.load(self.state_dir, self.book_id, self.app.canonical_manifest_hash)
        self.journal = found if found and any(found.values()) else None

    def restore_journal(self) -> str:
        with self.lock:
            if self.journal is None:
                raise ValueError("No unsaved edits were kept")
            app = self.app
            app.pending.update(self.journal.get("pending") or {})
            app.new_characters.update(self.journal.get("new_characters") or {})
            app.taken.update(self.journal.get("taken") or {})
            for role_id, records in app.taken.items():
                app.roles.setdefault(role_id, records["role"])
                app.labels.setdefault(role_id, records["character"]["name"])
            count = len(self.journal.get("pending") or {})
            self.journal = None
            notice = f"{count} unsaved edit(s) restored; Save publishes them"
        self.changed()
        return notice

    def drop_journal(self):
        with self.lock:
            self.journal = None
            if self.state_dir is not None:
                journal.drop(self.state_dir, self.book_id)
        self.changed()

    # Following the book's files ------------------------------------------------------------------

    def _render_work(self):
        index = self.app.render_index
        try:
            from ..renderer.book_context import resolve_book_config
            from ..renderer.bundle import load_bundle
            if index._bundle is None:
                index._bundle = load_bundle(index.directory)
            return Path(resolve_book_config(index._bundle, index._settings())["render"]["work_dir"])
        except (OSError, ValueError):
            return None

    def _signatures(self):
        books = signature([self.directory / name for name in BOOK_FILES])
        work = self._render_work()
        renders = ()
        if work is not None:
            completed = work / "completed-chapters"
            try:
                checkpoints = sorted(completed.iterdir()) if completed.is_dir() else []
            except OSError:
                checkpoints = []
            renders = signature([work / "status.json", *checkpoints])
        return books, renders

    def rebaseline(self):
        self._book_files, self._render_files = self._signatures()

    def check_files(self):
        """Called by the change watch: follow a book changed by another program, and new render results."""
        books, renders = self._signatures()
        changed = False
        with self.lock:
            if books != self._book_files:
                self._book_files = books
                if self.app.unsaved_count():
                    # Edits are unsaved: the page offers to reload (keeping the edits whose passage is
                    # unchanged) or to discard; nothing is thrown away by itself.
                    self.stale = True
                else:
                    self.reload()
                changed = True
            if renders != self._render_files:
                self._render_files = renders
                self.app.render_index.reset()
                changed = True
            if changed:
                self.counter = next(self._counter)
        if changed:
            for listener in list(self.listeners):
                listener(self)

    def rerender_job(self):
        """The job that renders the changed chapters again and then packages the book: ``(key, fields, then)``."""
        with self.lock:
            numbers = sorted(self.app.awaiting_rerender)
        if not numbers:
            raise ValueError("No chapter is waiting to be rendered again")
        return (("renderer:render", {"bundle": [self.book_id], "chapters": ",".join(map(str, numbers)),
                                     "chapters_only": True}),
                ("renderer:assemble", {"bundle": self.book_id}))

    def rerender_started(self, numbers):
        with self.lock:
            self.app.awaiting_rerender.difference_update(numbers)
        self.changed()

    def reload(self) -> list[str]:
        """Read the saved book again, keeping unsaved edits whose passage did not change (``ReviewApp.reload``)."""
        with self.lock:
            app = self.app
            dropped = app.reload()
            app.ignored_chapters = app._load_ignored_chapters()
            app.ignored_lines, app.stale_lines = app._load_ignored_lines()
            self.stale = False
            self._spans = None
            self.notice = (f"Read the book again; {len(dropped)} unsaved edit(s) dropped because their passage "
                           "changed" if dropped else "Read the book again")
            self._keep_journal()
            self._book_files = signature([self.directory / name for name in BOOK_FILES])
            return dropped

    notice = ""

    # Reads -------------------------------------------------------------------------------------

    def book_view(self, *, show_ignored=False, voice=None) -> dict:
        with self._view(show_ignored=show_ignored, voice=voice) as app:
            from ..book_details import document_book
            book = document_book(app.document)
            slots = app.role_slots()
            legend = [{"role_id": role["id"], "voice_id": role.get("voice_id"),
                       "label": app.labels.get(role["id"], role["id"]),
                       "kind": role.get("kind", "dialogue"), "colour_slot": slots.get(role["id"]),
                       "lines": app.line_counts.get(role["id"], 0)}
                      for role in app.role_order() if app.line_counts.get(role["id"], 0)]
            chapters = []
            for row in app.chapter_rows():
                failure = row.get("failure")
                chapters.append({
                    "chapter": row["id"], "title": row["title"], "passages": row.get("voice_count", row["passage_count"]),
                    "review": row["review_count"], "unassigned": row["unassigned_count"],
                    "ignored": bool(row.get("ignored")), "ignored_lines": int(row.get("ignored_lines", 0)),
                    "failed": failure is not None,
                    "failure": (failure.get("error") or "This chapter failed to render") if failure else None,
                })
            notice, self.notice = self.notice, ""
            return {"book_id": self.book_id, "title": str(book.get("title") or ""),
                    "authors": [str(author) for author in book.get("authors") or []],
                    "chapters": chapters, "legend": legend, "palette": web_palette(),
                    "main_narrator": app.main_narrator, "pending": app.unsaved_count(),
                    "notice": notice or app.notice or "", "version": self.version(),
                    "stale": self.stale, "stale_lines": len(app.stale_lines),
                    "journal": len((self.journal or {}).get("pending") or {}),
                    "pending_text": (f"{app.unsaved_count()} unsaved edit(s)" if app.unsaved_count()
                                     else "No unsaved edits"),
                    "banners": self._banners(app), "flows": self.flow_list()}

    def _banners(self, app) -> list[dict]:
        """What the book needs said above it, each with what may be done about it."""
        banners = []
        kept = len((self.journal or {}).get("pending") or {})
        if kept:
            banners.append({"id": "journal", "severity": "info",
                            "text": f"{kept} unsaved edit(s) were kept when the web server last stopped.",
                            "actions": [{"id": "journal:restore", "label": "Restore them", "primary": True},
                                        {"id": "journal:drop", "label": "Drop them", "primary": False}]})
        if self.stale:
            banners.append({"id": "stale", "severity": "warning",
                            "text": "This book was saved by something else while you have unsaved edits.",
                            "actions": [{"id": "reload", "label": "Read it again, keeping edits whose passage is "
                                         "unchanged", "primary": True},
                                        {"id": "flow:discard", "label": "Discard my edits", "primary": False}]})
        if app.awaiting_rerender:
            numbers = sorted(app.awaiting_rerender)
            banners.append({"id": "rerender", "severity": "info",
                            "text": (f"{len(numbers)} chapter(s) changed since their last render: "
                                     + ", ".join(map(str, numbers))
                                     + ". One job renders them again, then packages the book."),
                            "actions": [{"id": "rerender", "label": "Re-render", "primary": True}]})
        if app.stale_lines:
            banners.append({"id": "stale_lines", "severity": "warning",
                            "text": f"{len(app.stale_lines)} ignored line(s) no longer match this book's words; the "
                                    "next render refuses until they are dropped.",
                            "actions": [{"id": "flow:drop_stale_lines", "label": "Drop them…", "primary": True}]})
        return banners

    def chapter_page(self, chapter: int, *, show_ignored=False, voice=None, query=None) -> dict:
        """One chapter's passages; with ``query``, each row's matches of it (``ReviewApp.search_spans``)."""
        with self._view(chapter=chapter, show_ignored=show_ignored, voice=voice, query=query) as app:
            titles = {row["id"]: row for row in app.chapter_rows()}
            if chapter not in titles:
                raise LookupError("No such chapter in this book")
            document = app._effective_document()
            segments = {segment["id"]: segment for segment in document["segments"]}
            index = self._render_index(chapter)
            failure = titles[chapter].get("failure")
            rows, previous_block = [], None
            for row in app.passage_rows():
                segment = segments[row["segment_id"]]
                rows.append(self._row(app, row, segment, index, previous_block))
                previous_block = segment["block_id"]
            state = ("ignored" if titles[chapter].get("ignored") else "failed" if failure
                     else {"indexed": "rendered"}.get(index.get("status"), "not rendered"))
            page = {"chapter": chapter, "title": titles[chapter]["title"], "state": state,
                    "version": self.version(), "rows": rows}
        page["flows"] = self.flow_list({"chapter": chapter})
        return page

    def passage_flows(self, segment_id) -> list[dict]:
        return self.flow_list({"segment_id": segment_id})

    def _render_index(self, chapter):
        try:
            return self.app.render_index.chapter(chapter + 1)
        except (OSError, ValueError):
            return {"status": "unavailable", "segments": {}}

    def _row(self, app, row, segment, index, previous_block) -> dict:
        role_ids = list(row["role_ids"])
        roles = app.roles
        narration = segment["kind"] == "narration" or all(roles.get(role_id, {}).get("kind") == "narration"
                                                          for role_id in role_ids) and bool(role_ids)
        reader = None
        if narration and role_ids:
            reader = "main" if role_ids == [app.main_narrator] else "other"
        flags = []
        if row.get("review_required"):
            flags.append("review")
        if not role_ids:
            flags.append("unassigned")
        if row.get("failed"):
            flags.append("failed")
        if row.get("corrected"):
            flags.append("corrected")
        clips = index.get("segments", {}).get(segment["id"]) or []
        mark = _render_mark("failed" if row.get("failed") else "accepted" if clips else "none")
        if clips:
            mark["request_hash"] = clips[0].get("request_hash")
        book_text = None
        if row.get("corrected"):
            from ..text_edits import book_words
            book_text = book_words(segment).strip()
        return {
            "segment_id": segment["id"], "block_id": segment["block_id"],
            "start": int(segment["start"]), "end": int(segment["end"]),
            "text": row["text"], "book_text": book_text, "kind": segment["kind"],
            "role_ids": role_ids, "labels": list(row["speaker_labels"]),
            "speaker": JOINER.join(row["speaker_labels"]) if row["speaker_labels"] else UNASSIGNED,
            "colour_slots": list(row["role_indices"]), "reader": reader,
            "direction": (segment.get("delivery") or {}).get("direction") or "",
            "cues": [{"kind": kind, "label": label} for kind, label in app.passage_cues(segment["id"])],
            "flags": flags, "ignored": bool(row.get("ignored")), "pending": segment["id"] in app.pending,
            "paragraph_start": segment["block_id"] != previous_block,
            "render": mark, "time_range": None,
            "matches": [list(span) for span in app.search_spans(row["text"])],
        }

    def chapter_takes(self, chapter: int, start=None) -> dict:
        """Play from here: the chapter's accepted takes in reading order (dry), from ``start`` on."""
        with self._view(chapter=chapter, show_ignored=False) as app:
            items, started = [], start is None
            for row in app.passage_rows():
                started = started or row["segment_id"] == start
                if not started:
                    continue
                app.info_segment_id = row["segment_id"]
                take = app.accepted_take()
                if take and take.get("audio_path"):
                    try:
                        audio = self.audio.url(take["audio_path"])
                    except ValueError:
                        continue
                    items.append({"segment_id": row["segment_id"], "audio": audio,
                                  "label": f"take {take.get('attempt', '?')}"})
            return {"chapter": chapter, "items": items}

    def search(self, query: str, *, show_ignored=False, voice=None) -> dict:
        with self._view(show_ignored=show_ignored, voice=voice, query=query) as app:
            matches = app.search_matches(scope="book") if query.strip() else []
            quoted = "“" + " ".join(query.split()) + "”"
            notice = (f"{quoted}: {len(matches)} match" + ("es" if len(matches) != 1 else "")) if matches \
                else (f"Not found: {quoted}" if query.strip() else "Type what to look for.")
            return {"query": query, "matches": [{"chapter": chapter, "segment_id": segment_id}
                                                for chapter, segment_id in matches], "notice": notice}
