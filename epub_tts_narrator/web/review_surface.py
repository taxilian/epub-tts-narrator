"""The review of one book for the web: ``ReviewApp`` with its focus set per call (stdlib).

Every call sets the focus and view settings it needs on the one ``ReviewApp`` and reads or acts
under the surface lock, so tabs and requests never see each other's focus. The rows and their
wording are ``ReviewApp``'s and ``review_tui_model``'s; this module only shapes them as
``web/schema.py`` says.
"""

from __future__ import annotations

from contextlib import contextmanager

from ..review_tui_model import JOINER, UNASSIGNED, web_palette
from .surfaces import Surface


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

    def __init__(self, surface_id, epoch, *, book_id, directory, render_config=None, opener=None):
        super().__init__(surface_id, epoch)
        from ..review_tui import open_review
        self.book_id = book_id
        self.app = (opener or open_review)(directory, player=BrowserPlayback(), render_config=render_config)

    def has_unsaved(self):
        return bool(self.app.pending or self.app.new_characters)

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

    # Reads -------------------------------------------------------------------------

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
            return {"book_id": self.book_id, "title": str(book.get("title") or ""),
                    "authors": [str(author) for author in book.get("authors") or []],
                    "chapters": chapters, "legend": legend, "palette": web_palette(),
                    "main_narrator": app.main_narrator, "pending": app.unsaved_count(),
                    "notice": app.notice or "", "version": self.version()}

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
            return {"chapter": chapter, "title": titles[chapter]["title"], "state": state,
                    "version": self.version(), "rows": rows}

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

    def search(self, query: str, *, show_ignored=False, voice=None) -> dict:
        with self._view(show_ignored=show_ignored, voice=voice, query=query) as app:
            matches = app.search_matches(scope="book") if query.strip() else []
            quoted = "“" + " ".join(query.split()) + "”"
            notice = (f"{quoted}: {len(matches)} match" + ("es" if len(matches) != 1 else "")) if matches \
                else (f"Not found: {quoted}" if query.strip() else "Type what to look for.")
            return {"query": query, "matches": [{"chapter": chapter, "segment_id": segment_id}
                                                for chapter, segment_id in matches], "notice": notice}
