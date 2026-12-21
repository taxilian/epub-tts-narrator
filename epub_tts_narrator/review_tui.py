"""Interactive terminal review for published analyses; existing cast members only.

``ReviewApp`` owns every review state and decision (no curses, no Textual).
Two views drive it: the full-screen Textual screen (``review_tui_app``, the
default in a terminal) through its shared actions, and the curses adapter
below (``--plain``, or without Textual) through ``handle_key``/``draw``.
"""
# noqa: SIZE_OK — the pure terminal state machine and its sole curses adapter
# share one event/draw contract and are deliberately independent of the model.

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any

from .analysis_directory import _completed_directory
from .attribution_edits import DIRECTION_LIMIT
from .analysis_revision import read_for_revision, related_directories, revise_directories
from . import chapter_ignores, line_ignores
from .renderer import playback_speed
from .renderer.terminal import play_sample
from .review_tui_model import (
    apply_edits, edit_direction, edit_review, edit_speaker, ignored_empty_chapters, metadata,
    JOINER, UNASSIGNED, palette, passages, toc,
)
from .review_tui_render import (
    ChapterIndex, ClipRef, RenderIndex, TakeRow, archive_checkpoint, format_take, playback_notice,
)
from .speaker_decisions import _display, _role_labels
from .speaker_suggestions import rank_speakers


_KIND_BADGES = {"narration": "N", "dialogue": "D", "thought": "T",
                "letter": "L", "heading": "H", "other": "O"}


def _flat(value):
    """Make untrusted book/display text safe and single-line for a terminal."""
    return " ".join(_display(value).split())


def _selected(selected, role=None):
    return {"reverse": bool(selected), "role": role}


def _audio_player(command):
    from .renderer.audition import AudioPlayer
    return AudioPlayer(command)


# Vim keys the review handles like page and Home/End keys (Ctrl+D/Ctrl+U arrive as control characters).
VIM_KEYS = {"\x04": "NPAGE", "\x15": "PPAGE", "g": "HOME", "G": "END"}


# The audit note of a take a person chose in review-ui (``take_selection``'s manual selection).
TAKE_NOTE = "Accepted by a person listening in review-ui"


CHANGED_AFTER_SAVE = ("Another save changed this book right after yours; it was read again, so your next save "
                      "keeps that change.")
TAKES_BUSY = ("A render of this book is running, and it writes these takes too. Use or mark them in that "
              "render's run shell, or here after it finishes.")


@contextmanager
def no_render_running(work):
    """Hold the book's render locks while takes change (``workflow.exclusive_book_locks``), so no render races it.

    A running render makes it refuse (``ValueError``, ``TAKES_BUSY``); a render
    that starts meanwhile waits for the lock or refuses, as it would beside prune.
    """
    from .renderer.workflow import RenderBlocked, exclusive_book_locks
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive_book_locks(work))
        except RenderBlocked as exc:
            raise ValueError(TAKES_BUSY) from exc
        yield


def rerender_commands(directory, chapters):
    """The renderer argvs that rebuild ``chapters`` (manifest numbers) of a book, then package it again.

    ``--chapters-only`` takes no value, so the chapters go to ``--chapters``;
    ``assemble`` then republishes the whole book from its chapter audio.
    """
    book = str(directory)
    numbers = ",".join(str(number) for number in sorted(set(chapters)))
    return [["render", book, "--chapters", numbers, "--chapters-only"], ["assemble", book]]


class ReviewApp:
    """Curses-independent review state machine with receipt-bound saves."""

    def __init__(self, directory, document, *, revise_directories, related_directories,
                 player=None, play_sample=play_sample, list_takes=None, select_take=None, render_config=None,
                 receipt=None):
        """``receipt``: taken before ``document`` was read (``analysis_revision.read_for_revision``); every save
        is published under it. Without one it is taken now."""
        self.directory = Path(directory).resolve()
        self.document = document
        self._revise = revise_directories
        self.directories = [Path(path).resolve() for path in related_directories([self.directory])]
        self.expected_manifest_hashes = dict(receipt) if receipt is not None else self._manifest_hashes()
        self.canonical_manifest_hash = self._canonical_manifest_hash()
        self._rank_colours()
        self.player = player if player is not None else _audio_player(["/usr/bin/afplay"])
        self._play_sample = play_sample
        self._list_takes = list_takes
        self._select_take = select_take
        self.render_index = RenderIndex(self.directory, config=render_config)
        # Chapters whose takes changed here since their last render (manifest numbers): one re-render covers them.
        self.awaiting_rerender = set()
        # How a front end says to rebuild them (the web's Re-render bar); None: the commands to run.
        self.rerender_hint = None
        self.pending = {}
        # New characters staged for passages (``choose_speaker``): {segment_id: {"name", "description"}}.
        # Their passages stay unresolved in ``pending``; saving adds them through speaker decisions.
        self.new_characters = {}
        self.running = True
        self.view = "toc"
        rows = toc(self.document)
        self.toc_index = 0
        self.chapter_index = rows[0]["id"] if rows else 0
        self.passage_index = 0
        self.passage_scroll = 0
        self.info_segment_id: str | None = None
        self.info_cursor = 0
        self.info_scroll = 0
        self.speaker_options = []
        self.speaker_index = 0
        self.speaker_selected = []
        self.speaker_candidates = []
        self.speaker_reasons = {}
        self.direction_buffer = ""
        # The passage-text editor (``x``): the words typed so far and the cursor position in them.
        self.text_buffer = ""
        self.text_cursor = 0
        # What Drama 3 was given (``o``): its lines and the first one shown.
        self.sent_lines: list[str] = []
        self.sent_scroll = 0
        self.takes_segment_id: str | None = None
        self.takes_chapter: ChapterIndex | None = None
        self.takes_clips: list[ClipRef] = []
        self.takes_chunk_index = 0
        self.takes_rows: list[TakeRow] = []
        self.takes_index = 0
        self.takes_scroll = 0
        self.confirm_take_attempt: int | None = None
        self.return_view = "toc"
        self.notice = ""
        self.progress = []
        self.show_ignored = False
        # A voice whose lines alone are listed (``set_voice_filter``), else None.
        self.voice_filter: str | None = None
        self.ignored_chapters = self._load_ignored_chapters()
        # Single passages left out of the audiobook (``line_ignores``); ``show_ignored`` lists them too.
        self.ignored_lines, self.stale_lines = self._load_ignored_lines()
        if self.stale_lines:
            # Choices whose words changed: the render refuses until a person drops them (asked first).
            self.view = "confirm_stale_lines"
        self.confirm_ignore_index: int | None = None
        self.confirm_ignore_ignored = False
        self.book_cursor = 0
        self.book_field = "title"
        self.book_buffer = ""
        # Vim-style search in the current chapter (``search``/``next_match``/``previous_match``).
        self.search_query: str | None = None
        self.search_backward = False
        self.search_buffer = ""
        self.search_prompt_backward = False
        self.search_return = "passages"
        self.search_start: int | None = None
        self._sync_toc_selection()
        self.page_size = 10
        self._cast_labels(document)
        # Characters only earlier books of the series have: offered as speakers too, and taken into the book
        # with that book's records when a saved edit gives one a line (``earlier_cast``).
        self.taken = {}
        self.earlier = self._earlier_choices()

    def _cast_labels(self, document):
        self.roles = {role["id"]: role for role in document["cast"]["roles"]}
        self.labels = _role_labels(document["cast"]["roles"],
                                   {row["id"]: row for row in document["cast"]["characters"]},
                                   document["source"]["book"], document["cast"]["voices"])

    def _earlier_choices(self):
        from .earlier_cast import earlier_choices
        try:
            registry = _completed_directory(self.directory)[1]
        except (OSError, ValueError, KeyError):
            return {}
        return {records["role"]["id"]: records for records in earlier_choices(self.document, registry)}

    def _take(self, role_id):
        """Bring an earlier book's character into this review (saved with the edit that uses it)."""
        records = self.earlier[role_id]
        self.taken[role_id] = records
        self.roles[role_id] = records["role"]
        self.labels[role_id] = records["character"]["name"]

    def _with_taken(self, document, edits):
        """``document`` with the taken-in characters ``edits`` give lines to."""
        from .earlier_cast import take_in
        used = {role_id for segment in edits.values()
                for role_id in [segment.get("role_id"),
                                *(speaker.get("role_id") for speaker in segment.get("simultaneous_speakers", []))]}
        return take_in(document, [records for role_id, records in self.taken.items() if role_id in used])

    def _manifest_hashes(self):
        """The receipt of this book as it is now (``analysis_revision.receipt``: this book only)."""
        from .analysis_revision import receipt
        return receipt(self.directory)

    def _publish(self, candidate, scope, messages, **options):
        """Publish ``candidate`` under this review's receipt; the backup line goes to ``messages``."""
        from .analysis_revision import publish
        return publish({self.directory: candidate}, scope, self.expected_manifest_hashes,
                       progress=messages.append, revise=self._revise, directories=self.directories, **options)

    def _saved(self, document, messages, result=None):
        """After a save: the saved ``document`` and its receipt; ``messages`` join the progress lines.

        The receipt is the manifest hash the save itself wrote (``result``'s
        ``manifest_sha256``). When the book on disk no longer has it, another save
        landed after this one: the book is read again (``reload``), so the next save
        never writes this older document over that change.
        """
        self.progress.extend(messages)
        written = ((result.get("manifest_sha256") or {}).get(str(self.directory))
                   if isinstance(result, dict) else None)
        if written is None:
            self.document = document
            self.expected_manifest_hashes = self._manifest_hashes()
            self.canonical_manifest_hash = self._canonical_manifest_hash()
            self._rank_colours()
            return
        from .renderer.common import digest, regular_file
        import hashlib
        data = regular_file(self.directory / "manifest.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != written:
            self.reload()
            self.progress.append(CHANGED_AFTER_SAVE)
            return
        self.document = document
        self.expected_manifest_hashes = {str(self.directory): written}
        self.canonical_manifest_hash = digest(json.loads(data))
        self._rank_colours()

    def reload(self):
        """Read the saved book again (receipt first, ``read_for_revision``), keeping pending edits that still apply.

        A pending edit whose passage changed on disk is dropped and named in the
        returned list (segment IDs); the others stay staged.
        """
        document, _, taken = read_for_revision(self.directory)
        before = {segment["id"]: segment for segment in self.document["segments"]}
        after = {segment["id"]: segment for segment in document["segments"]}
        dropped = [segment_id for segment_id in self.pending
                   if after.get(segment_id) != before.get(segment_id)]
        for segment_id in dropped:
            self.pending.pop(segment_id, None)
            self.new_characters.pop(segment_id, None)
        self.document = document
        self.expected_manifest_hashes = dict(taken)
        self.canonical_manifest_hash = self._canonical_manifest_hash()
        self._rank_colours()
        self._cast_labels(document)
        for role_id, records in self.taken.items():
            self.roles.setdefault(role_id, records["role"])
            self.labels.setdefault(role_id, records["character"]["name"])
        self.earlier = self._earlier_choices()
        self.render_index.reset()
        return dropped

    def discard(self):
        """Drop every unsaved edit and staged new character."""
        self.pending.clear()
        self.new_characters.clear()
        self.taken = {}
        self.notice = "No unsaved changes"

    def _canonical_manifest_hash(self):
        """Canonical digest of this book's manifest (chapter_ignores' staleness key)."""
        from .renderer.common import digest, read_json, regular_file
        return digest(read_json(regular_file(self.directory / "manifest.json")))

    def _effective_document(self):
        if not self.pending:
            return self.document
        return apply_edits(self._with_taken(self.document, self.pending), self.pending)

    def _load_ignored_chapters(self):
        try:
            return chapter_ignores.ignored_indices(self.directory, self.document)
        except (ValueError, OSError) as exc:
            self.notice = "Could not load ignored chapters: " + _flat(exc)
            return frozenset()

    def _load_ignored_lines(self):
        try:
            found, stale = line_ignores.state(self.directory, self.document)
        except (ValueError, OSError) as exc:
            self.notice = "Could not load ignored lines: " + _flat(exc)
            return frozenset(), []
        if stale:
            self.notice = (f"{len(stale)} ignored line(s) no longer match this book's words; "
                           "the next render refuses until they are dropped.")
        return found, stale

    def line_ignored(self, segment_id=None):
        """Whether a passage (default: the focused one) is left out of the audiobook."""
        return (self.info_segment_id if segment_id is None else segment_id) in self.ignored_lines

    def set_line_ignored(self, ignored=None):
        """Ignore (or restore) the focused passage now (default: toggle); return whether it was saved.

        Saved at once, like a chapter ignore, and kept apart from unsaved attribution edits.
        """
        segment_id = self.info_segment_id
        if segment_id is None:
            self.notice = "Choose a passage first."
            return False
        if ignored is None:
            ignored = segment_id not in self.ignored_lines
        try:
            found, stale = line_ignores.save(
                self.directory, self.document, ignore=[segment_id] if ignored else [],
                restore=[] if ignored else [segment_id], expected_manifest_hash=self.canonical_manifest_hash)
        except (ValueError, OSError) as exc:
            self.notice = "Ignore save failed: " + _flat(exc)
            return False
        self.ignored_lines, self.stale_lines = found, stale
        if ignored:
            again = " (H shows ignored lines; i on it restores it)" if not self.show_ignored else " (i again restores it)"
            self.notice = ("Line ignored. The next render leaves it out of the audiobook and composes its chapter "
                           "again" + again + "; unsaved attribution edits are unchanged.")
        else:
            self.notice = ("Line restored. The next render reads it again and composes its chapter again; "
                           "unsaved attribution edits are unchanged.")
        self._keep_passage_in_range()
        return True

    def drop_stale_lines(self):
        """Forget ignored lines whose words changed (a person agreed); return whether it was saved."""
        count = len(self.stale_lines)
        try:
            found, stale = line_ignores.save(self.directory, self.document, drop_stale=True,
                                             expected_manifest_hash=self.canonical_manifest_hash)
        except (ValueError, OSError) as exc:
            self.notice = "Ignore save failed: " + _flat(exc)
            return False
        self.ignored_lines, self.stale_lines = found, stale
        self.notice = (f"Dropped {count} ignored line(s) whose words changed; those passages are read again. "
                       "Ignore them again if you still want them left out.")
        return True

    def _keep_passage_in_range(self):
        count = len(self._passage_rows())
        self.passage_index = max(0, min(self.passage_index, count - 1))

    def _filtered_toc_rows(self):
        """Apply the ignore filter without touching the cached render failures."""
        document = self._effective_document()
        rows = toc(document)
        if self.show_ignored:
            # Ignored chapters with no passages are hidden by toc(); surface
            # them so an explicit ignore can be restored.
            known = {row["id"] for row in rows}
            rows.extend(row for row in ignored_empty_chapters(document, self.ignored_chapters)
                        if row["id"] not in known)
            rows.sort(key=lambda row: row["id"])
        else:
            rows = [row for row in rows if row["id"] not in self.ignored_chapters]
        for row in rows:
            row["ignored"] = row["id"] in self.ignored_chapters
        if self.ignored_lines:
            from .review_tui_model import _chapter_spans
            lines = {index: sum(segment["id"] in self.ignored_lines for segment in segments)
                     for index, (_, _, segments) in enumerate(_chapter_spans(document))}
            for row in rows:
                if lines.get(row["id"]):
                    row["ignored_lines"] = lines[row["id"]]
        if self.voice_filter is not None:
            counts = self._voice_chapter_counts(document)
            rows = [dict(row, voice_count=counts[row["id"]]) for row in rows if counts.get(row["id"])]
        return rows

    def _voice_chapter_counts(self, document):
        """``{chapter index: passages in the filtered voice}``."""
        from .review_tui_model import _chapter_spans, segment_voices
        return {index: sum(self.voice_filter in segment_voices(document, segment) for segment in segments)
                for index, (_, _, segments) in enumerate(_chapter_spans(document))}

    def _sync_toc_selection(self):
        """Keep the cursor on the same original chapter id after filtering changes."""
        rows = self._filtered_toc_rows()
        for position, row in enumerate(rows):
            if row["id"] == self.chapter_index:
                self.toc_index = position
                return
        self.toc_index = max(0, min(self.toc_index, len(rows) - 1))
        if rows:
            self.chapter_index = rows[self.toc_index]["id"]

    def _request_ignore_toggle(self):
        rows = self._toc_rows()
        if not rows:
            return
        row = rows[self.toc_index]
        self.confirm_ignore_index = row["id"]
        self.confirm_ignore_ignored = row["id"] not in self.ignored_chapters
        self.view = "confirm_ignore"

    def _apply_ignore_toggle(self):
        chapter_index = self.confirm_ignore_index
        ignored = self.confirm_ignore_ignored
        self.view = "toc"
        if chapter_index is not None:
            self.set_ignored(chapter_index, ignored)

    def set_ignored(self, chapter_index, ignored):
        """Ignore (or restore) one chapter now; return whether it was saved (``notice`` says what happened)."""
        try:
            updated = chapter_ignores.set_ignored(
                self.directory, self.document, chapter_index, ignored,
                expected_manifest_hash=self.canonical_manifest_hash,
            )
        except (ValueError, OSError) as exc:
            self.notice = "Ignore save failed: " + _flat(exc)
            return False
        self.ignored_chapters = frozenset(updated)
        self._sync_toc_selection()
        number = chapter_index + 1
        if ignored:
            self.notice = (f"Chapter {number} ignored. The next render and assemble skip it; "
                           "unsaved attribution edits are unchanged.")
        else:
            self.notice = (f"Chapter {number} restored. The next render and assemble include it; "
                           "unsaved attribution edits are unchanged.")
        return True

    def _chapter_failure(self, chapter_index=None):
        """Return the persisted render failure for one chapter, if any."""
        index = self.chapter_index if chapter_index is None else chapter_index
        try:
            return self.render_index.failures().get(index + 1)
        except (ValueError, OSError):
            return None

    def _toc_rows(self):
        rows = self._filtered_toc_rows()
        for row in rows:
            row["failure"] = self._chapter_failure(row["id"])
        return rows

    def _passage_rows(self):
        rows = passages(self._effective_document(), self.chapter_index)
        failure = self._chapter_failure()
        known_ids = {row["segment_id"] for row in rows}
        failed_ids = set(failure["segment_ids"]) & known_ids if failure else set()
        slots = self.role_slots()
        for row in rows:
            row["failed"] = row["segment_id"] in failed_ids
            row["ignored"] = row["segment_id"] in self.ignored_lines
            if row["segment_id"] in self.new_characters:
                # A staged new character: named, in a colour of its own (as the speaker screen shows it),
                # until the save adds it.
                from .speaker_decisions import NEW
                name = self.new_characters[row["segment_id"]]["name"]
                row["speaker_labels"], row["role_ids"] = [name + " (new)"], [NEW + name]
            row["role_indices"] = [slots.get(role_id) for role_id in row["role_ids"]]
        if not self.show_ignored:
            rows = [row for row in rows if not row["ignored"]]
        if self.voice_filter is not None:
            from .review_tui_model import segment_voices
            document = self._effective_document()
            wanted = {segment["id"] for segment in document["segments"]
                      if self.voice_filter in segment_voices(document, segment)}
            rows = [row for row in rows if row["segment_id"] in wanted]
        return rows

    def _segment(self, segment_id):
        if segment_id in self.pending:
            return self.pending[segment_id]
        return next(segment for segment in self.document["segments"] if segment["id"] == segment_id)

    def _current_passage_id(self):
        rows = self._passage_rows()
        return rows[self.passage_index]["segment_id"] if rows else None

    def _original(self, segment_id):
        return next(row for row in self.document["segments"] if row["id"] == segment_id)

    def _store_edit(self, segment):
        original = self._original(segment["id"])
        if segment == original:
            self.pending.pop(segment["id"], None)
        else:
            self.pending[segment["id"]] = segment
        self.notice = "Unsaved changes" if self.unsaved_count() else "No unsaved changes"

    def _move_chapter(self, amount):
        rows = self._toc_rows()
        self.toc_index = max(0, min(len(rows) - 1, self.toc_index + amount))
        if rows:
            self.chapter_index = rows[self.toc_index]["id"]

    def _move_passage(self, amount):
        count = len(self._passage_rows())
        self.passage_index = max(0, min(count - 1, self.passage_index + amount))

    def failed_passage(self):
        """The current chapter's first known failed passage (its row index), or None (``notice`` says why)."""
        failure = self._chapter_failure()
        if failure is None:
            self.notice = "This chapter has no recorded render failure."
            return None
        rows = self._passage_rows()
        target = next((index for index, row in enumerate(rows) if row["failed"]), None)
        if target is None:
            self.notice = (f"Chapter {self.chapter_index + 1} render failed "
                           f"({failure['error_type']}); no exact failed-passage linkage was recorded.")
        return target

    def _jump_to_failure(self):
        """Open the chapter at its first known failed passage, when linkage exists."""
        target = self.failed_passage()
        if target is None:
            return
        self.passage_index = target
        self.passage_scroll = 0
        self.view = "passages"

    def _open_info(self):
        segment_id = self._current_passage_id()
        if segment_id is not None:
            self.info_segment_id = segment_id
            self.info_cursor = 0
            self.info_scroll = 0
            self.view = "info"

    def _open_speaker(self):
        self._load_speaker_options()
        self.view = "speaker"

    def _load_speaker_options(self):
        document = self._effective_document()
        segment = self._segment(self.info_segment_id)
        ranked = rank_speakers(document, segment)
        self.speaker_candidates = [row["role_id"] for row in ranked if row["role_id"] in self.roles]
        self.speaker_reasons = {row["role_id"]: row.get("reason", "") for row in ranked}
        ordered = list(self.speaker_candidates)
        ordered.extend(role["id"] for role in document["cast"]["roles"] if role["id"] not in ordered)
        # Then every character only earlier books of the series have, marked with its book.
        ordered.extend(role_id for role_id in [*self.taken, *self.earlier] if role_id not in ordered)
        self.speaker_options = [None, *ordered]
        current: list[str] = metadata(document, self.info_segment_id)["role_ids"]
        self.speaker_selected = list(current)
        self.speaker_index = self.speaker_options.index(current[0]) if current else 0

    def _commit_speaker(self, role_ids):
        if self.set_speakers(role_ids):
            self.view = "info"

    def _toggle_review(self):
        self.toggle_review()

    # Shared actions: the curses keys and the Textual screen both use these ------------

    def focus(self, chapter_index=None, segment_id=None):
        """Make a chapter (original partition index) and a passage the ones the actions apply to."""
        if chapter_index is not None:
            self.chapter_index = chapter_index
        if segment_id is not None:
            self.info_segment_id = segment_id

    def chapter_rows(self):
        return self._toc_rows()

    def passage_rows(self):
        return self._passage_rows()

    def detail_rows(self):
        """``[(field or None, text)]`` for the focused passage; fields are speaker, direction, review, takes."""
        return self._info_rows()

    def speaker_choices(self):
        """``([(role_id or None, label, reason)], selected role IDs)`` for the focused passage, ranked."""
        self._load_speaker_options()
        from .earlier_cast import note
        options = [(role_id, "Unresolved" if role_id is None else self.speaker_label(role_id),
                    self.speaker_reasons.get(role_id, "") or (note(self.earlier[role_id]) if role_id in self.earlier else ""))
                   for role_id in self.speaker_options]
        return options, list(self.speaker_selected)

    def speaker_view(self, paragraphs=6):
        """The focused passage as the shared speaker screen shows it (``speaker_decisions.passage_view``).

        The likely speakers first, every cast voice, earlier books' characters this book lacks
        (labelled with their book), and new characters staged in this review (``new:NAME``).
        """
        from .speaker_decisions import NEW, offer_new_names, review_view
        # The list's own order, so every voice has the colour the passage list gives it.
        roles = [role for role in self.role_order() if not role["id"].startswith(NEW)]
        view = review_view(self._effective_document(), self._segment(self.info_segment_id), labels=self.labels,
                           roles=roles, earlier={**self.earlier, **self.taken}, paragraphs=paragraphs)
        view = offer_new_names(view, self.new_names())
        view["main_narrator"] = self.main_narrator
        return view

    def new_names(self):
        """Names of the new characters staged in this review, in first-use order."""
        return list(dict.fromkeys(row["name"] for row in self.new_characters.values()))

    def new_character_blocked(self):
        """Why a new character could not be saved now (a render of this book), else None."""
        from .analysis_revision import save_blocked
        return save_blocked([self.directory], "speaker-decisions", action="adding a character")

    def take_in_blocked(self):
        """Why an earlier book's character could not join this book now (a render of it), else None."""
        from .analysis_revision import save_blocked
        return save_blocked([self.directory], "earlier-characters",
                            action="taking in a character from an earlier book")

    def choose_speaker(self, answer):
        """Apply the shared speaker screen's answer to the focused passage (``speaker_decisions.staged_answer``).

        False with ``notice`` saying why when the answer is refused.
        """
        from .speaker_decisions import check_new_character, staged_answer
        try:
            choice = staged_answer(answer)
            if choice is None:
                return True
            if choice[0] != "new":
                return self.set_speakers(choice[1] if choice[0] == "assign" else [])
            if (blocked := self.new_character_blocked()):
                raise ValueError(blocked)
            taken_names = [records["character"]["name"] for records in self.earlier.values()]
            name, description = check_new_character(self.document, list(self.new_characters.values()),
                                                    choice[1], choice[2], taken_names=taken_names)
            edited = edit_speaker(self._segment(self.info_segment_id), [], self.roles, self.labels)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        self.new_characters[self.info_segment_id] = {"name": name, "description": description}
        self.notice = f"{name} joins the cast when you save"
        return True

    def speaker_label(self, role_id):
        """A speaker choice's name: the cast's, or an earlier book's character's (its book is in the reason)."""
        return self.labels.get(role_id) or self.earlier[role_id]["character"]["name"]

    def role_order(self):
        """Every voice a passage can be given, in the order that fixes its colour on every screen: the cast's
        (taken-in characters included), earlier books' characters, then new characters staged here (``new:NAME``)."""
        from .speaker_decisions import NEW
        document = self.document  # the saved cast: a character taken in keeps its colour
        cast_ids = {role["id"] for role in document["cast"]["roles"]}
        earlier = {**self.earlier, **self.taken}
        from .review_tui_model import ranked_roles
        return [*ranked_roles([*document["cast"]["roles"],
                               *(records["role"] for role_id, records in earlier.items() if role_id not in cast_ids)],
                              self.line_counts),
                *({"id": NEW + name, "kind": "dialogue"} for name in self.new_names())]

    def _rank_colours(self):
        """Fix the speakers' colour order from the saved book (``line_counts``, ``main_narrator``).

        Done when the review opens and after each save or reload, never while the
        person reads, so no speaker's colour shifts under them.
        """
        from .review_tui_model import main_narrator, role_line_counts
        self.line_counts = role_line_counts(self.document)
        self.main_narrator = main_narrator(self.document, self.line_counts)

    def role_slots(self):
        """``review_tui_model.role_slots`` over ``role_order``: each voice's colour slot, None for the narrator."""
        from .review_tui_model import role_slots
        return role_slots(self.role_order(), self.main_narrator)

    def role_colors(self):
        """``review_tui_model.role_colors`` over ``role_order``: an xterm colour per voice, None for the narrator."""
        from .review_tui_model import role_colors
        return role_colors(self.role_order(), self.main_narrator)

    def role_slot(self, role_id, colors=None):
        """The voice's colour slot (its place among coloured voices), or None for the narrator or an unknown voice."""
        return self.role_slots().get(role_id)

    def set_speakers(self, role_ids):
        """Reassign the focused passage to existing cast members (two or more: simultaneous)."""
        earlier = [role_id for role_id in role_ids or [] if role_id not in self.roles and role_id in self.earlier]
        roles = {**self.roles, **{role_id: self.earlier[role_id]["role"] for role_id in earlier}}
        labels = {**self.labels, **{role_id: self.earlier[role_id]["character"]["name"] for role_id in earlier}}
        try:
            edited = edit_speaker(self._segment(self.info_segment_id), role_ids,
                                  roles, labels, candidates=self.speaker_candidates)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        if earlier and (blocked := self.take_in_blocked()):
            # Asked now, not when the person saves every edit of this review.
            self.notice = blocked
            return False
        for role_id in earlier:
            self._take(role_id)
        self.new_characters.pop(self.info_segment_id, None)
        self._store_edit(edited)
        if earlier:
            self.notice = ("Joins this book's cast when you save: "
                           + ", ".join(self.labels[role_id] for role_id in earlier))
        return True

    # Search within a chapter (vim ``/``, ``n``, ``N``): every passage stays listed --------

    @staticmethod
    def _search_pattern(query):
        """Smartcase: case-insensitive unless the query has a capital letter."""
        flags = 0 if any(character.isupper() for character in query) else re.IGNORECASE
        return re.compile(re.escape(query), flags)

    def search_spans(self, text):
        """``[(start, end)]`` of the active search in ``text`` (as shown), for highlighting; [] with no search."""
        if not self.search_query:
            return []
        return [match.span() for match in self._search_pattern(self.search_query).finditer(text)]

    def search_matches(self, scope="chapter"):
        """Where the active search matches a listed passage's text, speaker names or direction.

        ``scope="chapter"`` (the terminal's): row indexes of ``passage_rows``.
        ``scope="book"`` (the web page's): ``[(chapter_index, segment_id)]`` over every
        listed chapter in order, each chapter's rows listed as ``passage_rows`` lists them.
        """
        if not self.search_query:
            return []
        pattern = self._search_pattern(self.search_query)
        directions = {segment["id"]: segment["delivery"]["direction"]
                      for segment in self._effective_document()["segments"]}

        def hits(rows):
            return [index for index, row in enumerate(rows)
                    if any(pattern.search(_flat(field)) for field in
                           (row["text"], *row["speaker_labels"], directions.get(row["segment_id"]) or ""))]
        if scope == "chapter":
            return hits(self._passage_rows())
        if scope != "book":
            raise ValueError("search scope must be chapter or book")
        found, here = [], self.chapter_index
        try:
            for chapter in self._toc_rows():
                self.chapter_index = chapter["id"]
                rows = self._passage_rows()
                found += [(chapter["id"], rows[index]["segment_id"]) for index in hits(rows)]
        finally:
            self.chapter_index = here
        return found

    def search(self, query, backward=False, current=None):
        """Find ``query`` in the current chapter's listed passages (vim ``/``, or ``?`` with ``backward``).

        An empty query repeats the last search. The cursor moves to the first
        match after (before) row ``current`` (default: ``passage_index``; -1
        searches from the top), wrapping around the chapter. Returns the row
        index of the match, or None; ``notice`` says "match N of M" or why not.
        """
        query = query if query and query.strip() else (self.search_query or "")
        if not query:
            self.notice = "No previous search: type what to look for."
            return None
        self.search_query = query
        self.search_backward = bool(backward)
        return self._step_match(self.search_backward, current)

    def next_match(self, current=None):
        """Vim ``n``: the next match in the search's own direction, wrapping around the chapter."""
        return self._step_match(self.search_backward, current)

    def previous_match(self, current=None):
        """Vim ``N``: the next match in the opposite direction, wrapping around the chapter."""
        return self._step_match(not self.search_backward, current)

    def _step_match(self, backward, current):
        if not self.search_query:
            self.notice = "No search yet: press / to search this chapter."
            return None
        quoted = "“" + _flat(self.search_query) + "”"
        matches = self.search_matches()
        if not matches:
            where = " in the listed passages" if self.voice_filter is not None else ""
            self.notice = f"Not found{where}: {quoted}"
            return None
        here = self.passage_index if current is None else current
        if backward:
            earlier = [index for index in matches if index < here]
            target, wrapped = (earlier[-1], False) if earlier else (matches[-1], True)
        else:
            later = [index for index in matches if index > here]
            target, wrapped = (later[0], False) if later else (matches[0], True)
        self.passage_index = target
        self.info_segment_id = self._passage_rows()[target]["segment_id"]
        self.notice = f"{quoted}: match {matches.index(target) + 1} of {len(matches)}"
        if wrapped:
            self.notice += " (wrapped to the " + ("bottom)" if backward else "top)")
        return target

    def _open_search(self, backward):
        """Curses ``/`` or ``?``: type a query; from the chapter list it searches the highlighted chapter from its top."""
        if self.view == "toc":
            if not self._toc_rows():
                return
            self.passage_index = self.passage_scroll = 0
            self.search_start = len(self._passage_rows()) if backward else -1
        else:
            self.search_start = None
        self.search_return = self.view
        self.search_prompt_backward = backward
        self.search_buffer = ""
        self.view = "search"

    def _handle_search(self, key):
        if key == "ENTER":
            self.view = "passages"
            self.search(self.search_buffer, backward=self.search_prompt_backward, current=self.search_start)
        elif key == "ESC":
            self.view = self.search_return
        elif key == "BACKSPACE":
            self.search_buffer = self.search_buffer[:-1]
        elif key == "SPACE":
            self.search_buffer += " "
        elif isinstance(key, str) and len(key) == 1 and key.isprintable():
            self.search_buffer += key

    def _write_marked(self, screen, line, x, text, selected, role=None):
        """Write ``text`` with the active search's matches marked; return the column after it."""
        position = 0
        for start, end in self.search_spans(text):
            if start > position:
                screen.write(line, x + position, text[position:start], _selected(selected, role))
            screen.write(line, x + start, text[start:end], dict(_selected(selected, role), match=True))
            position = end
        if position < len(text) or not text:
            screen.write(line, x + position, text[position:], _selected(selected, role))
        return x + len(text)

    # Several voices (COLLECTIVE_VOICES.md) ------------------------------------------

    def _voices_by_id(self):
        return {voice["id"]: voice for voice in self.document["cast"]["voices"]}

    def voice_label(self, voice_id):
        """A voice's name in this book: its character, else "GROUP, voice N" for a pool voice."""
        names = {character["voice_id"]: character["name"] for character in self.document["cast"]["characters"]}
        if voice_id in names:
            return names[voice_id]
        voice = self._voices_by_id().get(voice_id, {})
        lead = self._voices_by_id().get(voice.get("member_of"), {})
        members = (lead.get("ensemble") or {}).get("members", [])
        if voice_id in members:
            return f"{names.get(lead['id'], lead['id'])}, voice {members.index(voice_id) + 2}"
        return voice_id

    def voice_name(self, voice_id):
        """Who reads in a voice: its character, a group's pool voice, or the roles on it (a narrator)."""
        label = self.voice_label(voice_id)
        if label != voice_id:
            return label
        names = [self.labels[role["id"]] for role in self.document["cast"]["roles"] if role["voice_id"] == voice_id]
        return ", ".join(dict.fromkeys(names)) or voice_id

    def voice_choices(self):
        """``[(voice_id, name, passages)]`` for every cast voice, most-used first, voices with no lines last."""
        from .review_tui_model import voice_line_counts
        counts = voice_line_counts(self._effective_document())
        rows = [(voice["id"], self.voice_name(voice["id"]), counts.get(voice["id"], 0))
                for voice in self.document["cast"]["voices"]]
        return sorted(rows, key=lambda row: (-row[2], row[1].casefold()))

    def set_voice_filter(self, voice_id):
        """List only ``voice_id``'s lines (None lists every passage); the notice says how many and where."""
        self.voice_filter = voice_id
        if voice_id is None:
            self.notice = "Showing every passage."
        else:
            rows = self._filtered_toc_rows()
            total = sum(row["voice_count"] for row in rows)
            name = self.voice_name(voice_id)
            self.notice = (f"{name} has no lines in this book." if not total else
                           f"Showing {name}'s {total} line(s) in {len(rows)} chapter(s); w then All passages shows every passage.")
            if rows and self.chapter_index not in {row["id"] for row in rows}:
                self.chapter_index = rows[0]["id"]
        self.passage_index = 0
        self.passage_scroll = 0
        self._sync_toc_selection()

    def voices_kind(self):
        """``"group"`` (a cast ensemble's line), ``"simultaneous"`` (named characters together) or None."""
        segment = self._segment(self.info_segment_id)
        if segment.get("simultaneous_speakers"):
            return "simultaneous"
        lead = self._voices_by_id().get(segment.get("voice_id"))
        return "group" if lead and lead.get("ensemble") else None

    def group_choices(self):
        """The focused group line: its ensemble's voices, default mode and this line's override."""
        segment = self._segment(self.info_segment_id)
        lead = self._voices_by_id()[segment["voice_id"]]
        from .ensembles import lanes_of
        return {"voices": [(voice_id, self.voice_label(voice_id)) for voice_id in lanes_of(lead)],
                "mode": lead["ensemble"]["mode"], "override": dict(segment.get("ensemble") or {}),
                "simultaneous_mode": segment.get("simultaneous_mode", "unison")}

    def set_line_voices(self, **choice):
        """Set (or, with no choice, clear) the focused group line's override."""
        from .attribution_edits import edit_ensemble
        try:
            edited = edit_ensemble(self._segment(self.info_segment_id), self._voices_by_id(), **choice)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        return True

    def set_simultaneous_mode(self, mode):
        from .attribution_edits import edit_simultaneous_mode
        try:
            edited = edit_simultaneous_mode(self._segment(self.info_segment_id), mode)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        return True

    # Line fields a text rule gives and a person may change (line_rules) ---------

    OVERLAP_WORDS = {"text": "As the text says", "interrupt": "Cuts in before the line before it ends",
                     "together": "Starts with the line before it (different words at once)",
                     "none": "After the line before it, as usual"}
    SPACE_WORDS = {"text": "As the text says", "small_room": "A small room", "hall": "A hall",
                   "vast": "A vast space (a cathedral, a cavern)", "none": "The voice's own sound, no space of its own"}

    def _rule_choice(self, field, key, unset):
        """``(choice, words)``: the focused line's ``field`` (``text`` when the text's rule decides)."""
        value = self._segment(self.info_segment_id).get(field) or {}
        if value.get("basis") != "user":
            return "text", f"{value[key]}, as the text says" if value else unset
        return value[key], f"{value[key]} (your choice)"

    def _set_rule_choice(self, allowed, why, change, choice):
        """Stage a person's ``choice`` (``text``: the rule's) for the focused line through ``change``."""
        try:
            if not allowed:
                raise ValueError(why)
            revised = change(self._effective_document(), self.info_segment_id, None if choice == "text" else choice)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(next(row for row in revised["segments"] if row["id"] == self.info_segment_id))
        return True

    def can_overlap(self):
        """True when the focused line is one speaker's spoken line, so it may be said over the line before it."""
        segment = self._segment(self.info_segment_id)
        return segment.get("kind") == "dialogue" and not segment.get("simultaneous_speakers")

    def overlap_choice(self):
        return self._rule_choice("overlap", "mode", "after the line before it, as usual")

    def set_overlap(self, choice):
        """A person's choice for the focused line: ``interrupt``, ``together``, ``none``, or ``text`` (the rule)."""
        from .line_overlaps import set_overlap
        return self._set_rule_choice(self.can_overlap(), "Only one speaker's spoken line can be said over the line "
                                     "before it", set_overlap, choice)

    def can_set_space(self):
        return self._segment(self.info_segment_id).get("kind") == "dialogue"

    def space_choice(self):
        return self._rule_choice("voice_space", "space", "none, as the text says")

    def set_space(self, choice):
        """A person's choice for the focused line: a space, ``none``, or ``text`` (the text's rule)."""
        from .line_spaces import set_space
        return self._set_rule_choice(self.can_set_space(), "Only a spoken line can be heard in a space of its own",
                                     set_space, choice)

    def space_text(self):
        """One line for the details when the line has a space (or a person chose none), else ''."""
        if not self.can_set_space() or not self._segment(self.info_segment_id).get("voice_space"):
            return ""
        return "Heard in: " + self.space_choice()[1]

    # Performance controls (a line's in-line delivery, pauses and sounds) -------

    def control_choices(self):
        """``[(index, words)]``: the focused line's controls a person may keep or remove (pronunciations aside)."""
        from .attribution_edits import REMOVABLE_CONTROLS, describe_control
        from .spoken_text import build_spoken
        segment = self._segment(self.info_segment_id)
        text = build_spoken(segment)[0]
        return [(index, describe_control(control, text))
                for index, control in enumerate((segment.get("performance_controls") or {}).get("controls", []))
                if control["kind"] in REMOVABLE_CONTROLS]

    def controls_chosen(self):
        from .person_choices import chosen
        return chosen(self._segment(self.info_segment_id), "performance_controls")

    def set_controls(self, kept):
        """Keep only the controls at ``kept`` (indices from ``control_choices``) on the focused line."""
        from .attribution_edits import edit_controls
        try:
            edited = edit_controls(self._segment(self.info_segment_id), kept)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        return True

    # Crowd murmur --------------------------------------------------------------

    def murmur_here(self):
        """The murmur starting at the focused passage, or None."""
        return deepcopy(self._segment(self.info_segment_id).get("murmur")) or None

    def murmur_groups(self):
        """``[(character id, name)]``: groups a murmur can be heard from (analysis's or a person's groups)."""
        voices = self._voices_by_id()
        return [(character["id"], character["name"]) for character in self.document["cast"]["characters"]
                if character.get("group") or (voices.get(character["voice_id"], {}).get("ensemble") or {}).get("members")]

    def murmur_ends(self, limit=30):
        """``[(segment id, label)]``: this passage and the next ones of its chapter where a murmur may end."""
        segments = self._effective_document()["segments"]
        chapter_of = {block["id"]: block["chapter_id"] for block in self.document["source"]["blocks"]}
        start = next(index for index, row in enumerate(segments) if row["id"] == self.info_segment_id)
        chapter = chapter_of[segments[start]["block_id"]]
        result = []
        for row in segments[start:]:
            if chapter_of[row["block_id"]] != chapter or len(result) >= limit:
                break
            text = " ".join(row["text"].split())
            result.append((row["id"], text[:70] + ("…" if len(text) > 70 else "")))
        return result

    def set_murmur(self, **choice):
        from .attribution_edits import edit_murmur
        try:
            edited = edit_murmur(self._segment(self.info_segment_id), **choice)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        return True

    CUE_FIELDS = ("ensemble", "simultaneous_speakers", "simultaneous_mode", "overlap", "voice_space", "murmur")

    def passage_cues(self, segment_id):
        """``[(kind, words)]`` for one passage, worded as its details say them: several voices or said over
        the line before (``voices_text``), a murmur, a space, and how many performance controls it has."""
        segment = self._segment(segment_id)
        cues = []
        if any(field in segment for field in self.CUE_FIELDS):
            here = self.info_segment_id
            self.info_segment_id = segment_id
            try:
                cues += [(kind, text) for kind, text in (("voices", self.voices_text()),
                                                         ("murmur", self.murmur_text()),
                                                         ("space", self.space_text())) if text]
            finally:
                self.info_segment_id = here
        controls = (segment.get("performance_controls") or {}).get("controls") or []
        if controls:
            cues.append(("controls", f"{len(controls)} performance control" + ("s" if len(controls) != 1 else "")))
        return cues

    def murmur_text(self):
        value = self.murmur_here()
        if not value:
            return ""
        names = dict(self.murmur_groups())
        return (f"Murmur: {names.get(value['group'], value['group'])} under this passage to {value['until']}, "
                f"{value.get('shape', 'steady')}, {value.get('level', 'low')}")

    def voices_text(self):
        """One line for the details: how the focused line's several voices speak, or ''."""
        kind = self.voices_kind()
        segment = self._segment(self.info_segment_id)
        if kind == "simultaneous":
            return "Said together: " + segment.get("simultaneous_mode", "unison")
        if kind != "group":
            # Shown only for a line heard over the one before it (or a person's choice): most lines are not.
            said_over = self.can_overlap() and segment.get("overlap")
            return "Said over the line before: " + self.overlap_choice()[1] if said_over else ""
        choice = self.group_choices()
        override = choice["override"]
        mode = override.get("mode", choice["mode"])
        parts = [mode + ("" if "mode" in override else " (the group's default)")]
        if override.get("members"):
            parts.append("voices: " + ", ".join(self.voice_label(voice) for voice in override["members"]))
        if override.get("lanes"):
            parts.append(f"{override['lanes']} voice(s)")
        if override.get("slot"):
            parts.append(f"member {override['slot']}")
        return "Several voices: " + "; ".join(parts)

    def direction(self):
        return self._segment(self.info_segment_id)["delivery"]["direction"]

    def set_direction(self, text):
        """Replace the focused passage's delivery direction (at most ``DIRECTION_LIMIT`` characters)."""
        try:
            edited = edit_direction(self._segment(self.info_segment_id), text)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        return True

    def spoken_text(self):
        """The words the focused passage is read with (a person's corrections included), without its outer spaces."""
        from .spoken_text import build_spoken
        return build_spoken(self._segment(self.info_segment_id))[0].strip()

    def book_text(self):
        """The book's own words for the focused passage when a person corrected them, else None."""
        from .text_edits import book_words, corrected
        segment = self._segment(self.info_segment_id)
        return book_words(segment).strip() if corrected(segment) else None

    def set_spoken_text(self, text):
        """Correct the words the focused passage reads aloud (a typo); empty text restores the book's words.

        The book's text stays as it is (``text_edits``); the correction is a person's
        speech edit, saved with the other edits and kept by every rerun. Only this
        passage renders again.
        """
        from .text_edits import edit_spoken_text
        try:
            edited = edit_spoken_text(self._segment(self.info_segment_id), text)
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        if not text.strip():
            self.notice = "The passage reads the book's words again" + (" (unsaved)" if self.pending else "")
        return True

    def book(self):
        """The book's title and authors as the audiobook names them (a chosen title/author included)."""
        from .book_details import document_book
        return document_book(self.document)

    def book_details_text(self):
        """The book's title and authors in one line, as the save notice says them."""
        from .book_details import describe
        return describe(self.book())

    def set_book_details(self, *, title=None, authors=None):
        """Save a new title and/or authors at once (``authors``: a list, or text with ``;`` between names).

        Saved separately from pending attribution edits, like a chapter ignore;
        the next render or assemble uses them (spoken ending, tags, file name).
        """
        from .book_details import _UNSET, save_details, split_authors
        messages = []
        try:
            if isinstance(authors, str):
                authors = split_authors(authors)
            result = save_details(self.directory, title=_UNSET if title is None else title,
                                  authors=_UNSET if authors is None else authors, basis="user",
                                  document=self.document, receipt=self.expected_manifest_hashes,
                                  progress=messages.append, revise=self._revise)
        except (ValueError, OSError) as exc:
            self.notice = "Not saved: " + _flat(exc)
            return False
        if result is None:
            self.notice = "The title and author are unchanged"
            return True
        self._saved(result["document"], messages, result)
        self.notice = ("Saved: " + _flat(self.book_details_text())
                       + ". The next render or assemble uses it (spoken ending, tags, file name).")
        return True

    def chapter_title(self, chapter_index=None):
        """The title chapter ``chapter_index`` (default: the selected one) has now, and the one its file gives it."""
        from .chapter_partitions import script_partitions
        from .chapter_titles import _without_choices
        index = self.chapter_index if chapter_index is None else chapter_index
        return (script_partitions(self.document)[index]["title"],
                script_partitions(_without_choices(self.document))[index]["title"])

    def set_chapter_title(self, chapter_index, title):
        """Rename one chapter now (empty ``title``: back to its file's title); returns whether it was saved.

        Saved separately from pending attribution edits, like a chapter ignore;
        the next render or assemble retags its audio (nothing is rendered again).
        """
        from .chapter_partitions import script_partitions
        from .chapter_titles import save_titles
        part = script_partitions(self.document)[chapter_index]
        if not part["block_ids"]:
            self.notice = "This chapter has no text to name"
            return False
        messages = []
        try:
            result = save_titles(self.directory, {part["block_ids"][0]: (title or "").strip() or None}, basis="user",
                                 document=self.document, receipt=self.expected_manifest_hashes,
                                 progress=messages.append, revise=self._revise)
        except (ValueError, OSError) as exc:
            self.notice = "Not saved: " + _flat(exc)
            return False
        if result is None:
            self.notice = "The chapter's title is unchanged"
            return True
        candidate = result["document"]
        self._saved(candidate, messages, result)
        self.notice = (f"Chapter {chapter_index + 1} is now “{_flat(script_partitions(candidate)[chapter_index]['title'])}”. "
                       "The next render or assemble retags its audio; nothing is rendered again.")
        return True

    def _open_book(self):
        self.book_cursor = 0
        self.return_view = self.view
        self.view = "book"

    def _book_rows(self):
        book = self.book()
        return [("title", "Title: " + book["title"]),
                ("authors", "Author(s): " + ("; ".join(book["authors"]) or "(unknown)"))]

    def _handle_book(self, key):
        if key == "ESC":
            self.view = self.return_view
        elif key in {"UP", "k"}:
            self.book_cursor = 0
        elif key in {"DOWN", "j"}:
            self.book_cursor = 1
        elif key == "ENTER":
            self.book_field = self._book_rows()[self.book_cursor][0]
            book = self.book()
            self.book_buffer = book["title"] if self.book_field == "title" else "; ".join(book["authors"])
            self.view = "book_edit"

    def _handle_book_edit(self, key):
        if key == "ENTER":
            value = self.book_buffer
            if self.set_book_details(**{self.book_field: value}):
                self.view = "book"
        elif key == "ESC":
            self.view = "book"
        elif key == "BACKSPACE":
            self.book_buffer = self.book_buffer[:-1]
        elif key == "SPACE":
            self.book_buffer += " "
        elif isinstance(key, str) and len(key) == 1 and key.isprintable():
            self.book_buffer += key

    def toggle_review(self):
        segment = self._segment(self.info_segment_id)
        try:
            edited = edit_review(segment, not segment["attribution"]["review_required"])
        except ValueError as exc:
            self.notice = str(exc)
            return False
        self._store_edit(edited)
        return True

    def passage_clips(self):
        """``(chapter index, clips)`` of the focused passage; no clips sets ``notice`` to why."""
        chapter = self._render_chapter()
        clips = list(chapter["segments"].get(self.info_segment_id, []))
        if not clips:
            self.notice = self._not_rendered_notice(chapter)
        return chapter, clips

    def accepted_take(self):
        """The focused passage's accepted take row, or None (``notice`` says why).

        A passage rendered in several chunks has no single take: the notice
        says so, and ``passage_clips`` lists them.
        """
        chapter, clips = self.passage_clips()
        if not clips:
            return None
        if len(clips) > 1:
            self.notice = "This passage has multiple rendered chunks; choose a chunk and take to play."
            return None
        try:
            # The shared take review's list: a repaired, copied or finished take in use counts too.
            rows = self._clip_takes(chapter, clips[0])
        except (ValueError, OSError) as exc:
            self.notice = "Could not list takes: " + _flat(exc)
            return None
        accepted = next((row for row in rows if row.get("accepted")), None)
        if accepted is None:
            self.notice = "Not rendered: this passage has no accepted take."
        return accepted

    def sent_to_drama3(self):
        """Lines showing exactly what Drama 3 was given for the focused passage's accepted take(s).

        One section per rendered chunk (or per voice of a line several voices
        say), each the literal prompt ``renderer/sent_prompt`` rebuilds from the
        take's records. None when nothing is rendered (``notice`` says why).
        """
        chapter, clips = self.passage_clips()
        if not clips:
            return None
        from .renderer import sent_prompt
        from .renderer.take_feedback import clip_folder
        names = {voice_id: self._sent_voice_name(voice_id) for voice_id in self._voices_by_id()}
        result = []
        for index, clip in enumerate(clips):
            if len(clips) > 1:
                who = (self.voice_label(clip["voice_id"]) if clip.get("voice_id")
                       else f"chunk {index + 1} of {len(clips)}")
                result += [*([""] if result else []), f"── {who} ──"]
            try:
                folder = clip_folder(chapter["work_directory"], clip["request_hash"])
                if folder is None:
                    raise ValueError("This passage's take folder is missing from the render work.")
                described = sent_prompt.describe(folder, voice_names=names)
                result += sent_prompt.lines(described)
            except (ValueError, OSError) as exc:
                result.append(_flat(exc))
        return result

    def _sent_voice_name(self, voice_id):
        """A voice's name for the prompt view; a changed voice names its character."""
        derived = (self._voices_by_id().get(voice_id) or {}).get("derived_from") or {}
        if derived.get("voice_id") and self.voice_label(voice_id) == voice_id:
            return f"{self.voice_label(derived['voice_id'])} (changed voice {voice_id})"
        return self.voice_label(voice_id)

    def _open_sent(self):
        lines = self.sent_to_drama3()
        if lines is None:
            return
        self.sent_lines, self.sent_scroll = lines, 0
        self.view = "sent"

    def _handle_sent(self, key):
        last = max(0, len(self.sent_lines) - 1)
        if key in {"UP", "k"}:
            self.sent_scroll = max(0, self.sent_scroll - 1)
        elif key in {"DOWN", "j"}:
            self.sent_scroll = min(last, self.sent_scroll + 1)
        elif key == "PPAGE":
            self.sent_scroll = max(0, self.sent_scroll - self.page_size)
        elif key == "NPAGE":
            self.sent_scroll = min(last, self.sent_scroll + self.page_size)
        elif key in {"HOME", "END"}:
            self.sent_scroll = 0 if key == "HOME" else last
        elif key in {"ESC", "q", "Q", "o", "O"}:
            self.view = "info"

    def take_review(self, chapter, clip):
        """The shared take review (``renderer/take_review``) of one rendered chunk: list, listen, use, mark."""
        from .renderer.take_review import TakeReview
        work = chapter["work_directory"]
        return TakeReview(work, {"casting": {}}, None, clip["request_hash"],
                          list_takes=self._take_lister(), select_take=self._take_selector(), note=TAKE_NOTE,
                          guard=lambda: no_render_running(work))

    def use_take(self, chapter, clip, attempt, *, learn=False, review=None):
        """Use one take for a chunk, as the run shell does (``TakeReview.accept``: judged good, and with
        ``learn`` its heard words taught to the recognizer); supersede the chapter checkpoint so a rerender
        rebuilds it."""
        review = review if review is not None else self.take_review(chapter, clip)
        try:
            outcome = review.accept(attempt, learn=learn)
        except (ValueError, OSError) as exc:
            self.notice = _flat(exc)
            return False
        learned = "; ".join(f"{expected} → {heard}" for expected, heard in outcome.get("learned") or [])
        self.notice = (f"Accepted take {attempt}" + (f"; the recognizer learned: {_flat(learned)}" if learned else "")
                       + ". " + self.rerender_notice(chapter, attempt))
        return True

    def rerender_notice(self, chapter, token):
        """Supersede the focused chapter's checkpoint after its takes changed; say how to rerender."""
        chapter_number = self.chapter_index + 1
        try:
            with no_render_running(chapter["work_directory"]):
                archived = archive_checkpoint(chapter["work_directory"], chapter_number, token=token)
            archive_error = ""
        except (ValueError, OSError) as exc:
            archived = None
            archive_error = _flat(exc)
        self.awaiting_rerender.add(chapter_number)
        archived_notice = "Chapter checkpoint archived. " if archived else ""
        if archive_error:
            archived_notice = "Checkpoint archive failed: " + archive_error + ". "
        if self.rerender_hint is not None:
            return archived_notice + self.rerender_hint
        command = " && ".join(shlex.join(["audiobook-render", *argv])
                              for argv in rerender_commands(self.directory, [chapter_number]))
        return f"{archived_notice}Rerun: {command}"

    def _activate_info_field(self, field):
        if field == "speaker":
            self._open_speaker()
        elif field == "direction":
            self.direction_buffer = self.direction()
            self.view = "direction"
        elif field == "text":
            self.text_buffer = self.spoken_text()
            self.text_cursor = len(self.text_buffer)
            self.view = "text"
        elif field == "review":
            self._toggle_review()
        elif field == "ignored":
            self.set_line_ignored()
        elif field == "takes":
            self._open_takes()
        elif field in {"voices", "murmur", "controls"}:
            self.notice = ("Several voices, murmurs and performance controls are changed in the full-screen review "
                           "(run review-ui without --plain).")

    def _render_chapter(self) -> ChapterIndex:
        try:
            return self.render_index.chapter(self.chapter_index + 1)
        except (ValueError, OSError) as exc:
            return {"status": "error", "work_directory": self.directory / "render-work",
                    "segments": {}, "error": _flat(exc)}

    def _not_rendered_notice(self, chapter: ChapterIndex):
        failure = self._chapter_failure()
        if failure is not None:
            # The failure record alone never proves audio absence; only the
            # empty segment index does. Rejected takes can stay playable.
            return (f"Render failed for chapter {self.chapter_index + 1} "
                    f"({failure['error_type']}): {_flat(failure['error'])} "
                    "No completed audio is indexed for this passage; "
                    "rerun render to regenerate it.")
        status = chapter["status"]
        if status == "render_work_missing":
            return "Not rendered: this book has no render-work directory."
        if status == "checkpoint_missing":
            return f"Not rendered: chapter {self.chapter_index + 1} has no completed-chapter checkpoint."
        if status == "error":
            return "Could not read rendered takes: " + chapter.get("error", "unknown error")
        return "Not rendered: no clip for this passage."

    def _take_lister(self):
        if self._list_takes is None:
            from .renderer.take_selection import list_takes
            self._list_takes = list_takes
        return self._list_takes

    def _take_selector(self):
        if self._select_take is None:
            from .renderer.take_selection import select_take
            self._select_take = select_take
        return self._select_take

    def _clip_takes(self, chapter: ChapterIndex, clip: ClipRef):
        """Every take of one chunk, as the shared take review lists them (the take in use marked)."""
        return self.take_review(chapter, clip).takes()

    def _open_takes(self):
        self.takes_segment_id = self.info_segment_id
        self.takes_chapter = self._render_chapter()
        clips = self.takes_chapter["segments"].get(self.takes_segment_id, [])
        self.takes_clips = list(clips)
        self.takes_chunk_index = 0
        self.takes_index = self.takes_scroll = 0
        self.takes_rows = []
        self.view = "takes"
        if not self.takes_clips:
            self.notice = self._not_rendered_notice(self.takes_chapter)
            return
        self._load_takes()

    def _load_takes(self):
        if not self.takes_clips:
            self.takes_rows = []
            return
        clip = self.takes_clips[self.takes_chunk_index]
        assert self.takes_chapter is not None
        try:
            self.takes_rows = list(self._clip_takes(self.takes_chapter, clip))
        except (ValueError, OSError) as exc:
            self.takes_rows = []
            self.notice = "Could not list takes: " + _flat(exc)
            return
        self.takes_index = max(0, min(self.takes_index, len(self.takes_rows) - 1))

    def _current_take(self) -> TakeRow | None:
        if not self.takes_rows:
            return None
        return self.takes_rows[self.takes_index]

    def _play_audio(self, row: TakeRow, screen):
        attempt = row.get("attempt", "?")
        if not row.get("audio_path"):
            self.notice = f"Take {attempt} has no playable audio file."
            return
        if screen is not None:
            screen.clear()
            self._header(screen, f"Playing take {attempt}")
            screen.write(3, 0, f"Playing take {attempt} — any key stops", None)
            self._footer(screen, "Any key stops playback")
            screen.refresh()
        try:
            outcome = self._play_sample(self.player, row["audio_path"])
        except (ValueError, RuntimeError, OSError) as exc:
            outcome = exc
        self.notice = playback_notice(outcome)

    def _speed_help(self):
        return f"{playback_speed.KEY} speed {playback_speed.label(self.player)}"

    def _toggle_speed(self):
        """Switch every playback between 1x and 2x (pitch unchanged); applies from the next play."""
        playback_speed.toggle(self.player)
        self.notice = playback_speed.toggled_notice(self.player)

    def _play_info_accepted(self, screen):
        accepted = self.accepted_take()
        if accepted is not None:
            self._play_audio(accepted, screen)
        elif len(self._render_chapter()["segments"].get(self.info_segment_id, [])) > 1:
            notice = self.notice
            self._open_takes()
            self.notice = notice

    def _request_take_acceptance(self):
        assert self.takes_chapter is not None
        row = self._current_take()
        if row is None:
            self.notice = self._not_rendered_notice(self.takes_chapter)
            return
        attempt = row["attempt"]
        if row.get("echo"):
            reason = row.get("ineligible_reason") or "history echo"
            self.notice = f"Take {attempt} cannot be accepted: {_flat(reason)}."
            return
        if not row.get("eligible"):
            reason = row.get("ineligible_reason") or "not eligible"
            self.notice = f"Take {attempt} cannot be accepted: {_flat(reason)}."
            return
        self.confirm_take_attempt = attempt
        self.view = "confirm_take"

    def _confirm_take_acceptance(self):
        assert self.takes_chapter is not None and self.confirm_take_attempt is not None
        attempt = self.confirm_take_attempt
        clip = self.takes_clips[self.takes_chunk_index]
        self.view = "takes"
        if self.use_take(self.takes_chapter, clip, attempt):
            notice = self.notice
            self._load_takes()
            self.notice = notice

    def _handle_takes(self, key, screen):
        if key == "ESC":
            self.view = "info"
        elif key in {"UP", "k"} and self.takes_rows:
            self.takes_index = max(0, self.takes_index - 1)
        elif key in {"DOWN", "j"} and self.takes_rows:
            self.takes_index = min(len(self.takes_rows) - 1, self.takes_index + 1)
        elif key in {"LEFT", "RIGHT"} and self.takes_clips:
            amount = -1 if key == "LEFT" else 1
            self.takes_chunk_index = max(0, min(len(self.takes_clips) - 1, self.takes_chunk_index + amount))
            self.takes_index = self.takes_scroll = 0
            self._load_takes()
        elif key in {"ENTER", "p", "P"}:
            row = self._current_take()
            if row is not None:
                self._play_audio(row, screen)
        elif key == playback_speed.KEY:
            self._toggle_speed()
        elif key in {"a", "A"}:
            self._request_take_acceptance()

    def _handle_confirm_take(self, key):
        if key in {"y", "Y"}:
            self._confirm_take_acceptance()
        elif key in {"n", "ESC", "q", "Q"}:
            self.view = "takes"

    def _handle_confirm_stale_lines(self, key):
        if key in {"y", "Y"}:
            self.drop_stale_lines()
            self.view = "toc"
        elif key in {"n", "N", "ESC", "q", "Q"}:
            self.view = "toc"

    def toggle_show_ignored(self):
        """Show or hide ignored chapters and lines, keeping the cursor on the same passage."""
        current = self._current_passage_id() if self.view == "passages" else None
        self.show_ignored = not self.show_ignored
        self._sync_toc_selection()
        rows = self._passage_rows()
        ids = [row["segment_id"] for row in rows]
        if current in ids:
            self.passage_index = ids.index(current)
        self._keep_passage_in_range()

    def _handle_confirm_ignore(self, key):
        if key in {"y", "Y"}:
            self._apply_ignore_toggle()
        elif key in {"n", "N", "ESC", "q", "Q"}:
            self.view = "toc"

    def unsaved_count(self):
        """Passages with unsaved changes: edits, and passages a staged new character speaks."""
        return len(set(self.pending) | set(self.new_characters))

    def _request_quit(self):
        if not self.unsaved_count():
            self.running = False
            return
        self.return_view = self.view
        self.view = "confirm_quit"

    def save(self):
        """Publish pending edits without printing through the active curses screen.

        New characters are added in a second save, through speaker decisions exactly as the
        speaker-decisions run and verify-attribution add them, once their passages are saved
        unresolved by the first; if that second save fails, they stay staged to save again.
        """
        if not self.pending and not self.new_characters:
            self.notice = "No unsaved changes"
            return True
        if self.pending and not self._save_edits():
            return False
        if self.new_characters:
            return self._save_new_characters()
        return True

    def _save_new_characters(self):
        """Add the staged new characters to the saved book (scope ``speaker-decisions``)."""
        import io
        from .speaker_decisions import prompt_speaker_decisions, staged_chooser
        messages = []
        names = self.new_names()
        characters = deepcopy(self.new_characters)
        try:
            candidate = prompt_speaker_decisions(self.document, chooser=staged_chooser(characters),
                                                 output_stream=io.StringIO())
            result = self._publish(candidate, "speaker-decisions", messages,
                                   speaker_decision_inputs={self.directory: self.document})
        except (ValueError, OSError) as exc:
            self.notice = "Adding the new character(s) failed: " + str(exc)
            return False
        self._after_save(candidate, result, messages, characters=characters)
        self.notice = f"Saved; {', '.join(names)} joined the cast (design their voices in the cast screen)"
        return True

    def _after_save(self, revised, result, messages, *, published=None, characters=None):
        """After a save: clear only what it published (``published``/``characters``, the snapshots it saved).

        The full-screen review saves on a worker while the person keeps editing,
        so an edit staged or changed meanwhile stays pending.
        """
        self._saved(revised, messages, result)
        for segment_id, segment in (published or {}).items():
            if self.pending.get(segment_id) == segment:
                del self.pending[segment_id]
        for segment_id, staged in (characters or {}).items():
            if self.new_characters.get(segment_id) == staged:
                del self.new_characters[segment_id]
        for segment_id in [segment_id for segment_id, segment in self.pending.items()
                           if segment == self._original(segment_id)]:
            del self.pending[segment_id]
        self._cast_labels(self.document)
        saved_roles = set(self.roles)
        self.taken = {role_id: records for role_id, records in self.taken.items() if role_id not in saved_roles}
        for role_id, records in self.taken.items():
            self.roles[role_id] = records["role"]
            self.labels[role_id] = records["character"]["name"]
        self.earlier = self._earlier_choices()
        self.render_index.reset()

    def _save_edits(self):
        published = deepcopy(self.pending)
        revised = apply_edits(self._with_taken(self.document, published), published)
        from .spoken_text import build_spoken
        reworded = sum(build_spoken(segment)[0] != build_spoken(self._original(segment_id))[0]
                       for segment_id, segment in published.items())
        messages = []
        try:
            # The edits state the person's text corrections themselves, removals included.
            result = self._publish(revised, "attribution", messages, person_text=True)
        except (ValueError, OSError) as exc:
            self.notice = "Save failed: " + str(exc)
            return False
        self._after_save(revised, result, messages, published=published)
        self.notice = "Saved revision"
        if reworded:
            self.notice = (f"Saved revision; {reworded} passage(s) with changed text render again "
                           "on the next render")
        if self.render_index.failures():
            self.progress.append("Render failures are unchanged: failed chapters still need a successful rerender.")
            self.notice = "Saved revision; recorded render failures still need a successful rerender"
        return True

    def _handle_confirm_quit(self, key):
        if key == "y":
            if self.save():
                self.running = False
            else:
                self.view = self.return_view
        elif key == "n":
            self.running = False
        elif key in {"ESC", "q", "Q"}:
            self.view = self.return_view

    def _handle_direction(self, key):
        if key == "ENTER":
            if self.set_direction(self.direction_buffer):
                self.view = "info"
        elif key == "ESC":
            self.view = "info"
        elif key == "BACKSPACE":
            self.direction_buffer = self.direction_buffer[:-1]
        elif key == "SPACE":
            self.direction_buffer += " "
        elif isinstance(key, str) and len(key) == 1 and key.isprintable():
            self.direction_buffer += key

    def _handle_text(self, key):
        """The passage-text editor: type, move with the arrows and Home/End, Ctrl+U empties it."""
        buffer, cursor = self.text_buffer, self.text_cursor
        if key == "ENTER":
            if self.set_spoken_text(buffer):
                self.view = "info"
        elif key == "ESC":
            self.view = "info"
        elif key == "BACKSPACE" and cursor:
            self.text_buffer, self.text_cursor = buffer[:cursor - 1] + buffer[cursor:], cursor - 1
        elif key == "DELETE":
            self.text_buffer = buffer[:cursor] + buffer[cursor + 1:]
        elif key == "LEFT":
            self.text_cursor = max(0, cursor - 1)
        elif key == "RIGHT":
            self.text_cursor = min(len(buffer), cursor + 1)
        elif key in {"HOME", "\x01"}:
            self.text_cursor = 0
        elif key in {"END", "\x05"}:
            self.text_cursor = len(buffer)
        elif key == "\x15":
            self.text_buffer, self.text_cursor = "", 0
        elif key == "SPACE" or isinstance(key, str) and len(key) == 1 and key.isprintable():
            character = " " if key == "SPACE" else key
            self.text_buffer, self.text_cursor = buffer[:cursor] + character + buffer[cursor:], cursor + 1

    def _handle_speaker(self, key):
        if key == "ESC":
            self.view = "info"
            return
        if key in {"UP", "k"}:
            self.speaker_index = max(0, self.speaker_index - 1)
            return
        if key in {"DOWN", "j"}:
            self.speaker_index = min(len(self.speaker_options) - 1, self.speaker_index + 1)
            return
        role_id = self.speaker_options[self.speaker_index]
        if key == "SPACE" and role_id is not None:
            if role_id in self.speaker_selected:
                self.speaker_selected.remove(role_id)
            else:
                self.speaker_selected.append(role_id)
            return
        if key != "ENTER":
            return
        if role_id is None:
            self._commit_speaker([])
        elif len(self.speaker_selected) >= 2 or role_id in self.speaker_selected:
            self._commit_speaker(self.speaker_selected)
        else:
            self._commit_speaker([role_id])

    def _jump(self, key):
        """HOME/END (vim g/G): the first or last row of the current list."""
        far = -10 ** 9 if key == "HOME" else 10 ** 9
        if self.view == "toc":
            self._move_chapter(far)
        elif self.view == "passages":
            self._move_passage(far)
        elif self.view == "info":
            self.info_cursor = 0 if far < 0 else max(0, len(self._info_rows()) - 1)
            self.info_scroll = 0 if far < 0 else self.info_scroll
        elif self.view == "speaker" and self.speaker_options:
            self.speaker_index = 0 if far < 0 else len(self.speaker_options) - 1
        elif self.view == "takes" and self.takes_rows:
            self.takes_index = 0 if far < 0 else len(self.takes_rows) - 1

    def handle_key(self, key, *, screen=None):
        """Apply one symbolic key and return whether the app continues running."""
        if self.view == "confirm_quit":
            self._handle_confirm_quit(key)
            return self.running
        if self.view == "confirm_take":
            self._handle_confirm_take(key)
            return self.running
        if self.view == "confirm_ignore":
            self._handle_confirm_ignore(key)
            return self.running
        if self.view == "confirm_stale_lines":
            self._handle_confirm_stale_lines(key)
            return self.running
        if self.view == "direction":
            self._handle_direction(key)
            return self.running
        if self.view == "text":
            self._handle_text(key)
            return self.running
        if self.view == "book_edit":
            self._handle_book_edit(key)
            return self.running
        if self.view == "book":
            self._handle_book(key)
            return self.running
        if self.view == "search":
            self._handle_search(key)
            return self.running
        # Vim movement (j/k are handled with UP/DOWN below): page, first/last, and h/l between a passage's clips.
        key = VIM_KEYS.get(key, key)
        if self.view == "takes" and key in {"h", "l"}:
            key = "LEFT" if key == "h" else "RIGHT"
        if self.view == "sent":
            self._handle_sent(key)
            return self.running
        if key in {"HOME", "END"}:
            self._jump(key)
            return self.running
        if self.view == "speaker":
            self._handle_speaker(key)
            return self.running
        if self.view == "takes":
            self._handle_takes(key, screen)
            return self.running
        if key in {"s", "S"}:
            self.save()
            return self.running
        if key in {"q", "Q"}:
            self._request_quit()
            return self.running
        if self.view == "toc":
            if key in {"UP", "k"}:
                self._move_chapter(-1)
            elif key in {"DOWN", "j"}:
                self._move_chapter(1)
            elif key == "PPAGE":
                self._move_chapter(-self.page_size)
            elif key == "NPAGE":
                self._move_chapter(self.page_size)
            elif key == "ENTER":
                if self._toc_rows():
                    self.passage_index = self.passage_scroll = 0
                    self.view = "passages"
            elif key in {"f", "F"}:
                self._jump_to_failure()
            elif key in {"i", "I"}:
                self._request_ignore_toggle()
            elif key in {"h", "H"}:
                self.toggle_show_ignored()
            elif key in {"b", "B"}:
                self._open_book()
            elif key in {"/", "?"}:
                self._open_search(backward=key == "?")
        elif self.view == "passages":
            if key in {"UP", "k"}:
                self._move_passage(-1)
            elif key in {"DOWN", "j"}:
                self._move_passage(1)
            elif key == "PPAGE":
                self._move_passage(-self.page_size)
            elif key == "NPAGE":
                self._move_passage(self.page_size)
            elif key == "ENTER":
                self._open_info()
            elif key in {"x", "F5"}:
                self._open_info()
                if self.view == "info":
                    self._activate_info_field("text")
            elif key in {"o", "O"}:
                self._open_info()
                if self.view == "info":
                    self._open_sent()
            elif key in {"f", "F"}:
                self._jump_to_failure()
            elif key == "i":
                segment_id = self._current_passage_id()
                if segment_id is not None:
                    self.info_segment_id = segment_id
                    self.set_line_ignored()
            elif key == "I":
                self._request_ignore_toggle()
            elif key in {"h", "H"}:
                self.toggle_show_ignored()
            elif key in {"/", "?"}:
                self._open_search(backward=key == "?")
            elif key == "n":
                self.next_match()
            elif key == "N":
                self.previous_match()
            elif key == "ESC":
                self.view = "toc"
        elif self.view == "info":
            rows = self._info_rows()
            if key in {"UP", "k"}:
                self.info_cursor = max(0, self.info_cursor - 1)
            elif key in {"DOWN", "j"}:
                self.info_cursor = min(len(rows) - 1, self.info_cursor + 1)
            elif key == "PPAGE":
                self.info_scroll = max(0, self.info_scroll - self.page_size)
            elif key == "NPAGE":
                self.info_scroll = min(max(0, len(rows) - 1), self.info_scroll + self.page_size)
            elif key == "ENTER":
                self._activate_info_field(rows[self.info_cursor][0])
            elif key == "F2":
                self._open_speaker()
            elif key == "F3":
                self._activate_info_field("direction")
            elif key in {"x", "F5"}:
                self._activate_info_field("text")
            elif key in {"F4", "r"}:
                self._toggle_review()
            elif key == "i":
                self.set_line_ignored()
            elif key in {"t", "T"}:
                self._open_takes()
            elif key in {"o", "O"}:
                self._open_sent()
            elif key in {"p", "P"}:
                self._play_info_accepted(screen)
            elif key == playback_speed.KEY:
                self._toggle_speed()
            elif key == "ESC":
                self.view = "passages"
        return self.running

    def voice_origin(self, voice_id):
        """Where a voice came from: the chapter, paragraph and quote that made it (``voice_origins``)."""
        from .voice_origins import describe, places
        if getattr(self, "_origin_places", (None, None))[0] is not self.document:
            self._origin_places = (self.document, places(self.document))
        return describe(self.document, voice_id, self._origin_places[1])

    def _info_rows(self):
        data: dict[str, Any] = metadata(self._effective_document(), self.info_segment_id)
        attribution = data["attribution"]
        delivery = data["delivery"]
        speaker = JOINER.join(data["speaker_labels"]) if data["speaker_labels"] else UNASSIGNED
        if self.info_segment_id in self.new_characters:
            speaker = (self.new_characters[self.info_segment_id]["name"]
                       + " (new character, added to the cast when you save)")
        rows = [
            ("speaker", "Speaker(s): " + speaker),
            ("direction", "Direction: " + (delivery["direction"] or "(none)")),
            *([("voices", self.voices_text())] if self.voices_text() else []),
            *([("murmur", self.murmur_text())] if self.murmur_text() else []),
            *([("space", self.space_text())] if self.space_text() else []),
            ("review", "Review required: " + ("yes" if attribution["review_required"] else "no")),
            ("ignored", "Ignored: " + ("yes, left out of the audiobook" if self.line_ignored(data["id"]) else "no")),
            ("takes", "Takes: view and play rendered attempts"),
            (None, ""),
            *self._text_rows(data),
            (None, f"ID: {data['id']}  Block: {data['block_id']}  Chapter: {data['chapter_id']}"),
            (None, f"Sequence: {data['sequence']}  Kind: {data['kind']}  "
                   f"Offsets: {data['offsets']['start']}-{data['offsets']['end']}"),
            (None, "Role IDs: " + (", ".join(data["role_ids"]) or "(none)")),
            (None, "Voice IDs: " + (", ".join(data["voice_ids"]) or "(none)")),
        ]
        for index, description in enumerate(data["voice_descriptions"], 1):
            rows.append((None, f"Voice {index} description: {description}"))
        for index, voice_id in enumerate(data["voice_ids"], 1):
            origin = self.voice_origin(voice_id)
            if origin:
                rows.append((None, f"Voice {index} created from: {origin}"))
        rows.extend([
            (None, "Attribution basis: " + attribution["basis"]),
            (None, "Attribution reason: " + attribution["reason"]),
            (None, "Attribution candidates: " + (", ".join(attribution["candidates"]) or "(none)")),
        ])
        for item in attribution["evidence"]:
            rows.append((None, f"Attribution evidence {item['block_id']}: {item['quote']}"))
        for item in delivery["evidence"]:
            rows.append((None, f"Delivery evidence {item['block_id']}: {item['quote']}"))
        failure = self._chapter_failure()
        if failure is not None:
            rows.append((None, "Render: FAILED — " + failure["error_type"] + ": " + _flat(failure["error"])))
            linked = set(failure["segment_ids"])
            if data["id"] in linked:
                rows.append((None, "The recorded failure is linked to this passage."))
                rows.append((None, "These edits stay pending until a successful rerender."))
            elif linked:
                rows.append((None, "The recorded failure is linked to another passage, not this one."))
                rows.append((None, "This chapter still needs a successful rerender before edits "
                                   "reach audio."))
            else:
                rows.append((None, "The render failure has no exact passage linkage."))
                rows.append((None, "Which passages lack completed audio is unknown until a "
                                   "successful rerender."))
                rows.append((None, "These edits stay pending until then."))
        controls = data["performance_controls"]
        kinds = ", ".join(f"{kind}={count}" for kind, count in sorted(controls["kinds"].items())) or "none"
        chosen = " (your choice)" if self.controls_chosen() else ""
        rows.append(("controls", f"Performance controls: {controls['total']} ({kinds}){chosen}"))
        if "simultaneous_speakers" in data:
            rows.append((None, "Simultaneous: " + json.dumps(data["simultaneous_speakers"], ensure_ascii=False)))
        if data["additional"]:
            rows.append((None, "Additional metadata: " + json.dumps(data["additional"], ensure_ascii=False)))
        return rows

    def _text_rows(self, data):
        """The passage's words: what is read aloud, and the book's words beside a person's correction."""
        if not data["corrected"]:
            return [("text", "Passage: " + data["spoken_text"])]
        return [("text", "Passage (corrected): " + data["spoken_text"]),
                (None, "Book's text: " + data["book_text"]),
                (None, "Renders again with the corrected words on the next render.")]

    def _header(self, screen, title):
        _, width = screen.size()
        screen.write(0, 0, _flat(title), {"reverse": True})
        dirty = f"  {self.unsaved_count()} unsaved edit(s)" if self.unsaved_count() else ""
        screen.write(1, 0, _flat(self.book()["title"] + dirty), None)

    def _footer(self, screen, controls):
        height, _ = screen.size()
        if self.notice:
            screen.write(max(0, height - 2), 0, _flat(self.notice), None)
        screen.write(max(0, height - 1), 0, controls, {"reverse": True})

    def _draw_toc(self, screen):
        height, _ = screen.size()
        rows = self._toc_rows()
        self._header(screen, f"Review chapters  {self.toc_index + 1 if rows else 0}/{len(rows)}")
        if not rows:
            if self.ignored_chapters and not self.show_ignored:
                screen.write(3, 0, "All chapters are ignored. Press H to show them and restore any.", 0)
            else:
                screen.write(3, 0, "No chapters with passages. Press Q to quit.", 0)
        self.page_size = max(1, height - 5)
        start = max(0, min(self.toc_index - self.page_size + 1, len(rows) - self.page_size))
        start = max(0, start)
        for line, row in enumerate(rows[start:start + self.page_size], 3):
            index = start + line - 3
            marker = "> " if index == self.toc_index else "  "
            prefix = "IGNORED  " if row.get("ignored") else ""
            if row.get("ignored_lines"):
                prefix += f"{row['ignored_lines']} line(s) ignored  "
            if row.get("failure"):
                prefix += f"FAILED {row['failure']['error_type']}  "
            text = (f"{marker}{prefix}{row['title']}  {row['passage_count']} passages; "
                    f"{row['review_count']} review; {row['unassigned_count']} unassigned")
            screen.write(line, 0, text, _selected(index == self.toc_index))
        # At most 79 characters, so Q quit stays visible in an 80-column terminal.
        self._footer(screen, "Enter open  I ignore/restore  H ignored  F failed  B title  S save  Q quit")

    def _draw_passages(self, screen):
        height, _ = screen.size()
        rows = self._passage_rows()
        chapter = self._toc_rows()[self.toc_index]
        title = chapter["title"] + f"  Passage {self.passage_index + 1}/{len(rows)}"
        if chapter.get("failure"):
            title = "FAILED  " + title + "  " + _flat(chapter["failure"]["error"])
        self._header(screen, title)
        self.page_size = max(1, height - 5)
        if self.passage_index < self.passage_scroll:
            self.passage_scroll = self.passage_index
        if self.passage_index >= self.passage_scroll + self.page_size:
            self.passage_scroll = self.passage_index - self.page_size + 1
        for line, row in enumerate(rows[self.passage_scroll:self.passage_scroll + self.page_size], 3):
            index = self.passage_scroll + line - 3
            selected = index == self.passage_index
            badge = f"{_KIND_BADGES.get(row['kind'], '?')}{'!' if row['review_required'] else ' '}"
            screen.write(line, 0, ("> " if selected else "  ") + badge + " ", _selected(selected))
            x = 5
            if row.get("ignored"):
                screen.write(line, x, "[ignored] ", _selected(selected))
                x += len("[ignored] ")
            if row.get("failed"):
                screen.write(line, x, "[failed] ", _selected(selected))
                x += len("[failed] ")
            if row["speaker_labels"]:
                for speaker_index, (label, role_index) in enumerate(zip(row["speaker_labels"], row["role_indices"])):
                    if speaker_index:
                        screen.write(line, x, JOINER, _selected(selected))
                        x += len(JOINER)
                    x = self._write_marked(screen, line, x, _flat(label), selected, role_index)
            else:
                screen.write(line, x, UNASSIGNED, _selected(selected))
                x += len(UNASSIGNED)
            # A small mark on a passage whose words a person corrected (it lists the corrected words).
            self._write_marked(screen, line, x, "  " + ("✎ " if row.get("corrected") else "") + _flat(row["text"]),
                               selected)
        if not rows and self.ignored_lines and not self.show_ignored:
            screen.write(3, 0, "Every passage here is ignored. Press H to show them and restore any.", 0)
        self._footer(screen, "Enter info  X text  i ignore  H ignored  /? search  F failed  Esc back  Q quit")

    def _draw_info(self, screen):
        height, _ = screen.size()
        self._header(screen, "Passage metadata")
        rows = self._info_rows()
        self.page_size = max(1, height - 5)
        if self.info_cursor < self.info_scroll:
            self.info_scroll = self.info_cursor
        if self.info_cursor >= self.info_scroll + self.page_size:
            self.info_scroll = self.info_cursor - self.page_size + 1
        for line, (field, text) in enumerate(rows[self.info_scroll:self.info_scroll + self.page_size], 3):
            index = self.info_scroll + line - 3
            marker = "> " if index == self.info_cursor and field else "  "
            self._write_marked(screen, line, 0, marker + _flat(text), index == self.info_cursor and field is not None)
        self._footer(screen, "Enter edit/action  P play  T takes  O sent  F2 speaker  F3 direction  X text  F4/R review  i ignore  "
                     + self._speed_help() + "  Esc back  S save")

    def _draw_takes(self, screen):
        height, _ = screen.size()
        chapter_number = self.chapter_index + 1
        self._header(screen, f"Rendered takes  Chapter {chapter_number}")
        if not self.takes_clips:
            screen.write(3, 0, "No rendered clips for this passage.", None)
            failure = self._chapter_failure()
            if failure is not None:
                screen.write(4, 0, "Render failed: " + _flat(failure["error_type"]) + ": "
                             + _flat(failure["error"]), None)
                screen.write(5, 0, "No completed audio is indexed for this passage.", None)
            self._footer(screen, "Esc passage")
            return
        clip = self.takes_clips[self.takes_chunk_index]
        chunk = f"Chunk {self.takes_chunk_index + 1}/{len(self.takes_clips)}  {clip['chunk_id']}"
        screen.write(3, 0, chunk, None)
        screen.write(4, 0, "* accepted", None)
        self.page_size = max(1, height - 9)
        if self.takes_index < self.takes_scroll:
            self.takes_scroll = self.takes_index
        if self.takes_index >= self.takes_scroll + self.page_size:
            self.takes_scroll = self.takes_index - self.page_size + 1
        for line, row in enumerate(self.takes_rows[self.takes_scroll:self.takes_scroll + self.page_size], 6):
            index = self.takes_scroll + line - 6
            selected = index == self.takes_index
            screen.write(line, 0, ("> " if selected else "  ") + format_take(row), _selected(selected))
        chunks = "  Left/Right chunk" if len(self.takes_clips) > 1 else ""
        self._footer(screen, "Up/Down take  Enter/P play  A accept" + chunks + "  " + self._speed_help() + "  Esc passage")

    def _draw_confirm_take(self, screen):
        self._header(screen, "Accept rendered take")
        row = next(row for row in self.takes_rows if row["attempt"] == self.confirm_take_attempt)
        screen.write(3, 0, f"Accept take {self.confirm_take_attempt}?", None)
        if row.get("passed") is not True:
            screen.write(4, 0, "It did not pass ordinary verification.", None)
        self._footer(screen, "Y accept  N/Esc cancel")

    def _draw_confirm_ignore(self, screen):
        number = (self.confirm_ignore_index or 0) + 1
        action = "Ignore" if self.confirm_ignore_ignored else "Restore"
        self._header(screen, f"{action} chapter {number}")
        screen.write(3, 0, f"{action} chapter {number}?", None)
        screen.write(4, 0, "Saves now. Applies to the next render and assemble.", None)
        self._footer(screen, "Y confirm  N/Esc cancel")

    def _draw_confirm_stale_lines(self, screen):
        count = len(self.stale_lines)
        self._header(screen, "Ignored lines that changed")
        screen.write(3, 0, f"{count} ignored line(s) no longer match this book's words (their paragraphs changed).", None)
        screen.write(4, 0, "The next render refuses until they are dropped. Drop them now?", None)
        screen.write(5, 0, "Dropped lines are read again; ignore them again if you still want them left out.", None)
        self._footer(screen, "Y drop  N/Esc keep (render stays blocked)")

    def _draw_speaker(self, screen):
        height, _ = screen.size()
        self._header(screen, "Choose existing speaker(s)")
        self.page_size = max(1, height - 5)
        start = max(0, min(self.speaker_index - self.page_size + 1, len(self.speaker_options) - self.page_size))
        start = max(0, start)
        for line, role_id in enumerate(self.speaker_options[start:start + self.page_size], 3):
            index = start + line - 3
            label = "Unresolved" if role_id is None else self.speaker_label(role_id)
            chosen = role_id in self.speaker_selected if role_id is not None else not self.speaker_selected
            reason = self.speaker_reasons.get(role_id, "") or (
                f"from {self.earlier[role_id]['book']}" if role_id in self.earlier else "")
            suffix = "  " + _flat(reason) if reason else ""
            marker = "> " if index == self.speaker_index else "  "
            screen.write(line, 0, f"{marker}[{'x' if chosen else ' '}] {_flat(label)}{suffix}",
                         _selected(index == self.speaker_index, self.role_slot(role_id)))
        self._footer(screen, "Space toggle group  Enter confirm/choose  Unresolved clears assignment  Esc cancel")

    def _draw_book(self, screen):
        self._header(screen, "Book title and author")
        for line, (index, (_, text)) in enumerate(enumerate(self._book_rows()), 3):
            selected = index == self.book_cursor
            screen.write(line, 0, ("> " if selected else "  ") + _flat(text), _selected(selected))
        screen.write(6, 0, "Saved at once; the next render or assemble uses them (spoken ending, tags, file name).",
                     None)
        self._footer(screen, "Up/Down choose  Enter edit  Esc back")

    def _draw_book_edit(self, screen):
        label = "title" if self.book_field == "title" else "author(s), several separated by ;"
        self._header(screen, "Edit the book's " + label)
        screen.write(3, 0, self.book_buffer, None)
        if self.book_field == "authors":
            screen.write(4, 0, "Empty: the book has no named author.", None)
        self._footer(screen, "Printable text  Backspace delete  Enter save  Esc cancel")

    def _draw_search(self, screen):
        self._header(screen, "Search this chapter" + (" backward" if self.search_prompt_backward else ""))
        screen.write(3, 0, ("?" if self.search_prompt_backward else "/") + self.search_buffer, None)
        repeat = f" (“{_flat(self.search_query)}”)" if self.search_query else ""
        screen.write(4, 0, "Passage text, speaker names and directions; a capital letter makes it case-sensitive. "
                           "Empty repeats the last search" + repeat + ".", None)
        self._footer(screen, "Printable text  Backspace delete  Enter search  Esc cancel  then n/N next/previous")

    def _draw_text(self, screen):
        height, width = screen.size()
        self._header(screen, "Edit the text read aloud (the book's text is kept)")
        line_width = max(10, width - 1)
        buffer = self.text_buffer + " "
        lines = [buffer[start:start + line_width] for start in range(0, len(buffer), line_width)]
        row, column = divmod(self.text_cursor, line_width)
        y = 3
        for index, text in enumerate(lines[:max(1, height - 8)]):
            screen.write(y + index, 0, text, None)
            if index == row:
                screen.write(y + index, column, buffer[self.text_cursor], {"reverse": True})
        y += min(len(lines), max(1, height - 8)) + 1
        book = self.book_text()
        if book is not None:
            screen.write(y, 0, "Book's text: " + _flat(book), None)
        screen.write(y + 1, 0, "Fix a typo; empty restores the book's words. Only this passage renders again.", None)
        self._footer(screen, "Type  Left/Right Home/End move  Backspace/Del delete  Ctrl+U clear  Enter apply  "
                             "Esc cancel")

    def _draw_sent(self, screen):
        height, width = screen.size()
        self._header(screen, "Sent to Drama 3 for this passage (audio shown as «…»)")
        rows = []
        for line in self.sent_lines:
            # Wrapped, never cut: the point is to see every character that was sent.
            width_ = max(10, width - 1)
            rows += [line[start:start + width_] for start in range(0, len(line), width_)] or [""]
        visible = max(1, height - 5)
        start = min(self.sent_scroll, max(0, len(rows) - visible))
        for offset, text in enumerate(rows[start:start + visible]):
            screen.write(3 + offset, 0, text, None)
        self._footer(screen, "Up/Down PgUp/PgDn Home/End scroll  O/Esc back")

    def _draw_direction(self, screen):
        self._header(screen, "Edit delivery direction")
        screen.write(3, 0, self.direction_buffer, None)
        screen.write(4, 0, f"{len(self.direction_buffer)}/{DIRECTION_LIMIT} characters", None)
        self._footer(screen, "Printable text  Backspace delete  Enter apply  Esc cancel")

    def draw(self, screen):
        """Render the current state through a curses-independent screen protocol."""
        screen.clear()
        if self.view == "toc":
            self._draw_toc(screen)
        elif self.view == "passages":
            self._draw_passages(screen)
        elif self.view == "info":
            self._draw_info(screen)
        elif self.view == "takes":
            self._draw_takes(screen)
        elif self.view == "confirm_take":
            self._draw_confirm_take(screen)
        elif self.view == "confirm_ignore":
            self._draw_confirm_ignore(screen)
        elif self.view == "confirm_stale_lines":
            self._draw_confirm_stale_lines(screen)
        elif self.view == "speaker":
            self._draw_speaker(screen)
        elif self.view == "direction":
            self._draw_direction(screen)
        elif self.view == "text":
            self._draw_text(screen)
        elif self.view == "sent":
            self._draw_sent(screen)
        elif self.view == "search":
            self._draw_search(screen)
        elif self.view == "book":
            self._draw_book(screen)
        elif self.view == "book_edit":
            self._draw_book_edit(screen)
        elif self.view == "confirm_quit":
            self._header(screen, "Unsaved changes")
            screen.write(3, 0, "Save changes before quitting?", None)
            screen.write(4, 0, "Y save and quit; N discard and quit; Esc return", None)
            self._footer(screen, "Y save  N discard  Esc cancel")
        screen.refresh()


class CursesScreen:
    """The only curses-aware adapter; attributes and keys remain symbolic outside."""

    def __init__(self, curses_module, screen, role_colors):
        self.curses = curses_module
        self.screen = screen
        self.color_pairs = {}
        self.screen.keypad(True)
        try:
            self.curses.curs_set(0)
        except self.curses.error:
            pass
        if not role_colors or not self.curses.has_colors():
            return
        try:
            self.curses.start_color()
            self.curses.use_default_colors()
            if self.curses.COLORS <= max(role_colors):
                return
            for slot, color in enumerate(role_colors[:self.curses.COLOR_PAIRS - 1], 1):
                self.curses.init_pair(slot, color, -1)
                self.color_pairs[slot - 1] = slot
        except self.curses.error:
            self.color_pairs.clear()

    def size(self):
        return self.screen.getmaxyx()

    def clear(self):
        self.screen.erase()

    def write(self, y, x, text, attributes):
        height, width = self.size()
        if y < 0 or y >= height or x < 0 or x >= width or not text:
            return
        attributes = attributes or {}
        attr = self.curses.A_REVERSE if attributes.get("reverse") else 0
        if attributes.get("match"):  # A search match: underlined and bold, also on the selected row.
            attr |= self.curses.A_UNDERLINE | self.curses.A_BOLD
        role = attributes.get("role")
        if role is not None and self.color_pairs:
            attr |= self.curses.color_pair(self.color_pairs[role % len(self.color_pairs)])
        available = width - x - (1 if y == height - 1 else 0)
        if available <= 0:
            return
        try:
            self.screen.addnstr(y, x, str(text), available, attr)
        except self.curses.error:
            # Wide Unicode at the last terminal cell has no safe partial write.
            return

    def refresh(self):
        self.screen.refresh()

    def read_key(self):
        key = self.screen.get_wch()
        if isinstance(key, int):
            mapping = {
                self.curses.KEY_UP: "UP", self.curses.KEY_DOWN: "DOWN",
                self.curses.KEY_LEFT: "LEFT", self.curses.KEY_RIGHT: "RIGHT",
                self.curses.KEY_PPAGE: "PPAGE", self.curses.KEY_NPAGE: "NPAGE",
                self.curses.KEY_HOME: "HOME", self.curses.KEY_END: "END",
                self.curses.KEY_ENTER: "ENTER", self.curses.KEY_BACKSPACE: "BACKSPACE",
                self.curses.KEY_DC: "DELETE", self.curses.KEY_F5: "F5",
                self.curses.KEY_F2: "F2", self.curses.KEY_F3: "F3", self.curses.KEY_F4: "F4",
                self.curses.KEY_RESIZE: "RESIZE",
            }
            return mapping.get(key, "UNKNOWN")
        if key in {"\n", "\r"}:
            return "ENTER"
        if key == "\x1b":
            return "ESC"
        if key in {"\b", "\x7f"}:
            return "BACKSPACE"
        if key == " ":
            return "SPACE"
        return key


def _drive(app, screen):
    while app.running:
        app.draw(screen)
        key = screen.read_key()
        if key is None:
            raise ValueError("review-ui input ended")
        app.handle_key(key, screen=screen)
    return app


def open_review(directory, *, player=None, player_command=None, render_config=None):
    """The review of a completed book (``ReviewApp``), read with its receipt; every front end opens it here."""
    directory = Path(directory).resolve()
    document, _, receipt = read_for_revision(directory)
    player = player if player is not None else _audio_player(player_command or ["/usr/bin/afplay"])
    return ReviewApp(directory, document, revise_directories=revise_directories,
                     related_directories=related_directories, player=player, receipt=receipt,
                     render_config=render_config)


def run_review(directory, *, screen=None, player_command=None):
    """Open a completed book in the review UI; never create voices or call models."""
    directory = Path(directory).resolve()
    if screen is None and (not sys.stdin.isatty() or not sys.stdout.isatty() or not os.environ.get("TERM")):
        raise ValueError("review-ui requires an interactive terminal")
    app = open_review(directory, player_command=player_command)
    if screen is not None:
        return _drive(app, screen)
    import curses

    def wrapped(stdscr):
        # Room for characters staged later in the review (``role_order`` grows); colours cycle anyway.
        adapter = CursesScreen(curses, stdscr, palette(len(app.role_order()) + 16))
        return _drive(app, adapter)

    return curses.wrapper(wrapped)
