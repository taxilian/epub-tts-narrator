"""Drive the review state machine through a fake screen, never a fake curses module."""
# noqa: SIZE_OK — one FakeScreen contract covers the complete ReviewApp state machine.

import contextlib
from collections.abc import Callable
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch
import wave

from epub_tts_narrator.analysis_directory import fresh_registry, publish_directory
from epub_tts_narrator.cli import export_bundle, main
from epub_tts_narrator.renderer.continuity_codes import history_digest
from epub_tts_narrator.review_tui import TAKE_NOTE, CursesScreen, ReviewApp, run_review
from epub_tts_narrator.series import link_analysis
from tests.test_contracts import valid_document


Document = dict[str, Any]


def review_document(*, two_chapters=False, unresolved=False, long_passage=False, empty_chapters=()) -> Document:
    document: Document = valid_document()
    if long_passage:
        text = " ".join(f"word{index}" for index in range(30)) + "."
        document["source"]["blocks"][1]["text"] = text
        document["segments"][2].update(text=text, end=len(text))
    if unresolved:
        document["segments"][1].update(role_id=None, voice_id=None)
        document["segments"][1]["attribution"].update(
            basis="unresolved", review_required=True, reason="No consensus.", candidates=["mara"])
    if two_chapters:
        document["source"]["chapters"].append({
            "id": "ch2", "title": "Chapter Two", "source_href": "text/ch2.xhtml", "block_ids": ["b3"],
        })
        document["source"]["blocks"].append({
            "id": "b3", "chapter_id": "ch2", "text": "Later, Lena waited.",
            "source": {"href": "text/ch2.xhtml", "element_id": None, "tag": "p"},
        })
        document["segments"].append({
            "id": "s4", "block_id": "b3", "start": 0, "end": 19, "text": "Later, Lena waited.",
            "kind": "narration", "role_id": "narrator", "voice_id": "vn",
            "delivery": {"direction": "", "evidence": []},
            "attribution": {"basis": "explicit", "reason": "Narrative.", "evidence": [],
                            "candidates": [], "review_required": False},
        })
    for offset, (position, title) in enumerate(empty_chapters):
        document["source"]["chapters"].insert(position, {
            "id": f"ch-empty-{offset}", "title": title,
            "source_href": f"text/ch-empty-{offset}.xhtml", "block_ids": [],
        })
    return document


def publish_book(root, *, two_chapters=False, unresolved=False, long_passage=False, empty_chapters=()):
    """Publish a self-contained temporary book through the real exporter/loader contract."""
    directory = Path(root) / "review-book"
    document = review_document(two_chapters=two_chapters, unresolved=unresolved,
                               long_passage=long_passage, empty_chapters=empty_chapters)
    registry = fresh_registry(directory)
    linked = link_analysis(document, registry)
    publish_directory(linked, registry, directory, export_bundle)
    return directory, linked


def write_wave(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x01\x00" * 80)


def add_render_work(directory, *, drift=False, chapter_number=1) -> dict[str, Any]:
    """Build chapter-local rendered state from the real one-chapter source plan."""
    from epub_tts_narrator.renderer.book_context import resolve_book_config
    from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
    from epub_tts_narrator.renderer.config import DEFAULTS

    bundle = load_bundle(directory)
    settings: dict[str, Any] = deepcopy(DEFAULTS)
    settings["render"].update(chapter_numbers=[chapter_number], max_chunk_chars=40)
    settings = resolve_book_config(bundle, settings)
    plan: dict[str, Any] = make_plan(bundle, settings)
    chunks: list[dict[str, Any]] = plan["chapters"][0]["chunks"]
    work = Path(settings["render"]["work_dir"])
    acceptance, clips = [], {}
    for chunk in chunks:
        if chunk["silent_control"]:
            continue
        segment_id = chunk["segment"]["id"]
        request_hash = hashlib.sha256(("rendered:" + chunk["chunk_id"]).encode()).hexdigest()
        clip = work / "clips" / request_hash
        audio_paths = []
        for attempt in (1, 2):
            audio = clip / f"passage-{segment_id}-attempt-{attempt:03d}.wav"
            write_wave(audio)
            audio_paths.append(audio)
            record = {"attempt": attempt, "report": {"passed": attempt == 2,
                      "reasons": [] if attempt == 2 else ["text_mismatch"]}}
            (clip / f"attempt-{attempt:03d}.json").write_text(json.dumps(record), encoding="utf-8")
        accepted = {"request_hash": request_hash, "request": {"kind": "speech", "chunk": chunk},
                    "audio_file": audio_paths[-1].name,
                    "audio_sha256": hashlib.sha256(audio_paths[-1].read_bytes()).hexdigest(),
                    "validation_key": "2" * 64, "report": {"passed": True}}
        (clip / "accepted.json").write_text(json.dumps(accepted), encoding="utf-8")
        checkpoint_chunk_id = ("drifted-" if drift else "") + chunk["chunk_id"]
        acceptance.append({"chunk_id": checkpoint_chunk_id, "request_hash": request_hash,
                           "audio_sha256": accepted["audio_sha256"], "validation_key": "2" * 64,
                           "report": {"passed": True}})
        clips[request_hash] = {"directory": clip, "audio_paths": audio_paths,
                               "chunk_id": checkpoint_chunk_id, "segment_id": segment_id}
    checkpoint = work / "completed-chapters" / f"chapter-{chapter_number:04d}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps({"format": "audiobook-chapter-checkpoint", "version": 1,
                                      "chapter_number": chapter_number, "acceptance": acceptance}),
                          encoding="utf-8")
    unrelated = work / "clips" / ("f" * 64)
    unrelated.mkdir(parents=True)
    (unrelated / "accepted.json").write_text("{not json", encoding="utf-8")
    return {"work": work, "checkpoint": checkpoint, "acceptance": acceptance, "clips": clips}


def add_failure_status(directory, number, *, error_type="SpeechVerificationFailed",
                       error="Verification exhausted", segment_ids=None,
                       chunk_id=None, request_hash=None):
    """Persist one ChaptersRenderFailed chapter entry in render-work/status.json."""
    work = Path(directory) / "render-work"
    work.mkdir(parents=True, exist_ok=True)
    entry = {"number": number, "error_type": error_type, "error": error}
    if segment_ids is not None:
        entry["segment_ids"] = list(segment_ids)
    if chunk_id is not None:
        entry["chunk_id"] = chunk_id
    if request_hash is not None:
        entry["request_hash"] = request_hash
    record = {"status": "blocked", "error_type": "ChaptersRenderFailed",
              "error": "Rendering incomplete: 1 chapter failed; completed chapters were retained.",
              "failed_chapters": [entry]}
    (work / "status.json").write_text(json.dumps(record), encoding="utf-8")
    return work


class TakeSelectionStub:
    def __init__(self, fixture: dict[str, Any]):
        self.fixture = fixture
        self.rows_by_hash = {}
        self.list_calls = []
        self.select_calls = []
        self.error: ValueError | None = None
        for request_hash, clip in fixture["clips"].items():
            self.rows_by_hash[request_hash] = [
                {"attempt": 1, "audio_path": str(clip["audio_paths"][0]), "passed": False,
                 "reasons": ["text_mismatch"], "text_confirmation_method": None,
                 "duration_seconds": 1.25, "transcript": "DO NOT DISPLAY", "echo": False,
                 "eligible": True, "ineligible_reason": None, "accepted": False},
                {"attempt": 2, "audio_path": str(clip["audio_paths"][1]), "passed": True,
                 "reasons": [], "text_confirmation_method": "verbatim", "duration_seconds": 2.5,
                 "transcript": "DO NOT DISPLAY", "echo": False, "eligible": True,
                 "ineligible_reason": None, "accepted": True},
            ]

    def list(self, clips_directory, request_hash):
        self.list_calls.append((Path(clips_directory), request_hash))
        return deepcopy(self.rows_by_hash[request_hash])

    def select(self, clips_directory, request_hash, attempt, *, note=""):
        self.select_calls.append((Path(clips_directory), request_hash, attempt, note))
        if self.error is not None:
            raise self.error
        for row in self.rows_by_hash[request_hash]:
            row["accepted"] = row["attempt"] == attempt
        return {"request_hash": request_hash, "attempt": attempt}


class PlaybackStub:
    def __init__(self, outcome: bool | Exception = True):
        self.outcome = outcome
        self.calls = []
        self.before: Callable[[], None] | None = None

    def __call__(self, player, path):
        if self.before is not None:
            self.before()
        self.calls.append((player, path))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class FakeScreen:
    def __init__(self, keys=(), *, height=24, width=110):
        self.keys = list(keys)
        self.height = height
        self.width = width
        self.frames = []
        self.current = []

    def size(self):
        return self.height, self.width

    def clear(self):
        self.current = []
        self.frames.append(self.current)

    def write(self, y, x, text, attributes):
        self.current.append({"y": y, "x": x, "text": str(text), "attributes": attributes})

    def refresh(self):
        return None

    def read_key(self):
        return self.keys.pop(0) if self.keys else None

    @property
    def text(self):
        return "\n".join(row["text"] for row in self.current)


class ClippedScreen(FakeScreen):
    """FakeScreen that clips each write the way CursesScreen clips at the edge."""

    def write(self, y, x, text, attributes):
        height, width = self.height, self.width
        if y < 0 or y >= height or x < 0 or x >= width or not text:
            return
        available = width - x - (1 if y == height - 1 else 0)
        if available <= 0:
            return
        super().write(y, x, str(text)[:available], attributes)


class RawKeyTerminal:
    """get_wch-only terminal so keys reach ReviewApp through the real CursesScreen.read_key normalization."""

    def __init__(self, characters):
        self.characters = list(characters)

    def keypad(self, enabled):
        pass

    def get_wch(self):
        return self.characters.pop(0)


class RevisionStub:
    def __init__(self, directory, *, error=None, rewrite_manifest=False):
        self.directory = Path(directory)
        self.error = error
        self.rewrite_manifest = rewrite_manifest
        self.calls = []

    def __call__(self, revisions, **kwargs):
        self.calls.append({"revisions": revisions, **kwargs})
        if self.error is not None:
            raise self.error
        kwargs["progress"]("Updated fixture revision")
        if self.rewrite_manifest:
            manifest = self.directory / "manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b" ")
        return {"backup_directory": str(self.directory / ".analysis-revisions" / "fixture")}


class ReviewAppTests(unittest.TestCase):
    root: Path = Path()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root: Path = Path(temporary.name).resolve()

    def app(self, *, two_chapters=False, unresolved=False, error=None, rewrite_manifest=False,
            empty_chapters=()):
        directory, document = publish_book(self.root, two_chapters=two_chapters, unresolved=unresolved,
                                           empty_chapters=empty_chapters)
        revision = RevisionStub(directory, error=error, rewrite_manifest=rewrite_manifest)
        related_calls = []

        def related(directories):
            related_calls.append(list(directories))
            return [directory]

        app = ReviewApp(directory, document, revise_directories=revision, related_directories=related)
        return app, revision, related_calls

    def rendered_app(self, *, root=None, long_passage=False, drift=False, playback=None,
                     empty_chapters=(), chapter_number=1):
        root = Path(root) if root is not None else self.root
        root.mkdir(parents=True, exist_ok=True)
        directory, document = publish_book(root, long_passage=long_passage, empty_chapters=empty_chapters)
        fixture = add_render_work(directory, drift=drift, chapter_number=chapter_number)
        revision = RevisionStub(directory)
        takes = TakeSelectionStub(fixture)
        playback = playback if playback is not None else PlaybackStub()
        app = ReviewApp(directory, document, revise_directories=revision,
                        related_directories=lambda directories: [directory], player=object(),
                        play_sample=playback, list_takes=takes.list, select_take=takes.select,
                        render_config={"render": {"max_chunk_chars": 40}})
        return app, fixture, takes, playback

    def open_second_passage(self, app):
        app.handle_key("ENTER")
        app.handle_key("DOWN")
        app.handle_key("ENTER")

    def test_vim_keys_page_and_jump_to_the_first_and_last_row(self):
        app, _, _ = self.app(two_chapters=True)
        app.handle_key("G")
        self.assertEqual(app.toc_index, 1)
        app.handle_key("g")
        self.assertEqual(app.toc_index, 0)
        app.handle_key("\x04")  # Ctrl+D pages down
        self.assertEqual(app.toc_index, 1)
        app.handle_key("\x15")  # Ctrl+U pages up
        self.assertEqual(app.toc_index, 0)
        app.handle_key("ENTER")
        app.handle_key("G")
        last = app.passage_index
        self.assertGreater(last, 0)
        app.handle_key("g")
        self.assertEqual(app.passage_index, 0)
        app.handle_key("j")
        self.assertEqual(app.passage_index, 1)
        # Typing a direction keeps every letter.
        app.handle_key("ENTER")
        app._activate_info_field("direction")
        app.direction_buffer = ""
        for key in "gGjk":
            app.handle_key(key)
        self.assertEqual(app.direction_buffer, "gGjk")

    def test_toc_navigation_opens_the_selected_chapter_passages(self):
        app, _, _ = self.app(two_chapters=True)
        first = FakeScreen()
        app.draw(first)

        app.handle_key("DOWN")
        second = FakeScreen()
        app.draw(second)
        app.handle_key("ENTER")
        third = FakeScreen()
        app.draw(third)

        self.assertIn("Chapter One", first.text)
        self.assertIn("Chapter Two", first.text)
        self.assertIn("> Chapter Two", second.text)
        self.assertEqual(app.view, "passages")
        self.assertIn("Later, Lena waited.", third.text)

    def test_search_jumps_between_matches_in_the_chapter_wrapping_and_keeps_every_passage_listed(self):
        app, _, _ = self.app(two_chapters=True)
        # Chapter One: s1 "Mara said softly, ", s2 "“Hello.”" (Mara), s3 "They left."
        self.assertEqual(app.search("e"), 1)
        self.assertEqual((app.passage_index, app.info_segment_id), (1, "s2"))
        self.assertEqual(app.notice, "“e”: match 1 of 2")
        self.assertEqual(len(app.passage_rows()), 3)  # Search, not a filter.
        self.assertEqual(app.next_match(), 2)
        self.assertEqual(app.notice, "“e”: match 2 of 2")
        self.assertEqual(app.next_match(), 1)
        self.assertEqual(app.notice, "“e”: match 1 of 2 (wrapped to the top)")
        self.assertEqual(app.previous_match(), 2)
        self.assertEqual(app.notice, "“e”: match 2 of 2 (wrapped to the bottom)")
        # Backward search: n keeps going backward, N forward; an empty query repeats the last one.
        self.assertEqual(app.search("", backward=True, current=2), 1)
        self.assertEqual(app.next_match(), 2)
        self.assertIn("wrapped to the bottom", app.notice)
        self.assertEqual(app.previous_match(), 1)
        self.assertIn("wrapped to the top", app.notice)
        # Speaker names match too; -1 searches from the top of the chapter.
        self.assertEqual(app.search("mara", current=-1), 0)
        self.assertEqual(app.search_matches(), [0, 1])
        self.assertEqual(app.search_spans("Mara said softly,"), [(0, 4)])

    def test_search_is_case_insensitive_unless_the_query_has_a_capital(self):
        app, _, _ = self.app()
        self.assertEqual(app.search("they"), 2)
        self.assertEqual(app.search("They"), 2)
        self.assertIsNone(app.search("THEY"))
        self.assertEqual(app.notice, "Not found: “THEY”")
        self.assertEqual(app.passage_index, 2)  # The cursor stays where it was.
        self.assertEqual(app.search_spans("they THEY"), [(5, 9)])

    def test_search_matches_directions_and_respects_the_voice_filter(self):
        app, _, _ = self.app()
        app.focus(segment_id="s3")
        self.assertTrue(app.set_direction("whispering"))
        self.assertEqual(app.search("whisper", current=-1), 2)
        mara = next(row["voice_id"] for row in app.document["cast"]["characters"] if row["name"] == "Mara")
        app.set_voice_filter(mara)
        self.assertIsNone(app.search("they"))
        self.assertEqual(app.notice, "Not found in the listed passages: “they”")
        self.assertEqual(app.search("hello"), 0)  # Row indexes are the listed (filtered) rows.

    def test_n_without_a_search_says_how_to_start_one(self):
        app, _, _ = self.app()
        self.assertIsNone(app.next_match())
        self.assertIn("press / to search", app.notice)
        self.assertIsNone(app.search(""))
        self.assertIn("No previous search", app.notice)

    def test_curses_slash_types_a_search_and_n_N_move_between_highlighted_matches(self):
        app, _, _ = self.app(two_chapters=True)
        # From the chapter list, / searches the highlighted chapter from its top.
        for key in ["/", "e", "SPACE", "BACKSPACE", "ENTER"]:
            app.handle_key(key)
        self.assertEqual((app.view, app.passage_index), ("passages", 1))
        screen = FakeScreen()
        app.draw(screen)
        marked = [row["text"] for row in screen.current if (row["attributes"] or {}).get("match")]
        self.assertEqual(marked, ["e", "e", "e"])  # “Hello.”, They and left.
        self.assertIn("“e”: match 1 of 2", screen.text)
        app.handle_key("n")
        self.assertEqual(app.passage_index, 2)
        app.handle_key("N")
        self.assertEqual(app.passage_index, 1)
        # ? searches backward; g/G and other letters type into the prompt.
        app.handle_key("?")
        self.assertEqual(app.view, "search")
        for key in ["G", "ENTER"]:
            app.handle_key(key)
        self.assertEqual(app.view, "passages")
        self.assertIn("Not found", app.notice)
        app.handle_key("/")
        app.handle_key("x")
        app.handle_key("ESC")
        self.assertEqual((app.view, app.search_query), ("passages", "G"))
        # The detail view highlights matches as well.
        app.search("hello")
        app.handle_key("ENTER")
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("Hello", [row["text"] for row in screen.current if (row["attributes"] or {}).get("match")])

    def test_toc_hides_empty_chapters_and_navigation_skips_them(self):
        app, _, _ = self.app(two_chapters=True, empty_chapters=((0, "Cover"), (2, "Interlude")))
        first = FakeScreen()
        app.draw(first)

        app.handle_key("DOWN")
        second = FakeScreen()
        app.draw(second)
        app.handle_key("ENTER")
        third = FakeScreen()
        app.draw(third)

        self.assertNotIn("Cover", first.text)
        self.assertNotIn("Interlude", first.text)
        self.assertIn("Chapter One", first.text)
        self.assertIn("Chapter Two", first.text)
        self.assertEqual(app.chapter_index, 3)
        self.assertIn("> Chapter Two", second.text)
        self.assertEqual(app.view, "passages")
        self.assertIn("Later, Lena waited.", third.text)
        self.assertNotIn("Hello", third.text)

    def test_toc_hides_a_trailing_empty_chapter(self):
        app, _, _ = self.app(two_chapters=True, empty_chapters=((2, "End Matter"),))
        screen = FakeScreen()
        app.draw(screen)

        app.handle_key("DOWN")
        app.handle_key("DOWN")
        second = FakeScreen()
        app.draw(second)
        app.handle_key("ENTER")
        third = FakeScreen()
        app.draw(third)

        self.assertIn("Chapter Two", screen.text)
        self.assertNotIn("End Matter", screen.text)
        self.assertEqual(app.chapter_index, 1)
        self.assertIn("> Chapter Two", second.text)
        self.assertEqual(app.view, "passages")
        self.assertIn("Later, Lena waited.", third.text)

    def test_all_empty_chapters_draw_safely_and_enter_stays_in_toc(self):
        app, _, _ = self.app()
        app.document["segments"] = []
        screen = FakeScreen()
        app.draw(screen)

        app.handle_key("DOWN")
        app.handle_key("ENTER")
        app.draw(FakeScreen())

        self.assertEqual(app.view, "toc")
        self.assertIn("0/0", screen.text)
        self.assertIn("No chapters with passages", screen.text)

    def test_failure_lookup_uses_original_chapter_numbers_when_earlier_chapters_are_hidden(self):
        app, _, _ = self.app(two_chapters=True, empty_chapters=((0, "Cover"),))
        add_failure_status(app.directory, 3, segment_ids=["s4"])
        screen = FakeScreen()
        app.draw(screen)

        app.handle_key("DOWN")
        app.handle_key("f")

        self.assertIn("FAILED SpeechVerificationFailed  Chapter Two", screen.text)
        self.assertEqual(app.view, "passages")
        rows = app._passage_rows()
        self.assertEqual(rows[0]["segment_id"], "s4")
        self.assertTrue(rows[0]["failed"])

    def test_playback_and_take_acceptance_use_the_original_chapter_number(self):
        app, fixture, takes, playback = self.rendered_app(empty_chapters=((0, "Cover"),),
                                                          chapter_number=2)
        self.assertEqual(app.chapter_index, 1)
        self.open_second_passage(app)

        app.handle_key("p", screen=FakeScreen())

        self.assertEqual(len(playback.calls), 1)
        self.assertEqual(app.notice, "Playback finished")

        app.handle_key("t")
        app.handle_key("a")
        app.handle_key("y")

        s2_hash = next(key for key, clip in fixture["clips"].items() if clip["segment_id"] == "s2")
        self.assertEqual({call[1] for call in takes.list_calls}, {s2_hash})
        self.assertEqual(len(takes.select_calls), 1)
        self.assertIn("--chapters 2 --chapters-only", app.notice)
        self.assertFalse(fixture["checkpoint"].exists())
        archived = list(fixture["checkpoint"].parent.glob("chapter-0002.json.superseded-*"))
        self.assertEqual(len(archived), 1)

    def test_passage_rows_use_cast_role_colors_and_review_badges(self):
        app, _, _ = self.app()
        app.document["segments"][1]["attribution"]["review_required"] = True
        app.handle_key("ENTER")
        screen = FakeScreen()

        app.draw(screen)

        narrator = next(row for row in screen.current if row["text"] == "Narrator")
        mara = next(row for row in screen.current if row["text"] == "Mara")
        # Narration reads plainly, as on the speaker screen; each character has its colour.
        self.assertIsNone(narrator["attributes"]["role"])
        # Slots count coloured voices only, the most-heard first: Mara has the first colour.
        self.assertEqual(mara["attributes"]["role"], 0)
        self.assertTrue(any("D!" in row["text"] for row in screen.current))
        self.assertTrue(any(row["attributes"]["reverse"] for row in screen.current if row["y"] == 3))

    def test_colours_go_to_the_most_heard_speakers_and_stay_fixed_until_a_save(self):
        from epub_tts_narrator.review_tui_model import role_line_counts
        app, _, _ = self.app()
        counts = role_line_counts(app.document)
        coloured = [role["id"] for role in app.role_order() if app.role_slots()[role["id"]] is not None]
        self.assertEqual(coloured, sorted(coloured, key=lambda role_id: -counts.get(role_id, 0)))
        before = app.role_slots()
        app.info_segment_id = next(segment["id"] for segment in app.document["segments"]
                                   if segment.get("role_id") == coloured[-1])
        # Staged edits change no colour.
        app.set_direction("calmly")
        self.assertEqual(app.role_slots(), before)

    def test_info_dialog_displays_passage_attribution_and_delivery_metadata(self):
        app, _, _ = self.app()
        self.open_second_passage(app)
        screen = FakeScreen()

        app.draw(screen)

        self.assertEqual(app.view, "info")
        self.assertIn("Speaker(s): Mara", screen.text)
        self.assertIn("Direction: (none)", screen.text)
        self.assertIn("Attribution basis: explicit", screen.text)
        self.assertIn("Role IDs: mara", screen.text)
        self.assertIn("Voice IDs: " + app.document["segments"][1]["voice_id"], screen.text)
        self.assertIn("Voice 1 description: Proposed light, distinct voice.", screen.text)

    def test_assigned_passage_picker_offers_all_roles_and_records_user_choice(self):
        app, _, _ = self.app()
        self.open_second_passage(app)
        app.handle_key("F2")
        picker = FakeScreen()
        app.draw(picker)

        app.handle_key("UP")
        app.handle_key("ENTER")

        self.assertIn("Narrator", picker.text)
        self.assertIn("Mara", picker.text)
        edited = app.pending["s2"]
        self.assertEqual(edited["role_id"], "narrator")
        self.assertEqual(edited["kind"], "narration")
        self.assertEqual(edited["attribution"]["basis"], "user")
        self.assertEqual(app.document["segments"][1]["role_id"], "mara")
        self.assertEqual(app.view, "info")

    def test_direction_editor_applies_printable_text_and_preserves_pending_state(self):
        app, _, _ = self.app()
        self.open_second_passage(app)
        app.handle_key("F3")
        for character in "Quietly":
            app.handle_key(character)

        app.handle_key("ENTER")

        self.assertEqual(app.pending["s2"]["delivery"]["direction"], "Quietly")
        self.assertEqual(app.view, "info")
        self.assertEqual(app.document["segments"][1]["delivery"]["direction"], "")

    def test_direction_editor_escape_cancels_without_creating_an_edit(self):
        app, _, _ = self.app()
        self.open_second_passage(app)
        app.handle_key("F3")
        app.handle_key("x")

        app.handle_key("ESC")

        self.assertEqual(app.pending, {})
        self.assertEqual(app.view, "info")

    @unittest.skipUnless(os.name == "posix", "POSIX required")
    def test_direction_editor_accepts_spaces_through_real_key_normalization_and_saves(self):
        import curses
        app, revision, _ = self.app()
        self.open_second_passage(app)
        app.handle_key("F3")

        terminal = RawKeyTerminal("Quietly loudly\n")
        screen = CursesScreen(curses, terminal, [])
        while terminal.characters:
            app.handle_key(screen.read_key())

        self.assertEqual(app.view, "info")
        self.assertEqual(app.pending["s2"]["delivery"]["direction"], "Quietly loudly")

        app.handle_key("S")

        self.assertEqual(len(revision.calls), 1)
        call = revision.calls[0]
        self.assertEqual(call["scope"], "attribution")
        self.assertEqual(call["revisions"][app.directory]["segments"][1]["delivery"]["direction"],
                         "Quietly loudly")
        self.assertEqual(app.pending, {})
        self.assertEqual(app.document["segments"][1]["delivery"]["direction"], "Quietly loudly")

    @unittest.skipUnless(os.name == "posix", "POSIX required")
    def test_speaker_picker_space_toggles_selection_through_real_key_normalization(self):
        import curses
        app, _, _ = self.app()
        self.open_second_passage(app)
        app.handle_key("F2")
        self.assertEqual(app.view, "speaker")
        selected = list(app.speaker_selected)
        self.assertTrue(selected)
        self.assertEqual(app.speaker_options[app.speaker_index], selected[0])

        screen = CursesScreen(curses, RawKeyTerminal("  "), [])
        app.handle_key(screen.read_key())
        self.assertEqual(app.speaker_selected, [])

        app.handle_key(screen.read_key())
        self.assertEqual(app.speaker_selected, selected)

    def test_review_key_toggles_an_assigned_passage(self):
        app, _, _ = self.app()
        self.open_second_passage(app)

        app.handle_key("r")

        self.assertTrue(app.pending["s2"]["attribution"]["review_required"])

    def test_review_guard_surfaces_unresolved_error_without_an_edit(self):
        app, _, _ = self.app(unresolved=True)
        self.open_second_passage(app)

        app.handle_key("r")

        self.assertEqual(app.pending, {})
        self.assertIn("Unresolved attribution", app.notice)
        self.assertEqual(app.view, "info")

    def test_takes_action_lists_every_attempt_for_the_passage_clip(self):
        app, fixture, takes, _ = self.rendered_app()
        self.open_second_passage(app)

        app.handle_key("t")
        screen = FakeScreen()
        app.draw(screen)

        clip = next(clip for clip in fixture["clips"].values() if clip["segment_id"] == "s2")
        request_hash = clip["directory"].name
        self.assertEqual(app.view, "takes")
        self.assertEqual(takes.list_calls, [(fixture["work"] / "clips", request_hash)])
        self.assertEqual([row["attempt"] for row in app.takes_rows], [1, 2])
        self.assertIn("Take 1", screen.text)
        self.assertIn("* Take 2", screen.text)
        self.assertIn("text_mismatch", screen.text)
        self.assertNotIn("DO NOT DISPLAY", screen.text)

    def test_takes_playback_draws_status_first_and_maps_completion_interruption_and_failure(self):
        cases = ((True, "Playback finished"), (False, "Playback interrupted"),
                 (ValueError("player failed\n\x1b[31mraw"), "Playback failed:"))
        for index, (outcome, notice) in enumerate(cases):
            with self.subTest(outcome=outcome):
                playback = PlaybackStub(outcome)
                app, _, _, _ = self.rendered_app(root=self.root / str(index), playback=playback)
                self.open_second_passage(app)
                app.handle_key("t")
                screen = FakeScreen()
                playback.before = lambda: self.assertIn("Playing take 1 — any key stops", screen.text)

                app.handle_key("ENTER", screen=screen)

                self.assertEqual(len(playback.calls), 1)
                self.assertTrue(playback.calls[0][1].endswith("attempt-001.wav"))
                self.assertIn(notice, app.notice)
                self.assertNotIn("\x1b", app.notice)
                self.assertNotIn("\n", app.notice)
                self.assertTrue(app.running)

    def test_o_shows_exactly_what_drama3_was_given_for_the_passage(self):
        # Given a rendered passage whose accepted take records its own generation (wire text and codes).
        app, fixture, _, _ = self.rendered_app()
        self.open_second_passage(app)
        clips = [clip for clip in fixture["clips"].values() if clip["segment_id"] == app.info_segment_id]
        self.assertTrue(clips)
        for index, clip in enumerate(clips):
            accepted_path = clip["directory"] / "accepted.json"
            accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
            wire = f"<|speaker:0|> [Scandinavian accent][quiet] Part {index}."
            (clip["directory"] / f"take-{index}.codes.json").write_text(json.dumps(
                {"version": 2, "codebook_size": 10, "text": wire, "speakers": ["asset"], "codes": [[1], [2]]}),
                encoding="utf-8")
            accepted["attempt"] = 2
            accepted["request"].update(engine={"sampling": {"temperature": 0.7}}, continuity={"takes": []},
                                       synthesis_identity={"voice": {"reference_text": "A reference line."}})
            accepted["engine_metadata"] = {"render_worker": "local", "seed": 5, "history_turns": 0,
                                           "history_sha256": history_digest([]),
                                           "continuity_codes": {"file": f"take-{index}.codes.json"}}
            accepted_path.write_text(json.dumps(accepted), encoding="utf-8")

        # When the person presses o in the passage's details.
        app.handle_key("o")
        screen = FakeScreen()
        app.draw(screen)

        # Then every chunk's literal prompt is shown, confirmed against its records, and Esc goes back.
        self.assertEqual(app.view, "sent")
        text = "\n".join(app.sent_lines)
        self.assertIn("Text: <|speaker:0|> A reference line.", text)
        self.assertIn("<|speaker:0|> [Scandinavian accent][quiet] Part 0.<|im_end|>", text)
        self.assertIn("Confirmed against the take's recorded history digest.", text)
        self.assertIn("Sent to Drama 3", screen.text)
        self.assertIn("[Scandinavian accent][quiet] Part 0.", screen.text)
        app.handle_key("ESC")
        self.assertEqual(app.view, "info")

    def test_o_on_a_take_without_its_own_generation_says_why(self):
        app, _, _, _ = self.rendered_app()
        self.open_second_passage(app)
        app.handle_key("o")
        self.assertEqual(app.view, "sent")
        self.assertIn("not one Drama 3 generation", "\n".join(app.sent_lines))

    def test_info_play_key_plays_the_accepted_take(self):
        app, _, _, playback = self.rendered_app()
        self.open_second_passage(app)

        app.handle_key("p", screen=FakeScreen())

        self.assertEqual(len(playback.calls), 1)
        self.assertTrue(playback.calls[0][1].endswith("attempt-002.wav"))
        self.assertEqual(app.view, "info")
        self.assertEqual(app.notice, "Playback finished")

    def test_play_and_takes_find_a_take_in_use_the_take_list_does_not_mark(self):
        # Given a passage whose take in use is a repaired copy: no listed attempt is marked accepted.
        app, fixture, takes, playback = self.rendered_app()
        request_hash = next(key for key, clip in fixture["clips"].items() if clip["segment_id"] == "s2")
        for row in takes.rows_by_hash[request_hash]:
            row["accepted"] = False
        clip = fixture["clips"][request_hash]["directory"]
        write_wave(clip / "passage-s2-repaired-take.wav")
        accepted = json.loads((clip / "accepted.json").read_text(encoding="utf-8"))
        accepted.update(attempt=7, audio_file="passage-s2-repaired-take.wav")
        (clip / "accepted.json").write_text(json.dumps(accepted), encoding="utf-8")
        self.open_second_passage(app)

        # When the person plays the passage and opens its takes.
        app.handle_key("p", screen=FakeScreen())
        app.handle_key("t")

        # Then the take in use plays, and the takes list shows it as the one used (as the full-screen takes do).
        self.assertTrue(playback.calls[-1][1].endswith("passage-s2-repaired-take.wav"))
        self.assertEqual([(row["attempt"], row["accepted"]) for row in app.takes_rows],
                         [(1, False), (2, False), (7, True)])

    def test_greater_than_switches_playback_speed_in_the_passage_and_its_takes(self):
        from types import SimpleNamespace
        from epub_tts_narrator.renderer.playback_speed import PlaybackSpeed
        app, _, _, playback = self.rendered_app()
        app.player = SimpleNamespace(speed=PlaybackSpeed())
        self.open_second_passage(app)
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("> speed 1x", screen.text)

        app.handle_key(">")

        self.assertEqual(app.player.speed.label, "2x")
        self.assertIn("Playback speed is now 2x", app.notice)
        app.handle_key("t")
        app.draw(screen)
        self.assertIn("> speed 2x", screen.text)
        app.handle_key(">")
        self.assertEqual(app.player.speed.label, "1x")
        app.handle_key("ENTER", screen=FakeScreen())
        self.assertIs(playback.calls[-1][0], app.player)  # Plays through the same player and its speed.

    def test_multi_chunk_passage_can_change_the_selected_chunk(self):
        app, _, takes, _ = self.rendered_app(long_passage=True)
        app.handle_key("ENTER")
        app.handle_key("DOWN")
        app.handle_key("DOWN")
        app.handle_key("ENTER")
        app.handle_key("t")
        first_hash = takes.list_calls[-1][1]

        app.handle_key("RIGHT")
        screen = FakeScreen()
        app.draw(screen)

        self.assertGreater(len(app.takes_clips), 1)
        self.assertNotEqual(takes.list_calls[-1][1], first_hash)
        self.assertIn(f"Chunk 2/{len(app.takes_clips)}", screen.text)

    def test_accepting_a_failed_eligible_take_confirms_archives_and_refreshes(self):
        app, fixture, takes, _ = self.rendered_app()
        self.open_second_passage(app)
        app.handle_key("t")

        app.handle_key("a")
        confirmation = FakeScreen()
        app.draw(confirmation)
        app.handle_key("y")

        self.assertIn("It did not pass ordinary verification.", confirmation.text)
        self.assertEqual(len(takes.select_calls), 1)
        self.assertEqual(takes.select_calls[0][2:], (1, TAKE_NOTE))
        # Choosing a take also judges it good, as in the run shell and the full-screen review.
        from epub_tts_narrator.renderer.take_feedback import verdicts
        request_hash = takes.select_calls[0][1]
        self.assertEqual(verdicts(fixture["work"], request_hash), {1: "good"})
        self.assertFalse(fixture["checkpoint"].exists())
        archived = list(fixture["checkpoint"].parent.glob("chapter-0001.json.superseded-*"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(len(archived[0].name.rsplit("-", 1)[1]), 12)
        self.assertTrue(app.takes_rows[0]["accepted"])
        self.assertFalse(app.takes_rows[1]["accepted"])
        self.assertIn("--chapters 1 --chapters-only", app.notice)
        self.assertIn("audiobook-render assemble", app.notice)

    def test_a_save_another_process_follows_at_once_rereads_the_book_instead_of_keeping_a_stale_receipt(self):
        import hashlib
        from epub_tts_narrator.review_tui import CHANGED_AFTER_SAVE
        app, revision, _ = self.app()
        directory = app.directory
        manifest = directory / "manifest.json"
        written = hashlib.sha256(manifest.read_bytes()).hexdigest()

        def save_then_another(revisions, **kwargs):
            kwargs["progress"]("Updated fixture revision")
            # Another process publishes right after this save, before the review reads the manifest again.
            manifest.write_bytes(manifest.read_bytes() + b" ")
            return {"backup_directory": str(directory / "backup"), "manifest_sha256": {str(directory): written}}
        app._revise = save_then_another
        app.info_segment_id = "s3"
        app.set_direction("calmly")
        self.assertTrue(app.save())
        self.assertIn(CHANGED_AFTER_SAVE, app.progress)
        # The receipt is the book as it is now, read with it; the next save cannot overwrite the other change.
        self.assertEqual(app.expected_manifest_hashes,
                         {str(directory): hashlib.sha256(manifest.read_bytes()).hexdigest()})

    def test_a_save_keeps_its_own_written_receipt_when_nothing_followed(self):
        import hashlib
        app, _, _ = self.app()
        directory = app.directory
        written = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
        app._revise = lambda revisions, **kwargs: {"manifest_sha256": {str(directory): written}}
        app.info_segment_id = "s3"
        app.set_direction("calmly")
        self.assertTrue(app.save())
        self.assertEqual(app.expected_manifest_hashes, {str(directory): written})
        self.assertEqual(app.pending, {})
        self.assertEqual(app.direction(), "calmly")

    def test_edits_made_while_a_save_runs_stay_pending(self):
        app, revision, _ = self.app()
        app.info_segment_id = "s3"
        app.set_direction("calmly")

        def while_saving(revisions, **kwargs):
            # The full-screen review saves on a worker; the person keeps editing meanwhile.
            app.info_segment_id = "s3"
            app.set_direction("softly")
            app.info_segment_id = "s2"
            app.set_direction("loudly")
            return revision(revisions, **kwargs)
        app._revise = while_saving
        self.assertTrue(app.save())
        self.assertEqual(set(app.pending), {"s2", "s3"})
        app.info_segment_id = "s3"
        self.assertEqual(app.direction(), "softly")

    def test_takes_are_neither_used_nor_marked_while_a_render_of_the_book_runs(self):
        from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
        from epub_tts_narrator.review_tui import TAKES_BUSY
        app, fixture, takes, _ = self.rendered_app()
        self.open_second_passage(app)
        app.handle_key("t")
        lock = acquire_directory_lock(fixture["work"] / ".render.lock")
        try:
            app.handle_key("a")
            app.handle_key("y")
            self.assertEqual(takes.select_calls, [])
            self.assertEqual(app.notice, TAKES_BUSY)
            self.assertTrue(fixture["checkpoint"].exists())
            review = app.take_review(app.takes_chapter, app.takes_clips[0])
            with self.assertRaisesRegex(ValueError, "render of this book is running"):
                review.mark(1, "bad")
        finally:
            lock.rmdir()
        from epub_tts_narrator.renderer.take_feedback import verdicts
        self.assertEqual(verdicts(fixture["work"], app.takes_clips[0]["request_hash"]), {})

    def test_the_rerender_commands_parse_as_the_renderer_reads_them(self):
        from epub_tts_narrator.renderer.cli import parser
        from epub_tts_narrator.review_tui import rerender_commands
        render, assemble = rerender_commands(Path("/books/A Book"), [5, 3, 5])
        arguments = parser().parse_args(render)
        self.assertEqual((arguments.command, arguments.chapters, arguments.chapters_only),
                         ("render", "3,5", True))
        self.assertEqual(parser().parse_args(assemble).command, "assemble")

    def test_book_text_is_the_passages_own_words_and_the_title_has_its_own_name(self):
        app, _, _ = self.app()
        app.info_segment_id = "s3"
        self.assertIsNone(app.book_text())
        app.set_spoken_text("They lft.")
        self.assertEqual(app.book_text(), "They left.")
        self.assertIn(app.book()["title"], app.book_details_text())

    def test_take_selection_refusal_changes_no_acceptance_or_checkpoint(self):
        app, fixture, takes, _ = self.rendered_app()
        takes.error = ValueError("selection refused")
        self.open_second_passage(app)
        app.handle_key("t")
        app.handle_key("a")

        app.handle_key("y")

        self.assertEqual(app.notice, "selection refused")
        self.assertTrue(fixture["checkpoint"].exists())
        self.assertEqual(list(fixture["checkpoint"].parent.glob("*.superseded-*")), [])
        self.assertFalse(app.takes_rows[0]["accepted"])
        self.assertTrue(app.takes_rows[1]["accepted"])

    def test_ineligible_and_echo_takes_refuse_before_calling_selection(self):
        cases = (("echo", {"echo": True, "eligible": False, "ineligible_reason": "history_echo"}),
                 ("ineligible", {"echo": False, "eligible": False, "ineligible_reason": "corrupt_audio"}))
        for name, changes in cases:
            with self.subTest(name=name):
                app, fixture, takes, _ = self.rendered_app(root=self.root / name)
                request_hash = next(key for key, clip in fixture["clips"].items() if clip["segment_id"] == "s2")
                takes.rows_by_hash[request_hash][0].update(changes)
                self.open_second_passage(app)
                app.handle_key("t")

                app.handle_key("a")

                self.assertEqual(app.view, "takes")
                self.assertEqual(takes.select_calls, [])
                self.assertIn(changes["ineligible_reason"], app.notice)
                self.assertTrue(fixture["checkpoint"].exists())

    def test_toc_marks_failed_chapters_with_the_saved_error_type(self):
        app, _, _ = self.app(two_chapters=True)
        add_failure_status(app.directory, 2, error_type="SpeechVerificationFailed",
                           error="Verification exhausted")

        screen = FakeScreen()
        app.draw(screen)

        self.assertIn("FAILED SpeechVerificationFailed", screen.text)
        self.assertFalse(app.notice)

    def test_jump_key_opens_the_chapter_at_its_first_known_failed_passage(self):
        app, _, _ = self.app(two_chapters=True)
        add_failure_status(app.directory, 2, segment_ids=["s4"])
        app.handle_key("DOWN")

        app.handle_key("f")

        self.assertEqual(app.view, "passages")
        self.assertEqual(app.passage_index, 0)
        rows = app._passage_rows()
        self.assertEqual(rows[0]["segment_id"], "s4")
        self.assertTrue(rows[0]["failed"])
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("Later, Lena waited.", screen.text)
        self.assertIn("[failed]", screen.text)
        self.assertIn("FAILED Chapter Two", screen.text)
        self.assertIn("Verification exhausted", screen.text)

    def test_jump_key_without_linkage_keeps_the_chapter_only_failure_visible(self):
        app, _, _ = self.app(two_chapters=True)
        add_failure_status(app.directory, 2, error_type="RenderBlocked",
                           error="Chapter cache unreadable")
        app.handle_key("DOWN")

        app.handle_key("f")

        self.assertEqual(app.view, "toc")
        self.assertIn("no exact failed-passage linkage", app.notice)
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("FAILED RenderBlocked", screen.text)

    def test_unknown_segment_ids_never_mark_passages_failed(self):
        app, _, _ = self.app()
        add_failure_status(app.directory, 1, segment_ids=["bogus", "s2"])
        app.handle_key("ENTER")

        rows = app._passage_rows()

        self.assertEqual([row["failed"] for row in rows], [False, True, False])

    def test_failed_chapter_reports_missing_indexed_audio_instead_of_claiming_absence(self):
        app, _, _ = self.app()
        add_failure_status(app.directory, 1, error="Verification exhausted")
        app.handle_key("ENTER")
        app.handle_key("ENTER")

        app.handle_key("p", screen=FakeScreen())

        self.assertEqual(app.view, "info")
        self.assertIn("Render failed for chapter 1", app.notice)
        self.assertIn("(SpeechVerificationFailed)", app.notice)
        self.assertIn("Verification exhausted", app.notice)
        self.assertIn("No completed audio is indexed for this passage", app.notice)
        self.assertNotIn("No audio exists", app.notice)

        app.handle_key("t")
        screen = FakeScreen()
        app.draw(screen)

        self.assertEqual(app.view, "takes")
        self.assertIn("No completed audio is indexed for this passage", app.notice)
        self.assertIn("No completed audio is indexed for this passage.", screen.text)
        self.assertIn("Render failed: SpeechVerificationFailed", screen.text)

    def test_info_dialog_shows_the_saved_error_and_pending_rerender_state(self):
        app, _, _ = self.app()
        add_failure_status(app.directory, 1, error="Verification exhausted", segment_ids=["s2"])
        self.open_second_passage(app)
        screen = FakeScreen()

        app.draw(screen)

        self.assertIn("Render: FAILED — SpeechVerificationFailed: Verification exhausted", screen.text)
        self.assertIn("linked to this passage", screen.text)
        self.assertIn("stay pending until a successful rerender", screen.text)

    def test_info_dialog_rerender_guidance_stays_visible_at_80_columns(self):
        app, _, _ = self.app()
        add_failure_status(app.directory, 1, error="Verification exhausted", segment_ids=["s2"])
        self.open_second_passage(app)
        screen = ClippedScreen(width=80)

        app.draw(screen)

        self.assertIn("linked to this passage", screen.text)
        self.assertIn("stay pending until a successful rerender", screen.text)
        for row in screen.current:
            self.assertLessEqual(row["x"] + len(row["text"]), 80, msg=row["text"])

    def test_chapter_only_failure_shows_the_generic_pending_rerender_notice(self):
        app, _, _ = self.app()
        add_failure_status(app.directory, 1)
        self.open_second_passage(app)
        screen = FakeScreen()

        app.draw(screen)

        self.assertIn("no exact passage linkage", screen.text)
        self.assertIn("Which passages lack completed audio is unknown", screen.text)

    def test_unaffected_passage_in_a_failed_chapter_reports_linkage_elsewhere(self):
        app, _, _ = self.app()
        add_failure_status(app.directory, 1, error="Verification exhausted", segment_ids=["s2"])
        app.handle_key("ENTER")
        app.handle_key("DOWN")
        app.handle_key("DOWN")
        app.handle_key("ENTER")
        screen = FakeScreen()

        app.draw(screen)

        self.assertEqual(app.info_segment_id, "s3")
        self.assertIn("Render: FAILED — SpeechVerificationFailed: Verification exhausted", screen.text)
        self.assertIn("linked to another passage, not this one", screen.text)
        self.assertNotIn("no exact passage linkage", screen.text)

    def test_failed_chapter_with_indexed_takes_keeps_playback_available(self):
        app, _, takes, playback = self.rendered_app()
        add_failure_status(app.directory, 1, error="Verification exhausted", segment_ids=["s2"])
        self.open_second_passage(app)
        info_screen = FakeScreen()
        app.draw(info_screen)

        self.assertIn("Render: FAILED — SpeechVerificationFailed: Verification exhausted", info_screen.text)
        self.assertIn("linked to this passage", info_screen.text)

        app.handle_key("p", screen=FakeScreen())

        self.assertEqual(len(playback.calls), 1)
        self.assertTrue(playback.calls[0][1].endswith("attempt-002.wav"))

        app.handle_key("t")

        self.assertEqual(app.view, "takes")
        self.assertEqual(len(takes.list_calls), 2)
        self.assertEqual([row["attempt"] for row in app.takes_rows], [1, 2])
        self.assertNotIn("No completed audio is indexed", app.notice)
        self.assertNotIn("No audio exists", app.notice)

    def test_editing_and_saving_a_failed_chapter_keeps_the_failure_pending_rerender(self):
        app, revision, _ = self.app()
        add_failure_status(app.directory, 1, segment_ids=["s2"])
        self.open_second_passage(app)
        app.handle_key("r")

        app.handle_key("S")

        self.assertEqual(len(revision.calls), 1)
        self.assertIn("still need a successful rerender", app.notice)
        info_screen = FakeScreen()
        app.draw(info_screen)
        self.assertIn("Render: FAILED", info_screen.text)
        self.assertTrue(app._passage_rows()[1]["failed"])
        app.handle_key("ESC")
        app.handle_key("ESC")
        self.assertEqual(app.view, "toc")
        toc_screen = FakeScreen()
        app.draw(toc_screen)
        self.assertIn("FAILED SpeechVerificationFailed", toc_screen.text)

    def test_toc_failure_marker_stays_visible_with_long_titles_at_80_columns(self):
        document = review_document(two_chapters=True)
        document["source"]["chapters"][1]["title"] = (
            "Chapter Two: The Extremely Long Chapter Title That Would Push "
            "Any Trailing Failure Marker Right Off The Narrow Terminal")
        directory = self.root / "long-title-book"
        registry = fresh_registry(directory)
        linked = link_analysis(document, registry)
        publish_directory(linked, registry, directory, export_bundle)
        app = ReviewApp(directory, linked, revise_directories=RevisionStub(directory),
                        related_directories=lambda directories: [directory])
        add_failure_status(directory, 2, error="Verification exhausted")
        app.handle_key("DOWN")
        screen = ClippedScreen(width=80)

        app.draw(screen)

        failed_rows = [row for row in screen.current
                       if "FAILED SpeechVerificationFailed" in row["text"]]
        self.assertEqual(len(failed_rows), 1)
        row = failed_rows[0]
        self.assertTrue(row["text"].startswith("> FAILED SpeechVerificationFailed"))
        self.assertLessEqual(row["x"] + len(row["text"]), 80)

    def test_passage_failure_marker_stays_visible_with_long_passages_at_80_columns(self):
        directory, document = publish_book(self.root, long_passage=True)
        app = ReviewApp(directory, document, revise_directories=RevisionStub(directory),
                        related_directories=lambda directories: [directory])
        add_failure_status(directory, 1, error="Verification exhausted", segment_ids=["s3"])
        app.handle_key("ENTER")
        screen = ClippedScreen(width=80)

        app.draw(screen)

        marker = next(row for row in screen.current if "[failed]" in row["text"])
        self.assertEqual(marker["x"], 5)
        self.assertTrue(marker["text"].startswith("[failed] "))
        self.assertLessEqual(marker["x"] + len(marker["text"]), 80)
        header = next(row for row in screen.current if row["y"] == 0)
        self.assertTrue(header["text"].startswith("FAILED Chapter One"))
        self.assertLessEqual(len(header["text"]), 80)

    def test_takes_view_reports_a_book_without_render_state(self):
        app, _, _ = self.app()
        self.open_second_passage(app)

        app.handle_key("t")
        screen = FakeScreen()
        app.draw(screen)

        self.assertEqual(app.view, "takes")
        self.assertIn("Not rendered: this book has no render-work directory.", app.notice)
        self.assertIn("No rendered clips for this passage.", screen.text)

    def test_x_corrects_the_words_read_aloud_marks_the_passage_and_shows_the_books_text(self):
        app, revision, _ = self.app()
        app.handle_key("ENTER")
        app.handle_key("DOWN")
        app.handle_key("DOWN")
        app.handle_key("x")
        self.assertEqual((app.view, app.text_buffer, app.text_cursor), ("text", "They left.", 10))
        for key in ("LEFT", "BACKSPACE", "BACKSPACE", "BACKSPACE", "BACKSPACE", *"lft"):
            app.handle_key(key)
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("They lft.", screen.text)
        app.handle_key("ENTER")

        self.assertEqual(app.view, "info")
        self.assertEqual(app.pending["s3"]["text"], "They left.", "the book's text is kept")
        self.assertEqual(app.pending["s3"]["spoken_text"], "They lft.")
        row = app.passage_rows()[2]
        self.assertEqual((row["text"], row["corrected"]), ("They lft.", True))
        details = [text for _, text in app.detail_rows()]
        self.assertIn("Passage (corrected): They lft.", details)
        self.assertIn("Book's text: They left.", details)
        app.handle_key("ESC")
        screen = FakeScreen()
        app.draw(screen)
        self.assertIn("✎ They lft.", screen.text)

        app.handle_key("S")
        self.assertTrue(revision.calls[0]["person_text"])
        self.assertEqual(revision.calls[0]["revisions"][app.directory]["segments"][2]["spoken_text"], "They lft.")
        self.assertIn("render again", app.notice)

        # Emptied (Ctrl+U), the passage reads the book's words again.
        app.handle_key("x")
        app.handle_key("\x15")
        app.handle_key("ENTER")
        self.assertNotIn("speech_normalization", app.pending["s3"])
        self.assertFalse(app.passage_rows()[2]["corrected"])

    def test_text_the_passage_cannot_say_keeps_the_editor_open_with_the_reason(self):
        app, _, _ = self.app()
        app.handle_key("ENTER")
        app.handle_key("DOWN")
        app.handle_key("DOWN")
        app.handle_key("ENTER")
        app.handle_key("x")
        for key in ("HOME", *"[", "END", *"]"):
            app.handle_key(key)
        self.assertEqual(app.text_buffer, "[They left.]")
        app.handle_key("ENTER")
        self.assertEqual(app.view, "text")
        self.assertIn("brackets", app.notice)
        self.assertEqual(app.pending, {})

    def test_save_publishes_revised_document_and_clears_pending_edits(self):
        app, revision, related_calls = self.app()
        original_hash = hashlib.sha256((app.directory / "manifest.json").read_bytes()).hexdigest()
        self.open_second_passage(app)
        app.handle_key("r")

        app.handle_key("S")

        self.assertEqual(related_calls, [[app.directory]])
        self.assertEqual(len(revision.calls), 1)
        call = revision.calls[0]
        self.assertEqual(call["directories"], [app.directory])
        self.assertEqual(call["expected_manifest_hashes"], {str(app.directory): original_hash})
        self.assertEqual(call["scope"], "attribution")
        self.assertTrue(call["revisions"][app.directory]["segments"][1]["attribution"]["review_required"])
        self.assertEqual(app.pending, {})
        self.assertTrue(app.document["segments"][1]["attribution"]["review_required"])
        self.assertEqual(app.notice, "Saved revision")
        self.assertIn("Updated fixture revision", app.progress)

    def test_second_save_uses_refreshed_manifest_hash(self):
        app, revision, _ = self.app(rewrite_manifest=True)
        self.open_second_passage(app)
        app.handle_key("r")
        app.handle_key("S")
        refreshed = hashlib.sha256((app.directory / "manifest.json").read_bytes()).hexdigest()
        app.handle_key("r")

        app.handle_key("S")

        self.assertEqual(len(revision.calls), 2)
        first = revision.calls[0]["expected_manifest_hashes"][str(app.directory)]
        second = revision.calls[1]["expected_manifest_hashes"][str(app.directory)]
        self.assertNotEqual(first, second)
        self.assertEqual(second, refreshed)

    def test_save_error_keeps_pending_edits_and_shows_the_message(self):
        app, revision, _ = self.app(error=ValueError("revision rejected"))
        self.open_second_passage(app)
        app.handle_key("r")

        app.handle_key("S")

        self.assertIn("s2", app.pending)
        self.assertFalse(app.document["segments"][1]["attribution"]["review_required"])
        self.assertIn("Save failed: revision rejected", app.notice)
        self.assertEqual(len(revision.calls), 1)

    def test_quit_with_unsaved_changes_warns_before_discarding(self):
        app, _, _ = self.app()
        self.open_second_passage(app)
        app.handle_key("r")

        app.handle_key("q")
        screen = FakeScreen()
        app.draw(screen)

        self.assertEqual(app.view, "confirm_quit")
        self.assertTrue(app.running)
        self.assertIn("Unsaved changes", screen.text)
        app.handle_key("n")
        self.assertFalse(app.running)

    def test_injected_screen_runs_the_real_loader_without_a_tty(self):
        directory, _ = publish_book(self.root)
        screen = FakeScreen(["q"])

        app = run_review(directory, screen=screen)

        self.assertFalse(app.running)
        self.assertIn("Chapter One", screen.text)

    def test_cli_dispatches_review_ui_with_the_resolved_directory(self):
        config_path = self.root / "config.toml"
        with (patch("epub_tts_narrator.review_tui.run_review") as review,
              patch("epub_tts_narrator.cli.load_config", return_value={"casting": {"player": ["fixture-player"]}}) as config):
            status = main(["review-ui", str(self.root / "book"), "--config", str(config_path)])

        self.assertEqual(status, 0)
        config.assert_called_once_with(config_path)
        review.assert_called_once_with((self.root / "book").resolve(), player_command=["fixture-player"])

    def test_non_tty_cli_returns_the_interactive_terminal_error_before_loading(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (patch.dict(os.environ, {"TERM": "xterm-256color"}),
              patch("sys.stdin") as stdin,
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            stdin.isatty.return_value = False
            status = main(["review-ui", str(self.root / "missing-book")])

        self.assertEqual(status, 1)
        self.assertIn("Error: review-ui requires an interactive terminal", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
