"""The full-screen review (Textual): the same ReviewApp decisions, driven headlessly through real keys."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from epub_tts_narrator.cli import main
from epub_tts_narrator.review_tui import ReviewApp
from tests.test_review_tui import (
    RevisionStub, TakeSelectionStub, add_failure_status, add_render_work, publish_book,
)


class PlayerStub:
    """``AudioPlayer``'s start/poll/stop; plays for ``polls`` polls."""

    def __init__(self, polls=2):
        self.started, self.stopped, self.polls, self._left = [], 0, polls, 0

    def start(self, path):
        self.started.append(str(path))
        self._left = self.polls

    def poll(self):
        self._left -= 1
        return self._left > 0

    def stop(self):
        self.stopped += 1
        self._left = 0


class ReviewTuiAppTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def make(self, *, rendered=False, two_chapters=False, empty_chapters=()):
        from epub_tts_narrator.review_tui_app import ReviewTuiApp
        directory, document = publish_book(self.root, two_chapters=two_chapters, empty_chapters=empty_chapters)
        self.revision = RevisionStub(directory)
        self.player = PlayerStub()
        options = {}
        if rendered:
            self.fixture = add_render_work(directory)
            self.takes = TakeSelectionStub(self.fixture)
            options = {"list_takes": self.takes.list, "select_take": self.takes.select,
                       "render_config": {"render": {"max_chunk_chars": 40}}}
        self.controller = ReviewApp(directory, document, revise_directories=self.revision,
                                    related_directories=lambda directories: [directory], player=self.player,
                                    **options)
        self.app = ReviewTuiApp(self.controller)
        return self.app

    async def wait_for(self, pilot, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("Timed out waiting for the review screen")
            await pilot.pause(0.05)

    def logged(self):
        return "\n".join(text for _, _, text in self.app.messages)

    async def open_mara(self, pilot):
        """Chapter One → its passages → the second passage (Mara's line)."""
        await pilot.press("enter", "down")
        await pilot.pause()
        self.assertEqual(self.controller.info_segment_id, "s2")

    async def test_chapters_passages_and_metadata_show_with_original_numbers_and_colors(self):
        app = self.make(two_chapters=True, empty_chapters=((0, "Cover"),))
        add_failure_status(app.controller.directory, 3, segment_ids=["s4"])
        async with app.run_test(size=(150, 45)) as pilot:
            chapters = app.query_one("#chapters")
            # The empty cover is hidden, yet the chapters keep their book numbers.
            self.assertEqual(app._chapter_keys, ["1", "2"])
            self.assertEqual(str(chapters.get_row_at(1)[0]), "3")
            self.assertIn("FAILED", str(chapters.get_row_at(1)[3]))
            await self.open_mara(pilot)
            passages = app.query_one("#passages")
            speaker = passages.get_row_at(1)[1]
            narrator = passages.get_row_at(0)[1]
            self.assertEqual(speaker.plain, "Mara")
            self.assertNotEqual(speaker.spans[0].style, narrator.spans[0].style)
            detail = str(app.query_one("#detail").render())
            self.assertIn("Speaker(s): Mara", detail)
            self.assertIn("Role IDs: mara", detail)
            # F goes to the failed passage of the failed chapter.
            await pilot.press("escape", "down", "F")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s4")
            self.assertIn("FAILED", passages.get_row_at(0)[0].plain)

    async def test_slash_searches_the_chapter_and_n_N_jump_between_highlighted_matches(self):
        from epub_tts_narrator.review_tui_app import MATCH_STYLE
        from epub_tts_narrator.tui_widgets import TextEditScreen
        app = self.make(two_chapters=True)
        async with app.run_test(size=(150, 45)) as pilot:
            # From the chapter list, / searches the highlighted chapter from its top.
            await pilot.press("slash")
            await pilot.pause()
            self.assertIsInstance(app.screen, TextEditScreen)
            await pilot.press("e", "enter")
            await pilot.pause()
            passages = app.query_one("#passages")
            self.assertIs(app.focused, passages)
            self.assertEqual(self.controller.info_segment_id, "s2")
            self.assertEqual(passages.row_count, 3)  # Every passage stays listed.
            self.assertIn("“e”: match 1 of 2", self.logged())
            self.assertIn("search “e”", app.sub_title)
            hello = passages.get_row_at(1)[2]
            self.assertEqual([(span.start, span.end, str(span.style)) for span in hello.spans],
                             [(2, 3, MATCH_STYLE)])
            self.assertEqual(passages.get_row_at(0)[2].spans, [])
            await pilot.press("n")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s3")
            await pilot.press("n")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s2")
            self.assertIn("(wrapped to the top)", self.logged())
            await pilot.press("N")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s3")
            detail = app.query_one("#detail").render()
            passage = detail.plain.index("Passage: They left.") + len("Passage: ")
            marked = {(span.start - passage, span.end - passage) for span in detail.spans}
            self.assertLessEqual({(2, 3), (6, 7)}, marked)  # The detail highlights both e's of "They left."
            # Not found leaves the cursor; c (not n) renames the chapter now.
            await pilot.press("slash", *"zzz", "enter")
            await pilot.pause()
            self.assertEqual(self.controller.info_segment_id, "s3")
            self.assertIn("Not found: “zzz”", self.logged())
            await pilot.press("c")
            await pilot.pause()
            self.assertIsInstance(app.screen, TextEditScreen)
            self.assertIn("title", str(app.screen.title_text))

    async def test_w_lists_one_voices_lines_across_chapters_and_shows_a_voice_without_any(self):
        app = self.make(two_chapters=True)
        cast = app.controller.document["cast"]
        mara = next(row["voice_id"] for row in cast["characters"] if row["name"] == "Mara")
        spoken = {segment["id"] for segment in app.controller.document["segments"] if segment.get("voice_id") == mara}
        async with app.run_test(size=(150, 45)) as pilot:
            await pilot.press("w")
            await pilot.pause()
            await pilot.press(*"mara", "enter")
            await pilot.pause()
            self.assertEqual(app.controller.voice_filter, mara)
            listed = set()
            for key in app._chapter_keys:
                app.controller.focus(chapter_index=int(key))
                listed |= {row["segment_id"] for row in app.controller.passage_rows()}
            self.assertEqual(listed, spoken)
            self.assertIn("only Mara's lines", app.sub_title)
            self.assertIn(f"Showing Mara's {len(spoken)} line(s)", self.logged())
            # Escape keeps the filter; "All passages" lists everything again.
            await pilot.press("w", "escape")
            await pilot.pause()
            self.assertEqual(app.controller.voice_filter, mara)
            await pilot.press("w", "enter")
            await pilot.pause()
            self.assertIsNone(app.controller.voice_filter)
        # A voice with no lines says so instead of listing nothing silently.
        silent = {"id": "voice_silent", "description": "Unused.", "traits": []}
        app.controller.document["cast"]["voices"].append(silent)
        self.assertIn(("voice_silent", "voice_silent", 0), app.controller.voice_choices())
        app.controller.set_voice_filter("voice_silent")
        self.assertEqual(app.controller.chapter_rows(), [])
        self.assertIn("has no lines in this book", app.controller.notice)

    async def test_speaker_direction_and_review_edits_stay_pending_until_saved(self):
        from epub_tts_narrator.speaker_tui import SpeakerScreen
        from epub_tts_narrator.tui_widgets import TextEditScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("e")
            # The same speaker screen resolve-speakers and verify-attribution use.
            self.assertIsInstance(app.screen, SpeakerScreen)
            self.assertEqual(app.screen.view["segment_id"], "s2")
            app.screen.dismiss({"action": "assign", "roles": ["narrator"]})
            await pilot.pause()
            self.assertEqual(self.controller.pending["s2"]["role_id"], "narrator")
            self.assertEqual(self.controller.pending["s2"]["attribution"]["basis"], "user")

            await pilot.press("d")
            self.assertIsInstance(app.screen, TextEditScreen)
            await pilot.press(*"x" * 241, "enter")
            self.assertIsInstance(app.screen, TextEditScreen)  # Too long: the limit is shown and it stays open.
            self.assertIn("240", str(app.screen.query_one("#error").render()))
            await pilot.press("ctrl+a", "ctrl+k", *"Quietly", "enter")
            await pilot.pause()
            self.assertEqual(self.controller.pending["s2"]["delivery"]["direction"], "Quietly")

            await pilot.press("r")
            self.assertTrue(self.controller.pending["s2"]["attribution"]["review_required"])
            self.assertIn("1 unsaved", app.sub_title)

            await pilot.press("S")
            await self.wait_for(pilot, lambda: not self.controller.pending)
            call = self.revision.calls[0]
            self.assertEqual(call["scope"], "attribution")
            self.assertEqual(set(call["expected_manifest_hashes"]), {str(self.controller.directory)})
            self.assertEqual(call["revisions"][self.controller.directory]["segments"][1]["delivery"]["direction"],
                             "Quietly")
            self.assertIn("Saved revision", self.logged())

    async def test_x_corrects_the_text_read_aloud_and_the_detail_shows_the_books_words(self):
        from epub_tts_narrator.tui_widgets import TextEditScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("x")
            self.assertIsInstance(app.screen, TextEditScreen)
            self.assertEqual(app.screen.text(), "“Hello.”")
            # Curly quotes are no keys a pilot can press: put the edited words in the editor, then save.
            app.screen.query_one("#editor").load_text("“Helo.”")
            await pilot.press("ctrl+s")
            await pilot.pause()
            self.assertEqual(self.controller.pending["s2"]["spoken_text"], "“Helo.”")
            detail = app.query_one("#detail").render().plain
            self.assertIn("Passage (corrected): “Helo.”", detail)
            self.assertIn("Book's text: “Hello.”", detail)
            table = app.query_one("#passages")
            self.assertIn("✎", table.get_row_at(1)[0].plain)

            await pilot.press("S")
            await self.wait_for(pilot, lambda: not self.controller.pending)
            self.assertTrue(self.revision.calls[0]["person_text"])
            self.assertIn("render again", self.logged())

    async def test_a_and_v_set_a_spoken_lines_space_and_overlap_through_one_choice_menu(self):
        from epub_tts_narrator.tui_widgets import ChoiceScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("a")
            self.assertIsInstance(app.screen, ChoiceScreen)
            app.screen.dismiss("hall")
            await pilot.pause()
            self.assertEqual(self.controller.pending["s2"]["voice_space"],
                             {"space": "hall", "basis": "user", "evidence": []})
            self.assertIn("Heard in: hall (your choice)", app.query_one("#detail").render().plain)
            await pilot.press("v")
            self.assertIsInstance(app.screen, ChoiceScreen)
            app.screen.dismiss("interrupt")
            await pilot.pause()
            self.assertEqual(self.controller.pending["s2"]["overlap"]["mode"], "interrupt")

    async def test_u_keeps_only_the_performance_controls_a_person_leaves_marked(self):
        from epub_tts_narrator.performance_plan import text_sha256, validate_performance
        from epub_tts_narrator.tui_widgets import MultiChoiceScreen
        app = self.make()
        line = next(row for row in self.controller.document["segments"] if row["id"] == "s2")
        text = line["text"]
        word = next(part.strip("“”,.!?") for part in text.split() if part.strip("“”,.!?").isalpha())
        start = text.index(word)
        line["performance_controls"] = validate_performance(
            {"version": 1, "text_sha256": text_sha256(text), "controls": [
                {"kind": "delivery", "start": start, "end": start + len(word), "text": word, "tag": "emphasis"},
                {"kind": "pause", "offset": start + len(word), "duration_ms": 400}]}, text)
        line["spoken_text"] = text
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("u")
            self.assertIsInstance(app.screen, MultiChoiceScreen)
            self.assertEqual(app.screen.marked, [0, 1], "every control starts kept")
            app.screen.dismiss([1])
            await pilot.pause()
            pending = self.controller.pending["s2"]
            self.assertEqual([row["kind"] for row in pending["performance_controls"]["controls"]], ["pause"])
            self.assertEqual(pending["person_choices"], ["performance_controls"])
            self.assertIn("Performance controls: 1 (pause=1) (your choice)", app.query_one("#detail").render().plain)

    async def test_speakers_said_together_reach_the_shared_edit(self):
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("e")
            app.screen.dismiss({"action": "assign", "roles": ["mara", "narrator"]})
            await pilot.pause()
        # The group reached the shared edit, which keeps narration out of simultaneous speech.
        self.assertEqual(self.controller.pending, {})
        self.assertIn("Simultaneous speech requires dialogue roles", self.logged())

    async def test_a_new_character_is_staged_then_added_through_speaker_decisions(self):
        from epub_tts_narrator.speaker_tui import NewVoiceScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("e", "n")
            self.assertIsInstance(app.screen, NewVoiceScreen)
            app.screen.dismiss({"action": "new", "name": "Oren", "description": "A gruff older man"})
            await pilot.pause()
            self.assertEqual(self.controller.new_characters, {"s2": {"name": "Oren",
                                                                     "description": "A gruff older man"}})
            self.assertIn("Oren (new)", app.query_one("#passages").get_row_at(1)[1].plain)
            self.assertIn("1 unsaved", app.sub_title)
            # A second passage may reuse the staged character, offered on the screen like any voice.
            await pilot.press("up")
            await pilot.press("e")
            self.assertIn("new:Oren", [role["role_id"] for role in app.screen.view["roles"]])
            # The staged character has the same colour in the passage list and on the speaker screen.
            listed = app.query_one("#passages").get_row_at(1)[1]
            self.assertIn(app.screen.voice_styles["new:Oren"], str(listed.spans[0].style))
            app.screen.dismiss({"action": "assign", "roles": ["new:Oren"]})
            await pilot.pause()
            self.assertEqual(self.controller.new_names(), ["Oren"])
            await pilot.press("S")
            await self.wait_for(pilot, lambda: not self.controller.new_characters)
        scopes = [call["scope"] for call in self.revision.calls]
        self.assertEqual(scopes, ["attribution", "speaker-decisions"])
        added = self.revision.calls[1]["revisions"][self.controller.directory]
        self.assertIn("Oren", [row["name"] for row in added["cast"]["characters"]])
        self.assertEqual(self.revision.calls[1]["speaker_decision_inputs"],
                         {self.controller.directory: self.revision.calls[0]["revisions"][self.controller.directory]})

    async def test_quitting_with_unsaved_edits_asks_and_can_discard(self):
        from epub_tts_narrator.tui_widgets import ChoiceScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("r", "q")
            self.assertIsInstance(app.screen, ChoiceScreen)
            await pilot.press("escape")
            self.assertTrue(app.is_running)
            await pilot.press("q", "down", "enter")
            await self.wait_for(pilot, lambda: not app.is_running)
        self.assertEqual(self.revision.calls, [])

    async def test_ignoring_a_chapter_saves_at_once_and_hidden_chapters_can_be_restored(self):
        app = self.make(two_chapters=True)
        async with app.run_test(size=(150, 45)) as pilot:
            await pilot.press("down", "I", "y")
            await pilot.pause()
            self.assertEqual(self.controller.ignored_chapters, frozenset({1}))
            self.assertEqual(app._chapter_keys, ["0"])
            sidecar = json.loads((self.controller.directory / "chapter-ignores.json").read_text())
            self.assertEqual(len(sidecar["ignored"]), 1)
            await pilot.press("H")
            await pilot.pause()
            self.assertEqual(app._chapter_keys, ["0", "1"])
            self.assertIn("IGNORED", str(app.query_one("#chapters").get_row_at(1)[3]))
            await pilot.press("down", "I", "y")
            await pilot.pause()
            self.assertEqual(self.controller.ignored_chapters, frozenset())

    async def test_play_uses_the_accepted_take_and_space_stops_it(self):
        app = self.make(rendered=True)
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("p")
            await self.wait_for(pilot, lambda: self.player.started)
            self.assertTrue(self.player.started[-1].endswith("attempt-002.wav"))
            await self.wait_for(pilot, lambda: app.playback.playing is None)
            self.assertIn("Playback finished", self.logged())
            self.player.polls = 1000
            await pilot.press("p")
            await self.wait_for(pilot, lambda: len(self.player.started) == 2)
            await pilot.press("space")
            self.assertIsNone(app.playback.playing)
            await self.wait_for(pilot, lambda: self.player.stopped)
            self.assertIn("Playback stopped", self.logged())

    async def test_a_slow_playback_start_never_freezes_the_screen(self):
        # Given a player whose start takes a while (a 2x copy made with FFmpeg by a player without a rate option).
        import threading
        app = self.make(rendered=True)
        release = threading.Event()
        self.addCleanup(release.set)
        started = self.player.start

        def slow_start(path):
            release.wait(5)
            started(path)
        self.player.start = slow_start
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            # When the person plays the passage, the screen still answers keys while the take is prepared.
            begun = time.monotonic()
            await pilot.press("p", "question_mark")
            self.assertLess(time.monotonic() - begun, 2)
            from epub_tts_narrator.tui_widgets import KeysScreen
            self.assertIsInstance(app.screen, KeysScreen)
            self.assertEqual(self.player.started, [])
            release.set()
            await self.wait_for(pilot, lambda: self.player.started)

    async def test_o_opens_what_drama3_was_given_for_the_passage(self):
        from epub_tts_narrator.tui_widgets import DetailScreen
        app = self.make(rendered=True)
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("o")
            await self.wait_for(pilot, lambda: isinstance(app.screen, DetailScreen))
            self.assertIn("Sent to Drama 3", app.screen.title_text)
            # The fixture's takes record no generation of their own, so each chunk says so rather than guessing.
            self.assertIn("not one Drama 3 generation", app.screen.text)
            await pilot.press("escape")
            await self.wait_for(pilot, lambda: not isinstance(app.screen, DetailScreen))

    async def test_greater_than_switches_playback_speed_and_restarts_the_take_playing(self):
        from epub_tts_narrator.renderer.playback_speed import PlaybackSpeed
        app = self.make(rendered=True)
        self.player.speed, restarts = PlaybackSpeed(), []
        self.player.restart = lambda: restarts.append(self.player.speed.label)
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            self.assertIn("> speed (1x)", app.sub_title)
            self.player.polls = 1000
            await pilot.press("p")
            await self.wait_for(pilot, lambda: self.player.started)
            await pilot.press("greater_than_sign")
            await self.wait_for(pilot, lambda: restarts)
            self.assertEqual(restarts, ["2x"])  # The take playing starts again at 2x.
            self.assertIn("> speed (2x)", app.sub_title)
            self.assertIn("Playback speed is now 2x", self.logged())
            self.assertIsNotNone(app.playback.playing)
            await pilot.press("question_mark")
            self.assertIn("Speed", " ".join(description for _, description in app.screen.rows))

    async def test_takes_open_the_shared_take_dialog_and_using_one_archives_the_checkpoint(self):
        from epub_tts_narrator.run_shell_screens import TakesScreen
        app = self.make(rendered=True)
        async with app.run_test(size=(150, 45)) as pilot:
            await self.open_mara(pilot)
            await pilot.press("t")
            self.assertIsInstance(app.screen, TakesScreen)
            table = app.screen.query_one("#takes-table")
            self.assertEqual(table.row_count, 2)
            await pilot.press("u")  # Take 1 (rejected) → confirm the use.
            await pilot.press("enter")
            await self.wait_for(pilot, lambda: self.takes.select_calls)
            await self.wait_for(pilot, lambda: "Accepted take 1" in self.logged())
        from epub_tts_narrator.review_tui import TAKE_NOTE
        self.assertEqual(self.takes.select_calls[0][2:], (1, TAKE_NOTE))
        self.assertFalse(self.fixture["checkpoint"].exists())
        self.assertIn("--chapters 1 --chapters-only", self.logged())
        feedback = json.loads((self.fixture["work"] / "take-feedback.json").read_text())
        self.assertEqual([entry["verdict"] for entry in feedback["takes"].values()], ["good"])

    async def test_using_a_take_and_teaching_the_recognizer_reaches_the_shared_take_review(self):
        from epub_tts_narrator.renderer.take_review import TakeReview
        from epub_tts_narrator.run_shell_screens import TakesScreen
        app = self.make(rendered=True)
        calls = []
        original = TakeReview.accept

        def accept(review, attempt, *, learn=False):
            calls.append((attempt, learn))
            return original(review, attempt, learn=learn)
        with patch.object(TakeReview, "accept", accept):
            async with app.run_test(size=(150, 45)) as pilot:
                await self.open_mara(pilot)
                await pilot.press("t")
                self.assertIsInstance(app.screen, TakesScreen)
                # The dialog's "Use it, and teach the recognizer…" answer.
                app.screen.dismiss({"attempt": 1, "learn": True})
                await self.wait_for(pilot, lambda: "Accepted take 1" in self.logged())
        self.assertEqual(calls, [(1, True)])

    async def test_keys_dialog_lists_every_key(self):
        from epub_tts_narrator.tui_widgets import KeysScreen
        app = self.make()
        async with app.run_test(size=(150, 45)) as pilot:
            await pilot.press("question_mark")
            self.assertIsInstance(app.screen, KeysScreen)
            keys = " ".join(keys for keys, _ in app.screen.rows)
            for key in ("S", "e", "d", "r", "p", "t", "F", "I", "H"):
                self.assertIn(key, keys)


    async def test_quitting_during_a_save_waits_in_a_dialog_that_can_quit_now(self):
        import threading
        from epub_tts_narrator.tui_widgets import QuitWaitScreen
        root = self.root
        for key, forced in (("none", None), ("Q", 130)):
            self.root = root / key  # each pass publishes its own book
            self.root.mkdir()
            app = self.make()
            app.exit_process = []
            app.exit_process = app.exit_process.append
            release = threading.Event()
            self.addCleanup(release.set)
            async with app.run_test(size=(150, 45)) as pilot:
                app.run_worker(lambda: release.wait(10), thread=True, group="save")  # a save still writing
                await pilot.pause(0.2)
                await pilot.press("q")
                await self.wait_for(pilot, lambda: isinstance(app.screen, QuitWaitScreen))
                self.assertIn("Saving your edits", app.screen.describe())
                if key == "none":
                    release.set()
                else:
                    await pilot.press(key)
                await self.wait_for(pilot, lambda: not app.is_running)
            release.set()
            self.assertEqual(app.forced_exit, forced)


class ReviewUiCliTests(unittest.TestCase):
    def test_a_terminal_opens_the_full_screen_review_and_plain_keeps_curses(self):
        book = Path("/books/fixture")
        with (patch("epub_tts_narrator.cli.load_config", return_value={"casting": {"player": ["fixture-player"]}}),
              patch("epub_tts_narrator.tui_support.wants_tui", return_value=True),
              patch("epub_tts_narrator.review_tui_app.run_review_tui") as full,
              patch("epub_tts_narrator.review_tui.run_review") as curses):
            self.assertEqual(main(["review-ui", str(book)]), 0)
        full.assert_called_once_with(book.resolve(), player_command=["fixture-player"])
        curses.assert_not_called()
        with (patch("epub_tts_narrator.cli.load_config", return_value={}),
              patch("epub_tts_narrator.review_tui_app.run_review_tui") as full,
              patch("epub_tts_narrator.review_tui.run_review") as curses):
            self.assertEqual(main(["review-ui", str(book), "--plain"]), 0)
        full.assert_not_called()
        curses.assert_called_once_with(book.resolve(), player_command=["/usr/bin/afplay"])


if __name__ == "__main__":
    unittest.main()
