"""The full-screen casting UI, driven headlessly with Textual's test pilot (no terminal, no models)."""

import asyncio
import unittest
from unittest.mock import patch

from textual.widgets import DataTable, Input, TextArea

from epub_tts_narrator.renderer.cast_tui import CastApp
from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen, TextEditScreen, UnsavedChangesScreen
from cast_tui_fixtures import FakePlayer, FakeSession


class CastAppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = FakeSession()
        self.player = FakePlayer()
        self.controller = CastController(self.session, self.player, describe_error=str)
        self.addCleanup(self.controller.close)
        self.app = CastApp(self.controller, title="Fixture Book", startup=False)

    async def asyncSetUp(self):
        # Debug-mode event loops report every slow screen redraw; that is noise here.
        asyncio.get_running_loop().slow_callback_duration = 10

    async def settle(self, pilot):
        self.controller.jobs.wait_idle(5)
        await pilot.pause()
        await pilot.pause()

    def voice_keys(self):
        table = self.app.query_one("#voices", DataTable)
        return [table.coordinate_to_cell_key((index, 0)).row_key.value for index in range(table.row_count)]

    async def select(self, pilot, voice_id):
        table = self.app.query_one("#voices", DataTable)
        table.focus()
        table.move_cursor(row=self.voice_keys().index(voice_id))
        await pilot.pause()

    async def test_the_cast_list_shows_every_voice_with_its_status_and_detail(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            self.assertEqual(self.voice_keys(), ["v-ava", "v-ben", "v-cole", "v-dee", "v-eli", "v-fay", "v-ava-old"])
            self.assertIn("4/7 ready", self.app.sub_title)
            await self.select(pilot, "v-ava")
            detail = str(self.app.query_one("#detail").render())
            self.assertIn("A calm voice for Ava.", detail)
            self.assertEqual(self.app.query_one("#takes", DataTable).row_count, 2)

    async def test_many_changes_read_the_cast_again_one_at_a_time_and_end_with_the_newest(self):
        import threading
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.settle(pilot)
            refresh, gate = self.controller.refresh, threading.Event()
            self.addCleanup(gate.set)
            reading, most, readings = [0], [0], [0]

            def slow():
                reading[0] += 1
                readings[0] += 1
                most[0] = max(most[0], reading[0])
                gate.wait(5)
                refresh()
                reading[0] -= 1
            self.controller.refresh = slow
            for _ in range(20):
                self.app._schedule_reload()
            await pilot.pause()
            self.session._rows[1]["label"] = "Benjamin"
            gate.set()
            await self.app.workers.wait_for_complete()
            await self.settle(pilot)
            await self.app.workers.wait_for_complete()
            self.assertEqual((most[0], readings[0]), (1, 2))
            self.assertEqual(self.controller.row("v-ben")["label"], "Benjamin")

    async def test_the_log_keeps_going_once_its_kept_messages_are_full(self):
        from epub_tts_narrator.tui_widgets import MessageLog
        async with self.app.run_test(size=(160, 45)) as pilot:
            log = self.app.query_one("#log", MessageLog)
            for number in range(self.controller.messages.maxlen + 20):
                self.controller.messages.append((0.0, "info", f"message {number}"))
            self.app.render_all()
            await pilot.pause()
            self.controller.log("Failed: the newest message", "error")
            self.app.render_all()
            await pilot.pause()
            self.app.render_all()
            await pilot.pause()
            written = [line.text for line in log.lines]
            self.assertEqual(sum("the newest message" in line for line in written), 1)
            self.assertIn("the newest message", written[-1])

    async def test_a_failed_generation_says_why_in_the_list_the_details_the_jobs_and_the_log(self):
        from epub_tts_narrator.tui_widgets import MessageLog
        reason = "HTTP 402: Your prepayment credits are depleted."
        self.session.fail["regenerate"] = RuntimeError(
            "Speech verification failed after 3 attempts. Inspect /work/abc\nLast error: " + reason)
        async with self.app.run_test(size=(200, 45)) as pilot:
            self.controller.regenerate(self.controller.row("v-ben"), "local")
            await self.settle(pilot)
            self.app.render_all()
            await self.select(pilot, "v-ben")
            row = [str(cell) for cell in self.app.query_one("#voices", DataTable).get_row("v-ben")]
            self.assertIn("failed", row)
            self.assertTrue(any(reason in cell for cell in row), row)
            self.assertIn("Status: failed — " + reason, str(self.app.query_one("#detail").render()))
            jobs = self.app.query_one("#jobs", DataTable)
            self.assertEqual(str(jobs.get_row_at(jobs.row_count - 1)[3]), reason)
            text = " ".join(line.text for line in self.app.query_one("#log", MessageLog).lines)
            self.assertIn(reason, " ".join(text.split()))

    async def test_l_lists_the_voices_lines_and_how_each_is_heard(self):
        from epub_tts_narrator.tui_widgets import DetailScreen
        self.session.bundle = {
            "cast": {"voices": [{"id": "v-ava"}], "characters": []},
            "source": {"blocks": [{"id": "b1", "text": "“Over here,” Ava called."}]},
            "chapters": [{"entry": {"title": "Chapter One"}, "rows": [
                {"id": "s1", "block_id": "b1", "text": "“Over here,”", "kind": "dialogue", "voice_id": "v-ava",
                 "role_id": "ava"}]}]}
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("L")
            await pilot.pause()
            screen = self.app.screen
            self.assertIsInstance(screen, DetailScreen)
            self.assertIn("1 line in 1 chapter", screen.text)
            self.assertIn("“Over here,” Ava called.", screen.text)

    async def test_a_model_request_shows_the_busy_banner_the_accent_plan_uses(self):
        import threading
        from epub_tts_narrator.renderer.cast_tui_model import ASK_LANE, SAVE_LANE
        from epub_tts_narrator.tui_widgets import BusyBanner
        release = threading.Event()
        self.addCleanup(release.set)
        async with self.app.run_test(size=(160, 45)) as pilot:
            banner = self.app.query_one("#busy", BusyBanner)
            self.controller.jobs.submit("Save a note", lambda: release.wait(5), lane=SAVE_LANE)
            await pilot.pause(0.6)
            self.assertFalse(banner.has_class("running"), "only model requests show it")
            self.controller.jobs.submit("Revise 2 descriptions", lambda: release.wait(5), lane=ASK_LANE)
            for _ in range(40):
                if banner.has_class("running"):
                    break
                await pilot.pause(0.1)
            self.assertIn("Asking the model: Revise 2 descriptions", str(banner.render()))
            release.set()
            for _ in range(40):
                if not banner.has_class("running"):
                    break
                await pilot.pause(0.1)
            self.assertFalse(banner.has_class("running"))

    async def test_h_lists_every_voice_of_the_series_and_an_earlier_books_one_is_only_listened_to(self):
        from cast_tui_fixtures import take, voice_row
        unused = dict(voice_row("v-gil", "Gil", selected=take("c-gil", selected=True)), unused=True)
        earlier = dict(voice_row("v-hal", "Hal", selected=take("c-hal", selected=True, inherited=True)),
                       unused=True, earlier_book="Book 1", accent_book="Book 1")
        self.session.unused_rows = lambda: [dict(unused), dict(earlier)]
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.settle(pilot)
            self.assertNotIn("v-hal", self.voice_keys())
            await pilot.press("H")
            await self.settle(pilot)
            self.assertEqual(self.voice_keys()[-2:], ["v-gil", "v-hal"])
            self.assertIn("4/7 ready", self.app.sub_title, "the extra voices are not counted")
            self.assertIn("all voices of the series", self.app.sub_title)
            table = self.app.query_one("#voices", DataTable)
            self.assertIn("no line in this book", str(table.get_row("v-gil")[2]))
            self.assertIn("from Book 1, not in this book", str(table.get_row("v-hal")[2]))
            self.assertEqual(str(table.get_row("v-hal")[0]), "Hal", "the book is in the note, not the name")
            await self.select(pilot, "v-hal")
            self.assertIn("Recording from: Book 1: the character is not in this book",
                          str(self.app.query_one("#detail").render()))
            await pilot.press("e")
            await pilot.pause()
            self.assertNotIsInstance(self.app.screen, TextEditScreen, "an earlier book's voice is not edited here")
            await pilot.press("p")
            await self.settle(pilot)
            self.assertEqual(self.app.playback.key[0], "v-hal")
            await pilot.press("H")
            await self.settle(pilot)
            self.assertNotIn("v-gil", self.voice_keys())

    async def test_both_sides_of_a_shared_voice_are_marked_in_the_list(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.settle(pilot)
            table = self.app.query_one("#voices", DataTable)
            self.assertTrue(str(table.get_row("v-fay")[0]).endswith("⇄"))
            self.assertTrue(str(table.get_row("v-ava")[0]).endswith("⇄"))
            self.assertFalse(str(table.get_row("v-ben")[0]).endswith("⇄"))
            self.assertIn("uses Ava's voice", str(table.get_row("v-fay")[2]))

    async def test_playing_never_closes_the_screen_and_a_missing_voice_is_easy_to_spot(self):
        def broken(path):
            raise KeyError("reference_audio")  # any unexpected failure while starting playback
        self.player.start = broken
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.settle(pilot)
            self.assertIn("1 missing (f shows them)", self.app.sub_title)
            status = self.app.query_one("#voices", DataTable).get_row("v-ben")[1]
            self.assertIn("on yellow", str(status.style))
            for voice_id in ("v-ben", "v-ava"):  # no voice at all, then an accepted take
                await self.select(pilot, voice_id)
                await pilot.press("p")
                await pilot.pause(0.3)
                self.assertTrue(self.app.is_running)
            messages = [text for _, _, text in self.controller.messages]
            self.assertTrue(any("Ben has no voice yet: press g" in text for text in messages))
            self.assertTrue(any("KeyError" in text for text in messages))

    async def test_x_cancels_this_voices_queued_job(self):
        import threading
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.session.regenerate = lambda voice_id, voice_designer=None: gate.wait(5)
        async with self.app.run_test(size=(160, 45)) as pilot:
            await pilot.pause()
            self.controller.regenerate(self.controller.row("v-ben"), "local")
            queued = self.controller.regenerate(self.controller.row("v-cole"), "local")
            await self.select(pilot, "v-cole")
            await pilot.press("X")
            await pilot.pause()
            self.assertEqual(queued.state, "cancelled")
            gate.set()

    async def test_filter_and_status_keys_narrow_the_list(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await pilot.press("f")
            self.assertEqual(self.voice_keys(), ["v-ben"])
            await pilot.press("f", "f", "f", "f", "f", "f", "f")
            self.assertEqual(len(self.voice_keys()), 7)
            await pilot.press("slash", "c", "o", "l", "e")
            self.assertEqual(self.voice_keys(), ["v-cole"])
            self.assertIsInstance(self.app.focused, Input)

    async def test_editing_a_field_validates_inline_and_saves_through_the_session(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("e")
            screen = self.app.screen
            self.assertIsInstance(screen, TextEditScreen)
            screen.query_one(TextArea).text = ""
            await pilot.press("ctrl+s")
            self.assertIs(self.app.screen, screen)
            self.assertIn("Voice prompt", str(screen.query_one("#error").render()))
            screen.query_one(TextArea).text = "A bright alto with a quick, warm laugh."
            await pilot.press("ctrl+s")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, TextEditScreen)
            self.assertEqual(self.session.calls[-1],
                             ("update_prompt", ("v-ava",), {"prompt": "A bright alto with a quick, warm laugh."}))

    async def test_n_edits_a_persons_notes_and_offers_a_description_that_follows_them(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            await pilot.press("n")
            screen = self.app.screen
            self.assertIsInstance(screen, TextEditScreen)
            self.assertIn("names:", screen.query_one(TextArea).text)
            screen.query_one(TextArea).text = "names: <Zandramas>"
            await pilot.press("ctrl+s")
            self.assertIs(self.app.screen, screen)  # refused inline: brackets
            screen.query_one(TextArea).text = "names: Zandramas\ngender: female\norigin: Mallorea"
            await pilot.press("ctrl+s")
            await self.settle(pilot)
            self.assertIn(("save_notes", ("v-ben", {"names": ["Zandramas"], "gender": "female",
                                                    "origin": "Mallorea"}), {}), self.session.calls)
            self.assertIsInstance(self.app.screen, ConfirmScreen)  # revise the description to agree?
            await pilot.press("escape")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, ConfirmScreen)
            self.assertIn("Zandramas", str(self.app.query_one("#detail").render()))

    async def test_j_and_k_move_through_the_voices_and_J_merges(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            table = self.app.query_one("#voices", DataTable)
            table.focus()
            await pilot.press("j", "j", "k")
            await pilot.pause()
            self.assertEqual(table.cursor_row, 1)
            await pilot.press("G")
            await pilot.pause()
            self.assertEqual(table.cursor_row, len(self.voice_keys()) - 1)
            bindings = {binding.key: binding.action for binding in CastApp.BINDINGS}
            self.assertEqual(bindings["J"], "flow('merge')")
            self.assertEqual(bindings["g"], "flow('generate')")  # the cast's own g keeps generating

    async def test_b_generates_the_voices_you_choose_after_confirming(self):
        from epub_tts_narrator.tui_widgets import MultiChoiceScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await pilot.press("B")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            self.app.screen.dismiss("chosen")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, MultiChoiceScreen)
            self.app.screen.dismiss(["v-ben", "v-cole"])
            await pilot.pause()
            self.assertIsInstance(self.app.screen, ChoiceScreen)  # which designer
            self.app.screen.dismiss("local")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            self.assertEqual([call[0] for call in self.session.calls], [])  # nothing before confirming
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual([call for call in self.session.calls if call[0] == "regenerate"],
                             [("regenerate", ("v-ben",), {"voice_designer": "local"}),
                              ("regenerate", ("v-cole",), {"voice_designer": "local"})])

    async def test_w_opens_pronounce_for_one_of_the_characters_names(self):
        self.session._rows[0]["pronunciations"] = {"Ava": "engine default"}
        self.session.bundle = {"directory": "/books/one"}
        ran = []
        self.app.run_external = lambda argv: ran.append(argv) or 0
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            self.assertIn("Ava: engine default", str(self.app.query_one("#detail").render()))
            await pilot.press("w")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            self.app.screen.dismiss("Ava")
            await self.settle(pilot)
            self.assertEqual(ran[0][3:6], ["pronounce", "/books/one", "Ava"])
            self.assertIn("--voice-id", ran[0])

    async def test_escape_discards_an_edit(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("t")
            self.app.screen.query_one(TextArea).text = "Gravelly Scots accent"
            await pilot.press("escape")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [])

    async def test_generate_asks_for_a_designer_and_confirms_replacing_an_accepted_voice(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("g")
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            await pilot.press("enter")  # Gemini is first when it is the configured designer.
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [("regenerate", ("v-ava",), {"voice_designer": "gemini"})])

    async def test_a_missing_voice_generates_without_a_replacement_warning(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            await pilot.press("g", "down", "enter")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [("regenerate", ("v-ben",), {"voice_designer": "local"})])

    async def test_a_take_is_played_and_accepted_from_the_takes_table(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            takes = self.app.query_one("#takes", DataTable)
            takes.focus()
            takes.move_cursor(row=0)
            await pilot.press("enter")
            await self.settle(pilot)
            self.assertEqual(self.player.started, ["/voices/c-ava-1.wav"])
            await pilot.press("space")
            self.assertEqual(self.player.stopped, 1)
            await pilot.press("a")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [("accept", ("v-ava", "c-ava-1"), {})])

    async def test_a_take_that_failed_verification_can_be_heard_and_accepted_after_a_warning(self):
        from cast_tui_fixtures import failed_take
        from epub_tts_narrator.renderer.cast_tui_model import candidate_rows, voice_status
        row = next(row for row in self.session._rows if row["voice_id"] == "v-ben")
        row["rejected"] = [failed_take("r-ben-1")]
        self.assertEqual(voice_status(row)[0], "missing")
        self.assertIn("failed verification", voice_status(row)[1])
        self.assertEqual(candidate_rows(row)[0]["verified"], "no: text_mismatch")
        self.controller.refresh()
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            takes = self.app.query_one("#takes", DataTable)
            takes.focus()
            takes.move_cursor(row=0)
            await pilot.press("enter")
            await self.settle(pilot)
            self.assertEqual(self.player.started, ["/work/casting-candidates/r-ben-1/attempt-001.wav"])
            await pilot.press("space", "a")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            self.assertIn("there a town", self.app.screen.message)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [
                ("accept_rejected", ("v-ben", "/work/casting-candidates/r-ben-1/attempt-001.json"), {})])

    async def test_clip_count_sharing_and_unsharing(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            await pilot.press("c", "down", "down", "enter")
            await self.settle(pilot)
            await pilot.press("c", "enter")
            await self.settle(pilot)
            await pilot.press("d")
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            await pilot.press("A", "v", "a", "enter")
            await pilot.press("y")
            await self.settle(pilot)
            await self.select(pilot, "v-fay")
            await pilot.press("D")
            await self.settle(pilot)
            self.assertIn("uses Ava's voice", self.app.screen.message, "D says what it unties before doing it")
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [
                ("set_reference_clips", ("v-ben", 2), {}),
                ("set_reference_clips", ("v-ben", None), {}),
                ("share_voice", ("v-ben", "v-ava"), {}),
                ("stop_sharing", ("v-fay",), {}),
            ])

    async def test_f_makes_an_entry_another_books_character_after_a_confirmation(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            await pilot.press("F")
            await self.settle(pilot)
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            self.assertIn("Zandramas — Book Three  (same name)", str(self.app.screen.options))
            await pilot.press("enter")  # Zandramas from Book Three: one character
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            self.assertIn("Ben becomes Zandramas", str(self.app.screen.message))
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [("book_voice_options", ("v-ben",), {}),
                                                  ("join_plan", ("v-ben", "v-zan"), {}),
                                                  ("join", ("v-zan",), {})])
            self.assertTrue(self.app.controller.reopen, "the cast changed: the screen reopens on the saved book")

    async def test_f_copies_a_recording_when_the_voices_are_not_one_character(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            await pilot.press("F")
            await self.settle(pilot)
            await pilot.press("down", "enter")  # Overseer from Book Two
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls[-1], ("join", ("v-ove",), {}))
            self.assertFalse(self.app.controller.reopen)
            calls = len(self.session.calls)
            await self.select(pilot, "v-fay")
            await pilot.press("F")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, ChoiceScreen, "a shared voice stops sharing first")
            self.assertEqual(len(self.session.calls), calls)

    async def test_k_clones_a_voice_from_another_with_a_typed_direction_and_stops_it(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ben")
            await pilot.press("K")
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            # Only voices made on their own are offered: not the analysis's changed voice of Ava.
            self.assertNotIn("v-ava-old", str(self.app.screen.options))
            await pilot.press("A", "v", "a", "enter")
            self.assertIsInstance(self.app.screen, TextEditScreen)
            self.app.screen.query_one(TextArea).text = "older and rougher"
            await pilot.press("ctrl+s")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [("clone_voice", ("v-ben", "v-ava", "older and rougher"), {})])
            await pilot.press("K")
            await pilot.press("enter")  # the first choice now: stop cloning
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual(self.session.calls[-1], ("stop_cloning", ("v-ben",), {}))
            await self.select(pilot, "v-ava-old")
            await pilot.press("K")
            self.assertNotIsInstance(self.app.screen, ChoiceScreen, "the analysis's clone is edited with e")

    async def test_g_on_a_changed_voice_asks_how_to_make_it_and_then_for_that_ways_settings(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava-old")
            await pilot.press("g")
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            await pilot.press("enter")                     # Drama 3
            self.assertIsInstance(self.app.screen, TextEditScreen, "its direction")
            await pilot.press("ctrl+s")
            self.assertIsInstance(self.app.screen, TextEditScreen, "Drama 3 copies pitch from the recording")
            await pilot.press("escape")
            await self.settle(pilot)
            self.assertEqual(self.session.calls, [], "cancelling the pitch clones nothing")
            await pilot.press("g", "enter", "ctrl+s")
            self.app.screen.query_one(Input).value = "-20"
            await pilot.press("ctrl+s")
            self.assertIsInstance(self.app.screen, TextEditScreen, "a shift past an octave is refused in place")
            self.app.screen.query_one(Input).value = "-5"
            await pilot.press("ctrl+s")
            self.assertIsInstance(self.app.screen, ConfirmScreen, "it already has an accepted take")
            await pilot.press("y")
            await self.settle(pilot)
            # Saved by the clone's own job, just before it clones.
            self.assertEqual([call[0] for call in self.session.calls], ["update_prompt", "regenerate"])
            self.assertEqual(self.session.calls[0], ("update_prompt", ("v-ava-old",), {"pitch": -5}))

    async def test_g_opens_zonos3_minis_dials_and_enter_makes_the_clips(self):
        await self.tune((160, 45))

    async def test_minis_dials_fit_a_small_terminal(self):
        await self.tune((80, 24))

    @patch("epub_tts_narrator.renderer.cast_flows.not_installed", lambda name, settings: None)
    async def tune(self, size):
        from epub_tts_narrator.renderer.voice_tuning_tui import TuningScreen
        async with self.app.run_test(size=size) as pilot:
            await self.select(pilot, "v-ava-old")
            await pilot.press("g", "down", "enter")
            screen = self.app.screen
            self.assertIsInstance(screen, TuningScreen)
            await pilot.press("right", "right", "right", "right")          # age: 2 older
            self.assertIn("2 older", str(screen.query_one("#tuning-summary").render()))
            await pilot.press(*["down"] * (len(screen.draft.FIELDS) - 1))   # the last row scrolls into view
            rows = str(screen.query_one("#tuning-rows").render())
            self.assertIn("› Variation", rows)
            self.assertLessEqual(screen.query_one(".dialog").region.bottom, size[1])
            await pilot.press("right", "0", "up")                           # accent strength, no accent chosen
            await pilot.press("right")
            self.assertEqual(screen.draft.tuning["values"], {"age": 2})
            await pilot.press("escape")
            self.assertIsInstance(self.app.screen, UnsavedChangesScreen)
            await pilot.press("escape")
            self.assertIs(self.app.screen, screen, "still here to go on")
            await pilot.press("enter")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertEqual([call[0] for call in self.session.calls], ["update_prompt", "regenerate"])
            self.assertEqual(self.session.calls[0][2],
                             {"tuning": {"engine": "zonos3_mini", "values": {"age": 2}}})

    async def test_E_edits_a_voices_sound_listens_to_it_and_saves_it_without_new_takes(self):
        from epub_tts_narrator.renderer.voice_effects_tui import EffectsScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("E")
            self.assertIsInstance(self.app.screen, EffectsScreen)
            await pilot.press("down", "right")            # effect: digital
            await pilot.press("down", "down", "right")    # space: small room
            await pilot.press("p")
            for _ in range(40):
                if self.player.started:
                    break
                await pilot.pause(0.05)
            self.assertEqual(self.player.started, ["/previews/voice-effect-preview-v-ava.flac"],
                             "Listen plays one of its takes with the effect, nothing synthesized")
            await pilot.press("space")
            await pilot.press("d")
            for _ in range(40):
                if len(self.player.started) > 1:
                    break
                await pilot.pause(0.05)
            self.assertEqual([call[1] for call in self.session.calls if call[0] == "effect_preview"],
                             [("v-ava", {"effect": "digital", "space": "small_room"}), ("v-ava", None)],
                             "d plays the same take without the effects")
            await pilot.press("space")
            await pilot.press("escape")
            self.assertIsInstance(self.app.screen, UnsavedChangesScreen, "unsaved effects are asked about")
            await pilot.press("escape")                   # stay
            await pilot.press("enter")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, EffectsScreen)
            self.assertIn(("set_voice_sound", ("v-ava", {"effect": "digital", "space": "small_room"}), {}),
                          self.session.calls)
            self.assertFalse([call for call in self.session.calls if call[0] in {"shift_pitch", "regenerate"}])

    async def test_T_plays_each_clip_corrects_its_words_and_leaves_one_out(self):
        from epub_tts_narrator.renderer.sample_text_tui import SampleTextScreen
        from epub_tts_narrator.tui_widgets import TextEditScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("T")
            self.assertIsInstance(self.app.screen, SampleTextScreen)
            await pilot.press("down", "p")
            for _ in range(40):
                if self.player.started:
                    break
                await pilot.pause(0.05)
            self.assertEqual(self.player.started, ["/previews/v-ava-sample-clip-2.flac"], "p plays one clip alone")
            await pilot.press("space", "up", "e")
            self.assertIsInstance(self.app.screen, TextEditScreen)
            editor = self.app.screen.query_one("#editor")
            editor.text = "Lord Thedeim gave us the keys."
            await pilot.press("ctrl+s")
            self.assertIsInstance(self.app.screen, SampleTextScreen)
            await pilot.press("down", "x")              # clip 2 left out
            await pilot.press("ctrl+s")
            self.assertIsInstance(self.app.screen, ConfirmScreen, "every line of the voice is rendered again")
            await pilot.press("y")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, SampleTextScreen)
            self.assertIn(("correct_sample_text", ("v-ava", ["Lord Thedeim gave us the keys.", ""]),
                           {"expected_candidate_id": "accepted-take"}), self.session.calls)

    async def test_T_saves_words_that_were_never_recorded_without_a_change(self):
        from epub_tts_narrator.renderer.sample_text_tui import SampleTextScreen
        view = self.session.sample_clips("v-ava")
        self.session.sample_clips = lambda voice_id: dict(
            view, clips=[dict(clip, recorded=False) for clip in view["clips"]])
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("T")
            self.assertIsInstance(self.app.screen, SampleTextScreen)
            self.assertIn("no record of its words", str(self.app.screen.query_one("#clip-text").render()))
            await pilot.press("escape")
            self.assertNotIsInstance(self.app.screen, SampleTextScreen, "nothing typed, nothing to ask")
            await pilot.press("T", "ctrl+s")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertIn(("correct_sample_text", ("v-ava", [clip["text"] for clip in view["clips"]]),
                           {"expected_candidate_id": "accepted-take"}), self.session.calls)

    async def test_s_edits_every_clips_script_when_the_voice_is_made_from_several(self):
        from epub_tts_narrator.renderer.sample_text_tui import ScriptsScreen
        from epub_tts_narrator.tui_widgets import TextEditScreen
        self.session.next_clip_scripts = ["First clip words.", "Second clip words.", "Third clip words."]
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("s")
            self.assertIsInstance(self.app.screen, ScriptsScreen, "every clip's script, not only the first")
            await pilot.press("down", "down", "e")
            self.assertIsInstance(self.app.screen, TextEditScreen)
            self.app.screen.query_one("#editor").text = "A third clip the person wrote."
            await pilot.press("ctrl+s")
            await pilot.press("ctrl+s")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, ScriptsScreen)
            self.assertIn(("set_next_scripts", ("v-ava", ["First clip words.", "Second clip words.",
                                                          "A third clip the person wrote."]), {}),
                          self.session.calls)

    async def test_T_closes_without_saving_when_nothing_changed(self):
        from epub_tts_narrator.renderer.sample_text_tui import SampleTextScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("T", "x", "x", "escape")
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, SampleTextScreen)
            self.assertFalse([call for call in self.session.calls if call[0] == "correct_sample_text"])

    async def test_E_asks_before_a_pitch_change_that_needs_new_takes(self):
        from epub_tts_narrator.renderer.voice_effects_tui import EffectsScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.select(pilot, "v-ava")
            await pilot.press("E", "left", "enter")
            self.assertIsInstance(self.app.screen, ConfirmScreen, "every line gets new takes")
            await pilot.press("n")
            self.assertIsInstance(self.app.screen, EffectsScreen)
            await pilot.press("enter")
            await pilot.press("y")
            await self.settle(pilot)
            self.assertIn(("shift_pitch", ("v-ava", -1), {}), self.session.calls)

    async def test_a_failed_job_is_retried_with_r_while_the_screen_stays_open(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            self.session.fail["regenerate"] = ValueError("Gemini quota exceeded")
            await self.select(pilot, "v-ben")
            await pilot.press("g", "enter")
            await self.settle(pilot)
            self.assertEqual(len(self.controller.failures()), 1)
            self.assertIn("failed", str(self.app.query_one("#jobs", DataTable).get_row_at(0)[0]))
            jobs = self.app.query_one("#jobs", DataTable)
            jobs.focus()
            await pilot.press("enter")
            from epub_tts_narrator.tui_widgets import DetailScreen
            self.assertIsInstance(self.app.screen, DetailScreen)
            self.assertIn("ValueError: Gemini quota exceeded", self.app.screen.text)
            await pilot.press("escape")
            await pilot.press("R")
            await self.settle(pilot)
            self.assertEqual(self.controller.failures(), [])
            self.assertEqual([call[0] for call in self.session.calls], ["regenerate", "regenerate"])

    async def test_print_output_from_casting_code_lands_in_the_log(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            print("Rechecking v-ava against", "the current verification settings")
            await pilot.pause()
            self.assertIn("Rechecking v-ava against the current verification settings",
                          [text for _, _, text in self.controller.messages])

    async def test_the_keys_screen_lists_keys_the_footer_hides(self):
        from epub_tts_narrator.tui_widgets import KeysScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await pilot.press("question_mark")
            self.assertIsInstance(self.app.screen, KeysScreen)
            listed = dict(self.app.screen.rows)
            self.assertIn("Compare", " ".join(listed.values()))
            self.assertIn("D", listed)
            self.assertIn("Derive this voice from another", listed["K"], "the word the status column uses")
            await pilot.press("escape")
            self.assertNotIsInstance(self.app.screen, KeysScreen)

    async def test_the_keys_screen_scrolls_to_its_last_key_on_a_short_terminal(self):
        from epub_tts_narrator.tui_widgets import KeysScreen
        async with self.app.run_test(size=(100, 30)) as pilot:
            await pilot.press("question_mark")
            self.assertIsInstance(self.app.screen, KeysScreen)
            listing = self.app.screen.query_one("#keys-list")
            self.assertGreater(listing.max_scroll_y, 0, "more keys than lines: the list must scroll")
            for _ in range(listing.max_scroll_y):
                await pilot.press("down")
            await pilot.pause()
            self.assertEqual(listing.scroll_y, listing.max_scroll_y)

    async def test_quit_exits_when_nothing_runs(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await pilot.press("q")
            await pilot.pause()
            self.assertFalse(self.app.is_running)



class CastCommandTests(unittest.TestCase):
    """``cast`` opens the full-screen UI only when wanted and keeps the line menu otherwise."""

    def run_cast(self, *options, tui=True):
        from unittest.mock import Mock
        from epub_tts_narrator.renderer.audition import casting_command
        from epub_tts_narrator.renderer.cli import parser
        args = parser().parse_args(["cast", "book", "--config", "renderer.toml", *options])
        session = Mock()
        session.rows.return_value = []
        bundle = {"directory": "/books/fixture", "source": {"book": {"title": "Fixture Book"}},
                  "cast": {"voices": [{"id": "voice-1"}]}}
        with (patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session) as factory,
              patch("epub_tts_narrator.renderer.audition.AudioPlayer"),
              patch("epub_tts_narrator.audition_scripts.ensure_bundle_scripts", return_value=bundle),
              patch("epub_tts_narrator.renderer.book_context.voice_store"),
              patch("epub_tts_narrator.renderer.voice_clip_counts.extra_clip_plan", return_value=0),
              patch("epub_tts_narrator.tui_support.textual_available", return_value=True),
              patch("epub_tts_narrator.tui_support.interactive_terminal", return_value=tui),
              patch("epub_tts_narrator.renderer.cast_tui.run_cast_tui", return_value=0) as screen,
              patch("epub_tts_narrator.renderer.audition.run_casting") as menu):
            self.assertEqual(casting_command(args, bundle, {"casting": {"player": ["afplay"],
                                                                         "normalize_samples": False}}), 0)
        return factory, screen, menu, session

    def test_an_interactive_terminal_opens_the_casting_screen(self):
        factory, screen, menu, session = self.run_cast()
        menu.assert_not_called()
        controller = screen.call_args.args[0]
        self.assertIs(controller.session, session)
        self.assertEqual(screen.call_args.kwargs["title"], "Fixture Book")
        session.close.assert_called_once()

    def test_plain_and_non_terminal_runs_keep_the_line_menu(self):
        for options, tui in ((("--plain",), True), ((), False)):
            with self.subTest(options=options, tui=tui):
                factory, screen, menu, _ = self.run_cast(*options, tui=tui)
                screen.assert_not_called()
                menu.assert_called_once()


class ModelPromptBridgeTests(unittest.TestCase):
    """While a full-screen UI is open, model download questions use its streams, not the terminal."""

    def test_model_setup_asks_through_the_open_ui(self):
        from io import StringIO
        from types import SimpleNamespace
        from epub_tts_narrator.renderer.model_setup import ModelSetup
        from epub_tts_narrator.tui_support import active_prompt_streams, prompt_streams

        class Answer(StringIO):
            def isatty(self):
                return True
        answer, question = Answer("y\n"), StringIO()
        model = SimpleNamespace(label="Fixture model", repo="org/fixture", revision="abc", size="1 GB")
        with prompt_streams(answer, question):
            self.assertEqual(ModelSetup({})._confirm("/models/fixture", model, ["weights"]), (True, "Model download declined"))
        self.assertIn("Download this model now?", question.getvalue())
        self.assertIsNone(active_prompt_streams())


class CastListStaysStillTests(unittest.IsolatedAsyncioTestCase):
    """A voice's status changing must not scroll the cast list or move its highlight."""

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    async def test_a_generation_starting_and_finishing_leaves_the_list_where_it_was(self):
        import threading
        from cast_tui_fixtures import voice_row
        from epub_tts_narrator.tui_widgets import highlighted_key
        session = FakeSession([voice_row(f"v{n:02d}", f"Voice {n:02d}") for n in range(60)])
        gate = threading.Event()
        session.regenerate = lambda voice_id, voice_designer=None: gate.wait(5)
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        self.addCleanup(gate.set)
        app = CastApp(controller, title="Fixture Book", startup=False)
        async with app.run_test(size=(160, 45)) as pilot:
            await pilot.pause()
            table = app.query_one("#voices", DataTable)
            table.focus()
            table.move_cursor(row=30)
            await pilot.pause()
            table.scroll_to(y=24, animate=False)
            await pilot.pause()
            await pilot.pause()
            where = (table.scroll_y, highlighted_key(table))
            self.assertEqual(where, (24, "v30"))
            controller.regenerate(controller.row("v30"), "local")
            await pilot.pause(0.3)
            self.assertEqual((table.scroll_y, highlighted_key(table)), where)  # now "generating"
            gate.set()
            controller.jobs.wait_idle(5)
            await pilot.pause(0.3)
            self.assertEqual((table.scroll_y, highlighted_key(table)), where)


if __name__ == "__main__":
    unittest.main()
