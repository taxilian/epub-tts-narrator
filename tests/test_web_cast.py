"""The cast on the web (``web/cast_surface.py``): the terminal's cast screen served from a job's worker."""

import unittest

from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.web.cast_surface import CastSurface
from epub_tts_narrator.web.editor_surfaces import editor_surface
from epub_tts_narrator.web.flows import FlowSessions, Lanes
from cast_tui_fixtures import FakePlayer, FakeSession


class _Hub:
    def __init__(self):
        self.events = []

    def publish(self, kind, data):
        self.events.append((kind, data))


class _Audio:
    @staticmethod
    def url(path):
        return f"audio:{path}"


class _Surfaces:
    def drop(self, surface_id):
        pass


class CastSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.controller = CastController(FakeSession(), FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()
        self.surface = CastSurface("cast-1", "job-1", self.controller, title="The Book",
                                   audio_ref=lambda path: f"audio-file:{path}")
        self.surface.lanes = Lanes()
        self.addCleanup(self.surface.lanes.shutdown)
        self.sessions = FlowSessions(_Hub(), _Audio(), _Surfaces())

    def test_opening_reads_the_cast_so_its_voices_are_listed_at_once(self):
        session = FakeSession()
        controller = CastController(session, FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(controller.close)
        surface = CastSurface("cast-2", "job-1", controller, title="The Book")
        surface.opening()
        snapshot = surface.snapshot()
        self.assertEqual({row["voice_id"] for row in snapshot["rows"]}, {row["voice_id"] for row in session.rows()})
        self.assertIsNone(snapshot["empty"])
        self.assertEqual(snapshot["filter"], {"status": None, "text": "", "by_status": False, "show_all": False})
        controller.jobs.wait_idle(5)
        self.assertEqual([job["label"] for job in surface.snapshot()["jobs"]], ["Save default voice drafts"],
                         "no copies are made for a player on this machine")

    def test_an_empty_list_says_why(self):
        self.surface.view({"status": "missing", "text": "zzz"})
        snapshot = self.surface.snapshot()
        every = len(self.controller.rows)
        self.assertEqual(snapshot["rows"], [])
        self.assertEqual(snapshot["empty"], {"text": f"No voice matches the filter (status missing, “zzz”). It hides {every} voices.",
                                             "filtered": True})
        self.surface.view({"status": None, "text": ""})
        self.assertEqual(len(self.surface.snapshot()["rows"]), every)
        controller = CastController(FakeSession([]), FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(controller.close)
        surface = CastSurface("cast-3", "job-1", controller)
        surface.opening()
        self.assertEqual(surface.snapshot()["empty"], {"text": "This book has no voices.", "filtered": False})

    def test_the_snapshot_lists_the_voices_as_the_terminal_does(self):
        snapshot = self.surface.snapshot()
        listed = [(row["voice_id"], row["status"]) for row in snapshot["rows"]]
        expected = [(row["voice_id"], status) for row, status, _ in self.controller.visible()]
        self.assertEqual(listed, expected)
        self.assertTrue(snapshot["summary"].startswith(f"{self.controller.ready()}/{len(self.controller.rows)} ready"))
        self.assertEqual(snapshot["title"], "The Book")
        self.assertTrue(snapshot["flows"])
        self.assertEqual({flow["scope"] for flow in snapshot["flows"]} - {"cast", "voice", "take", "job"}, set())

    def test_a_voice_shows_its_details_and_takes_with_audio_references(self):
        voice = self.surface.voice("v-ava")
        details = self.controller.details(self.controller.row("v-ava"))
        self.assertEqual([item["title"] for item in voice["details"]], [title for title, _, _ in details])
        self.assertTrue(voice["takes"])
        self.assertTrue(all(url.startswith("audio-file:") for item in voice["takes"] for url in item["audio"]))
        with self.assertRaises(LookupError):
            self.surface.voice("v-nobody")

    def test_a_voice_of_several_clips_plays_them_one_after_another(self):
        row = self.controller.row("v-ava")
        files = [f"/voices/c-ava-clip-{number}.flac" for number in (1, 2, 3)]
        clips = [{"reference_audio": path, "reference_text": "Words."} for path in files]
        accepted = next(take for take in row["candidates"] if take.get("selected"))
        for take in (accepted, row["selected"]):
            take.pop("reference_audio", None)
            take["clips"] = clips
        shown = next(item for item in self.surface.voice("v-ava")["takes"] if item["accepted"])
        self.assertEqual((shown["clips"], shown["audio"]), (3, [f"audio-file:{path}" for path in files]))
        target = {"voice_id": "v-ava", "take": None, "job": None}
        asked = self.sessions.start(self.surface, "play", target, self.surface.version())["ask"]
        self.assertEqual((asked["kind"], asked["audio"]), ("play", [f"audio:{path}" for path in files]))
        # The terminal's playback is keyed by the same take, so it marks what plays.
        self.assertEqual(self.controller.take_key(row, files), ("v-ava", None))

    def test_list_settings_filter_and_sort_as_the_terminal_does(self):
        every = len(self.surface.snapshot()["rows"])
        self.surface.view({"status": "missing"})
        self.assertEqual({row["status"] for row in self.surface.snapshot()["rows"]}, {"missing"})
        self.surface.view({"status": None, "text": "ava"})
        listed = [row["voice_id"] for row in self.surface.snapshot()["rows"]]
        self.assertEqual(listed, [row["voice_id"] for row, _, _ in self.controller.visible()])
        self.assertIn("v-ava", listed)
        self.assertLess(len(listed), every)
        self.surface.view({"text": "", "by_status": True})
        self.assertTrue(self.controller.filter.by_status)

    def test_background_work_redraws_without_ending_an_open_dialog(self):
        drawn = []
        self.surface.listeners.append(lambda surface: drawn.append(surface.snapshot()["drawn"]))
        version = self.surface.version()
        self.surface.refreshed()
        self.assertEqual(self.surface.version(), version)
        self.assertEqual(drawn, [1])

    def test_closing_says_what_still_runs(self):
        self.assertEqual(self.surface.close(), [])


class _Host:
    def __init__(self):
        self.hosted = {}

    @staticmethod
    def safe(value):
        return str(value)

    def host_surface(self, surface, kind):
        self.hosted[surface.surface_id] = surface
        return surface


class EditorTests(unittest.TestCase):
    """The editors a cast flow opens, served beside the cast; the flow saves once the page answers it."""

    def setUp(self):
        from cast_tui_fixtures import FakeSession as Session
        self.session = Session()
        self.controller = CastController(self.session, FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()
        self.host = _Host()

        def open_sub(ask, sessions, web_flow):
            surface = editor_surface(ask, f"editor-{len(self.host.hosted)}", "job-1",
                                     audio_ref=lambda path: f"audio-file:{path}", opener=(sessions, web_flow),
                                     host=self.host)
            return self.host.host_surface(surface, surface.kind)
        self.surface = CastSurface("cast-1", "job-1", self.controller, title="The Book",
                                   audio_ref=lambda path: f"audio-file:{path}", open_sub=open_sub)
        self.surface.lanes = Lanes()
        self.addCleanup(self.surface.lanes.shutdown)
        self.sessions = FlowSessions(_Hub(), _Audio(), _Surfaces())

    def open(self, flow_id, voice_id):
        response = self.sessions.start(self.surface, flow_id, {"voice_id": voice_id, "take": None, "job": None},
                                       self.surface.version())
        ask = response["ask"]
        self.assertEqual(ask["kind"], "open")
        return response, self.host.hosted[ask["surface_id"]]

    def test_effects_are_changed_listened_to_and_saved_through_the_flow(self):
        response, editor = self.open("effects", "v-ava")
        fields = {field["field"]: field for field in editor.snapshot()["fields"]}
        self.assertFalse(fields["strength"]["editable"])
        refused = editor.edit("set", {"field": "strength", "index": 0})
        self.assertEqual(refused["error"], "Choose an effect first: strength belongs to an effect")
        effect = fields["effect"]["options"].index(next(option for option in fields["effect"]["options"]
                                                        if option != "None"))
        self.assertTrue(editor.edit("set", {"field": "effect", "index": effect})["ok"])
        self.assertTrue(editor.snapshot()["changed"])
        heard = editor.edit("listen", {"dry": True})
        self.assertTrue(heard["audio"][0].startswith("audio-file:"))
        self.assertEqual(self.session.calls[-1][0], "effect_preview")
        self.assertEqual(self.session.calls[-1][1][1], None, "dry leaves the sound out")
        ending = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "save")
        self.assertEqual(ending["result"]["kind"], "run")

    def test_a_samples_words_are_checked_and_a_clip_left_out_as_the_terminal_does(self):
        response, editor = self.open("sample_text", "v-ava")
        snapshot = editor.snapshot()
        self.assertEqual([clip["name"] for clip in snapshot["clips"]], ["Clip 1", "Clip 2"])
        self.assertIn("rendered again", snapshot["save_question"])
        empty = editor.edit("set_text", {"position": 0, "text": "   "})
        self.assertEqual(empty["error"], "A clip needs words; leave it out with x instead")
        self.assertTrue(editor.edit("leave_out", {"position": 1})["ok"])
        self.assertEqual(editor.edit("leave_out", {"position": 0})["error"],
                         "Keep at least one clip, or make the voice again (g)")
        self.assertTrue(editor.edit("listen", {"position": 0})["audio"][0].endswith("sample-clip-1.flac"))
        ending = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "save")
        self.assertEqual(ending["result"]["kind"], "run")

    def test_a_next_generations_script_may_say_a_say_as_word_and_a_samples_words_may_not(self):
        from epub_tts_narrator.renderer import cast_editors
        asked = []

        def check(text, *, next_generation=False):
            asked.append(next_generation)
            return None if next_generation else "It says 'Marnedra', a word whose reading you chose"
        self.controller.check_sample_words = check
        row = self.controller.row("v-ava")
        cast_editors.check_script(self.controller, row, "Marnedra walked in.")
        with self.assertRaisesRegex(ValueError, "Marnedra"):
            cast_editors.check_sample_words(self.controller, "Marnedra walked in.")
        self.assertEqual(asked, [True, False])

    def test_pronounce_from_the_cast_runs_the_command_here_with_its_own_screen(self):
        from unittest import mock
        from epub_tts_narrator.tui_support import active_surface_host
        seen = {}

        def fake_main(argv, in_shell=False):
            seen["argv"], seen["in_shell"] = argv, in_shell

            def command(read, write, play, observe):
                write("Testing Zandramas")
                return 0 if read("> ") == "q" else 1
            return active_surface_host()("pronounce", command, title="pronounce — book")
        self.assertIsNone(active_surface_host(), "nothing hosts screens on this thread")
        self.session.bundle = {"directory": "/books/the-book"}
        with mock.patch("epub_tts_narrator.renderer.cli.main", fake_main):
            response = self.sessions.start(self.surface, "pronounce", {"voice_id": "v-ava", "take": None, "job": None},
                                           self.surface.version())
            choice = response["ask"]
            other = next(option["id"] for option in choice["options"] if option["label"] == "Another word…")
            response = self.sessions.answer(response["flow_id"], choice["ask_id"], other)
            response = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "Zandramas")
            self.assertEqual(response["ask"]["kind"], "open")
            screen = self.host.hosted[response["ask"]["surface_id"]]
            for _ in range(100):
                if screen.waiting:
                    break
                __import__("time").sleep(0.02)
            self.assertTrue(screen.waiting, "the tool waits for the page's answer")
            self.assertEqual(seen["argv"][:3], ["pronounce", seen["argv"][1], "Zandramas"])
            self.assertTrue(seen["in_shell"])
            screen.request_close()
            self.assertTrue(screen.closed.wait(5))
            ended = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], None)
        self.assertEqual(ended["result"]["kind"], "done")
        self.assertIn("Pronounce for Zandramas closed.", [text for _, _, text in self.controller.messages])

    def test_a_revision_saves_only_the_voices_chosen_from_it(self):
        from epub_tts_narrator.web.editor_surfaces import RevisionEditor
        editor = RevisionEditor("rev-1", "job-1", self.controller,
                                {"changes": {"v-ava": ["a calm voice", "a calm low voice"]}, "names": {"v-ava": "Ava"},
                                 "instructions": "lower"}, title="1 revised", audio_ref=str)
        voice = editor.snapshot()["voices"][0]
        self.assertIn({"text": "low ", "tone": "added"}, voice["revised"])
        self.assertEqual(editor.result_of_open(["v-ava", "v-ava"]), ["v-ava"])
        with self.assertRaises(ValueError):
            editor.result_of_open(["v-nobody"])


class AccentSurfaceTests(unittest.TestCase):
    def setUp(self):
        from test_renderer_accent_review import PlannerCase, split
        from epub_tts_narrator.renderer.accent_review import AccentController
        from epub_tts_narrator.web.accent_surface import AccentSurface
        case = PlannerCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.planner = case.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        self.controller = AccentController(self.planner, describe_error=str)
        self.addCleanup(self.controller.close)
        self.pickers = []
        self.surface = AccentSurface("accents-1", "job-1", self.controller, title="Accents",
                                     open_sub=lambda sub: self.pickers.append(sub) or sub)
        self.surface.lanes = Lanes()
        self.addCleanup(self.surface.lanes.shutdown)
        self.sessions = FlowSessions(_Hub(), _Audio(), _Surfaces())

    def first_plan(self):
        self.assertEqual(self.surface.snapshot()["first"], "first_plan", "no saved plan: instructions are asked first")
        response = self.sessions.start(self.surface, "first_plan", None, self.surface.version())
        self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "")
        self.controller.jobs.wait_idle(5)
        self.assertIsNone(self.surface.snapshot()["first"])

    def test_the_plan_is_drawn_from_the_reviews_own_words(self):
        from epub_tts_narrator.renderer.accent_review import group_rows
        self.first_plan()
        snapshot = self.surface.snapshot()
        self.assertEqual([group["key"] for group in snapshot["groups"]], [key for key, _ in group_rows(self.planner)])
        group = self.surface.group("0")
        self.assertEqual(group["lines"][0][0]["text"], "Scottish")
        self.assertTrue(group["members"])
        self.assertIsNone(self.surface.group("nope")["key"], "a group no longer there shows nothing")

    def test_an_accent_is_picked_from_the_list_and_leaving_asks_about_unsaved_changes(self):
        self.first_plan()
        response = self.sessions.start(self.surface, "accent", {"group": "0", "voice_id": None}, self.surface.version())
        picker = self.pickers[-1]
        rows = picker.snapshot()["rows"]
        self.assertEqual(rows[-1]["value"], picker.snapshot()["own"])
        with self.assertRaises(ValueError):
            picker.result_of_open("Atlantis")
        self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "Edinburgh")
        self.assertEqual(self.planner.groups[0]["accent"], "Edinburgh accent")
        leave = self.sessions.start(self.surface, "leave", None, self.surface.version())
        self.assertEqual(leave["ask"]["kind"], "choice", "unsaved: save, discard or stay")
        discard = next(option["id"] for option in leave["ask"]["options"] if "Discard" in option["label"])
        ended = self.sessions.answer(leave["flow_id"], leave["ask"]["ask_id"], discard)
        self.assertTrue(ended["result"]["ok"], "the page closes the view")
        self.assertIsNone(ended["result"]["value"])


if __name__ == "__main__":
    unittest.main()
