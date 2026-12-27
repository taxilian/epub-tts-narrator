"""The cast on the web (``web/cast_surface.py``): the terminal's cast screen served from a job's worker."""

import tempfile
import threading
import unittest
from unittest.mock import patch
import wave
from pathlib import Path

from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.web.cast_surface import CastSurface
from epub_tts_narrator.web.editor_surfaces import editor_surface
from epub_tts_narrator.web.flows import FlowSessions, Lanes
from cast_tui_fixtures import FakePlayer, FakeSession
from tests.test_web_jobs import wait_for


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

    def test_a_changed_cast_reopens_once_its_jobs_are_done(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.controller.jobs.submit("Generate a voice", lambda: release.wait(10))
        self.surface.refreshed()
        self.assertFalse(self.surface.closed.is_set())
        self.controller.reopen = True  # as a saved merge or rename leaves it
        self.surface.refreshed()
        self.assertFalse(self.surface.closed.is_set(), "its queued work still needs this cast")
        release.set()
        self.controller.jobs.wait_idle(5)
        self.surface.refreshed()
        self.assertTrue(self.surface.closed.is_set())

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

    def test_lines_chosen_on_the_read_page_reach_the_flow(self):
        spec, target = self.surface.flows["try"], {"voice_id": "v-ava", "segments": ["s1", "s2"]}
        self.assertEqual(self.surface.flow_arguments(spec, self.controller, target)[1]["segments"], ["s1", "s2"])
        self.assertIsNone(self.surface.flow_arguments(spec, self.controller, {"voice_id": "v-ava"})[1]["segments"])
        for wrong in ("s1", [], [1]):
            with self.assertRaises(ValueError):
                self.surface.flow_arguments(spec, self.controller, {"voice_id": "v-ava", "segments": wrong})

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

    @patch("epub_tts_narrator.renderer.cast_flows.not_installed", lambda name, settings: None)
    def test_a_changed_voices_dials_are_set_and_make_its_clips(self):
        response = self.sessions.start(self.surface, "generate", {"voice_id": "v-ava-old", "take": None, "job": None},
                                       self.surface.version())
        mini = next(option["id"] for option in response["ask"]["options"] if option["label"] == "ZONOS3-Mini")
        response = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], mini)
        self.assertEqual(response["ask"]["kind"], "open")
        editor = self.host.hosted[response["ask"]["surface_id"]]
        fields = {field["field"]: field for field in editor.snapshot()["fields"]}
        age = fields["age"]
        self.assertEqual((age["group"], age["options"][age["index"]], age["moved"]), ("Who", "as it is", False))
        self.assertEqual(editor.edit("set", {"field": "accent_strength", "index": 0})["error"],
                         "Choose an accent first: the strength belongs to it")
        self.assertEqual(editor.edit("set", {"field": "age", "index": 99})["error"], "Choose one of its values")
        for _ in range(3):  # keys pressed before the page has drawn the last one
            editor.edit("step", {"field": "age", "up": True})
        self.assertEqual(editor.draft.value("age"), 1.5)
        self.assertTrue(editor.edit("set", {"field": "age", "index": age["options"].index("2 older")})["ok"])
        self.assertTrue(editor.edit("set", {"field": "husky", "index": 2})["ok"])
        self.assertTrue(editor.edit("put_back", {"field": "husky"})["ok"])
        self.assertIn("Reads this voice's sample scripts in Ava's voice: 2 older.", editor.snapshot()["summary"])
        response = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], "save")
        self.assertEqual(response["ask"]["kind"], "confirm")
        ending = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], True)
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


class _Playback:
    """A playback on another front end that ends as ``how`` after ``polls`` looks."""

    def __init__(self, how, polls=2):
        self.how, self.polls, self.stopped = how, polls, False

    def poll(self):
        self.polls -= 1
        return None if self.polls >= 0 else self.how

    def stop(self):
        self.stopped = True


class PlaybackHostTests(unittest.TestCase):
    """Under a web job every ``AudioPlayer`` plays on the page and starts no player here."""

    def play(self, how):
        from unittest import mock
        from epub_tts_narrator.renderer.audition import AudioPlayer
        from epub_tts_narrator.renderer.terminal import play_sample
        from epub_tts_narrator.tui_support import playback_host
        played = []
        with mock.patch("epub_tts_narrator.renderer.audition.subprocess.Popen",
                        side_effect=AssertionError("audio played on the server")):
            with playback_host(lambda path: played.append(path) or _Playback(how)):
                heard = play_sample(AudioPlayer(["/usr/bin/afplay"]), "/books/take.flac", stream=object())
        self.assertEqual(played, ["/books/take.flac"])
        return heard

    def test_only_audio_heard_to_its_end_counts_as_heard(self):
        self.assertTrue(self.play("finished"))
        self.assertFalse(self.play("stopped"))
        with self.assertRaisesRegex(ValueError, "could not be played"):
            self.play("failed")

    def test_stopping_the_player_ends_the_pages_playback(self):
        from epub_tts_narrator.renderer.audition import AudioPlayer
        from epub_tts_narrator.tui_support import playback_host
        playback = _Playback("finished", polls=100)
        player = AudioPlayer(["/usr/bin/afplay"])
        with playback_host(lambda path: playback):
            player.start("/books/take.flac")
            self.assertTrue(player.poll())
            player.stop()
        self.assertTrue(playback.stopped)
        self.assertFalse(player.poll())


class RealCastWorkerTests(unittest.TestCase):
    """``cast BOOK`` in its own worker process, on a book with recorded voices; no model is loaded."""

    def setUp(self):
        from epub_tts_narrator.web.audio import AudioTokens
        from epub_tts_narrator.web.jobs import Jobs
        from tests.test_web import settings_for
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        # A player that would leave a trace of any audio played on this machine.
        self.trace = root / "played-on-the-server.txt"
        player = root / "server-player.sh"
        player.write_text(f'#!/bin/sh\necho "$@" >> "{self.trace}"\n', encoding="utf-8")
        player.chmod(0o755)
        config = root / "epub-tts-narrator.toml"
        config.write_text(f'''[web]
library = ["runs"]
[casting]
player = ["{player}"]
[verification]
model = "{root / 'no-verifier'}"
[engine]
checkpoint = "{root / 'no-engine'}"
''', encoding="utf-8")
        self.voices = self.publish(root / "runs" / "cast-book", config)
        self.jobs = Jobs(hub=_Hub(), settings=settings_for(root), audio=AudioTokens())
        self.addCleanup(self.jobs.shutdown)

    @staticmethod
    def publish(directory, config_path):
        """A book whose first voice is one recording and whose second is three clips; their voice IDs."""
        from audition_fixtures import prepare_document
        from epub_tts_narrator.analysis_directory import fresh_registry, publish_directory
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
        from epub_tts_narrator.renderer.bundle import load_bundle
        from epub_tts_narrator.renderer.config import load_config
        from epub_tts_narrator.series import link_analysis
        from tests.test_review_tui import review_document
        registry = fresh_registry(directory)
        publish_directory(prepare_document(link_analysis(review_document(), registry)), registry, directory, export_bundle)
        bundle = load_bundle(directory)
        config = resolve_book_config(bundle, load_config(config_path, require_verifier=False, require_engine=False))
        store = voice_store(bundle, config)
        voices = [voice["id"] for voice in bundle["cast"]["voices"]]
        with tempfile.TemporaryDirectory() as folder:
            clips = []
            for number in range(1, 5):
                path = Path(folder) / f"cast-fixture-clip-{number}.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                    audio.writeframes(bytes([number, 0]) * 22050)
                clips.append({"audio": path, "text": f"Clip {number} words."})
            store.publish(voices[0], {"description": "A clear voice."}, clips[0]["audio"], clips[0]["text"],
                          {"engine": "fixture"}, {"passed": True}, {})
            store.publish(voices[1], {"description": "A low voice."}, clips[1:], None,
                          {"engine": "fixture"}, {"passed": True}, {})
        return voices

    def start(self, **fields):
        return self.jobs.get(self.jobs.start("renderer:cast", {"bundle": "0:cast-book", **fields})["job_id"])

    def test_the_cast_opens_with_its_voices_and_plays_them_only_in_the_browser(self):
        job = self.start()
        self.assertTrue(wait_for(lambda: job.surfaces or not job.running, 60), job.snapshot())
        self.assertTrue(job.running, job.snapshot())
        surface = self.jobs.surfaces[job.surfaces[0]["surface_id"]]
        # The first thing the page draws, before anything on it is clicked.
        self.assertEqual({row["voice_id"] for row in surface.latest["rows"]}, set(self.voices))
        self.assertTrue(surface.latest["summary"].startswith("2/2 ready"))
        for voice_id, clips in zip(self.voices, (1, 3)):
            asked = surface.call("start", flow="play", version=None,
                                 target={"voice_id": voice_id, "take": None, "job": None})["ask"]
            self.assertEqual((asked["kind"], len(asked["audio"])), ("play", clips))
            self.assertTrue(all(url.startswith("/api/audio/") for url in asked["audio"]))
        self.assertFalse(self.trace.exists())

    def test_a_rename_opens_the_changed_cast_again_by_itself(self):
        job = self.start()
        self.assertTrue(wait_for(lambda: job.surfaces or not job.running, 60), job.snapshot())
        first = job.surfaces[0]["surface_id"]
        surface = self.jobs.surfaces[first]
        voice_id = next(row["voice_id"] for row in surface.latest["rows"] if row["label"] == "Mara")
        target = {"voice_id": voice_id, "take": None, "job": None}
        # An editor left open in another tab closes with the cast it is about.
        surface.call("start", flow="effects", version=None, target=target)
        self.assertTrue(wait_for(lambda: len(job.surfaces) == 2, 10), job.surfaces)
        step = surface.call("start", flow="rename", version=None, target=target)
        for answer in ("Marnie", True):
            step = surface.call("answer", flow_id=step["flow_id"], ask_id=step["ask"]["ask_id"], answer=answer)
        self.assertEqual(step["result"]["kind"], "run", step)
        self.assertTrue(wait_for(lambda: job.surfaces and all(item["surface_id"] != first for item in job.surfaces), 20),
                        surface.latest["log"])
        self.assertEqual([item["kind"] for item in job.surfaces], ["cast"])
        self.assertTrue(job.running, job.snapshot())
        reopened = self.jobs.surfaces[job.surfaces[0]["surface_id"]].latest
        self.assertIn((voice_id, "Marnie"), [(row["voice_id"], row["label"]) for row in reopened["rows"]])

    def test_the_play_command_plays_on_the_page_and_a_stop_ends_it(self):
        job = self.start(action="play", voice_id=self.voices[1])
        heard = []
        for answer in ("finished", "stopped"):
            self.assertTrue(wait_for(lambda: job.questions or not job.running, 60), job.snapshot())
            question = next(iter(job.questions.values()))
            self.assertEqual(question["kind"], "listen")
            heard.append(question["audio"])
            with self.assertRaisesRegex(ValueError, "how the audio ended"):
                self.jobs.answer(job.id, question["id"], "yes")
            self.jobs.answer(job.id, question["id"], answer)
        self.assertTrue(wait_for(lambda: not job.running, 30), job.snapshot())
        self.assertEqual(job.snapshot()["status"], 0, job.snapshot())
        self.assertEqual(len(set(heard)), 2, "the third clip is not played once the person stops")
        self.assertTrue(all(url.startswith("/api/audio/") for url in heard))
        self.assertFalse(self.trace.exists())


if __name__ == "__main__":
    unittest.main()
