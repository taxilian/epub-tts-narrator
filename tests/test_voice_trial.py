"""Trying a voice on lines of the book (``renderer/voice_trial.py``): as a render sends them, changing nothing in the book."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from epub_tts_narrator.renderer import voice_trial
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.continuity import compose
from audition_fixtures import prepare_bundle
from shared_fixtures import fixture_codes, render_after_casting, renderer_config, snapshot
from test_renderer_workflow import EXAMPLE, FFMPEG, FixtureEngine, FixtureVerifier

WAIT, WARM, HEAR = "b000003:0:7", "b000003:16:44", "b000006:0:20"
LENA = "b000004:40:64"


class TrialEngine(FixtureEngine):
    """Records what a line is sent with and which earlier lines it hears."""

    capabilities = {**FixtureEngine.capabilities, "structured_performance": True}

    def __init__(self, transcripts):
        super().__init__(transcripts)
        self.trials, self.fail = [], {}

    def synthesize(self, text, voice, path, *, seed, direction="", performance=None, traits=""):
        if text in self.fail:
            raise self.fail[text]
        _, history = compose(f"<|speaker:0|> {text}", [voice])
        self.trials.append({"text": text, "voice": voice, "seed": seed, "direction": direction,
                            "heard": [turn.split("|> ", 1)[1] for turn, _ in history]})
        return {**self._write(text, path, seed), **fixture_codes(text, [voice])}


@unittest.skipUnless(FFMPEG, "FFmpeg is required for voice trials")
class VoiceTrialTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        shutil.copytree(EXAMPLE / "bundle", self.root / "book")
        self.bundle = prepare_bundle(load_bundle(self.root / "book"))
        for row in self.bundle["chapters"][0]["rows"]:
            if row["id"] == WARM:
                row["delivery"] = {"direction": "worried", "evidence": []}
        self.config = renderer_config(self.root, series_id="trial-series")
        self.transcripts = {}
        self.engine = TrialEngine(self.transcripts)
        self.verifier = FixtureVerifier(self.transcripts)
        self.session = CastingSession(self.bundle, self.config, engine_factory=lambda settings: self.engine,
                                      verifier_factory=lambda model, language: self.verifier, notify=lambda _: None)
        self.addCleanup(self.session.close)
        from epub_tts_narrator.renderer.workflow import create_voices
        self.voices = create_voices(self.bundle, self.session.config, self.engine, self.verifier, notify=lambda _: None)

    def trial(self, lines=(WAIT, WARM, HEAR), *, voice_id="voice_mara", source=None):
        source = source or {"kind": "cast", "voice_id": "voice_lena"}
        return voice_trial.Trial(self.session, voice_id, voice_trial.tried_voice(self.session, voice_id, source), lines)

    def test_lines_are_sent_in_the_tried_voice_with_the_books_direction_and_hear_the_ones_before(self):
        trial = self.trial()
        trial.make(self.session)
        self.assertEqual([line["state"] for line in trial.lines], ["ready"] * 3)
        self.assertEqual([call["text"] for call in self.engine.trials], ["Wait,", "the lantern is still warm.", "Did you hear that?"])
        self.assertEqual({call["voice"]["reference_sha256"] for call in self.engine.trials},
                         {self.voices["voice_lena"]["reference_sha256"]})
        self.assertEqual([call["direction"] for call in self.engine.trials], ["", "worried", ""])
        self.assertEqual([call["heard"] for call in self.engine.trials],
                         [[], ["Wait,"], ["Wait,", "the lantern is still warm."]], "the first and the latest, as in a render")
        self.assertTrue(all(Path(path).is_file() and path.endswith(".flac") for line in trial.lines for path in line["audio"]))
        self.assertEqual([path.name for path in trial.directory.iterdir() if path.suffix == ".wav"], [])

    def test_the_accent_of_the_tried_voice_opens_every_line(self):
        from epub_tts_narrator.renderer.speech_traits import save_accent
        save_accent(self.bundle, self.session.config, "voice_lena", "Scottish accent")
        self.trial((WARM,)).make(self.session)
        self.assertEqual(self.engine.trials[0]["direction"], "Scottish accent; worried")

    def test_a_trial_changes_nothing_of_the_book_and_a_render_never_reads_it(self):
        before = snapshot(self.root / "book"), snapshot(self.root / "voices")
        work = {path.name for path in (self.root / "work").iterdir()}
        trial = self.trial()
        trial.make(self.session)
        self.assertEqual((snapshot(self.root / "book"), snapshot(self.root / "voices")), before)
        self.assertEqual({path.name for path in (self.root / "work").iterdir()} - work, {"voice-trials"})
        made = len(self.engine.trials)
        render_after_casting(self.bundle, self.config, self.engine, self.verifier, chapters_only=True, notify=lambda _: None)
        self.assertGreater(len(self.engine.trials), made, "the book's lines are spoken on their own")

    def test_the_same_trial_again_plays_what_is_there(self):
        self.trial().make(self.session)
        made = len(self.engine.trials)
        again = self.trial()
        again.make(self.session)
        self.assertEqual(len(self.engine.trials), made)
        self.assertEqual([line["state"] for line in again.lines], ["ready"] * 3)

    def test_redoing_a_line_uses_another_seed_and_leaves_the_others(self):
        trial = self.trial()
        trial.make(self.session)
        others = [trial.lines[0]["audio"], trial.lines[2]["audio"]]
        first = trial.lines[1]["audio"]
        trial.redo(1)
        trial.make(self.session)
        self.assertEqual(len(self.engine.trials), 4)
        self.assertNotEqual(self.engine.trials[3]["seed"], self.engine.trials[1]["seed"])
        self.assertEqual(self.engine.trials[3]["heard"], ["Wait,"], "it hears only what comes before it")
        self.assertEqual([trial.lines[0]["audio"], trial.lines[2]["audio"]], others)
        self.assertNotEqual(trial.lines[1]["audio"], first)
        again = self.trial()
        again.make(self.session)
        self.assertEqual(again.lines[1]["audio"], trial.lines[1]["audio"], "the last take of a line is the one kept")
        self.assertEqual(len(self.engine.trials), 4)

    def test_a_line_that_fails_says_why_and_the_rest_are_made(self):
        self.engine.fail["the lantern is still warm."] = RuntimeError("Drama 3 did not finish the text")
        trial = self.trial()
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            trial.make(self.session)
        self.assertEqual([line["state"] for line in trial.lines], ["ready", "failed", "ready"])
        self.assertIn("did not finish", trial.lines[1]["problem"])
        self.engine.fail.clear()
        trial.make(self.session)
        self.assertEqual([line["state"] for line in trial.lines], ["ready"] * 3)

    def test_the_same_failure_twice_stops_the_trial(self):
        error = RuntimeError("The local speech server is not running")
        self.engine.fail.update({"Wait,": error, "the lantern is still warm.": error, "Did you hear that?": error})
        trial = self.trial()
        with self.assertRaises(RuntimeError):
            trial.make(self.session)
        self.assertEqual([line["state"] for line in trial.lines], ["failed", "failed", "waiting"])

    def test_stopping_finishes_the_line_being_spoken_and_going_on_makes_the_rest(self):
        trial = self.trial()
        trial.listeners.append(lambda: trial.stop() if trial.lines[0]["state"] == "ready" else None)
        trial.make(self.session)
        self.assertEqual([line["state"] for line in trial.lines], ["ready", "waiting", "waiting"])
        trial.listeners.clear()
        trial.begin()
        trial.make(self.session)
        self.assertEqual([call["heard"] for call in self.engine.trials][1], ["Wait,"])

    def test_a_line_redone_while_the_others_are_made_is_made_in_the_same_run(self):
        trial = self.trial()

        def again():
            if trial.lines[1]["state"] == "ready" and trial.lines[0]["attempt"] == 1:
                trial.redo(0)
        trial.listeners.append(again)
        trial.make(self.session)
        self.assertEqual([call["text"] for call in self.engine.trials],
                         ["Wait,", "the lantern is still warm.", "Wait,", "Did you hear that?"])
        self.assertEqual(self.engine.trials[2]["heard"], [])
        self.assertEqual([line["state"] for line in trial.lines], ["ready"] * 3)

    def test_deleting_removes_its_folder_and_nothing_else(self):
        trial, other = self.trial(), self.trial((HEAR,))
        trial.make(self.session)
        other.make(self.session)
        trial.delete()
        self.assertFalse(trial.directory.exists())
        self.assertTrue(other.directory.is_dir())

    def test_prune_removes_trials_with_the_other_casting_audio(self):
        from epub_tts_narrator.renderer.prune import prune_book
        trial = self.trial()
        trial.make(self.session)
        self.session.close()
        prune_book(self.bundle, self.config, groups=("chapters",))
        self.assertTrue(trial.directory.is_dir())
        report = prune_book(self.bundle, self.config, groups=("voices",))
        self.assertFalse(trial.directory.exists())
        self.assertGreater(report["groups"]["voices"]["categories"]["voice_trials"]["files"], 0)

    def test_an_unsettled_speaker_elsewhere_or_on_the_line_stops_nothing(self):
        for row in self.session.bundle["chapters"][0]["rows"]:
            if row["id"] in {LENA, WAIT}:
                row.update(voice_id=None, role_id=None)
        trial = self.trial((WAIT,))
        trial.make(self.session)
        self.assertEqual(trial.lines[0]["state"], "ready")
        self.assertEqual(trial.lines[0]["who"], "no speaker yet")

    def test_the_books_own_take_of_a_line_is_found_to_compare_with(self):
        self.config["render"]["paragraph_synthesis"] = False
        render_after_casting(self.bundle, self.config, self.engine, self.verifier, chapters_only=True, notify=lambda _: None)
        trial = self.trial((LENA, HEAR), source={"kind": "cast", "voice_id": "voice_mara"})
        trial.make(self.session)
        self.assertTrue(all(len(line["book"]) == 1 and Path(line["book"][0]).is_file() for line in trial.lines))
        self.assertNotEqual(trial.lines[0]["book"], trial.lines[0]["audio"])

    def test_the_voices_sound_is_heard_in_the_trial(self):
        from epub_tts_narrator.renderer.stored_audio import audio_hash
        plain = self.trial((HEAR,), voice_id="voice_mara", source={"kind": "take", "take": self.voices["voice_mara"]["candidate_id"]})
        plain.make(self.session)
        self.session.set_voice_sound("voice_mara", {"effect": "robot"})
        robot = self.trial((HEAR,), voice_id="voice_mara", source={"kind": "take", "take": self.voices["voice_mara"]["candidate_id"]})
        robot.make(self.session)
        self.assertNotEqual(audio_hash(plain.lines[0]["audio"][0]), audio_hash(robot.lines[0]["audio"][0]))

    def test_only_spoken_lines_that_are_not_ignored_are_offered(self):
        lines = voice_trial.book_lines(self.session.bundle, voice_id="voice_mara")
        self.assertIn(WAIT, [line["segment_id"] for line in lines])
        self.assertNotIn(LENA, [line["segment_id"] for line in lines])
        with self.assertRaisesRegex(ValueError, "None of these lines"):
            self.trial(("no-such-line",))


    # The two screens, over the same trial -----------------------------------------------------------

    def controller(self):
        from cast_tui_fixtures import FakePlayer
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        controller = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        return controller

    def opened(self, controller):
        trial = controller.voice_trial(controller.row("voice_mara"), {"kind": "cast", "voice_id": "voice_lena"},
                                       [WAIT, WARM, HEAR])
        controller.jobs.wait_idle(30)
        return trial

    def test_an_edited_book_is_read_again_for_the_next_trial(self):
        controller = self.controller()
        before = controller.trial_lines(voice_id="voice_mara")
        self.assertIs(controller._saved_book(), controller._saved_book(), "read once while nothing is saved")
        directory = Path(self.bundle["directory"])
        manifest = directory / "manifest.json"
        document = json.loads(manifest.read_text())
        manifest.write_text(json.dumps(document | {"title": "saved again"}))
        with patch("epub_tts_narrator.renderer.bundle.load_bundle", return_value=self.bundle) as load:
            self.assertEqual(controller.trial_lines(voice_id="voice_mara"), before)
            load.assert_called_once()

    def test_the_web_editor_plays_redoes_and_stops_when_it_closes(self):
        from types import SimpleNamespace
        from epub_tts_narrator.web.editor_surfaces import editor_surface
        controller = self.controller()
        trial = self.opened(controller)
        ask = SimpleNamespace(what="trial", title="Lena, tried for Mara", args={"voice_id": "voice_mara", "trial": trial})
        web_flow = SimpleNamespace(surface=SimpleNamespace(ctl=controller), used=0)
        editor = editor_surface(ask, "editor-1", "job-1", audio_ref=lambda path: f"audio:{path}",
                                opener=(SimpleNamespace(clock=lambda: 7), web_flow), host=None)
        view = editor.snapshot()
        self.assertEqual((view["summary"], view["making"], view["missing"]), ("3 of 3 line(s) made", False, 0))
        self.assertEqual([line["place"] for line in view["lines"]], ["Chapter 1"] * 3)
        self.assertEqual(len(editor.edit("listen", {"position": None, "book": False})["audio"]), 3)
        self.assertEqual(web_flow.used, 7, "listening keeps it from being given up as idle")
        self.assertEqual(len(editor.edit("listen", {"position": 1, "book": False})["audio"]), 1)
        self.assertIn("no audio of its own", editor.edit("listen", {"position": 1, "book": True})["error"])
        self.assertEqual(editor.edit("redo", {"position": 9})["error"], "Choose a line")
        counter = editor.version()["counter"]
        self.assertTrue(editor.edit("redo", {"position": 1})["ok"])
        controller.jobs.wait_idle(30)
        self.assertEqual(trial.lines[1]["attempt"], 2)
        self.assertGreater(editor.version()["counter"], counter, "the page draws the new take")
        self.assertEqual(editor.result_of_open("use"), "use")
        trial.usable = False
        with self.assertRaises(ValueError):
            editor.result_of_open("use")
        self.assertTrue(editor.edit("delete", {})["ok"])
        self.assertFalse(trial.directory.exists())
        editor.dispose()
        self.assertEqual(trial.listeners, [])

class SuggestedLinesTests(unittest.TestCase):
    def line(self, number, text, direction="", controls=(), kind="dialogue"):
        return {"segment_id": f"s{number}", "chapter": 1, "text": text, "row": {
            "id": f"s{number}", "kind": kind, "text": text, "start": 0, "end": len(text),
            "delivery": {"direction": direction, "evidence": []}, "performance_controls": {"controls": list(controls)}}}

    def test_the_most_different_lines_are_chosen_in_the_books_order(self):
        plain = [self.line(number, "He went down to the harbour with the others then.") for number in range(20)]
        plain[3] = self.line(3, "Get out!", "furious")
        plain[8] = self.line(8, "Are you still there, after all of this?", "afraid, quiet")
        plain[12] = self.line(12, "Not so loud, they will hear us.", controls=[{"kind": "delivery", "tag": "whisper"}])
        plain[15] = self.line(15, "It is only the wind.", controls=[{"kind": "vocalization", "sound": "sigh"}])
        chosen = voice_trial.suggested(plain, 5)
        self.assertEqual(len(chosen), 5)
        self.assertLessEqual({"s3", "s8", "s12", "s15"}, set(chosen))
        self.assertEqual(chosen, sorted(chosen, key=lambda value: int(value[1:])))

    def test_few_lines_are_all_of_them_and_a_heading_is_none(self):
        lines = [self.line(1, "Chapter One", kind="heading"), self.line(2, "Who goes there?")]
        self.assertEqual(voice_trial.suggested(lines), ["s2"])
        self.assertEqual(voice_trial.suggested([]), [])


@unittest.skipUnless(FFMPEG, "FFmpeg is required for voice trials")
class TrialScreenTests(unittest.IsolatedAsyncioTestCase):
    """The terminal's dialog (``trial_tui``)."""

    setUp = VoiceTrialTests.setUp
    controller = VoiceTrialTests.controller
    opened = VoiceTrialTests.opened

    async def test_lines_are_heard_redone_and_the_voice_used(self):
        from textual.app import App
        from cast_tui_fixtures import FakePlayer
        from epub_tts_narrator.renderer.trial_tui import TrialScreen
        from epub_tts_narrator.tui_widgets import Playback
        controller = self.controller()
        trial = self.opened(controller)
        answers, played = [], []

        class Host(App):
            def on_mount(self):
                playback = Playback(self, FakePlayer(), report=lambda *_: None)
                playback.play = lambda paths, title, key=None: played.append((len(paths), title))
                self.push_screen(TrialScreen(controller, trial, playback, title="Lena, tried for Mara"), answers.append)

        app = Host()
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.pause()
            text = str(app.screen.query_one("#trial-line-1").content)
            self.assertIn("the lantern is still warm.", text)
            self.assertIn("[worried]", text)
            await pilot.press("p", "down", "p", "a", "b")
            self.assertEqual([count for count, _ in played], [1, 1, 3], "the book has no take of its own to play")
            self.assertTrue(played[1][1].endswith("line 2"))
            await pilot.press("n")
            for _ in range(200):
                if trial.lines[1]["attempt"] == 2 and trial.lines[1]["state"] == "ready":
                    break
                await pilot.pause(0.05)
            self.assertEqual((trial.lines[1]["attempt"], trial.lines[1]["state"]), (2, "ready"))
            trial.usable = False
            await pilot.press("u")
            self.assertEqual(answers, [], "it is the character's voice already")
            trial.usable = True
            await pilot.press("u")
            await pilot.pause()
        self.assertEqual(answers, ["use"])
        self.assertEqual(trial.listeners, [])


if __name__ == "__main__":
    unittest.main()
