"""Shared voices made from recordings of a person (``renderer/recorded_voices``): tones, throwaway libraries, no models."""

import contextlib
import io
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from epub_tts_narrator import ui_flows
from epub_tts_narrator.renderer import cast_editors, recorded_voices, reference_levels, shared_cast_flows, stored_audio
from epub_tts_narrator.renderer.common import file_hash
from epub_tts_narrator.renderer.recorded_voices import (NotUsable, Recordings, clip_warnings, given_path, heard_words,
                                                        read_clip, together_warnings)
from epub_tts_narrator.renderer.reference_parts import clip_count, clips, scripts
from epub_tts_narrator.renderer.shared_casting import SharedCastController, cast_id
from cast_tui_fixtures import FakePlayer
from test_shared_casting import SharedCastFixture
from test_shared_voices import tone

WORDS = ["The lamps were lit early that winter evening.", "Somebody had left the garden gate open again.",
         "Nobody in the village would say a word about it."]


class RecordedVoiceFixture(SharedCastFixture):
    def setUp(self):
        super().setUp()
        self.given = self.root / "given"
        self.given.mkdir()
        self.kept = self.root / "kept"

    def wav(self, name="take.wav", seconds=8, level=6000, rate=44100):
        return Path(tone(self.given / name, int(seconds * rate), level, rate=rate))

    def convert(self, source, name, *options):
        path = self.given / name
        subprocess.run([self.config["render"]["ffmpeg"], "-v", "error", "-y", "-i", str(source), *options, str(path)],
                       check=True, stdin=subprocess.DEVNULL)
        return path

    def read(self, path, **more):
        return read_clip(path, self.kept, config=self.config, name="Old innkeeper", **more)

    def recording(self, session, count=3, name="Old innkeeper"):
        recording = session.recordings.new(name=name, description="Warm and slow.", accent="Welsh accent")
        for position in range(count):
            recording.set_text(position, WORDS[position])
            recording.put(position, self.wav(f"{name}-{position}.wav", 8 + position), config=self.config)
        return recording


class OneFileTests(RecordedVoiceFixture):
    def test_every_lossless_kind_is_taken_and_the_file_given_is_not_changed(self):
        source = self.wav(rate=48000)
        given = {"16-bit WAV": source, "24-bit WAV": self.convert(source, "24.wav", "-c:a", "pcm_s24le"),
                 "float WAV": self.convert(source, "float.wav", "-c:a", "pcm_f32le"),
                 "FLAC": self.convert(source, "a.flac"), "ALAC": self.convert(source, "a.m4a", "-c:a", "alac"),
                 "AIFF": self.convert(source, "a.aiff"), "stereo": self.convert(source, "stereo.wav", "-ac", "2"),
                 "a name that says nothing": self.convert(source, "voice memo.wav").rename(self.given / "voice memo")}
        for kind, path in given.items():
            with self.subTest(kind):
                before = file_hash(path)
                clip = self.read(path)
                self.assertEqual(file_hash(path), before)
                self.assertEqual((clip["seconds"], clip["original"]["sample_rate"]), (8, 48000))
                stored = stored_audio.locate(clip["audio"])
                self.assertEqual(stored.suffix, ".flac")
                self.assertIn("Old innkeeper", stored.name)
                self.assertEqual(stored_audio.audio_hash(clip["audio"]), clip["sha256"])
        self.assertEqual([path for path in self.kept.iterdir() if path.suffix != ".flac"], [], "nothing else is left")

    def test_a_lossy_file_is_refused_by_what_it_holds_not_by_its_name(self):
        source = self.wav()
        for name, options, said in (("a.mp3", (), "MP3"), ("a.m4a", ("-c:a", "aac"), "AAC"),
                                    ("a.webm", ("-c:a", "libopus"), "Opus"), ("law.wav", ("-c:a", "pcm_mulaw"), "mulaw"),
                                    ("adpcm.wav", ("-c:a", "adpcm_ms"), "adpcm")):
            with self.subTest(name):
                path = self.convert(source, name, *options)
                if name == "a.mp3":
                    path = path.rename(self.given / "really.wav")
                with self.assertRaisesRegex(NotUsable, f"(?s)lossy recording.*{said}.*WAV, AIFF, FLAC or Apple Lossless"):
                    self.read(path)

    def test_what_is_not_a_recording_is_refused_in_plain_words(self):
        (self.given / "words.wav").write_text("not audio at all")
        (self.given / "empty.wav").touch()
        cases = [(self.given / "words.wav", "not an audio file"), (self.given / "empty.wav", "empty"),
                 (self.given / "gone.wav", "no such file"), (self.given, "not a file"),
                 (self.wav("silent.wav", level=0), "nothing to hear"), (self.wav("long.wav", 121), "at most 120 seconds")]
        for path, said in cases:
            with self.subTest(said), self.assertRaisesRegex(NotUsable, said):
                self.read(path)
        with self.assertRaisesRegex(NotUsable, "larger than 1 MB"):
            self.read(self.wav("big.wav", 30), limit=1 << 20)
        self.assertEqual(list(self.kept.iterdir()), [])

    def test_a_text_file_naming_another_file_is_never_followed(self):
        target = self.wav()
        for name, text in (("list.wav", f"file '{target}'\n"), ("play.m3u8", f"#EXTM3U\n#EXTINF:8,\n{target}\n")):
            path = self.given / name
            path.write_text(text)
            with self.subTest(name), self.assertRaisesRegex(NotUsable, "not an audio file"):
                self.read(path)

    def test_warnings_say_what_a_person_would_record_again(self):
        good = self.read(self.wav())
        self.assertEqual(clip_warnings(good, " ".join(["word"] * 20)), [])
        cases = [(self.wav("loud.wav", level=32767), 20, "too loud"), (self.wav("quiet.wav", level=60), 20, "very quiet"),
                 (self.wav("short.wav", 3), 8, "only 3 seconds"), (self.wav("long.wav", 60), 150, "60 seconds long"),
                 (self.wav("phone.wav", rate=16000), 20, "16 kHz"), (self.wav("words.wav"), 80, "80 words in 8 seconds")]
        for path, count, said in cases:
            with self.subTest(said):
                self.assertIn(said, " ".join(clip_warnings(self.read(path), " ".join(["word"] * count))))
        self.assertEqual(together_warnings([good, None]), [])
        self.assertIn("Clip 1 is", together_warnings([good, None, self.read(self.wav("quieter.wav", level=1500))])[0])

    def test_the_recognizer_only_says_what_it_heard(self):
        clip = self.read(self.wav())
        verifier = mock.Mock(transcribe_reference=lambda path: {"text": "the lamps were lit early that winter evening"})
        self.assertTrue(heard_words(clip, WORDS[0], verifier)["same"])
        self.assertEqual(heard_words(clip, WORDS[1], verifier),
                         {"same": False, "heard": "the lamps were lit early that winter evening"})

    def test_a_path_as_a_terminal_gives_it(self):
        path = self.wav("my take.wav")
        for text in (str(path), f"'{path}'", f'"{path}" ', str(path).replace(" ", "\\ ")):
            self.assertEqual(given_path(text), path)


class RecordedVoiceTests(RecordedVoiceFixture):
    def test_three_recordings_become_a_shared_voice_any_book_imports_without_a_model(self):
        with self.cast(models=False) as session:
            recording = self.recording(session)
            voice_id = session.add_recorded(recording)
            session.reconcile()
            row = next(row for row in session.rows() if row["voice_id"] == voice_id)
            self.assertEqual(session.recordings.kept(), [], "it is a voice now")
        made = self.shared_voice("Old innkeeper")
        self.assertEqual((scripts(made), clip_count(made)), (WORDS, 3))
        self.assertEqual((made["description"], made["accent"], made["source"]),
                         ("Warm and slow.", "Welsh accent", {"kind": "recorded"}))
        self.assertEqual(made["created_with"], recorded_voices.RECORDED_BY)
        audio = sorted(path.name for path in (self.shared / made["id"]).iterdir() if path.suffix != ".json")
        self.assertEqual(audio, [f"Old innkeeper-shared-reference-clip-{number}-of-3.flac" for number in (1, 2, 3)])
        self.assertEqual(row["characters"], ["Old innkeeper"])
        with contextlib.closing(self.session(self.second)) as book:
            book._verifier_factory = mock.Mock(side_effect=AssertionError("No model is loaded for this"))
            book.import_shared_voice(self.other, made["id"], expected=made["sha256"])
            chosen = next(row for row in book.rows() if row["voice_id"] == self.other)["selected"]
        self.assertEqual(scripts(chosen), WORDS)
        self.assertTrue(recorded_voices.is_recorded(chosen))

    def test_one_clip_is_a_voice_and_the_same_recording_twice_is_not(self):
        with self.cast(models=False) as session:
            session.add_recorded(self.recording(session, 1, name="One clip"))
            self.assertEqual(clip_count(self.shared_voice("One clip")), 1)
            twice = self.recording(session, 1, name="Twice")
            twice.put(2, self.given / "Twice-0.wav", config=self.config)
            with self.assertRaisesRegex(ValueError, "same recording"):
                session.add_recorded(twice)
            self.assertEqual(twice.recorded, [0, 2], "a refused save keeps every clip")
            self.assertEqual([item.id for item in session.recordings.kept()], [twice.id])

    def test_louder_clips_are_turned_down_and_the_later_level_review_leaves_them(self):
        with self.cast(models=False) as session:
            recording = self.recording(session, 1)
            recording.put(1, self.wav("loud.wav", 9, level=20000), config=self.config)
            session.add_recorded(recording)
        made = self.shared_voice("Old innkeeper")
        self.assertEqual(clip_count(made), 2)
        before = self.snapshot(self.shared / made["id"])
        with self.cast(models=False) as session:
            session.reconcile()
        self.assertEqual(self.snapshot(self.shared / made["id"]), before)

    def test_its_words_and_accent_can_be_corrected_and_a_generated_take_is_no_recording(self):
        with self.cast(models=False) as session:
            voice_id = session.add_recorded(self.recording(session))
        with self.cast() as session:
            session.update_prompt(voice_id, accent="Texan accent")
            session.reconcile()
            made = self.shared_voice("Old innkeeper")
            self.assertEqual((made["accent"], made["source"]), ("Texan accent", {"kind": "recorded"}))
            spoken, = next(row for row in session.rows() if row["voice_id"] == voice_id)["candidates"]
            changed = session.modify_take(voice_id, spoken["candidate_id"], instruction="gruff")
            self.assertEqual((changed["creation"]["modified_from"]["candidate_id"], scripts(changed)),
                             (spoken["candidate_id"], WORDS[:1]))
            self.assertFalse(recorded_voices.is_recorded(changed), "a person's recording changed is no recording")
            session.discard_takes(voice_id, [changed["candidate_id"]])
            take = session.regenerate(voice_id, voice_designer="local")
            session.reconcile()
            self.assertEqual(self.shared_voice("Old innkeeper"), made, "a try leaves the recording in use")
            session.accept(voice_id, take["candidate_id"])
            session.reconcile()
            self.assertEqual(self.shared_voice("Old innkeeper")["source"], {"kind": "made"})
            first = next(take for row in session.rows() if row["voice_id"] == voice_id for take in row["candidates"]
                         if recorded_voices.is_recorded(take))
            session.accept(voice_id, first["candidate_id"])
            session.reconcile()
        made = self.shared_voice("Old innkeeper")
        self.assertEqual((made["source"], scripts(made)), ({"kind": "recorded"}, WORDS))


class KeptRecordingTests(RecordedVoiceFixture):
    def test_what_is_recorded_survives_everything_but_a_save_or_a_discard(self):
        folder = self.root / "recordings"
        recording = Recordings(folder).new(name="Old innkeeper", description="Warm.", accent="")
        self.assertEqual(Recordings(folder).kept(), [], "nothing begun is nothing to go on with")
        recording.put(1, self.wav(), config=self.config)
        again = Recordings(folder).get(recording.id)
        self.assertEqual((again.recorded, again.name), ([1], "Old innkeeper"))
        first = again.audio(1)
        with self.assertRaises(NotUsable):
            again.put(1, self.given / "gone.wav", config=self.config)
        self.assertEqual(again.audio(1), first, "a refused file leaves the clip that was there")
        again.put(1, self.wav("second.wav", 9), config=self.config)
        self.assertEqual(len([path for path in again.folder.iterdir() if path.suffix == ".flac"]), 1)
        again.set_text(1, WORDS[1])
        self.assertIn("words", " ".join(again.warnings(1)))
        again.discard()
        self.assertFalse(again.folder.exists())
        with self.assertRaisesRegex(ValueError, "saved or discarded"):
            again.put(0, self.wav(), config=self.config)
        self.assertEqual(Recordings(folder).kept(), [])


class FlowTests(RecordedVoiceFixture):
    @contextlib.contextmanager
    def controller(self):
        with self.cast(models=False, reconcile=False) as session:
            controller = SharedCastController(session, FakePlayer(), describe_error=str)
            controller.startup(playback_copies=False)
            self.assertTrue(controller.jobs.wait_idle(20))
            try:
                yield controller
            finally:
                controller.close()

    def answer(self, flow, item, *answers):
        for value in answers:
            item = flow.answer(value)
        return item

    def test_a_new_voice_from_recordings_and_one_left_for_later(self):
        with self.controller() as ctl:
            flow, item = ui_flows.begin(shared_cast_flows.new_voice, ctl, {})
            item = self.answer(flow, item, "recordings", "Old innkeeper", "Warm and slow.", "Welsh accent")
            self.assertEqual((item.kind, item.what), ("open", "recording"))
            recording = item.args["recording"]
            recording.put(0, self.wav(), config=self.config)
            self.assertIsInstance(flow.answer(None), ui_flows.Cancelled)
            self.assertEqual([kept.id for kept in ctl.session.recordings.kept()], [recording.id])
            flow, item = ui_flows.begin(shared_cast_flows.new_voice, ctl, {})
            item = flow.answer("recordings")
            self.assertEqual([option.value for option in item.choices], [recording.id, "new"])
            item = flow.answer(recording.id)
            self.assertEqual(item.args["recording"].recorded, [0])
            ending = flow.answer(item.args["recording"])
            ending.work()
            self.assertTrue(ctl.jobs.wait_idle(20))
            ctl.refresh()
            self.assertIn("Old innkeeper", [row["characters"][0] for row in ctl.rows])
        self.assertEqual(scripts(self.shared_voice("Old innkeeper")), [recorded_voices.SCRIPTS[0]])

    def test_an_editor_opened_and_left_untouched_leaves_nothing(self):
        with self.controller() as ctl:
            flow, item = ui_flows.begin(shared_cast_flows.new_voice, ctl, {})
            item = self.answer(flow, item, "recordings", "Old innkeeper", "Warm and slow.", "")
            folder = item.args["recording"].folder
            flow.answer(None)
            self.assertFalse(folder.exists())

    def test_saving_asks_about_exactly_what_was_said(self):
        recording = Recordings(self.root / "recordings").new(name="Old innkeeper", description="Warm.", accent="")
        recording.set_text(0, " ".join(["word"] * 20))
        recording.put(0, self.wav(), config=self.config)
        self.assertEqual(cast_editors.recording_save_question(recording),
                         "Only clip 1 is recorded, so the voice has 1 clip. 3 carry a voice better.")
        for position in (1, 2):
            recording.set_text(position, " ".join(["word"] * 20))
            recording.put(position, self.wav(f"{position}.wav", 8 + position), config=self.config)
        self.assertEqual(cast_editors.recording_save_question(recording), "")


class TerminalDialogTests(RecordedVoiceFixture, unittest.IsolatedAsyncioTestCase):
    async def test_files_words_and_leaving(self):
        from textual.app import App
        from epub_tts_narrator.renderer.recording_tui import RecordingScreen
        from epub_tts_narrator.tui_widgets import Playback, TextEditScreen
        recording = Recordings(self.root / "recordings").new(name="Old innkeeper", description="Warm.", accent="")
        controller = mock.Mock()
        controller.put_recording = lambda item, position, path: item.put(position, path, config=self.config)
        answers = []

        class Host(App):
            def on_mount(self):
                self.push_screen(RecordingScreen(controller, recording, Playback(self, FakePlayer(), report=lambda *_: None), title="Record"),
                                 answers.append)

        async def until(true):
            for _ in range(200):
                if true():
                    return
                await pilot.pause(0.05)
            self.fail("it did not happen")

        app = Host()
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            dialog = app.screen
            await pilot.press("ctrl+s")
            self.assertEqual(answers, [], "nothing recorded is nothing to save")
            await pilot.press("f")
            await pilot.pause()
            app.screen.query_one("#editor").value = str(self.convert(self.wav(), "a.mp3"))
            await pilot.press("ctrl+s")
            await until(lambda: app.screen is dialog and dialog.reading is None)
            self.assertEqual(recording.recorded, [], "a lossy file is not taken")
            await pilot.press("f")
            await pilot.pause()
            app.screen.query_one("#editor").value = str(self.wav())
            await pilot.press("ctrl+s")
            await until(lambda: recording.recorded == [0] and dialog.reading is None)
            await pilot.press("down", "e")
            await pilot.pause()
            self.assertIsInstance(app.screen, TextEditScreen)
            app.screen.query_one("#editor").text = WORDS[1]
            await pilot.press("ctrl+s")
            await pilot.pause()
            self.assertEqual(recording.clips[1]["text"], WORDS[1])
            await pilot.press("w")
            controller.check_recorded_words.assert_called_once_with(recording)
            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(answers, [], "leaving asks first")
            await pilot.press("s")
            await pilot.pause()
        self.assertEqual(answers, [None])
        self.assertEqual(Recordings(self.root / "recordings").get(recording.id).recorded, [0])


class WebRecordingTests(RecordedVoiceFixture):
    """The page's recorder against the real server and the shared cast's own worker process; no model is loaded."""

    BASE = "http://127.0.0.1:8765"
    HEADERS = {"Origin": BASE, "Sec-Fetch-Site": "same-origin"}

    def setUp(self):
        super().setUp()
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("the web extra is not installed")
        from epub_tts_narrator.web.app import WebServer, create_app
        from epub_tts_narrator.web.auth import COOKIE
        from tests.test_web import settings_for
        (self.root / "runs").mkdir()
        static = self.root / "static"
        static.mkdir()
        (static / "index.html").write_text("<!doctype html>")
        (self.root / "epub-tts-narrator.toml").write_text(f'''[web]
library = ["runs"]
[voices]
shared_directory = "shared-voices"
[verification]
model = "{self.root / 'no-verifier'}"
[engine]
checkpoint = "{self.root / 'no-engine'}"
''')
        self.server = WebServer(settings_for(self.root, shared_voices=self.shared), self.config, static=static)
        self.addCleanup(self.server.shutdown)
        self.client = TestClient(create_app(self.server), base_url=self.BASE, follow_redirects=False)
        self.client.cookies.set(COOKIE, self.server.guard.exchange(self.server.guard.login_token))

    def post(self, path, body):
        return self.client.post(path, json=body, headers=self.HEADERS)

    def send(self, surface, position, path):
        return self.client.post(f"/api/job-surfaces/{surface}/recording", params={"position": position},
                                content=Path(path).read_bytes(), headers=self.HEADERS)

    def open_editor(self, cast, answers):
        step = self.post(f"/api/surfaces/{cast}/flows", {"flow": "new_voice", "target": {
            "voice_id": None, "take": None, "job": None}, "version": None}).json()
        for answer in answers:
            ask = step["ask"]
            if ask["kind"] == "choice":
                answer = next(option["id"] for option in ask["options"] if option["label"].startswith(answer))
            step = self.post(f"/api/flows/{step['flow_id']}", {"ask_id": ask["ask_id"], "answer": answer}).json()
        self.assertEqual((step["ask"]["kind"], step["ask"]["what"]), ("open", "recording"), step)
        return step

    def test_clips_recorded_in_the_page_become_a_shared_voice(self):
        from tests.test_web_jobs import wait_for
        job = self.server.jobs.get(self.server.jobs.open_view("cast", "shared-voices")["job_id"])
        self.assertTrue(wait_for(lambda: job.surfaces or not job.running, 60), job.snapshot())
        cast = job.surfaces[0]["surface_id"]
        self.assertTrue(wait_for(lambda: not self.server.jobs.surfaces[cast].latest["jobs"] or all(
            row["state"] not in ("queued", "running") for row in self.server.jobs.surfaces[cast].latest["jobs"]), 30))
        step = self.open_editor(cast, ["From recordings", "Page reader", "Warm and slow.", "Welsh accent"])
        surface = step["ask"]["surface_id"]
        view = self.client.get(f"/api/job-surfaces/{surface}").json()
        self.assertEqual([clip["text"] for clip in view["clips"]], list(recorded_voices.SCRIPTS))
        self.assertIn("https", view["microphone"]["insecure"])
        for page_path in ({"action": "put", "values": {"position": 0, "path": str(self.wav())}},
                          {"action": "file", "values": {"path": str(self.wav())}}):
            self.assertEqual(self.post(f"/api/job-surfaces/{surface}/editor", page_path).status_code, 400,
                             "the page never names a file of this machine")
        floats = self.convert(self.wav("page.wav", 16, rate=48000), "float.wav", "-c:a", "pcm_f32le")
        self.assertEqual(self.send(surface, 0, floats).json(), {"ok": True, "error": "", "audio": []})
        refused = self.send(surface, 1, self.convert(self.wav(), "phone.webm", "-c:a", "libopus")).json()
        self.assertFalse(refused["ok"])
        self.assertIn("lossy", refused["error"])
        self.assertEqual(self.send(cast, 0, floats).status_code, 404)
        self.assertEqual(self.send(surface, 7, floats).json()["ok"], False)
        self.assertEqual(self.client.post(f"/api/job-surfaces/{surface}/recording", params={"position": 0}, content=b"x",
                                          headers={"Origin": "https://elsewhere.example"}).status_code, 403)
        uploads = self.server.jobs.uploads.root
        self.assertEqual(list(uploads.iterdir()), [], "nothing sent is left lying about")
        view = self.client.get(f"/api/job-surfaces/{surface}").json()
        self.assertEqual([clip["recorded"] for clip in view["clips"]], [True, False, False])
        self.assertIn("48 kHz, 32-bit uncompressed", view["clips"][0]["state"])
        self.assertIn("Only clip 1 is recorded", view["save_question"])
        heard = self.post(f"/api/job-surfaces/{surface}/editor", {"action": "listen", "values": {"position": 0}}).json()
        played = self.client.get(heard["audio"][0])
        self.assertEqual((played.status_code, played.headers["content-type"]), (200, "audio/flac"))
        # The page is closed and opened again: the clip is still there.
        self.post(f"/api/flows/{step['flow_id']}", {"ask_id": step["ask"]["ask_id"], "answer": None})
        step = self.open_editor(cast, ["From recordings", "Go on with"])
        surface = step["ask"]["surface_id"]
        for position in (1, 2):
            self.assertTrue(self.send(surface, position, self.wav(f"{position}.wav", 15 + position)).json()["ok"])
        ending = self.post(f"/api/flows/{step['flow_id']}", {"ask_id": step["ask"]["ask_id"], "answer": "save"}).json()
        self.assertEqual(ending["result"]["kind"], "run", ending)
        self.assertTrue(wait_for(lambda: "Page reader" in [voice["name"] for voice in self.library.voices()], 30),
                        self.server.jobs.surfaces[cast].latest["log"])
        made = self.shared_voice("Page reader")
        self.assertEqual((clip_count(made), scripts(made), made["accent"]), (3, list(recorded_voices.SCRIPTS), "Welsh accent"))
        self.assertTrue(wait_for(lambda: "Page reader" in [
            row["label"] for row in self.server.jobs.surfaces[cast].latest["rows"]], 20))

    def test_only_this_page_may_use_the_microphone(self):
        policy = self.client.get("/").headers["permissions-policy"]
        self.assertIn("microphone=(self)", policy)
        self.assertIn("camera=()", policy)


class CommandTests(RecordedVoiceFixture):
    def run_command(self, *argv, stdin=""):
        from epub_tts_narrator.renderer import cli
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "load_config", return_value=self.config), \
                mock.patch("sys.stdin", io.StringIO(stdin)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["add-shared-voice", "--name", "Old innkeeper", "--description", "Warm and slow.", *argv])
        return code, out.getvalue() + err.getvalue()

    def test_files_and_words_make_the_voice(self):
        words = self.given / "words.txt"
        words.write_text(" ".join(["word"] * 20) + "\n")
        paths = [self.wav(f"{number}.wav", 8 + number) for number in range(3)]
        code, said = self.run_command("--accent", "Welsh accent",
                                      *(part for path in paths for part in ("--clip", str(path), f"@{words}")))
        self.assertEqual(code, 0, said)
        self.assertIn("with 3 clips", said)
        self.assertEqual(self.shared_voice("Old innkeeper")["accent"], "Welsh accent")
        code, said = self.run_command("--clip", str(paths[0]), f"@{words}")
        self.assertEqual(code, 2)
        self.assertIn("Old innkeeper", said)

    def test_a_warning_needs_a_yes_and_a_lossy_file_is_never_taken(self):
        short = self.wav("short.wav", 3)
        code, said = self.run_command("--clip", str(short), WORDS[0])
        self.assertEqual(code, 2)
        self.assertIn("only 3 seconds", said)
        self.assertNotIn("Old innkeeper", [voice["name"] for voice in self.library.voices()])
        self.assertEqual(self.run_command("--yes", "--clip", str(short), WORDS[0])[0], 0)
        self.library.remove(self.shared_voice("Old innkeeper")["id"])
        lossy = self.convert(self.wav(), "a.mp3")
        code, said = self.run_command("--yes", "--clip", str(lossy), WORDS[0])
        self.assertEqual(code, 2)
        self.assertIn("lossy", said)


if __name__ == "__main__":
    unittest.main()
