"""``serve`` owns its machine's speech models: loaded when asked for, one at a time, switched only when unused.

The seat, the server, its HTTP and the designers' processes are real; every model is a stand-in.
"""

from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import http.client
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from epub_tts_narrator.renderer import auto_serve, speech_memory
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.config import DEFAULTS, load_config
from epub_tts_narrator.renderer.engines import EngineError
from epub_tts_narrator.renderer.fish_http import FishHTTPEngine, FishHTTPError
from epub_tts_narrator.renderer.local_designers import CHANGERS, SPECS
from epub_tts_narrator.renderer.local_server_command import describe
from epub_tts_narrator.renderer.model_seat import AskerGone, InUse, ModelSeat, SeatClosed, SeatModel
from epub_tts_narrator.renderer.served_designers import ModelJob, ServedDesigner
from epub_tts_narrator.renderer.server import make_server
from epub_tts_narrator.renderer.voice_design import create_designer
from epub_tts_narrator.renderer.workflow import DesignerUnavailable
from epub_tts_narrator.renderer.zonos_voice import SMALL, Maker, make_tuning
from epub_tts_narrator import ui_flows
from epub_tts_narrator.tui_jobs import CANCELLED, DONE, JobQueue
import local_server_guard
import test_renderer_local_designers as local_designer_tests  # as a module: its tests are not run twice
from test_renderer_local_designers import alive
from test_renderer_server_idle import FakeServeEngine, wav_bytes


def until(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("it never happened")
        time.sleep(0.005)


class SeatTests(unittest.TestCase):
    def setUp(self):
        self.loaded, self.history, self.said, self.leaves = [], [], [], []
        self.now = 1000.0
        self.seat = ModelSeat(idle_seconds=60, notify=self.said.append, clock=lambda: self.now)
        self.addCleanup(self.seat.stop)
        self.drama3 = self.model("drama-3", "Drama 3", shared=True)
        self.qwen, self.moss = self.model("qwen3", "Qwen3-TTS"), self.model("moss", "MOSS")

    def model(self, name, label, **options):
        def load():
            self.assertEqual(self.loaded, [], "two models at once")
            self.loaded.append(name)
            self.history.append(name)
        return SeatModel(name, label, load, lambda: self.loaded.remove(name) if name in self.loaded else None, **options)

    def asking(self, model, **options):
        """Another thread asks for ``model``: ``(told, entered, leave)``."""
        told, entered, leave, failed = [], threading.Event(), threading.Event(), []

        def ask():
            try:
                with self.seat.use(model, tell=told.append, **options):
                    entered.set()
                    leave.wait(10)
            except Exception as error:
                failed.append(error)
        thread = threading.Thread(target=ask, daemon=True)
        thread.start()
        self.leaves.append(leave)
        self.addCleanup(thread.join, 10)
        self.addCleanup(lambda: [leave.set() for leave in self.leaves] and self.seat.stop())
        return told, entered, leave, failed, thread

    def use(self, model, **options):
        with self.seat.use(model, **options):
            self.assertEqual(self.loaded, [model.name])

    def test_nothing_is_loaded_until_asked_for_and_an_unused_model_makes_room(self):
        self.assertEqual((self.loaded, self.seat.status()["state"]), ([], "empty"))
        self.use(self.drama3)
        self.now += 61
        self.use(self.qwen, job=True)
        self.use(self.drama3)
        self.assertEqual(self.history, ["drama-3", "qwen3", "drama-3"])

    def test_a_request_under_way_and_the_minute_after_it_keep_the_model(self):
        _, entered, leave, _, _ = self.asking(self.drama3)
        self.assertTrue(entered.wait(5))
        told, ready, _, _, _ = self.asking(self.qwen, job=True)
        until(lambda: told)
        self.assertEqual(told, ["Drama 3 is in use (a render, a cast or a preview); Qwen3-TTS waits until it has been "
                                "unused for 60 seconds."])
        self.now += 500
        self.assertFalse(ready.wait(0.6), "a long request is not cut off")
        leave.set()
        self.assertFalse(ready.wait(0.6), "a render between two requests is still using it")
        self.now += 40
        self.use(self.drama3)                      # the render's next request does not wait behind the designer
        self.now += 40
        self.assertFalse(ready.wait(0.6))
        status = self.seat.status()
        self.assertTrue(status["in_use"])
        self.assertEqual([item["model"] for item in status["waiting"]], ["qwen3"])
        self.assertIn("Drama 3 is loaded, in use; Qwen3-TTS has waited", status["words"])
        self.now += 21
        self.assertTrue(ready.wait(5))
        self.assertEqual(self.history, ["drama-3", "qwen3"])

    def test_a_voice_keeps_its_model_between_recordings_and_then_whoever_waited_is_next(self):
        _, making, voice_made, _, _ = self.asking(self.qwen, job=True)
        self.assertTrue(making.wait(5))
        self.now += 1000                           # its words are being checked: no request runs
        told, render, _, _, _ = self.asking(self.drama3)
        until(lambda: told)
        self.assertIn("Qwen3-TTS is making a voice; Drama 3 waits until that voice is done.", told)
        _, next_voice, _, _, _ = self.asking(self.qwen, job=True)
        self.assertFalse(render.wait(0.6))
        voice_made.set()
        self.assertTrue(render.wait(5), "no minute's wait: the voice said it was done")
        self.assertFalse(next_voice.wait(0.3), "a list of voices does not keep the render out")
        self.assertEqual(self.history, ["qwen3", "drama-3"])

    def test_a_list_of_voices_nobody_interrupts_loads_its_model_once(self):
        for _ in range(3):
            self.use(self.qwen, job=True)
        self.assertEqual(self.history, ["qwen3"])

    def test_giving_up_and_stopping_end_a_wait(self):
        _, entered, _, _, _ = self.asking(self.drama3)
        self.assertTrue(entered.wait(5))
        gone = threading.Event()
        told, _, _, failed, thread = self.asking(self.qwen, job=True, gone=gone.is_set)
        until(lambda: told)
        gone.set()
        thread.join(5)
        self.assertIsInstance(failed[0], AskerGone)
        self.assertEqual(self.seat.status()["waiting"], [])
        told, _, _, failed, thread = self.asking(self.moss, job=True)
        until(lambda: told)
        self.seat.stop()
        thread.join(5)
        self.assertIsInstance(failed[0], SeatClosed)
        self.assertEqual(self.history, ["drama-3"])

    def test_a_failed_load_leaves_the_seat_empty_and_usable(self):
        def fail():
            self.loaded.append("broken")
            raise RuntimeError("the text being read")
        broken = SeatModel("broken", "Broken", fail, lambda: self.loaded.remove("broken"))
        self.use(self.drama3)
        self.now += 61
        with self.assertRaisesRegex(RuntimeError, "the text"):
            self.use(broken, job=True)
        self.assertEqual((self.loaded, self.seat.status()["state"]), ([], "empty"))
        self.assertNotIn("the text", " ".join(self.said))
        self.use(self.drama3)
        self.assertEqual(self.history, ["drama-3", "drama-3"])

    def test_a_model_that_will_not_unload_is_unloaded_before_anything_else_loads(self):
        works = threading.Event()

        def unload():
            if not works.is_set():
                raise RuntimeError("stuck")
            self.loaded.remove("moss")
        self.moss.unload = unload
        self.use(self.moss, job=True)
        with self.assertRaisesRegex(RuntimeError, "stuck"):
            self.use(self.qwen, job=True)
        with self.assertRaisesRegex(RuntimeError, "stuck"):
            self.use(self.qwen, job=True)
        self.assertEqual(self.history, ["moss"])
        works.set()
        self.use(self.qwen, job=True)

    def test_every_model_unloads_after_a_minute_unused(self):
        for model, job in ((self.drama3, False), (self.qwen, True)):
            with self.subTest(model.name):
                self.use(model, job=job)
                self.now += 59
                time.sleep(0.6)
                self.assertEqual(self.loaded, [model.name])
                self.now += 1
                until(lambda: self.seat.status()["state"] == "empty")
                self.assertEqual(self.loaded, [])

    def test_unloading_on_demand(self):
        self.assertIsNone(self.seat.unload())
        self.use(self.drama3)
        self.assertEqual(self.seat.unload(), "Drama 3", "no request runs, so the minute does not have to pass")
        self.assertEqual(self.loaded, [])
        for model, job, words in ((self.drama3, False, "working on 1 request"), (self.qwen, True, "making a voice")):
            with self.subTest(model.name), self.seat.use(model, job=job):
                with self.assertRaisesRegex(InUse, words):
                    self.seat.unload()
                self.assertEqual(self.loaded, [model.name])
            self.seat.unload()

    def test_many_askers_never_load_two(self):
        self.seat = ModelSeat(idle_seconds=0.01)
        self.addCleanup(self.seat.stop)

        def ask(index):
            model = (self.drama3, self.qwen, self.moss)[index % 3]
            with self.seat.use(model, job=model is not self.drama3):
                self.assertEqual(self.loaded, [model.name])
                time.sleep(0.002)
        with ThreadPoolExecutor(12) as pool:
            for future in [pool.submit(ask, index) for index in range(60)]:
                future.result(60)


class ServedDrama(FakeServeEngine):
    """Drama 3's stand-in, which holds the speech-model lock while it is loaded as the real engine does."""

    capabilities = {"voice_design": True}
    hold = None
    fails = False

    def warmup(self):
        if self.fails:
            raise EngineError("the weights are damaged")
        if self.hold is None:
            self.calls.append("LOAD")
            self.hold = speech_memory.hold_for_drama3(wait=0)

    def close(self):
        hold, self.hold = self.hold, None
        if hold is not None:
            hold.release()


class ServerCase(local_designer_tests.FakeModel):
    idle = 0.4

    def setUp(self):
        super().setUp()
        self.events = []
        self.engine = ServedDrama()
        self.config = deepcopy(DEFAULTS)
        self.config["server"].update(host="127.0.0.1", port=0, api_key="test-key", model_idle_seconds=self.idle)
        self.config["verification"]["model"] = ""
        for name in (*SPECS, *CHANGERS):
            self.config[name] = self.settings
        self.server = make_server(self.config, self.engine, notify=self.events.append)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]

    def designer(self, name="qwen3", **options):
        designer = ServedDesigner(name, self.settings, self.config, resolve=self.found, **options)
        self.addCleanup(designer.close)
        return designer

    def found(self, config, notify=None):
        return f"http://127.0.0.1:{self.port}", "test-key"

    def drama(self, name="take", **settings):
        client = FishHTTPEngine({"url": f"http://127.0.0.1:{self.port}/v1/tts", "protocol": "fish_inline",
                                 "name": "local-serve", "model": "drama-3", "api_key": "test-key", **settings},
                                sampling={"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048})
        reference = self.root / "reference-recording.wav"
        reference.write_bytes(wav_bytes())
        voice = {"kind": "reference", "reference_audio": str(reference), "reference_text": "The words."}
        return client.synthesize("Good evening.", voice, self.root / f"{name}.wav", seed=1)

    def health(self):
        return self.ask("GET", "/health")[1]

    def ask(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, json.dumps(body) if body is not None else None,
                           {"Authorization": "Bearer test-key", "Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())


class ServerTests(ServerCase):
    def test_the_server_starts_empty_loads_when_asked_and_unloads_while_it_goes_on(self):
        self.assertEqual(self.health()["models"]["state"], "empty")
        self.assertEqual(self.health()["models"]["available"], ["drama-3", *SPECS, "zonos3_mini"])
        self.assertEqual(self.engine.calls, [])
        self.drama()
        self.assertEqual(self.health()["models"]["loaded"], "drama-3")
        until(lambda: self.health()["models"]["state"] == "empty")
        self.assertIsNone(self.engine.hold)
        self.drama("another-take")
        self.assertEqual(self.engine.calls.count("LOAD"), 2)

    def test_a_voice_is_made_by_the_server_and_drama_3_comes_back(self):
        self.drama()
        designer, said = self.designer(), []
        designer._notify = said.append
        first, second = self.root / "first-clip.wav", self.root / "second-clip.wav"
        metadata = designer.create_voice("A warm voice.", "The lantern was lit.", first, seed=7)
        self.assertIsNone(self.engine.hold, "Drama 3 is out of memory first")
        self.assertEqual((metadata["seed"], metadata["designer"]), (7, designer.identity))
        designer.speak_clip("A warm voice.", "She walked home.", second, seed=8,
                            first={"audio": str(first), "text": "The lantern was lit."})
        made, continued = self.calls()
        self.assertEqual((made["pid"], continued["op"]), (continued["pid"], "continue"))
        self.assertTrue(continued["first_audio_present"])
        self.assertIn("Drama 3 is in use", said[0])
        self.assertIn("making a voice", self.health()["models"]["words"])
        with ThreadPoolExecutor(1) as pool:
            take = pool.submit(self.drama, "waiting-take")
            until(lambda: self.health()["models"]["waiting"])
            self.assertFalse(take.done())
            designer.release_model()
            take.result(20)
        self.assertFalse(alive(made["pid"]))
        self.assertEqual(self.engine.calls.count("LOAD"), 2)
        logged = " ".join(self.events)
        for words in ("lantern", "warm voice", "walked home"):
            self.assertNotIn(words, logged)

    def maker(self, tuning, *, clips=2):
        """What casting asks for a changed voice's clips, its model on this server."""
        recordings = []
        for index in range(clips):
            path = self.root / f"mara-clip-{index + 1}.wav"
            path.write_bytes(wav_bytes())
            recordings.append({"audio": path, "text": f"Script {index + 1}.", "seconds": index})
        with patch("epub_tts_narrator.renderer.served_designers.uses_speech_server", return_value=True), \
                patch("epub_tts_narrator.renderer.auto_serve.switching_server", self.found):
            maker = Maker(self.config, recordings, tuning)
        self.addCleanup(maker.release_model)
        return maker

    def test_a_changed_voice_is_made_by_the_server_in_drama_3s_place(self):
        self.drama()
        with patch("epub_tts_narrator.renderer.auto_serve.switching_server", self.found):
            mini = self.maker(make_tuning({"age": 2}))
            for seed in (1, 2):
                made = mini.speak_clip(None, f"The lantern was lit {seed}.", self.root / f"older-{seed}.wav", seed=seed)
            self.assertIsNone(self.engine.hold, "Drama 3 is out of memory first")
            mini.release_model()
            small = self.maker(make_tuning({"instruction": "Much older.", "variation": 1.0}, SMALL))
            small.speak_clip(None, "The lantern was lit.", self.root / "small.wav", seed=3, first={"audio": "its own"})
            small.release_model()
        first, second, third = self.calls()
        self.assertEqual((first["op"], first["controls"], len(first["clips"])), ("change", {"identity.age": 2}, 2))
        self.assertEqual(first["pid"], second["pid"], "loaded once for the whole voice")
        self.assertEqual((made["seed"], made["designer"]["engine"], mini.identity["engine"]),
                         (2, "zonos3_mini_voice_design", "zonos3_mini"))
        # ZONOS3-Small hears the main voice's longest clip with its script, never the changed voice's own first one.
        self.assertEqual((third["op"], third["description"], third["first_text"], third["first_audio_present"]),
                         ("continue", "Much older.", "Script 2.", True))
        self.assertEqual(small.identity["temperature"], 1)
        self.drama("another-take")
        self.assertNotIn("lantern", " ".join(self.events))

    def test_a_model_is_asked_only_for_what_it_does(self):
        clip = wav_bytes()
        with closing(ModelJob(f"http://127.0.0.1:{self.port}", "test-key", "zonos3_mini", {})) as job:
            for op, values, audio in (("design", {"description": "Warm.", "text": "Hello.", "seed": 1}, {}),
                                      ("change", {"tuning": {"engine": "zonos3_mini", "values": {"age": 99}},
                                                  "text": "Hello.", "seed": 1}, {"clip-01": clip}),
                                      ("change", {"tuning": {"engine": "zonos3_mini", "values": {"age": 1}},
                                                  "text": "Hello.", "seed": 1}, {})):
                with self.subTest(op=op), self.assertRaisesRegex(EngineError, "takes change"):
                    job.ask(op, values, audio, 10)
        self.assertEqual(self.calls(), [])

    def test_a_changed_voice_and_a_take_wait_for_each_other(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        self.engine.gate = (entered, release)
        with patch("epub_tts_narrator.renderer.auto_serve.switching_server", self.found), ThreadPoolExecutor(2) as pool:
            mini = self.maker(make_tuning({"age": 2}))
            take = pool.submit(self.drama)
            self.assertTrue(entered.wait(10))
            clip = pool.submit(mini.speak_clip, None, "The lantern was lit.", self.root / "older.wav", seed=1)
            until(lambda: self.health()["models"]["waiting"])
            self.assertFalse(clip.done())
            self.assertEqual(self.calls(), [], "ZONOS3-Mini is not started while Drama 3 speaks")
            self.assertIsNotNone(self.engine.hold)
            release.set()
            take.result(20)
            clip.result(20)
            self.assertIsNone(self.engine.hold)

            self.engine.gate = None
            later = pool.submit(self.drama, "later-take")
            until(lambda: self.health()["models"]["waiting"])
            self.assertFalse(later.done())
            self.assertEqual(self.engine.calls.count("LOAD"), 1, "Drama 3 is not loaded while the voice is open")
            self.assertTrue(alive(self.calls()[0]["pid"]))
            mini.release_model()
            later.result(20)
        self.assertFalse(alive(self.calls()[0]["pid"]))
        self.assertEqual(self.engine.calls.count("LOAD"), 2)

    def test_a_take_waits_for_a_voice_longer_than_its_own_time_limit(self):
        from epub_tts_narrator.renderer import server
        designer = self.designer()
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        with patch.object(server, "HEARTBEAT_SECONDS", 0.2), ThreadPoolExecutor(1) as pool:
            take = pool.submit(self.drama, "patient-take", timeout_seconds=1)
            until(lambda: self.health()["models"]["waiting"])
            time.sleep(2.5)
            self.assertFalse(take.done())
            self.assertEqual(sum("queued" in event for event in self.events), 1, "it kept its place")
            designer.release_model()
            take.result(20)

    def test_a_client_that_disappears_ends_its_job_and_its_recording(self):
        designer = self.designer()
        with ThreadPoolExecutor(1) as pool:
            making = pool.submit(designer.create_voice, "A voice.", "It HANGS.", self.root / "take.wav", seed=1)
            until(self.calls)
            designer._job.close()                          # what a killed program's connection does
            with self.assertRaises(EngineError):
                making.result(20)
        until(lambda: not self.health()["models"]["in_use"])
        self.assertFalse(alive(self.calls()[0]["pid"]))
        self.designer().create_voice("A voice.", "Good.", self.root / "next.wav", seed=2)

    def test_a_designer_that_fails_leaves_the_server_usable(self):
        (self.checkpoint / "load-fails").touch()
        with self.assertRaisesRegex(EngineError, "could not load: ValueError: these weights"):
            self.designer().create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        self.assertEqual(self.health()["models"]["state"], "empty")
        self.drama()
        (self.checkpoint / "load-fails").unlink()
        designer = self.designer()
        with self.assertRaisesRegex(EngineError, "length limit"):
            designer.create_voice("A voice.", "It FAILS.", self.root / "one.wav", seed=1)
        self.assertFalse((self.root / "one.wav").exists())
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=2)

    def test_drama_3_failing_to_load_is_said_and_the_server_stays_usable(self):
        self.engine.fails = True
        with self.assertRaisesRegex(FishHTTPError, "weights are damaged"):
            self.drama()
        self.designer().create_voice("A voice.", "One.", self.root / "one.wav", seed=1)

    def test_another_program_holding_a_model_is_the_safety_net(self):
        elsewhere = speech_memory.hold_for_drama3()
        with self.assertRaisesRegex(DesignerUnavailable, "loads it itself"):
            self.designer().create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        elsewhere.release()
        self.assertEqual(self.calls(), [])

    def test_a_model_not_installed_is_refused_before_anything_is_unloaded(self):
        self.drama()
        with patch("epub_tts_narrator.renderer.local_designers.not_installed", return_value="It is not installed"):
            status, body = self.ask("POST", "/v1/jobs", {"model": "moss", "options": {}})
            self.assertEqual((status, body["error"]["unavailable"]), (400, True))
        for body in ({"model": "other", "options": {}}, {"model": "qwen3", "options": {"checkpoint": "/x"}},
                     {"model": "qwen3", "options": {"temperature": 9}}, {"model": "qwen3"}):
            self.assertEqual(self.ask("POST", "/v1/jobs", body)[0], 400)
        self.assertIsNotNone(self.engine.hold)

    def test_unloading_on_demand_is_refused_while_a_voice_is_made(self):
        self.assertEqual(self.ask("POST", "/v1/models/unload"), (200, {"unloaded": []}))
        designer = self.designer()
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        status, body = self.ask("POST", "/v1/models/unload")
        self.assertEqual((status, body["error"]["message"]), (409, "Qwen3-TTS is making a voice."))
        designer.release_model()
        until(lambda: self.ask("POST", "/v1/models/unload")[0] == 200)
        self.assertFalse(alive(self.calls()[0]["pid"]))
        self.assertEqual(self.health()["models"]["state"], "empty")

    def test_waiting_designers_leave_the_render_its_places(self):
        entered, release = self.engine.gate = threading.Event(), threading.Event()
        release.wait = lambda seconds: threading.Event.wait(release, 30)
        with ThreadPoolExecutor(12) as pool:
            try:
                running = pool.submit(self.drama, "running-take")
                self.assertTrue(entered.wait(5))
                jobs = [pool.submit(self.designer(name).create_voice, "A voice.", "One.", self.root / f"{index}.wav",
                                    seed=1) for index, name in enumerate([*SPECS] * 2)]
                until(lambda: len(self.health()["models"]["waiting"]) == len(jobs))
                more = pool.submit(self.drama, "next-take")    # not refused as a full queue
                until(lambda: self.health()["work"]["requests"] == len(jobs) + 2)
                # With every place in the queue taken, the state can still be asked; more speech is turned away.
                time.sleep(0.1)
                places = 0
                while self.server.admission.acquire(blocking=False):
                    places += 1
                self.assertEqual(self.health()["models"]["loaded"], "drama-3")
                self.assertEqual(self.ask("POST", "/v1/tts", {"text": "x"})[0], 503)
                self.server.admission.release(places)
                self.server.seat.stop()
                for job in jobs:
                    with self.assertRaises(EngineError):
                        job.result(20)
            finally:
                self.server.seat.stop()
                release.set()
            running.result(20), more.result(20)

    def test_a_stopping_server_ends_the_jobs_and_their_models(self):
        designer = self.designer()
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        self.assertEqual(self.ask("POST", "/v1/shutdown")[0], 409)
        self.server.shutdown()
        self.server.server_close()
        self.assertFalse(alive(self.calls()[0]["pid"]))

    def test_the_status_command_and_the_render_screen_say_what_is_loaded(self):
        from epub_tts_narrator.run_shell_model import RunModel
        self.drama()
        status = {"port": self.port, "log": "x", "idle_timeout_seconds": 600, "state": "ready", "health": self.health()}
        self.assertIn("memory: Drama 3 is loaded, in use; a model is unloaded after 0.4s without use",
                      "\n".join(describe(status)))
        client = FishHTTPEngine({"url": f"http://127.0.0.1:{self.port}/v1/tts", "protocol": "fish_inline",
                                 "name": "local", "model": "drama-3", "api_key": "test-key"})
        self.designer().create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        nodes = [{"name": "this Mac", "role": "speech", "work": client.work_status()}]
        self.assertEqual(RunModel.node_states(nodes), {"this Mac": "Qwen3-TTS is loaded, making a voice"})


class WaitingInACastTests(ServerCase):
    idle = 30

    def test_a_waiting_job_says_why_and_can_be_cancelled(self):
        self.drama()
        queue = JobQueue()
        self.addCleanup(queue.close)
        job = queue.submit("Generate Mara", lambda: self.designer().create_voice(
            "A voice.", "One.", self.root / "one.wav", seed=1))
        until(lambda: job.waiting)
        self.assertIn("Drama 3 is in use", job.waiting)
        self.assertEqual(queue.cancel_waiting(), [job])
        self.assertTrue(queue.wait_idle(10))
        self.assertEqual((job.state, job.waiting, self.calls()), (CANCELLED, None, []))
        until(lambda: not self.health()["models"]["waiting"])
        self.assertIsNotNone(self.engine.hold, "Drama 3 was never touched")
        self.server.seat.unload()
        self.assertEqual(self.found(None)[1], "test-key")
        again = queue.retry(job.job_id)
        self.assertTrue(queue.wait_idle(20))
        self.assertEqual(again.state, DONE, again.error)
        self.assertEqual(queue.cancel_waiting(), [])


class CastScreenTests(ServerCase):
    idle = 30

    def controller(self):
        from epub_tts_narrator.renderer.cast_tui_model import SAVE_LANE, CastController
        session = SimpleNamespace(config={**self.config, "server": {**self.config["server"], "port": self.port}},
                                  notify=None, notify_choice=None)
        ctl = CastController.__new__(CastController)
        ctl.session, ctl.jobs, ctl._lock = session, JobQueue(), threading.RLock()
        ctl.jobs.add_independent_lane(SAVE_LANE)
        self.addCleanup(ctl.jobs.close)
        ctl.said, ctl.log = [], lambda text, *_: ctl.said.append(text)
        patcher = patch("epub_tts_narrator.renderer.served_designers.uses_speech_server", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        return ctl

    @local_server_guard.allow("asks this test's own server")
    def test_unloading_from_the_cast_and_the_words_it_shows(self):
        from epub_tts_narrator.renderer.served_designers import model_words
        ctl = self.controller()
        self.drama()
        self.assertEqual(model_words(ctl.session.config), "Drama 3 is loaded, in use")
        ctl.unload_speech_model()
        self.assertTrue(ctl.jobs.wait_idle(10))
        self.assertEqual(ctl.said, ["Unloaded: Drama 3"])
        self.assertEqual(model_words(ctl.session.config), "no speech model is loaded")
        designer = self.designer()
        designer.create_voice("A voice.", "One.", self.root / "one.wav", seed=1)
        refused = ctl.unload_speech_model()
        self.assertTrue(ctl.jobs.wait_idle(10))
        self.assertIn("Not unloaded: Qwen3-TTS is making a voice.", refused.error)

    def test_a_cast_on_the_shared_server_takes_no_model_place_on_the_web(self):
        from epub_tts_narrator import tui_support
        claims = []
        with patch.object(tui_support, "_MODEL_HOST", lambda: claims.append(1)):
            with tui_support.shares_speech_server():
                tui_support.claim_speech_model()
            self.assertEqual(claims, [])
            tui_support.claim_speech_model()
        self.assertEqual(claims, [1])


class OlderServerTests(unittest.TestCase):
    """A server from before the models were switched says nothing of them in ``/health``."""

    def setUp(self):
        self.old = {"protocol": "audiobook-fish-v2", "model": "drama-3", "code_changed": [], "idle_seconds": 5.0,
                    "work": {"requests": 0}}
        from epub_tts_narrator.renderer.fish_http import PROTOCOL
        self.old["protocol"] = PROTOCOL
        self.config = {"server": {"port": 8123, "api_key": "k"}, "engine": {"type": "drama3_mlx"}}

    def test_it_is_waited_for_while_in_use_and_then_replaced(self):
        states = [{**self.old, "work": {"requests": 2}, "idle_seconds": 0.0}, self.old, {**self.old, "idle_seconds": 61.0}]
        stopped, said = [], []

        def probe(port, **_):
            if stopped:
                return {**self.old, "models": {}}
            return states.pop(0) if len(states) > 1 else states[0]
        with (patch.object(auto_serve, "_probe", probe), patch.object(auto_serve, "SPAWN_POLL_SECONDS", 0.01),
              patch.object(auto_serve, "stop_server", lambda config: stopped.append(len(states)))):
            self.assertEqual(auto_serve.switching_server(self.config, notify=said.append),
                             ("http://127.0.0.1:8123", "k"))
        self.assertEqual(stopped, [1], "only once it had been unused for a minute")
        self.assertEqual(sum("cannot switch models, and it is in use" in words for words in said), 1)

    def test_drama_3_still_uses_it_and_unloading_says_it_is_too_old(self):
        with patch.object(auto_serve, "_probe", return_value=self.old):
            with local_server_guard.allowed("builds a client only; nothing is sent"):
                self.assertEqual(auto_serve.resolve_small_job_engine(self.config).url, "http://127.0.0.1:8123/v1/tts")
            with self.assertRaisesRegex(auto_serve.AutoServeError, "older code that cannot unload"):
                auto_serve.unload_models(self.config)


class SettingsTests(unittest.TestCase):
    def test_who_runs_a_designer(self):
        config = {**deepcopy(DEFAULTS), "_config_path": "/x/epub-tts-narrator.toml"}
        self.assertIsInstance(create_designer({"type": "qwen3"}, config), ServedDesigner)
        config["server"]["auto_start"] = False
        self.assertNotIsInstance(create_designer({"type": "qwen3"}, config), ServedDesigner)

    def test_the_idle_setting_is_checked(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epub-tts-narrator.toml"
            base = '[engine]\ncheckpoint = "models/drama"\n[verification]\nmodel = "models/asr"\n[server]\n'
            path.write_text(base)
            self.assertEqual(load_config(path)["server"]["model_idle_seconds"], 60)
            path.write_text(base + "model_idle_seconds = -1\n")
            with self.assertRaisesRegex(ValueError, "server.model_idle_seconds"):
                load_config(path)


class CastingOnTheServerTests(local_designer_tests.CastingWithLocalDesignersTests, ServerCase):
    """Casting's own tests again, with its designers on the server."""

    def setUp(self):
        super().setUp()      # its own book and engine, over ServerCase's server
        self.config["server"]["port"] = self.port
        patcher = patch("epub_tts_narrator.renderer.served_designers.uses_speech_server", return_value=True)
        # The server unloads a designer by itself soon after its voice is done.
        ended = patch.object(local_designer_tests, "alive", lambda pid: until(lambda: not alive(pid)))
        found = patch("epub_tts_narrator.renderer.auto_serve.switching_server", self.found)
        for item in (patcher, ended, found):
            item.start()
            self.addCleanup(item.stop)


@unittest.skipUnless(local_designer_tests.FFMPEG, "FFmpeg is required for casting integration")
class SharedVoicesOnTheServerTests(ServerCase):
    """New voices made in the shared voices' cast (``shared_casting``), by its own questions: every one is the server's."""

    SCRIPTS = ("The harbor lay quiet under the morning fog.", "Nobody had crossed the bridge since winter.")

    def setUp(self):
        super().setUp()
        self.config["voices"]["shared_directory"] = str(self.root / "shared-voices")
        self.config["render"].update(max_attempts=2, ffmpeg=local_designer_tests.FFMPEG,
                                     ffprobe=local_designer_tests.FFPROBE or "ffprobe")
        self.config["quality"] = local_designer_tests.validate_policy({})
        self.config["verification"]["model"] = str(self.root / "asr-model")
        for item in (patch("epub_tts_narrator.renderer.served_designers.uses_speech_server", return_value=True),
                     patch("epub_tts_narrator.renderer.auto_serve.switching_server", self.found),
                     patch("epub_tts_narrator.renderer.cast_flows.not_installed", return_value=None),
                     patch("epub_tts_narrator.renderer.local_designers.LocalDesigner.check")):
            item.start()
            self.addCleanup(item.stop)

    @contextmanager
    def controller(self):
        from cast_tui_fixtures import FakePlayer
        from epub_tts_narrator.renderer.shared_casting import SharedCastController, SharedCastingSession, Workspace
        workspace = Workspace(self.config)
        with workspace.opened():
            session = SharedCastingSession(
                workspace, self.config, engine_factory=lambda _: local_designer_tests.DramaEngine({}),
                verifier_factory=lambda *_, **__: local_designer_tests.SpokenWordsVerifier(self.calls),
                notify=self.events.append)
            controller = SharedCastController(session, FakePlayer(), describe_error=str)
            try:
                controller.startup(playback_copies=False)
                yield controller
            finally:
                controller.close()
                session.close()

    def begin(self, controller, *answers):
        """Answer ``n``'s questions and start what they ask for."""
        flow, item = ui_flows.begin(controller.flows["new_voice"].flow, controller, None)
        for answer in answers:
            self.assertIsInstance(item, ui_flows.Ask, getattr(item, "reason", item))
            item = flow.answer(answer(item) if callable(answer) else answer)
        self.assertIsInstance(item, ui_flows.Run, getattr(item, "reason", item))
        item.work()

    def finish(self, controller):
        self.assertTrue(controller.jobs.wait_idle(30))
        self.assertEqual([job.error for job in controller.jobs.failures()], [])
        controller.refresh()

    def test_every_way_of_making_one_waits_for_drama_3_and_runs_on_the_server(self):
        def older(ask):
            draft = ask.args["draft"]
            draft.values["age"] = 3
            return draft
        initial, first = (lambda ask: ask.initial), (lambda ask: ask.choices[0].value)
        with self.controller() as controller, ThreadPoolExecutor(1) as pool:
            base = lambda _: next(row["voice_id"] for row in controller.rows if row["characters"] == ["Innkeeper"])
            ways = (("design", ("description", "Innkeeper", "An old man.", "", "", "own", *self.SCRIPTS, "", "qwen3")),
                    ("change", ("voice", base, "Older innkeeper", "", initial, "zonos3_mini", older)),
                    ("continue", ("voice", base, "Texan innkeeper", "Texan accent", initial, SMALL, initial, first)))
            for number, (op, answers) in enumerate(ways):
                with self.subTest(op=op):
                    before = len(self.calls())
                    entered, release = threading.Event(), threading.Event()
                    self.addCleanup(release.set)
                    self.engine.gate = (entered, release)
                    take = pool.submit(self.drama, f"take-{number}")
                    self.assertTrue(entered.wait(10))
                    self.begin(controller, *answers)
                    until(lambda: self.health()["models"]["waiting"])
                    self.assertEqual(len(self.calls()), before, "no model is started while Drama 3 speaks")
                    release.set()
                    take.result(20)
                    self.finish(controller)
                    made = self.calls()[before:]
                    self.assertEqual(made[0]["op"], op)
                    # Each is only a try until a person uses it; then it can also be the voice another starts from.
                    row = next(row for row in controller.rows if row["characters"] == [answers[2 if op != "design" else 1]])
                    self.assertFalse(row["published"])
                    controller.keep(row, row["candidates"][-1]["candidate_id"])
                    self.finish(controller)
                    self.assertEqual([call["text"] for call in made], list(self.SCRIPTS))
                    self.assertEqual(len({call["pid"] for call in made}), 1, "one model for the whole voice")
                    until(lambda: not alive(made[0]["pid"]))
            self.assertEqual({row["characters"][0]: row["published"] for row in controller.rows},
                             {"Innkeeper": True, "Older innkeeper": True, "Texan innkeeper": True})
            self.assertEqual(self.engine.calls.count("LOAD"), 3, "Drama 3 made room each time")


for _name in dir(local_designer_tests.CastingWithLocalDesignersTests):
    # Only the tests about making voices; the rest concern a designer started by the cast itself.
    if _name.startswith("test_") and _name not in (
            "test_every_designer_makes_a_verified_voice_with_clips_that_carry_on_from_the_first",
            "test_a_changed_voice_says_its_main_voices_clips_again_with_either_zonos3",
            "test_a_failed_generation_keeps_the_voice_and_frees_the_memory"):
        setattr(CastingOnTheServerTests, _name, None)


if __name__ == "__main__":
    unittest.main()
