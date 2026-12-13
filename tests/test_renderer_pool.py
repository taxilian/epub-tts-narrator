"""Pool scheduling, local runtime exclusion, and byte-bound resume integration."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from threading import get_ident, Event, Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.common import file_hash, read_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.engines import DRAMA3_MODEL_REVISION, EngineError
from epub_tts_narrator.renderer.fish_http import PROTOCOL
from epub_tts_narrator.renderer.pool import RenderPool, create_render_engine
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.voices import VoiceStore
from epub_tts_narrator.renderer.speech_cache import SpeechCache
from epub_tts_narrator.renderer.workflow import (
    RenderBlocked, _render_chapter_chunks, assemble, ensure_voice,
    make_render_plan, render, verified_take,
)
from epub_tts_narrator.cli import export_bundle
from audition_fixtures import prepare_bundle
from test_renderer_workflow import EXAMPLE, FFMPEG, FFPROBE, FixtureEngine, FixtureVerifier
from test_renderer_paragraph_workflow import ParagraphFixtureEngine
from shared_fixtures import HISTORY_CAPABILITY
import local_server_guard
from epub_tts_narrator.renderer.stored_audio import audio_hash
from epub_tts_narrator.renderer import stored_audio


def worker(name, *, local=False, concurrency=1, multi_speaker=True):
    if local:
        return {"name": name, "type": "local", "concurrency": concurrency}
    return {"name": name, "type": "fish_http", "url": f"http://{name}.local:8080/v1/tts",
            "api_key": "private-token", "model": "drama-3", "timeout_seconds": 300,
            "concurrency": concurrency, "multi_speaker": multi_speaker}


def health_only_workers():
    """Answer each remote worker's one /health check; any synthesis request fails."""
    def open_request(request, timeout):
        if request.get_method() != "GET" or not request.full_url.endswith("/health"):
            raise AssertionError("contacted a worker for synthesis")
        return io.BytesIO(json.dumps({"status": "ready", "protocol": PROTOCOL}).encode())
    opener = Mock()
    opener.open.side_effect = open_request
    return patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener), opener


def pool_config(*workers):
    config = deepcopy(DEFAULTS)
    config["engine"]["checkpoint"] = "/does/not/exist/drama-3"
    config["render_pool"] = {"workers": list(workers), "model_revision": DRAMA3_MODEL_REVISION}
    return config


class LocalFixtureEngine(FixtureEngine):
    identity = {"engine": "drama3_mlx", "model": "fishaudio/drama-3", "fixture": True}
    capabilities = {**FixtureEngine.capabilities, "multi_speaker": False}


class ContractLocalFixtureEngine(ParagraphFixtureEngine):
    """PCM-only engine carrying an actual local adapter's compatibility inputs."""

    voice_binding_identity = LocalFixtureEngine.identity

    def __init__(self, config, transcripts):
        super().__init__()
        self.fixture_transcripts = transcripts
        contract = RenderPool(config).identity
        self.identity = {
            "engine": "drama3_mlx", "model": contract["model"], "adapter_version": 1,
            "runtime": "Sogni-AI/drama3-mlx", "installed_version": "fixture-version",
            "installed_revision": "fixture-runtime-revision",
            "model_revision": contract["model_revision"],
            "checkpoint": config["engine"]["checkpoint"],
            "checkpoint_files_sha256": {"model.safetensors": "a" * 64},
            "single_chunk": True, "output_encoding": "wav-float32-mono",
            **contract["sampling"],
        }


class QuantizedLocalFixtureEngine(ParagraphFixtureEngine):
    voice_binding_identity = {"engine": "drama3_mlx", "model": "fishaudio/drama-3"}

    def __init__(self, config, transcripts):
        super().__init__()
        self.fixture_transcripts = transcripts
        self.identity = {
            "engine": "drama3_mlx_audio", "adapter_version": 1,
            "model": "mlx-community/fish-audio-drama-3-4bit", "runtime": "mlx-audio",
            "model_revision": "quantized-fixture-revision", "installed_version": "0.6.1",
            "checkpoint_files_sha256": {"model-00001.safetensors": "c" * 64},
            "stream": False, "chunking": "mlx-audio-fish_drama3",
            "reference_decoder": "mlx_audio.audio_io.read-float32-mono",
            "output_encoding": "wav-float32-mono",
            **{key: config["engine"][key] for key in
               ("temperature", "top_p", "top_k", "max_new_tokens")},
        }


class PoolUnitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_unpooled_drama3_uses_one_lazy_local_slot_while_plugins_keep_their_factory(self):
        config = pool_config()
        sentinel = object()
        with patch("epub_tts_narrator.renderer.pool.create_engine", return_value=sentinel) as create:
            engine = create_render_engine(config)
            self.addCleanup(engine.close)
            self.assertIsInstance(engine, RenderPool)
            self.assertEqual(engine.max_parallel, 1)
            self.assertEqual([worker.settings["type"] for worker in engine._workers], ["local"])
            self.assertIsNotNone(engine.logical)
            create.assert_not_called()  # the model loads on the first take, not at construction
            self.assertEqual(config["render_pool"]["workers"], [])

            plugin = deepcopy(config)
            plugin["engine"]["type"] = "fixture_plugin"
            self.assertIs(create_render_engine(plugin), sentinel)
            create.assert_called_once_with(plugin["engine"])
            self.assertIs(create_render_engine(config, shared_inference=False), sentinel)

    def test_remote_only_pool_never_loads_local_model(self):
        config = pool_config(worker("remote"))
        with patch("epub_tts_narrator.renderer.pool.create_engine", side_effect=AssertionError("local model")), \
             patch("epub_tts_narrator.renderer.fish_http.FishHTTPEngine") as remote:
            remote.return_value.synthesize.return_value = {"seed": 2}
            remote.return_value.identity = {"engine": "remote-fixture", "model": "drama-3"}
            engine = create_render_engine(config)
            remote.assert_not_called()
            result = engine.synthesize("Hello", {}, self.root / "unused.wav", seed=2)
            self.assertEqual(result["render_worker"], "remote")
            remote.assert_called_once()
            with self.assertRaisesRegex(EngineError, "Remote workers reuse saved voices"):
                engine.create_voice("description", "script", self.root / "unused.wav", seed=2)

    def test_identity_excludes_worker_membership_order_urls_keys_and_local_paths(self):
        first = pool_config(worker("local", local=True), worker("remote"))
        second = deepcopy(first)
        second["engine"]["checkpoint"] = "/another/mac/model"
        second["render_pool"]["workers"] = [worker("new", concurrency=4)]
        second["render_pool"]["workers"][0]["api_key"] = "changed-token"
        self.assertEqual(RenderPool(first).identity, RenderPool(second).identity)
        second["engine"]["temperature"] = .5
        self.assertNotEqual(RenderPool(first).identity, RenderPool(second).identity)
        second = deepcopy(first)
        second["render_pool"]["model_revision"] = "another-revision"
        self.assertNotEqual(RenderPool(first).identity, RenderPool(second).identity)
        self.assertNotIn("private-token", repr(RenderPool(first).identity))

    def test_paragraphs_require_support_from_every_worker(self):
        pool = RenderPool(pool_config(worker("local", local=True), worker("remote", multi_speaker=False)))
        self.assertFalse(pool.capabilities["multi_speaker"])
        with self.assertRaisesRegex(EngineError, "Every render worker"):
            pool.synthesize_dialogue([], self.root / "unused.wav", seed=0)

    def test_free_fast_worker_takes_more_work_without_waiting_for_slow_worker(self):
        pool = RenderPool(pool_config(worker("slow"), worker("fast")))
        slow_started, release_slow = Event(), Event()
        calls = []

        class Slow:
            identity = {"engine": "fixture-slow"}
            def synthesize(self, text, *args, **kwargs):
                calls.append(("slow", text))
                slow_started.set()
                if not release_slow.wait(5):
                    raise AssertionError("slow worker was never released")
                return {}

        class Fast:
            identity = {"engine": "fixture-fast"}
            def synthesize(self, text, *args, **kwargs):
                calls.append(("fast", text))
                return {}

        pool._workers[0]._engine, pool._workers[1]._engine = Slow(), Fast()
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(pool.synthesize, "first", {}, self.root / "first", seed=1)
            self.assertTrue(slow_started.wait(5))
            try:
                second = executor.submit(pool.synthesize, "second", {}, self.root / "second", seed=1)
                self.assertEqual(second.result(5)["render_worker"], "fast")
                third = executor.submit(pool.synthesize, "third", {}, self.root / "third", seed=1)
                self.assertEqual(third.result(5)["render_worker"], "fast")
            finally:
                release_slow.set()
            self.assertEqual(first.result(5)["render_worker"], "slow")
        self.assertEqual(calls, [("slow", "first"), ("fast", "second"), ("fast", "third")])

    def test_local_recognition_and_plugin_verifier_methods_run_beside_local_synthesis(self):
        # Recognition has its own model thread: it never waits for local
        # generation, and plugin verifier methods stay on that thread.
        pool = RenderPool(pool_config(worker("local", local=True)))
        self.addCleanup(pool.close)
        local_started, release = Event(), Event()
        events = []

        class Local:
            identity = {"engine": "fixture"}
            def synthesize(self, *args, **kwargs):
                local_started.set()
                if not release.wait(5):
                    raise AssertionError("local worker was never released")
                events.append("synthesis")
                return {}

        class Verifier:
            identity = {"backend": "fixture"}
            def transcribe(self, path):
                events.append(("asr", get_ident()))
                return {"text": "words"}
            def judge_reference(self, *args):
                events.append(("judge", get_ident()))
                return {}

        pool._workers[0]._engine = Local()
        wrapped = pool.wrap_verifier(Verifier())
        self.assertEqual(wrapped.identity, {"backend": "fixture"})
        self.assertFalse(hasattr(wrapped, "corroborate_reference"))
        with ThreadPoolExecutor(max_workers=3) as executor:
            generation = executor.submit(pool.synthesize, "text", {}, self.root / "unused", seed=1)
            self.assertTrue(local_started.wait(5))
            try:
                self.assertEqual(executor.submit(wrapped.transcribe, self.root / "unused").result(5),
                                 {"text": "words"})
                executor.submit(wrapped.judge_reference, "words", "words").result(5)
                self.assertFalse(generation.done())
            finally:
                release.set()
            generation.result(5)
        recognition = pool._recognition_runtime.run(get_ident)
        self.assertEqual(events, [("asr", recognition), ("judge", recognition), "synthesis"])
        self.assertNotEqual(recognition, pool._local_runtime.run(get_ident))

    def two_slot_pool(self):
        engine = RenderPool(pool_config(worker("fixture", concurrency=2)))
        self.addCleanup(engine.close)
        # Chapter history support is confirmed per worker before synthesis;
        # these chunk-level fakes never reach the worker.
        engine._workers[0]._engine = SimpleNamespace(capabilities=HISTORY_CAPABILITY)
        return engine

    def test_one_chapter_runs_its_takes_in_order_while_another_chapter_overlaps(self):
        engine = self.two_slot_pool()
        second_chapter_started = Event()
        active, maximum, per_chapter = 0, 0, {1: 0, 2: 0}
        chapter_maximum = {1: 0, 2: 0}
        guard = Lock()
        completion = []

        def fake_chunk(chunk, number, *args, **kwargs):
            nonlocal active, maximum
            chapter = chunk["chapter"]
            with guard:
                active += 1
                per_chapter[chapter] += 1
                maximum = max(maximum, active)
                chapter_maximum[chapter] = max(chapter_maximum[chapter], per_chapter[chapter])
            if chapter == 2:
                second_chapter_started.set()
            elif number == 1 and not second_chapter_started.wait(5):
                raise AssertionError("the next chapter did not overlap the first chapter's take")
            time.sleep(.005)
            with guard:
                active -= 1
                per_chapter[chapter] -= 1
                completion.append((chapter, number))
            return {"chunk_id": (chapter, number)}, {"chunk_id": (chapter, number)}

        def chapter(number):
            chunks = [{"chapter": number, "segment": {}, "silent_control": False}] * 4
            return _render_chapter_chunks({"number": number, "chunks": chunks}, {}, engine, {}, None,
                                          {}, self.root, notify=lambda _: None)

        with patch("epub_tts_narrator.renderer.workflow._render_chunk", side_effect=fake_chunk), \
                ThreadPoolExecutor(max_workers=2) as executor:
            first, second = executor.submit(chapter, 1), executor.submit(chapter, 2)
            results = {1: first.result(10), 2: second.result(10)}
        for number, (clips, reports) in results.items():
            self.assertEqual([clip["chunk_id"] for clip in clips], [(number, index) for index in range(1, 5)])
            self.assertEqual([report["chunk_id"] for report in reports],
                             [(number, index) for index in range(1, 5)])
            self.assertEqual([item for item in completion if item[0] == number],
                             [(number, index) for index in range(1, 5)])
        self.assertEqual(chapter_maximum, {1: 1, 2: 1})
        self.assertEqual(maximum, 2)

    def test_failure_stops_its_chapter_without_cancelling_another_chapters_take(self):
        for name in ("direct engine", "pool scheduler"):
            with self.subTest(engine=name):
                engine = (SimpleNamespace(capabilities=HISTORY_CAPABILITY) if name == "direct engine"
                          else self.two_slot_pool())
                other_started, failed = Event(), Event()
                calls = []

                def fake_chunk(chunk, number, *args, **kwargs):
                    calls.append((chunk["chapter"], number))
                    if chunk["chapter"] == 1:
                        raise KeyboardInterrupt("fixture cancellation")
                    other_started.set()
                    if number == 1 and not failed.wait(5):
                        raise AssertionError("the failing chapter never stopped")
                    return {}, None

                def chapter(number):
                    chunks = [{"chapter": number, "segment": {}, "silent_control": False}] * 3
                    return _render_chapter_chunks({"number": number, "chunks": chunks}, {}, engine, {},
                                                  None, {}, self.root, notify=lambda _: None)

                with patch("epub_tts_narrator.renderer.workflow._render_chunk", side_effect=fake_chunk), \
                        ThreadPoolExecutor(max_workers=1) as executor:
                    other = executor.submit(chapter, 2)
                    self.assertTrue(other_started.wait(5))
                    with self.assertRaises(KeyboardInterrupt):
                        chapter(1)
                    failed.set()
                    clips, _ = other.result(10)
                self.assertEqual([call for call in calls if call[0] == 1], [(1, 1)])
                self.assertEqual([call for call in calls if call[0] == 2], [(2, 1), (2, 2), (2, 3)])
                self.assertEqual(len(clips), 3)

    def test_removed_stock_server_protocols_fail_before_any_request(self):
        for protocol in ("fish_native_drama3", "fish_sglang_drama3"):
            with self.subTest(protocol=protocol):
                pool = RenderPool(pool_config({**worker("stock"), "protocol": protocol}))
                self.addCleanup(pool.close)
                with patch("epub_tts_narrator.renderer.fish_http.build_opener",
                           side_effect=AssertionError("contacted a stock server")):
                    with self.assertRaisesRegex(EngineError, "cannot carry chapter history"):
                        pool.check_continuity()


    def _health_by_host(self, answers):
        """An opener answering /health per host: a dict body, an HTTP status, or no answer at all."""
        from urllib.error import HTTPError, URLError
        def open_request(request, timeout):
            if request.get_method() != "GET" or not request.full_url.endswith("/health"):
                raise AssertionError("contacted a worker for synthesis")
            answer = answers[request.full_url.split("//", 1)[1].split(".local", 1)[0]]
            if answer is None:
                raise URLError("timed out")
            if isinstance(answer, int):
                raise HTTPError(request.full_url, answer, "refused", {}, io.BytesIO(b""))
            return io.BytesIO(json.dumps(answer).encode())
        opener = Mock()
        opener.open.side_effect = open_request
        return patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener)

    def test_a_worker_that_does_not_answer_is_set_aside_and_the_render_goes_on(self):
        pool = RenderPool(pool_config(worker("near", concurrency=2), worker("far", concurrency=3)))
        self.addCleanup(pool.close)
        said = []
        with self._health_by_host({"near": {"status": "ready", "protocol": PROTOCOL}, "far": None}):
            pool.check_continuity(notify=said.append)
            pool.check_continuity(notify=said.append)  # checked once
        self.assertEqual(pool.set_aside_workers, ["far"])
        self.assertEqual(len(said), 1)
        self.assertIn("far does not answer", said[0])
        self.assertNotIn("private-token", said[0])
        self.assertEqual(pool._slots.qsize(), 2)
        claimed = [pool._slots.try_acquire() for _ in range(3)]
        self.assertEqual([slot.settings["name"] if slot else None for slot in claimed], ["near", "near", None])
        pool._slots.release(claimed[0])
        self.assertEqual(pool._slots.try_acquire().settings["name"], "near")

    def test_no_answering_worker_or_a_wrong_answer_still_stops_the_render(self):
        for answers, message in (({"near": None, "far": None}, "health check failed"),
                                 ({"near": {"status": "ready", "protocol": PROTOCOL}, "far": 401}, "401"),
                                 ({"near": {"status": "ready", "protocol": "old"}, "far": None},
                                  "does not support chapter history")):
            with self.subTest(answers=answers):
                pool = RenderPool(pool_config(worker("near"), worker("far")))
                self.addCleanup(pool.close)
                with self._health_by_host(answers), self.assertRaisesRegex(EngineError, message):
                    pool.check_continuity(notify=lambda message: None)
                self.assertEqual(pool.set_aside_workers, [])


class GoneFixture:
    """A remote worker's engine: answers takes, or has gone (no answer to takes or /health)."""

    identity = {"engine": "fish_http", "model": "drama-3"}
    capabilities = {"chapter_continuity": True}

    def __init__(self, name):
        self.name, self.gone, self.takes, self.rechecks = name, False, 0, 0

    def _no_answer(self):
        from epub_tts_narrator.renderer.fish_http import FishHTTPError
        return FishHTTPError(f"Fish HTTP request failed ({self.name}): No route to host")

    def synthesize(self, text, voice, output_path, *, seed, direction=""):
        self.takes += 1
        if self.gone:
            raise self._no_answer()
        return {"duration_seconds": 1.0}

    def reachable(self):
        return not self.gone

    def recheck_continuity(self):
        self.rechecks += 1
        if self.gone:
            raise self._no_answer()

    def close(self):
        pass


class WorkerDropTests(unittest.TestCase):
    """A remote worker that stops answering partway through is set aside, and brought back when it answers."""

    def pool(self, scheduler, *names):
        config = pool_config(*[worker(name) for name in names])
        config["render_pool"]["scheduler"] = scheduler
        pool = RenderPool(config)
        self.addCleanup(pool.close)
        engines = {}
        for slot in pool._workers:
            engines[slot.settings["name"]] = slot._engine = GoneFixture(slot.settings["name"])
        return pool, engines

    def take(self, pool, said):
        from epub_tts_narrator.renderer.progress import _GENERATION_NOTIFY
        token = _GENERATION_NOTIFY.set(said.append)
        try:
            return pool.synthesize("Words.", {}, "/does/not/matter.wav", seed=1)
        finally:
            _GENERATION_NOTIFY.reset(token)

    def test_a_take_on_a_worker_that_has_gone_is_made_on_another_and_the_worker_is_set_aside(self):
        for scheduler in ("pipeline", "legacy"):
            with self.subTest(scheduler=scheduler):
                pool, engines = self.pool(scheduler, "near", "far")
                said = []
                engines["near"].gone = True
                result = self.take(pool, said)
                self.assertEqual(result["render_worker"], "far")
                self.assertEqual(pool.set_aside_workers, ["near"])
                self.assertTrue(any("near stopped answering" in line for line in said))
                self.assertEqual(self.take(pool, said)["render_worker"], "far")
                self.assertEqual(engines["near"].takes, 1)  # never sent another take

    def test_a_worker_that_still_answers_or_is_the_last_one_keeps_its_failure_ordinary(self):
        from epub_tts_narrator.renderer.fish_http import FishHTTPError
        pool, engines = self.pool("pipeline", "near", "far")
        engines["near"].gone = True
        engines["near"].reachable = lambda: True  # answers /health: slow or refusing, not gone
        with self.assertRaises(FishHTTPError):
            self.take(pool, [])
        self.assertEqual(pool.set_aside_workers, [])
        pool, engines = self.pool("pipeline", "only")
        engines["only"].gone = True
        with self.assertRaises(FishHTTPError):
            self.take(pool, [])
        self.assertEqual(pool.set_aside_workers, [])

    def test_a_set_aside_worker_is_brought_back_when_it_answers_again(self):
        with patch("epub_tts_narrator.renderer.pool.REPROBE_SECONDS", 0.02):
            pool, engines = self.pool("pipeline", "near", "far")
            said = []
            engines["near"].gone = True
            self.take(pool, said)
            deadline = time.monotonic() + 5
            while engines["near"].rechecks < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(pool.set_aside_workers, ["near"])  # still gone: still set aside
            engines["near"].gone = False
            while pool.set_aside_workers and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(pool.set_aside_workers, [])
            self.assertTrue(any("near answers again" in line for line in said))
            self.assertEqual(self.take(pool, said)["render_worker"], "near")  # first in configured order again


def wait_until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


class HeldFixture(GoneFixture):
    """A remote engine whose takes wait until ``release`` is set."""

    def __init__(self, name):
        super().__init__(name)
        self.started, self.release = Event(), Event()

    def synthesize(self, text, voice, output_path, *, seed, direction=""):
        self.started.set()
        self.release.wait(5)
        return super().synthesize(text, voice, output_path, seed=seed, direction=direction)


class NodeSwitchTests(unittest.TestCase):
    """A person turns a speech node off (its takes finish, then it gives back its memory) and on again."""

    take = WorkerDropTests.take

    def pool(self, *names, scheduler="pipeline", fixture=GoneFixture, settings=None):
        config = pool_config(*[{**worker(name), **(settings or {}).get(name, {})} for name in names])
        config["render_pool"]["scheduler"] = scheduler
        pool = RenderPool(config)
        self.addCleanup(pool.close)
        engines = {}
        for slot in pool._workers:
            engines[slot.settings["name"]] = slot._engine = fixture(slot.settings["name"])
        return pool, engines

    def node(self, pool, name):
        return next(slot for slot in pool._workers if slot.settings["name"] == name)

    def test_a_node_turned_off_gets_no_speech_until_it_is_turned_on(self):
        for scheduler in ("pipeline", "legacy"):
            with self.subTest(scheduler=scheduler):
                pool, engines = self.pool("near", "far", scheduler=scheduler)
                said = []
                near = self.node(pool, "near")
                self.assertIn("Turning near off", pool.switch_worker(near, False, said.append))
                self.assertTrue(wait_until(lambda: pool.worker_state(near) == "off"))
                self.assertTrue(any("near is off" in line and "keeps running" in line for line in said))
                self.assertEqual([self.take(pool, said)["render_worker"] for _ in range(2)], ["far", "far"])
                self.assertEqual(engines["near"].takes, 0)
                self.assertIn("off already", pool.switch_worker(near, False, said.append))
                pool.switch_worker(near, True, said.append)
                self.assertTrue(wait_until(lambda: pool.worker_state(near) == "on"))
                self.assertEqual(engines["near"].rechecks, 1)  # asked again whether it carries history
                self.assertEqual(self.take(pool, said)["render_worker"], "near")
                self.assertIn("on already", pool.switch_worker(near, True, said.append))

    def test_takes_already_on_a_node_finish_before_it_is_off(self):
        pool, engines = self.pool("only", fixture=HeldFixture)
        only = self.node(pool, "only")
        with ThreadPoolExecutor(1) as executor:
            running = executor.submit(self.take, pool, [])
            self.assertTrue(engines["only"].started.wait(5))
            said = []
            self.assertIn("1 take(s) in progress finish first", pool.switch_worker(only, False, said.append))
            time.sleep(0.05)
            self.assertEqual(pool.worker_state(only), "turning off")
            engines["only"].release.set()
            self.assertEqual(running.result(5)["render_worker"], "only")
        self.assertTrue(wait_until(lambda: pool.worker_state(only) == "off"))
        self.assertTrue(any("Every speech node is off" in line for line in said))

    def test_with_every_node_off_the_render_waits_and_turning_one_on_goes_on(self):
        pool, engines = self.pool("only")
        only = self.node(pool, "only")
        pool.switch_worker(only, False, lambda message: None)
        self.assertTrue(wait_until(lambda: pool.worker_state(only) == "off"))
        with ThreadPoolExecutor(1) as executor:
            waiting = executor.submit(self.take, pool, [])
            time.sleep(0.1)
            self.assertFalse(waiting.done())  # no node is on: the take waits, it does not fail
            pool.switch_worker(only, True, lambda message: None)
            self.assertEqual(waiting.result(5)["render_worker"], "only")

    def test_turning_a_node_on_while_its_takes_finish_keeps_it_on(self):
        pool, engines = self.pool("near", "far", fixture=HeldFixture)
        near = self.node(pool, "near")
        with ThreadPoolExecutor(1) as executor:
            running = executor.submit(self.take, pool, [])
            self.assertTrue(engines["near"].started.wait(5))
            pool.switch_worker(near, False, lambda message: None)
            self.assertEqual(pool.switch_worker(near, True, lambda message: None), "near stays on")
            engines["near"].release.set()
            running.result(5)
        time.sleep(0.05)
        self.assertEqual(pool.worker_state(near), "on")

    def test_the_local_speech_server_stops_when_its_node_is_off_and_starts_again_when_on(self):
        pool, engines = self.pool("local", settings={"local": {"auto_serve": True}})
        pool._auto_serve = {"server": {"port": 1}}
        local = self.node(pool, "local")
        said = []
        with patch("epub_tts_narrator.renderer.auto_serve.stop_server", return_value=True) as stop, \
                patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine") as start:
            self.assertIn("then the local speech server stops", pool.switch_worker(local, False, said.append))
            self.assertTrue(wait_until(lambda: pool.worker_state(local) == "off"))
            stop.assert_called_once_with(pool._auto_serve)
            self.assertTrue(any("server has stopped and its memory is free" in line for line in said))
            start.assert_not_called()
            self.assertIn("starting the local speech server", pool.switch_worker(local, True, said.append))
            self.assertTrue(wait_until(lambda: pool.worker_state(local) == "on"))
            start.assert_called_once()
        self.assertEqual(self.take(pool, said)["render_worker"], "local")

    def test_a_local_server_that_cannot_start_leaves_the_node_off(self):
        from epub_tts_narrator.renderer.auto_serve import AutoServeError
        pool, engines = self.pool("local", settings={"local": {"auto_serve": True}})
        pool._auto_serve = {"server": {"port": 1}}
        local = self.node(pool, "local")
        said = []
        with patch("epub_tts_narrator.renderer.auto_serve.stop_server", return_value=True), \
                patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine",
                      side_effect=AutoServeError("no model")):
            pool.switch_worker(local, False, said.append)
            self.assertTrue(wait_until(lambda: pool.worker_state(local) == "off"))
            pool.switch_worker(local, True, said.append)
            self.assertTrue(wait_until(lambda: any("could not be turned on (no model)" in line for line in said)))
        self.assertEqual(pool.worker_state(local), "off")

    def test_an_in_process_local_model_is_unloaded(self):
        pool = RenderPool(pool_config(worker("local", local=True)))
        self.addCleanup(pool.close)
        local = pool._workers[0]
        engine = local._engine = Mock()
        pool.switch_worker(local, False, lambda message: None)
        self.assertTrue(wait_until(lambda: pool.worker_state(local) == "off"))
        engine.close.assert_called_once()
        self.assertIsNone(local._engine)  # the next take after turning it on loads it again
        with self.assertRaisesRegex(EngineError, "turned off"):
            pool.create_voice("A voice.", "Words.", "/does/not/matter.wav", seed=1)

    def test_a_node_turned_off_while_away_is_not_brought_back(self):
        with patch("epub_tts_narrator.renderer.pool.REPROBE_SECONDS", 0.02):
            pool, engines = self.pool("near", "far")
            near = self.node(pool, "near")
            engines["near"].gone = True
            self.take(pool, [])
            self.assertEqual(pool.worker_state(near), "away")
            pool.switch_worker(near, False, lambda message: None)
            engines["near"].gone = False
            self.assertTrue(wait_until(lambda: pool.worker_state(near) == "off"))
            time.sleep(0.1)
            self.assertEqual(pool.worker_state(near), "off")
            self.assertEqual(self.take(pool, [])["render_worker"], "far")

    def test_a_worker_started_off_is_never_loaded_or_checked_until_it_is_turned_on(self):
        config = pool_config(worker("local", local=True), worker("far"))
        config["_start_off"] = ["local"]
        pool = RenderPool(config)
        self.addCleanup(pool.close)
        local, far = pool._workers
        far._engine = GoneFixture("far")
        loaded = []

        class Loaded(GoneFixture):
            def __init__(self, settings):
                loaded.append(settings)
                super().__init__("local")
        self.assertEqual(pool.worker_state(local), "off")
        self.assertEqual(pool.max_parallel, 2)  # the lanes have room for it once it is on
        with patch("epub_tts_narrator.renderer.pool.create_engine", side_effect=Loaded):
            pool.check_continuity(notify=lambda message: None)
            self.assertEqual(loaded, [])  # off: neither loaded nor asked
            self.assertEqual([self.take(pool, [])["render_worker"] for _ in range(2)], ["far", "far"])
            said = []
            pool.switch_worker(local, True, said.append)
            self.assertTrue(wait_until(lambda: pool.worker_state(local) == "on"))
            self.assertEqual(len(loaded), 1)  # turning it on loads it and checks it carries history
            self.assertTrue(any("local is on" in line for line in said))
            self.assertEqual(self.take(pool, [])["render_worker"], "local")

    @local_server_guard.allow("checks how --no-local routes the local worker to the shared server; "
                              "the resolver that would contact it is a stand-in")
    def test_a_local_server_started_off_is_not_started_until_its_worker_is_turned_on(self):
        from epub_tts_narrator.renderer.auto_serve import shared_worker_config
        config = pool_config(worker("local", local=True, concurrency=4), worker("far"))
        config["engine"]["type"] = "drama3_mlx"
        config["_config_path"] = "/does/not/exist.toml"
        config["server"]["api_key"] = "fixture-key"
        config["_start_off"] = ["local"]
        with patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine") as start:
            routed = shared_worker_config(config)
        start.assert_not_called()
        local = routed["render_pool"]["workers"][0]
        self.assertEqual((local["type"], local["auto_serve"], local["concurrency"]), ("fish_http", True, 4))
        self.assertTrue(local["url"].startswith("http://127.0.0.1:"))
        self.assertEqual(routed["_auto_serve"]["server"]["batch_rows"], 4)

    def test_the_run_shell_sees_and_switches_nodes_through_the_activity_registry(self):
        from epub_tts_narrator.renderer.node_activity import NodeActivity
        activity = NodeActivity()
        with patch("epub_tts_narrator.renderer.node_activity.ACTIVITY", activity):
            pool, engines = self.pool("near", "far")
        states = {node["name"]: (node["state"], node["switchable"]) for node in activity.snapshot()
                  if node["role"] == "speech"}
        self.assertEqual(states, {"near": ("on", True), "far": ("on", True)})
        self.assertIn("Turning far off", activity.switch("far", False))
        self.assertTrue(wait_until(lambda: {node["name"]: node["state"] for node in activity.snapshot()
                                            if node["role"] == "speech"}["far"] == "off"))
        with self.assertRaisesRegex(ValueError, "can turn on or off"):
            activity.switch("local", False)  # the verify node is not a speech node


class TransportFailure(RuntimeError):
    transport_error = True
    def __init__(self, *, retryable=True):
        super().__init__("fixture transport failure")
        self.retryable = retryable


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg and ffprobe are required")
class PoolWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        export_bundle(read_json(EXAMPLE / "reviewed.json"), self.root / "bundle")
        self.bundle = prepare_bundle(load_bundle(self.root / "bundle"))
        self.config = pool_config(worker("first", concurrency=1), worker("second", concurrency=1))
        self.config["verification"]["model"] = str(self.root / "unused-asr")
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="pool-fixture")
        self.config["render"].update(work_dir=str(self.root / "work"), output_dir=str(self.root / "output"),
                                     max_attempts=2, ffmpeg=FFMPEG, ffprobe=FFPROBE, require_cover=False, ending=False, opening=False)
        self.config["quality"] = validate_policy({})
        self.pool = RenderPool(self.config)
        self.fixtures = {}
        self.engines = [ParagraphFixtureEngine(), ParagraphFixtureEngine()]
        for worker_entry, engine in zip(self.pool._workers, self.engines):
            engine.fixture_transcripts = self.fixtures
            worker_entry._engine = engine
        self.verifier = FixtureVerifier(self.fixtures)
        # Existing reference assets remain compatible; no remote voice creation.
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        for profile in self.bundle["cast"]["voices"]:
            reference = self.root / (profile["id"] + ".wav")
            self.engines[0]._write("Reference words.", reference, 17)
            store.publish(profile["id"], profile, reference, "Reference words.",
                          self.pool.voice_binding_identity, {"passed": True}, {})

    def chapters(self, engine=None):
        return render(self.bundle, self.config, engine or self.pool, self.verifier,
                      chapters_only=True, notify=lambda _: None)

    def accepted(self):
        return {path: read_json(path) for path in (self.root / "work" / "clips").glob("*/accepted.json")}

    def test_pooled_paragraphs_verify_serially_preserve_order_and_resume(self):
        # Keep one same-role paragraph to exercise grouped paragraph work; the
        # different-role/different-voice paragraph remains separate.
        for row in self.bundle["chapters"][0]["rows"]:
            if row["block_id"] == "b000003":
                row["role_id"] = "mara_dialogue"
        counter, maximum = 0, 0
        guard = Lock()
        original = self.verifier.transcribe

        def transcribe(path):
            nonlocal counter, maximum
            with guard:
                counter += 1
                maximum = max(maximum, counter)
            time.sleep(.005)
            result = original(path)
            with guard:
                counter -= 1
            return result

        with patch.object(self.verifier, "transcribe", side_effect=transcribe):
            first = self.chapters()
        self.assertEqual(maximum, 1)
        self.assertEqual(sum(len(e.voice_calls) for e in self.engines), 0)
        self.assertEqual(sum(len(e.dialogue_calls) for e in self.engines), 1)
        self.assertEqual(sum(len(e.speech_calls) for e in self.engines), 6)
        reports = self.accepted()
        self.assertEqual(len(reports), 7)
        self.assertTrue(all(row["report"]["passed"] for row in reports.values()))
        self.assertTrue(all(row["engine_metadata"]["render_worker"] in {"first", "second"}
                            for row in reports.values()))
        expected = [c["chunk_id"] for c in make_render_plan(self.bundle, self.config)["chapters"][0]["chunks"]
                   if not c["silent_control"]]
        checkpoint = read_json(next((self.root / "work" / "completed-chapters").glob("*.json")))
        self.assertEqual([row["chunk_id"] for row in checkpoint["acceptance"]], expected)
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("reverification")):
            self.assertEqual(self.chapters()["chapters"], first["chapters"])
            final = assemble(self.bundle, self.config, notify=lambda _: None)
        self.assertEqual(final["status"], "complete")

    def run_chapters(self, engine, chapters, voices, verifier, config, work):
        """Render chapters concurrently the way render() does: shared take locks and cache."""
        take_locks, guard = {}, Lock()
        cache = SpeechCache(work, voices)
        with ThreadPoolExecutor(max_workers=len(chapters)) as executor:
            futures = [executor.submit(_render_chapter_chunks, chapter, voices, engine, engine.identity,
                                       verifier, config, work, notify=lambda _: None,
                                       take_locks=take_locks, take_locks_guard=guard, speech_cache=cache)
                       for chapter in chapters]
            return [future.result(15) for future in futures]

    def test_next_chapter_keeps_single_remote_slot_busy_while_previous_chapter_verifies(self):
        self.config["render"]["paragraph_synthesis"] = False
        self.config["render_pool"]["workers"] = [worker("single")]
        single = RenderPool(self.config)
        self.addCleanup(single.close)
        single._workers[0]._engine = self.engines[0]
        self.assertEqual(single.max_parallel, 1)
        self.assertIsNotNone(single.logical)
        plan = make_render_plan(self.bundle, self.config)
        spoken = [chunk for chunk in plan["chapters"][0]["chunks"] if not chunk["silent_control"]]
        chapters = [{"number": 1, "chunks": [spoken[1]]}, {"number": 2, "chunks": [spoken[5]]}]
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        generated_second = Event()
        original_generation, original_asr = self.engines[0].synthesize, self.verifier.transcribe
        generation_calls, recognition_calls = [], []

        def generation(*args, **kwargs):
            generation_calls.append(args[0])
            result = original_generation(*args, **kwargs)
            if len(generation_calls) == 2:
                generated_second.set()
            return result

        def recognize(path):
            recognition_calls.append(path)
            if len(recognition_calls) == 1 and not generated_second.wait(5):
                raise AssertionError("remote synthesis stalled behind the other chapter's verification")
            return original_asr(path)

        with patch.object(self.engines[0], "synthesize", side_effect=generation), \
             patch.object(self.verifier, "transcribe", side_effect=recognize):
            results = self.run_chapters(single, chapters, voices, single.wrap_verifier(self.verifier),
                                        self.config, self.root / "work")
        self.assertEqual([len(clips) for clips, _ in results], [1, 1])
        self.assertTrue(all(report["report"]["passed"] for _, reports in results for report in reports))
        self.assertEqual(len(generation_calls), 2)

    def test_endpoint_membership_and_model_location_changes_keep_completed_chapter(self):
        first = self.chapters()
        self.config["render_pool"]["workers"] = [worker("replacement", concurrency=3)]
        self.config["render_pool"]["workers"][0]["api_key"] = "new-token"
        self.config["engine"]["checkpoint"] = "/another/mac/checkpoint"
        replacement = RenderPool(self.config)
        self.addCleanup(replacement.close)
        health, opener = health_only_workers()
        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("resynthesized")), \
             health:
            self.assertEqual(self.chapters(replacement)["chapters"], first["chapters"])
            self.assertEqual(assemble(self.bundle, self.config, notify=lambda _: None)["status"], "complete")
        # The new endpoint is only asked once whether it carries chapter history.
        self.assertEqual(opener.open.call_count, 1)

    def test_changed_pool_sampling_or_revision_requires_rerender_for_assembly(self):
        self.chapters()
        for section, key, value in (("engine", "temperature", .3),
                                    ("render_pool", "model_revision", "new-revision")):
            old = self.config[section][key]
            self.config[section][key] = value
            with self.assertRaisesRegex(RenderBlocked, "is stale"):
                assemble(self.bundle, self.config, notify=lambda _: None)
            self.config[section][key] = old

    def test_local_pool_local_switch_preserves_completed_book_without_remote_synthesis(self):
        local = ContractLocalFixtureEngine(self.config, self.fixtures)
        remote_workers = deepcopy(self.config["render_pool"]["workers"])
        self.config["render_pool"]["workers"] = []
        first = render(self.bundle, self.config, local, self.verifier, notify=lambda _: None)
        published = {path: file_hash(path) for path in (self.root / "output").rglob("*")
                     if path.is_file()}
        calls = len(local.speech_calls), len(local.dialogue_calls), len(self.verifier.calls)

        self.config["render_pool"]["workers"] = remote_workers
        remote_only = RenderPool(self.config)
        self.addCleanup(remote_only.close)
        health, opener = health_only_workers()
        with health, \
             patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("reverified speech")), \
             patch("epub_tts_narrator.renderer.workflow.prepare_chapter", side_effect=AssertionError("reencoded chapter")), \
             patch("epub_tts_narrator.renderer.workflow.package_audio", side_effect=AssertionError("repackaged audiobook")):
            pooled = render(self.bundle, self.config, remote_only, self.verifier, notify=lambda _: None)
            self.config["render_pool"]["workers"] = []
            returned = render(self.bundle, self.config, local, self.verifier, notify=lambda _: None)

        self.assertEqual(first["audio"]["chapters"], pooled["audio"]["chapters"])
        self.assertEqual(first["audio"]["chapters"], returned["audio"]["chapters"])
        self.assertEqual(calls, (len(local.speech_calls), len(local.dialogue_calls), len(self.verifier.calls)))
        # Each remote worker is asked once whether it carries chapter history.
        self.assertEqual(opener.open.call_count, len(remote_workers))
        self.assertEqual(published, {path: file_hash(path) for path in (self.root / "output").rglob("*")
                                     if path.is_file()})

    def test_local_and_pool_reuse_indexed_and_legacy_successes_in_both_directions(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        chunk = next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"])
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        local = ContractLocalFixtureEngine(self.config, self.fixtures)

        for origin in ("local", "pool"):
            for indexed in (False, True):
                with self.subTest(origin=origin, indexed=indexed):
                    work = self.root / f"switch-{origin}-{indexed}"
                    start, destination = (local, self.pool) if origin == "local" else (self.pool, local)
                    first = _render_chapter_chunks({"chunks": [chunk]}, voices, start,
                        start.identity, self.verifier, self.config, work, notify=lambda _: None)
                    if not indexed:
                        for path in (work / "speech-cache").glob("*.json"):
                            path.unlink()
                    count = len(self.verifier.calls)

                    with patch.object(destination, "synthesize", side_effect=AssertionError("regenerated compatible speech")):
                        resumed = _render_chapter_chunks({"chunks": [chunk]}, voices, destination,
                            destination.identity, self.verifier, self.config, work, notify=lambda _: None)

                    self.assertEqual(resumed, first)
                    self.assertEqual(len(self.verifier.calls), count)

    def test_pool_model_revision_and_sampling_changes_do_not_reuse_local_speech(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        chunk = next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"])
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        local = ContractLocalFixtureEngine(self.config, self.fixtures)

        for section, key, value in (("engine", "temperature", .3),
                                   ("render_pool", "model_revision", "new-model-revision")):
            with self.subTest(change=key):
                work = self.root / f"changed-{key}"
                first = _render_chapter_chunks({"chunks": [chunk]}, voices, local,
                    local.identity, self.verifier, self.config, work, notify=lambda _: None)
                config = deepcopy(self.config)
                config[section][key] = value
                changed = RenderPool(config)
                for entry, engine in zip(changed._workers, self.engines):
                    entry._engine = engine
                count = sum(len(engine.speech_calls) for engine in self.engines)

                second = _render_chapter_chunks({"chunks": [chunk]}, voices, changed,
                    changed.identity, self.verifier, config, work, notify=lambda _: None)

                self.assertEqual(sum(len(engine.speech_calls) for engine in self.engines), count + 1)
                self.assertNotEqual(first[0][0]["wav_path"], second[0][0]["wav_path"])
                self.assertTrue(second[1][0]["report"]["passed"])

    def test_pool_local_worker_reuse_ignores_runtime_but_keeps_weight_invalidation(self):
        self.config["render"]["paragraph_synthesis"] = False
        for change, value in (("checkpoint_files_sha256", {"model.safetensors": "b" * 64}),
                              ("installed_revision", "different-runtime-revision")):
            with self.subTest(change=change):
                local = ContractLocalFixtureEngine(self.config, self.fixtures)
                for engine in self.engines:
                    engine.identity = deepcopy(local.identity)
                self.config["render"]["work_dir"] = str(self.root / change)
                self.chapters()
                local.identity[change] = value
                self.config["render_pool"]["workers"] = []

                self.chapters(local)

                if change == "installed_revision":
                    self.assertEqual(len(local.speech_calls), 0)
                else:
                    self.assertGreater(len(local.speech_calls), 0)
                self.config["render_pool"]["workers"] = [worker("first"), worker("second")]

    def test_explicit_model_alias_preserves_completed_book_across_quantized_runtime(self):
        local = ContractLocalFixtureEngine(self.config, self.fixtures)
        self.config["render_pool"]["workers"] = []
        first = render(self.bundle, self.config, local, self.verifier, notify=lambda _: None)
        published = {path: file_hash(path) for path in (self.root / "output").rglob("*")
                     if path.is_file()}
        config = deepcopy(self.config)
        config["engine"].update(model="mlx-community/fish-audio-drama-3-4bit",
                                cache_model_alias="fishaudio/drama-3")
        quantized = QuantizedLocalFixtureEngine(config, self.fixtures)

        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("reverified speech")), \
             patch("epub_tts_narrator.renderer.workflow.prepare_chapter", side_effect=AssertionError("reencoded chapter")), \
             patch("epub_tts_narrator.renderer.workflow.package_audio", side_effect=AssertionError("repackaged audiobook")):
            assembled = assemble(self.bundle, config, notify=lambda _: None)
            resumed = render(self.bundle, config, quantized, self.verifier, notify=lambda _: None)

        self.assertEqual(first["audio"]["chapters"], assembled["audio"]["chapters"])
        self.assertEqual(first["audio"]["chapters"], resumed["audio"]["chapters"])
        self.assertEqual(quantized.speech_calls, [])
        self.assertEqual(quantized.dialogue_calls, [])
        self.assertEqual(published, {path: file_hash(path) for path in (self.root / "output").rglob("*")
                                     if path.is_file()})
        config["engine"]["temperature"] = .3
        with self.assertRaisesRegex(RenderBlocked, "is stale"):
            assemble(self.bundle, config, notify=lambda _: None)

    def test_only_alias_matching_original_model_reuses_its_verified_speech(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        chunk = next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"])
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        local = ContractLocalFixtureEngine(self.config, self.fixtures)

        for number, alias in enumerate((None, "some-other-model", "fishaudio/drama-3")):
            with self.subTest(alias=alias):
                work = self.root / f"alias-{number}"
                first = _render_chapter_chunks({"chunks": [chunk]}, voices, local,
                    local.identity, self.verifier, self.config, work, notify=lambda _: None)
                config = deepcopy(self.config)
                config["engine"]["model"] = "mlx-community/fish-audio-drama-3-4bit"
                if alias is not None:
                    config["engine"]["cache_model_alias"] = alias
                quantized = QuantizedLocalFixtureEngine(config, self.fixtures)

                second = _render_chapter_chunks({"chunks": [chunk]}, voices, quantized,
                    quantized.identity, self.verifier, config, work, notify=lambda _: None)

                if alias == "fishaudio/drama-3":
                    self.assertEqual(quantized.speech_calls, [])
                    self.assertEqual(first, second)
                else:
                    self.assertEqual(len(quantized.speech_calls), 1)
                    self.assertNotEqual(first[0][0]["wav_path"], second[0][0]["wav_path"])

    def test_first_assembly_with_model_alias_preserves_actual_saved_generation_provenance(self):
        local = ContractLocalFixtureEngine(self.config, self.fixtures)
        self.config["render_pool"]["workers"] = []
        self.chapters(local)
        self.assertFalse((self.root / "output" / "render.json").exists())
        config = deepcopy(self.config)
        config["engine"].update(model="mlx-community/fish-audio-drama-3-4bit",
                                cache_model_alias="fishaudio/drama-3")
        count = len(self.verifier.calls)

        with patch("epub_tts_narrator.renderer.workflow.verified_take", side_effect=AssertionError("reverified speech")), \
             patch("epub_tts_narrator.renderer.workflow.prepare_chapter", side_effect=AssertionError("reencoded chapter")):
            result = assemble(self.bundle, config, notify=lambda _: None)

        published = read_json(self.root / "output" / "render.json")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(published["engine"], local.identity)
        self.assertEqual(len(self.verifier.calls), count)
        self.assertTrue((self.root / "output" / result["audio"]["audiobook"]["path"]).is_file())

    def test_model_alias_does_not_reuse_changed_sampling_text_or_reference(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        chunk = next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"])
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        local = ContractLocalFixtureEngine(self.config, self.fixtures)

        for change in ("sampling", "text", "reference"):
            with self.subTest(change=change):
                work = self.root / f"alias-change-{change}"
                first = _render_chapter_chunks({"chunks": [chunk]}, voices, local,
                    local.identity, self.verifier, self.config, work, notify=lambda _: None)
                config = deepcopy(self.config)
                config["engine"].update(model="mlx-community/fish-audio-drama-3-4bit",
                                        cache_model_alias="fishaudio/drama-3")
                changed_chunk, changed_voices = deepcopy(chunk), dict(voices)
                if change == "sampling":
                    config["engine"]["temperature"] = .3
                elif change == "text":
                    changed_chunk["spoken_text"] += " More words."
                    changed_chunk["segment"]["text"] += " More words."
                    changed_chunk["segment"]["end"] += len(" More words.")
                    changed_chunk["source_ranges"][-1]["end"] += len(" More words.")
                else:
                    voice_id = chunk["segment"]["voice_id"]
                    replacement_store = VoiceStore(self.root / "replacement-voices", "pool-fixture")
                    reference = self.root / "replacement-reference.wav"
                    local._write("A new voice reference.", reference, 237)
                    replacement_store.publish(voice_id, voices[voice_id]["profile"], reference,
                        "A new voice reference.", local.voice_binding_identity, {"passed": True}, {})
                    changed_voices[voice_id] = replacement_store.load(voice_id)
                quantized = QuantizedLocalFixtureEngine(config, self.fixtures)

                second = _render_chapter_chunks({"chunks": [changed_chunk]}, changed_voices,
                    quantized, quantized.identity, self.verifier, config, work, notify=lambda _: None)

                self.assertEqual(len(quantized.speech_calls), 1)
                self.assertNotEqual(first[0][0]["wav_path"], second[0][0]["wav_path"])
                self.assertTrue(second[1][0]["report"]["passed"])

    def test_transient_generation_errors_resume_after_repair(self):
        request = {"kind": "fixture", "engine": self.pool.identity}
        folder = self.root / "transient"
        fail = SimpleNamespace(calls=0)

        def generate(path, seed):
            fail.calls += 1
            raise TransportFailure()

        with self.assertRaisesRegex(RenderBlocked, "after 2 attempts"):
            verified_take("Hello there.", generate, folder, request, self.verifier,
                          self.config, notify=lambda _: None)
        self.assertEqual(fail.calls, 2)
        self.assertTrue(read_json(folder / "attempt-001.json")["report"]["retry_on_resume"])
        wav, accepted = verified_take("Hello there.",
            lambda path, seed: self.engines[0]._write("Hello there.", path, seed),
            folder, request, self.verifier, self.config, notify=lambda _: None)
        self.assertTrue(stored_audio.audio_exists(wav))
        self.assertTrue(accepted["report"]["passed"])
        self.assertEqual(accepted["attempt"], 1)

    def test_permanent_http_error_stops_immediately_but_credentials_can_be_repaired(self):
        request, folder = {"kind": "fixture"}, self.root / "credentials"
        with patch.object(self.engines[0], "_write", side_effect=TransportFailure(retryable=False)) as generate:
            with self.assertRaisesRegex(RenderBlocked, "fixture transport failure"):
                verified_take("Hello.", generate, folder, request, self.verifier,
                              self.config, notify=lambda _: None)
            self.assertEqual(generate.call_count, 1)
        wav, accepted = verified_take("Hello.",
            lambda path, seed: self.engines[0]._write("Hello.", path, seed),
            folder, request, self.verifier, self.config, notify=lambda _: None)
        self.assertTrue(accepted["report"]["passed"])

    def test_identical_first_takes_of_concurrent_chapters_are_generated_only_once(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        chunk = next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"])
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        (first_clips, first_reports), (second_clips, second_reports) = self.run_chapters(
            self.pool, [{"number": 1, "chunks": [chunk]}, {"number": 2, "chunks": [chunk]}], voices,
            self.pool.wrap_verifier(self.verifier), self.config, self.root / "work")
        self.assertGreater(self.pool.max_parallel, 1)
        self.assertEqual(sum(len(e.speech_calls) for e in self.engines), 1)
        self.assertEqual(first_clips[0]["wav_path"], second_clips[0]["wav_path"])
        self.assertEqual(first_reports, second_reports)

        # Within one chapter the repeat follows the first take in the chapter
        # history, so it is a different generation and is synthesized again.
        _render_chapter_chunks({"number": 3, "chunks": [chunk, chunk]}, voices, self.pool,
            self.pool.identity, self.pool.wrap_verifier(self.verifier), self.config,
            self.root / "work", notify=lambda _: None)
        self.assertEqual(sum(len(e.speech_calls) for e in self.engines), 2)

    def test_concurrent_identical_speech_at_different_positions_keeps_both_current_mappings(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        original = deepcopy(next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"]))
        moved = deepcopy(original)
        moved["chunk_id"] = "moved-chunk"
        moved["segment"].update(id="moved-segment", block_id="moved-block", sequence=90)
        moved["segment"]["start"] += 100
        moved["segment"]["end"] += 100
        moved["source_ranges"] = [{"start": item["start"] + 100, "end": item["end"] + 100}
                                   for item in moved["source_ranges"]]
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}

        # The same speech opens two concurrently rendered chapters, so both
        # takes have the same (empty) chapter history.
        results = self.run_chapters(self.pool, [{"number": 1, "chunks": [original]},
                                                {"number": 2, "chunks": [moved]}],
                                    voices, self.pool.wrap_verifier(self.verifier), self.config,
                                    self.root / "work")
        clips = [result[0][0] for result in results]
        reports = [result[1][0] for result in results]

        self.assertGreater(self.pool.max_parallel, 1)
        self.assertEqual(sum(len(engine.speech_calls) for engine in self.engines), 1)
        self.assertEqual(len(self.verifier.calls), 1)
        self.assertEqual(clips[0]["wav_path"], clips[1]["wav_path"])
        self.assertEqual([report["chunk_id"] for report in reports], [original["chunk_id"], "moved-chunk"])
        self.assertEqual(reports[0]["request_hash"], reports[1]["request_hash"])
        for expected, clip in zip((original, moved), clips):
            self.assertEqual(clip["segment"], expected["segment"])
            self.assertEqual(clip["source_ranges"], expected["source_ranges"])
        self.assertEqual(len(self.accepted()), 1)

    def test_simultaneous_lanes_with_identical_reference_content_share_verified_audio_and_resume(self):
        self.config["render"]["paragraph_synthesis"] = False
        plan = make_render_plan(self.bundle, self.config)
        chunk = deepcopy(next(c for c in plan["chapters"][0]["chunks"] if not c["silent_control"]))
        chunk["segment"].update(role_id=None, voice_id=None, simultaneous_speakers=[
            {"role_id": "mara_dialogue", "voice_id": "voice_mara"},
            {"role_id": "lena_dialogue", "voice_id": "voice_lena"},
        ])
        store = VoiceStore(self.config["voices"]["directory"], "pool-fixture")
        voices = {key: store.load(key) for key in plan["voice_ids"]}
        args = ({"chunks": [chunk]}, voices, self.pool, self.pool.identity,
                self.pool.wrap_verifier(self.verifier), self.config, self.root / "work")
        clips, reports = _render_chapter_chunks(*args, notify=lambda _: None)
        self.assertEqual(sum(len(e.speech_calls) for e in self.engines), 1)
        lanes = reports[0]["speaker_lanes"]
        self.assertEqual([lane["voice_id"] for lane in lanes], ["voice_mara", "voice_lena"])
        self.assertEqual([lane["role_id"] for lane in lanes], ["mara_dialogue", "lena_dialogue"])
        self.assertTrue(all(lane["report"]["passed"] for lane in lanes))
        self.assertEqual(lanes[0]["request_hash"], lanes[1]["request_hash"])
        self.assertEqual(lanes[0]["audio_sha256"], lanes[1]["audio_sha256"])
        self.assertEqual(reports[0]["report"]["method"], "independently_verified_simultaneous_lanes")
        with patch.object(self.pool, "synthesize", side_effect=AssertionError("regenerated lanes")):
            resumed = _render_chapter_chunks(*args, notify=lambda _: None)
        self.assertEqual(resumed, (clips, reports))

    def test_missing_reference_created_once_locally_keeps_ordinary_voice_binding(self):
        config = deepcopy(self.config)
        config["voice_design"]["type"] = "engine"
        config["render_pool"]["workers"] = [worker("local", local=True)]
        pool = RenderPool(config)
        local = LocalFixtureEngine(self.fixtures)
        pool._workers[0]._engine = local
        store = VoiceStore(self.root / "empty-voices", "new-pool-fixture")
        profile = self.bundle["cast"]["voices"][0]
        lock = store.lock()
        try:
            first = ensure_voice(store, profile["id"], profile, pool, pool.wrap_verifier(self.verifier),
                                 config, self.root / "new-voices-work", notify=lambda _: None)
            self.assertEqual(first["created_with"], pool.voice_binding_identity)
            self.assertEqual(len(local.voice_calls), 1)
            second = ensure_voice(store, profile["id"], profile, pool, pool.wrap_verifier(self.verifier),
                                  config, self.root / "new-voices-work", notify=lambda _: None)
            self.assertEqual(first, second)
            self.assertEqual(len(local.voice_calls), 1)
        finally:
            lock.rmdir()

    def test_failure_keeps_book_locks_until_other_chapter_work_finishes_and_resumes(self):
        # Takes within a chapter are sequential, so the concurrent work that
        # must drain before locks are released belongs to another chapter.
        self.config["render"]["paragraph_synthesis"] = False
        original_chapter = self.bundle["chapters"][0]
        first_chapter, following = deepcopy(original_chapter), deepcopy(original_chapter)
        first_chapter["rows"] = first_chapter["rows"][:4]
        following["rows"] = following["rows"][4:]
        following["entry"]["title"] = "Following chapter"
        following["entry"]["path"] = "scripts/chapter-0002.json"
        self.bundle["chapters"] = [first_chapter, following]
        plan = make_render_plan(self.bundle, self.config)
        self.assertEqual(len(plan["chapters"]), 2)
        first_text = plan["chapters"][0]["chunks"][0]["spoken_text"]
        following_texts = [chunk["spoken_text"] for chunk in plan["chapters"][1]["chunks"]
                           if not chunk["silent_control"]]
        other_started, failed = Event(), Event()
        checked = []
        original = self.pool.synthesize
        calls = []

        def generation(text, *args, **kwargs):
            calls.append(text)
            if text == first_text:
                if not other_started.wait(5):
                    raise AssertionError("the following chapter never overlapped")
                failed.set()
                raise KeyboardInterrupt("fixture stop")
            other_started.set()
            if not failed.wait(5):
                raise AssertionError("the first chapter never failed")
            time.sleep(.01)
            checked.append(((self.root / "bundle" / ".audio-render.lock").is_dir(),
                            (self.root / "work" / ".render.lock").is_dir()))
            return original(text, *args, **kwargs)

        with patch.object(self.pool, "synthesize", side_effect=generation):
            with self.assertRaises(KeyboardInterrupt):
                self.chapters()
        # The failed chapter starts nothing after its failure; the already
        # started chapter drains while the book and cache locks stay held.
        self.assertEqual(calls.count(first_text), 1)
        self.assertEqual(len(calls), 1 + len(following_texts))
        self.assertEqual(checked, [(True, True)] * len(following_texts))
        self.assertFalse((self.root / "bundle" / ".audio-render.lock").exists())
        self.assertFalse((self.root / "work" / ".render.lock").exists())
        before = self.accepted()
        self.assertEqual(len(before), len(following_texts))
        generated = sum(len(engine.speech_calls) for engine in self.engines)
        self.chapters()
        after = self.accepted()
        for path, record in before.items():
            self.assertEqual(after[path], record)
        # Resume renders only the failed chapter; the drained chapter is reused.
        first_spoken = [chunk for chunk in plan["chapters"][0]["chunks"] if not chunk["silent_control"]]
        self.assertEqual(sum(len(engine.speech_calls) for engine in self.engines) - generated,
                         len(first_spoken))

if __name__ == "__main__":
    unittest.main()
