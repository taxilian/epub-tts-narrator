"""The speech server installs its missing models in the background (``model_downloads``, ``model_install``).

Hugging Face, git and uv are stand-ins on this machine (``fake_model_hub``); nothing is downloaded."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import fake_model_hub as hub_module
import local_server_guard  # noqa: F401 - a lock folder of these tests' own, and no real download
from fake_model_hub import FILES, FakeHub
from epub_tts_narrator.renderer import cast_flows, local_designers, model_downloads, model_install, speech_memory
from epub_tts_narrator.renderer.config import DEFAULTS, load_config
from epub_tts_narrator.renderer.local_designers import CHANGERS, SPECS, not_installed, resolve_paths, spec_of
from epub_tts_narrator.renderer.local_server_command import describe
from epub_tts_narrator.renderer.model_downloads import Downloads, progress_of
from epub_tts_narrator.renderer.model_install import InstallError, install
from epub_tts_narrator.renderer.server import _idle_watchdog, make_server, serve

ROOT = Path(__file__).resolve().parents[1]


def until(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("it did not happen in time")
        time.sleep(0.01)
    return True


class HubCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        designers, changers = hub_module.specs()
        lock_folder = self.root / "program-cache"
        for item in (patch.dict(SPECS, designers), patch.dict(CHANGERS, changers),
                     patch.object(model_install, "HUB", self.hub.url), patch.object(model_install, "_run", hub_module.run),
                     patch.object(model_install, "TRY_AGAIN_SECONDS", 0.01), patch.object(model_install, "CHUNK", 1024),
                     patch.object(speech_memory, "directory", lambda: lock_folder),
                     patch.object(model_downloads, "supported", lambda: True),
                     patch.object(model_install, "_free", lambda folder: self.free)):
            item.start()
            self.addCleanup(item.stop)
        self.free = 500 * 10 ** 9
        self.config = {name: resolve_paths(name, spec.settings, self.root) for name, spec in {**SPECS, **CHANGERS}.items()}

    def install(self, name, **options):
        install(name, self.config[name], **options)

    def folder(self, name):
        return Path(self.config[name]["checkpoint"])

    def fetched(self, name="model.safetensors"):
        """Where each request for this file's bytes started."""
        return [start for path, start, _key in self.hub.requests if path.startswith("/files/") and path.endswith(name)]


class InstallTests(HubCase):
    def test_a_model_is_installed_whole_with_the_records_hugging_face_would_leave(self):
        steps = []
        self.assertEqual(not_installed("fireredtts3", self.config["fireredtts3"]).short, "not installed")
        self.install("fireredtts3", say=steps.append)
        self.assertIsNone(not_installed("fireredtts3", self.config["fireredtts3"]))
        folder = self.folder("fireredtts3")
        for name, data in FILES["example/fireredtts3"].items():
            self.assertEqual((folder / name).read_bytes(), data)
        self.assertTrue((self.root / "models/program/program.py").is_file())
        files, revision = local_designers._model_files(folder)
        self.assertEqual(revision, hub_module.REVISION, "a voice names the model as if Hugging Face's tool had fetched it")
        self.assertRegex(files["model.safetensors"], r"^200000:[0-9a-f]{64}$")
        self.assertEqual((steps[-1]["done"], steps[-1]["total"]), (steps[-1]["total"], sum(map(len, FILES["example/fireredtts3"].values()))))
        self.assertEqual([path for path in self.root.rglob("*") if path.suffix in (".unfinished", ".partial")], [])
        self.hub.requests.clear()
        (self.root / "environments/fireredtts3/lib/python3.12/site-packages" / hub_module.MODULE).unlink()
        self.install("fireredtts3")
        self.assertEqual(self.hub.requests, [], "only its environment was missing")

    def test_a_broken_connection_goes_on_from_where_it_stopped(self):
        self.hub.cut["model.safetensors"] = 70_000
        self.install("moss")
        first, second = self.fetched()
        self.assertEqual(first, 0)
        self.assertGreater(second, 0)
        self.assertLessEqual(second, 70_000)
        self.assertEqual((self.folder("moss") / "model.safetensors").read_bytes(), FILES["example/moss"]["model.safetensors"])

    def test_a_stopped_download_is_not_installed_and_is_continued_later(self):
        stop = threading.Event()

        def say(progress):
            if progress["done"] > 50_000:
                stop.set()
        self.hub.slow.set()
        with patch.object(model_install._Progress, "moved", lambda progress, count: (
                setattr(progress, "done", progress.done + count), say({"done": progress.done}))):
            with self.assertRaisesRegex(InstallError, "Stopped"):
                self.install("zonos3", stop=stop)
        self.hub.slow.clear()
        self.assertEqual(not_installed("zonos3", self.config["zonos3"]).short, "not installed")
        self.install("zonos3")
        self.assertGreater(self.fetched()[-1], 0)
        self.assertIsNone(not_installed("zonos3", self.config["zonos3"]))

    def test_a_folder_being_filled_does_not_count_as_installed_even_with_the_needed_files_in_it(self):
        self.install("moss")
        mark = local_designers.unfinished(self.folder("moss"))
        mark.touch()
        self.assertIsNotNone(not_installed("moss", self.config["moss"]))
        self.hub.requests.clear()
        self.install("moss")
        self.assertEqual(self.fetched(), [], "what is right is not fetched again")
        self.assertFalse(mark.exists())

    def test_a_wrong_file_is_never_kept(self):
        self.hub.broken["model.safetensors"] = b"x" * 200_000
        with self.assertRaisesRegex(InstallError, "model.safetensors is not the expected file"):
            self.install("qwen3")
        self.assertFalse((self.folder("qwen3") / "model.safetensors").exists())
        self.assertIsNotNone(not_installed("qwen3", self.config["qwen3"]))
        self.hub.broken.clear()
        self.install("qwen3")

    def test_files_somebody_else_put_there_are_left_alone(self):
        folder = self.folder("moss")
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("my own")
        with self.assertRaisesRegex(InstallError, "has files in it that were not downloaded for this version"):
            self.install("moss")
        self.assertEqual([path.read_text() for path in folder.iterdir()], ["my own"])
        self.assertFalse((self.root / "environments").exists(), "refused before anything is begun")
        environment = self.root / "environments/zonos3"
        (environment / "bin").mkdir(parents=True)
        (environment / "bin/python").write_text("python")
        (environment / "lib/python3.12/site-packages/other-1.0.dist-info").mkdir(parents=True)
        with self.assertRaisesRegex(InstallError, "was not made by this program and lacks what the model needs"):
            self.install("zonos3")
        self.assertFalse((environment / "lib/python3.12/site-packages" / hub_module.MODULE).exists())

    def test_the_renderers_own_environment_is_never_changed(self):
        settings = {**self.config["qwen3"], "python": None}
        with patch.dict(SPECS, {"qwen3": replace(SPECS["qwen3"], python=None, requirements=None)}):
            with patch.object(model_install, "_run") as ran, self.assertRaisesRegex(InstallError, "never changed while it runs"):
                install("qwen3", settings)
        ran.assert_not_called()

    def test_too_little_disk_space_is_said_before_anything_is_begun(self):
        self.free = 11 * 10 ** 9
        with self.assertRaisesRegex(InstallError, "not enough free disk space: it needs 2 GB more with 10 GB left over, "
                                                  "and 11 GB is free"):
            self.install("moss")
        self.assertEqual(self.fetched(), [])
        self.assertFalse((self.root / "models").exists() or (self.root / "environments").exists())

    def test_the_token_goes_to_hugging_face_only(self):
        self.install("moss", token="DO-NOT-LEAK")
        self.assertEqual({key for path, _start, key in self.hub.requests if not path.startswith("/files/")},
                         {"Bearer DO-NOT-LEAK"})
        self.assertEqual({key for path, _start, key in self.hub.requests if path.startswith("/files/")}, {None})

    def test_a_refusal_is_final_and_a_lost_connection_is_worth_another_try(self):
        self.hub.refused["example/moss"] = 404
        with self.assertRaisesRegex(InstallError, "the pinned version is no longer there") as refused:
            self.install("moss")
        self.assertFalse(refused.exception.again)
        self.hub.refused["example/moss"] = 503
        with self.assertRaisesRegex(InstallError, "HTTP 503") as busy:
            self.install("moss")
        self.assertTrue(busy.exception.again)

    def test_zonos3_mini_keeps_its_own_layout_and_the_script_shares_the_code(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        import setup_zonos3_mini
        home = self.root / "models/mini"
        with patch("builtins.print") as said:
            self.assertEqual(setup_zonos3_mini.main([str(home)]), 0)
            self.assertEqual(setup_zonos3_mini.main([str(home)]), 0)
        self.assertIn("already in", said.call_args.args[0])
        self.assertEqual([path.name for path in (home / "models").glob("*.gguf")], ["voice.gguf"])
        self.assertIsNone(not_installed("zonos3_mini", self.config["zonos3_mini"]))
        other, copies = self.root / "elsewhere", self.root / "copies"
        copies.mkdir()
        (copies / "voice.gguf").write_bytes(b"something else")
        with patch("builtins.print"), self.assertRaisesRegex(SystemExit, "voice.gguf is not the expected file"):
            setup_zonos3_mini.main([str(other), "--weights-from", str(copies)])
        self.assertFalse((other / "models/voice.gguf").exists())
        (copies / "voice.gguf").write_bytes(FILES["example/zonos3_mini"]["gguf/voice.gguf"])
        with patch("builtins.print"):
            setup_zonos3_mini.main([str(other), "--weights-from", str(copies)])
        self.assertEqual(len(self.fetched("voice.gguf")), 1, "copied, not downloaded")


class DownloadsTests(HubCase):
    def setUp(self):
        super().setUp()
        self.said = []
        for item in (patch.object(model_downloads, "TRY_AGAIN_SECONDS", 0.01),
                     patch.object(model_downloads, "SAVE_SECONDS", 0),
                     patch.object(model_downloads, "command", lambda: [
                         sys.executable, str(ROOT / "tests/fake_model_hub.py"), self.hub.url])):
            item.start()
            self.addCleanup(item.stop)

    def downloads(self, **options):
        downloads = Downloads(self.config, notify=self.said.append, **options)
        self.addCleanup(downloads.stop)
        return downloads

    def usable(self):
        return {name for name in self.config if name in {**SPECS, **CHANGERS}
                and not not_installed(name, self.config[name])}

    def finish(self, downloads):
        downloads._thread.join(60)
        self.assertFalse(downloads._thread.is_alive())

    def test_everything_missing_is_installed_in_order_but_what_is_turned_off(self):
        self.config["voice_design"] = {"type": "moss"}
        self.config["zonos3"]["enabled"] = False
        seen = []
        downloads = self.downloads(finished=lambda: seen.append(self.usable()))
        self.assertEqual(downloads.wanted(), ["moss", "zonos3_mini", "qwen3", "fireredtts3"],
                         "the configured designer first, then the smallest")
        downloads.start()
        self.finish(downloads)
        self.assertEqual(self.usable(), {"moss", "zonos3_mini", "qwen3", "fireredtts3"})
        self.assertEqual([len(usable) for usable in seen], [1, 2, 3, 4])
        self.assertFalse(self.folder("zonos3").exists())
        self.assertFalse(any("example/zonos3/" in path for path, *_ in self.hub.requests))
        words = not_installed("zonos3", self.config["zonos3"])
        self.assertEqual(words.short, "turned off in the configuration")
        self.assertIn("[zonos3] enabled = false", words)
        self.assertEqual(downloads.status(), {"working": False, "models": {}})
        self.assertIn("FireRedTTS3 is installed and can be chosen in cast.", self.said)
        self.said.clear()
        self.hub.requests.clear()
        again = self.downloads()
        again.start()
        self.finish(again)
        self.assertEqual((self.said, self.hub.requests), ([], []), "what is there is never asked for again")

    def test_how_far_it_is_can_be_seen_by_every_program_and_stopping_keeps_it(self):
        self.config = {"zonos3": self.config["zonos3"], "moss": self.config["moss"]}
        self.config["zonos3"]["enabled"] = True
        self.hub.slow.set()
        first = self.downloads()
        first.start()
        partial = self.folder("moss") / ".cache/epub-tts-narrator"
        until(lambda: any(path.stat().st_size >= 95_000 for path in partial.glob("model.*.partial")))
        until(lambda: not_installed("moss", self.config["moss"]).short == "downloading, 0.0 of 0.0 GB")
        words = not_installed("moss", self.config["moss"])
        self.assertIn("is not ready yet", words)
        self.assertNotIn("\n", words)
        self.assertEqual(not_installed("zonos3", self.config["zonos3"]).short, "waiting to be downloaded")
        status = first.status()
        self.assertTrue(status["working"])
        self.assertEqual(status["models"]["moss"]["state"], "downloading")

        second = self.downloads()       # another server
        second.start()
        until(lambda: any("Another program is downloading" in line for line in self.said))
        self.assertFalse(second.working)
        self.assertEqual(second.status()["models"]["moss"]["state"], "downloading", "it says so too")
        process = first._process
        first.stop()
        self.assertIsNotNone(process.poll(), "the installer has ended")
        self.hub.slow.clear()
        self.finish(second)
        self.assertEqual(self.usable(), {"moss", "zonos3"})
        starts = [start for path, start, _key in self.hub.requests if path == "/files/example/moss/model.safetensors"]
        self.assertGreater(starts[-1], 90_000, "the second server went on where the first stopped")

    def test_one_failure_is_said_and_does_not_stop_the_others_or_repeat_for_ever(self):
        self.config["huggingface"] = {"api_key": "DO-NOT-ECHO"}
        self.hub.refused = {"example/moss": 404, "example/qwen3": 503}
        with patch.object(model_downloads, "TRIES", 2):
            downloads = self.downloads()
            downloads.start()
            self.finish(downloads)
        self.assertEqual(self.usable(), {"zonos3_mini", "fireredtts3", "zonos3"})
        asked = [path for path, *_ in self.hub.requests if "/api/models/example/moss/" in path]
        self.assertEqual(len(asked), 1, "a refusal is not asked again")
        words = not_installed("moss", self.config["moss"])
        self.assertEqual(words.short, "download failed: example/moss: the pinned version is no longer there")
        self.assertIn("run these in a terminal:\n", words)
        self.assertEqual(downloads.status()["models"]["moss"]["state"], "failed")
        self.assertEqual(sum("Downloading Qwen3-TTS again." == line for line in self.said), 1)
        self.assertNotIn("DO-NOT-ECHO", " ".join(self.said) + (speech_memory.directory() / model_downloads.STATE_NAME).read_text())
        self.hub.refused.clear()
        later = self.downloads()
        self.assertEqual(later.wanted(), ["qwen3", "moss"])
        later.start()
        self.finish(later)
        self.assertEqual(later.status()["models"], {})

    def test_the_installer_ends_when_the_server_is_gone(self):
        import subprocess
        self.hub.slow.set()
        process = subprocess.Popen(model_downloads.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                   cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, start_new_session=True)
        self.addCleanup(process.stdout.close)
        process.stdin.write(json.dumps({"name": "moss", "settings": self.config["moss"], "token": None}) + "\n")
        process.stdin.flush()
        until(lambda: self.fetched())
        process.stdin.close()
        self.assertNotEqual(process.wait(timeout=10), 0)

    def test_a_program_that_ended_while_it_downloaded_says_nothing(self):
        state = {"pid": 2 ** 22 + 12345, "models": {model_downloads._key("moss", self.config["moss"]): {
            "state": "downloading", "done": 1, "total": 2}}}
        folder = speech_memory.directory()
        folder.mkdir(parents=True)
        (folder / model_downloads.STATE_NAME).write_text(json.dumps(state))
        self.assertIsNone(progress_of("moss", self.config["moss"]))
        self.assertEqual(not_installed("moss", self.config["moss"]).short, "not installed")

    def test_words_for_a_large_model(self):
        self.assertEqual(model_downloads._words({"state": "downloading", "step": "downloading", "done": 12.2e9,
                                                 "total": 40.4e9}), "downloading, 12 of 40 GB")
        self.assertEqual(model_downloads._words({"state": "downloading", "step": "installing its Python packages",
                                                 "done": 0, "total": 1}), "being installed: installing its Python packages")


class ServerTests(HubCase):
    def server(self):
        config = {**deepcopy(DEFAULTS), **self.config}
        config["server"].update(host="127.0.0.1", port=0, api_key="k")
        config["verification"]["model"] = ""
        engine = SimpleNamespace(voice_capabilities=lambda: {}, close=lambda: None, history_layouts={"directing"})
        server = make_server(config, engine, notify=lambda line: None)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return server

    def test_health_says_what_is_downloaded_and_the_status_command_shows_it(self):
        server = self.server()
        server.downloads._entries = {"moss": {"state": "downloading", "step": "downloading", "done": int(3e9),
                                              "total": int(11.4e9)}}
        speech_memory.directory().mkdir(parents=True, exist_ok=True)
        server.downloads._save(now=True)
        with urlopen(Request(f"http://127.0.0.1:{server.server_address[1]}/health",
                             headers={"Authorization": "Bearer k"}), timeout=10) as response:
            health = json.load(response)
        self.assertEqual(health["downloads"]["models"]["moss"], {
            "label": "MOSS-VoiceGenerator", "state": "downloading", "words": "downloading, 3 of 11 GB",
            "done_gb": 3.0, "total_gb": 11.4})
        self.assertEqual(health["models"]["available"], ["drama-3"], "half a model is never offered")
        self.assertIn("  MOSS-VoiceGenerator: downloading, 3 of 11 GB",
                      describe({"port": 1, "state": "ready", "health": health, "log": "x", "idle_timeout_seconds": 600}))
        self.assertIsNone(server.downloads._thread, "only ``serve`` starts them")
        self.install("moss")
        server.models.look_again()
        self.assertEqual(server.models.installed(), ["moss"])

    def test_only_serve_starts_them_and_never_on_a_rented_gpu(self):
        for rented in (False, True):
            server = Mock(server_address=("127.0.0.1", 8080), keeps_model=rented, seat=SimpleNamespace(idle_seconds=60))
            with patch("epub_tts_narrator.renderer.server.make_server", return_value=server):
                serve({}, notify=lambda line: None)
            self.assertEqual(server.downloads.start.called, not rented)

    def test_the_idle_timeout_waits_for_a_download(self):
        ended = threading.Event()
        server = SimpleNamespace(idle_seconds=lambda: 99, downloads=SimpleNamespace(working=True), shutdown=ended.set)
        threading.Thread(target=_idle_watchdog, args=(server, 0.1, lambda line: None), daemon=True).start()
        self.assertFalse(ended.wait(0.2))
        server.downloads.working = False
        self.assertTrue(ended.wait(10))


class CastTests(HubCase):
    def test_the_designer_list_says_which_are_on_their_way_failed_or_turned_off(self):
        self.config["fireredtts3"]["enabled"] = False
        folder = speech_memory.directory()
        folder.mkdir(parents=True)
        (folder / model_downloads.STATE_NAME).write_text(json.dumps({"pid": os.getpid(), "models": {
            model_downloads._key(name, self.config[name]): entry for name, entry in {
                "zonos3": {"state": "downloading", "step": "downloading", "done": 12.1e9, "total": 40.4e9},
                "moss": {"state": "failed", "error": "the disk is full", "done": 0, "total": 1}}.items()}}))
        logged = []
        ctl = SimpleNamespace(session=SimpleNamespace(config=self.config), log=lambda line, tone=None: logged.append(line))
        labels = dict(cast_flows.designer_options(ctl))
        self.assertTrue(labels["zonos3"].endswith("ZONOS3-Small (downloading, 12 of 40 GB)"), labels["zonos3"])
        self.assertTrue(labels["moss"].endswith("(download failed: the disk is full)"))
        self.assertTrue(labels["fireredtts3"].endswith("(turned off in the configuration)"))
        self.assertTrue(labels["qwen3"].endswith("(not installed)"))
        for name, words in (("zonos3", "is not ready yet: downloading, 12 of 40 GB"),
                            ("fireredtts3", "is turned off in the configuration"),
                            ("moss", "the messages below say how to install it")):
            with self.assertRaisesRegex(cast_flows._Refusal, words):
                cast_flows._require_installed(ctl, name)
        self.assertIn("the disk is full", " ".join(logged))


class SettingsTests(unittest.TestCase):
    def test_a_model_is_turned_off_in_its_own_section(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epub-tts-narrator.toml"
            base = '[engine]\ncheckpoint = "models/drama"\n[verification]\nmodel = "models/asr"\n'
            path.write_text(base + "[zonos3]\nenabled = false\n")
            config = load_config(path)
            self.assertEqual([config[name]["enabled"] for name in (*SPECS, *CHANGERS)], [True, True, True, False, True])
            path.write_text(base + '[moss]\nenabled = "no"\n')
            with self.assertRaisesRegex(ValueError, "moss.enabled must be true or false"):
                load_config(path)

    def test_the_real_models_are_pinned(self):
        for name, spec in {**SPECS, **CHANGERS}.items():
            self.assertGreater(local_designers.estimated_gb(spec), 1)
            for part in spec.parts:
                self.assertRegex(part.revision, r"^[0-9a-f]{40}$")
                self.assertEqual(set(part.checksums) - set(part.files), set())
        self.assertEqual(set(spec_of("zonos3_mini").parts[0].checksums), set(spec_of("zonos3_mini").parts[0].files))


if __name__ == "__main__":
    unittest.main()
