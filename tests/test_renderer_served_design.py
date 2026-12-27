"""The cast tool designs voices on the shared local serve worker instead of loading its own Drama 3."""

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen
import wave

from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.engines import EngineError
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.served_design import OLDER_SERVER, ServedDrama3
from audition_fixtures import prepare_bundle
from shared_fixtures import HISTORY_CAPABILITY, pcm_hash

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "last-lantern" / "bundle"
FFMPEG = shutil.which("ffmpeg")
IDENTITY = {"engine": "drama3_mlx", "model": "fishaudio/drama-3",
            "checkpoint_files_sha256": {"model.safetensors": "a" * 64}, "temperature": 0.7}
CAPABILITIES = {"reference_voice": True, "voice_design": True, **HISTORY_CAPABILITY}
SECRET_TEXT = "DO NOT ECHO the sample line"
SECRET_DESCRIPTION = "DO NOT ECHO a gravelly old sailor"


def write_wav(path, seed):
    rate = 44100
    samples = [round(4000 * math.sin(2 * math.pi * (200 + seed % 300) * i / rate)) for i in range(rate)]
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(struct.pack("<" + "h" * rate, *samples))


class ServeEngine:
    """The model on the worker: designs voices (model-free)."""

    identity = IDENTITY
    voice_design_identity = {**IDENTITY, "voice_design_template_version": 1}
    voice_binding_identity = {"engine": "drama3_mlx", "model": "fishaudio/drama-3"}
    capabilities = CAPABILITIES

    def __init__(self, transcripts):
        self.transcripts = transcripts
        self.designs = []

    def create_voice(self, description, text, path, *, seed):
        self.designs.append({"description": description, "text": text, "seed": seed})
        write_wav(path, seed)
        self.transcripts[pcm_hash(path)] = text
        return {"description_applied": True, "seed": seed, "requested_description": description}

    def synthesize_fish(self, *args, **kwargs):
        raise AssertionError("not used")

    def close(self):
        pass


class ConfiguredEngine:
    """The cast tool's own configured engine: identities only, it must never generate."""

    identity = IDENTITY
    voice_design_identity = {**IDENTITY, "voice_design_template_version": 1}
    voice_binding_identity = {"engine": "drama3_mlx", "model": "fishaudio/drama-3"}
    capabilities = CAPABILITIES

    def create_voice(self, *args, **kwargs):
        raise AssertionError("the cast tool loaded its own Drama 3")

    def synthesize(self, *args, **kwargs):
        raise AssertionError("the cast tool loaded its own Drama 3")


class Verifier:
    identity = {"backend": "fixture-asr", "version": 1}

    def __init__(self, transcripts):
        self.transcripts = transcripts

    def transcribe(self, path):
        text = self.transcripts[pcm_hash(path)]
        words = text.split()
        return {"text": text, "segments": [{
            "text": text, "start": 0.0, "end": 1.0, "avg_logprob": -0.1, "no_speech_prob": 0.001,
            "words": [{"word": word, "start": index / len(words), "end": (index + 1) / len(words),
                       "probability": 0.99} for index, word in enumerate(words)]}]}

    def close(self):
        pass


def start_server(test, engine):
    from epub_tts_narrator.renderer.server import make_server
    events = []
    server = make_server({"server": {"host": "127.0.0.1", "port": 0}, "engine": {"type": "drama3_mlx"}},
                         engine, recognizers=None, notify=events.append)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop():
        server.shutdown()
        server.server_close()
        thread.join(5)
    test.addCleanup(stop)
    return server.server_address[1], events


def client_for(port):
    from epub_tts_narrator.renderer.fish_http import FishHTTPEngine
    return FishHTTPEngine({"url": f"http://127.0.0.1:{port}/v1/tts", "protocol": "fish_inline",
                           "model": "drama-3", "multi_speaker": True})


@unittest.skipUnless(importlib.util.find_spec("msgpack") and importlib.util.find_spec("soundfile"),
                     "requires renderer HTTP dependencies")
class DesignEndpointTests(unittest.TestCase):
    def setUp(self):
        self.transcripts = {}
        self.engine = ServeEngine(self.transcripts)
        self.port, self.events = start_server(self, self.engine)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def get(self, path):
        with urlopen(Request(f"http://127.0.0.1:{self.port}{path}"), timeout=5) as response:
            return json.loads(response.read())

    def test_health_says_the_worker_designs_voices_and_it_describes_its_engine(self):
        self.assertIs(self.get("/health")["voice_design"], True)
        engine = self.get("/v1/engine")
        self.assertEqual(engine["identity"], IDENTITY)
        self.assertEqual(engine["voice_binding_identity"], ServeEngine.voice_binding_identity)
        self.assertTrue(engine["capabilities"]["voice_design"])

    def test_a_design_round_trip_writes_the_sample_and_returns_the_engines_metadata(self):
        served = ServedDrama3(ConfiguredEngine(), {}, resolve=lambda config, notify=None: client_for(self.port))
        output = self.root / "designed-sample-for-test.wav"
        metadata = served.create_voice(SECRET_DESCRIPTION, SECRET_TEXT, output, seed=11)
        self.assertEqual(metadata["requested_description"], SECRET_DESCRIPTION)
        self.assertEqual(self.engine.designs, [{"description": SECRET_DESCRIPTION, "text": SECRET_TEXT, "seed": 11}])
        self.assertEqual(self.transcripts[pcm_hash(output)], SECRET_TEXT)
        with self.assertRaisesRegex(EngineError, "already exists"):
            served.create_voice(SECRET_DESCRIPTION, SECRET_TEXT, output, seed=11)
        log = "\n".join(self.events)
        self.assertIn("voice design completed", log)
        self.assertNotIn("DO NOT ECHO", log)

    def test_a_worker_running_other_weights_is_refused_before_designing(self):
        other = type("Other", (ConfiguredEngine,), {"identity": {**IDENTITY, "checkpoint_files_sha256": {"x": "b"}}})
        served = ServedDrama3(other(), {}, resolve=lambda config, notify=None: client_for(self.port))
        with self.assertRaisesRegex(EngineError, "different model or weights"):
            served.create_voice("A voice.", "A line.", self.root / "refused-sample.wav", seed=1)
        self.assertEqual(self.engine.designs, [])


class LazyServedEngineTests(unittest.TestCase):
    def test_identities_never_find_or_start_the_worker(self):
        resolve = Mock()
        served = ServedDrama3(ConfiguredEngine(), {}, resolve=resolve)
        self.assertEqual(served.identity, IDENTITY)
        self.assertEqual(served.voice_binding_identity, ConfiguredEngine.voice_binding_identity)
        self.assertTrue(served.capabilities["voice_design"])
        served.close()
        resolve.assert_not_called()

    def test_an_older_worker_without_voice_design_is_said_and_replaced_once_unused(self):
        from epub_tts_narrator.renderer.fish_http import FishHTTPError
        client = Mock(url="http://127.0.0.1:8080/v1/tts")
        client._get_json.side_effect = FishHTTPError("Fish HTTP 404", status=404)
        served = ServedDrama3(ConfiguredEngine(), {}, resolve=lambda config, notify=None: client)
        with self.assertRaisesRegex(EngineError, "replaced by itself once nothing has used it"):
            served.create_voice("A voice.", "A line.", Path("unused-sample.wav"), seed=1)
        self.assertIn("older code", OLDER_SERVER)


@unittest.skipUnless(FFMPEG and importlib.util.find_spec("msgpack") and importlib.util.find_spec("soundfile"),
                     "requires FFmpeg and renderer HTTP dependencies")
class CastToolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.bundle = prepare_bundle(load_bundle(EXAMPLE))
        self.config = deepcopy(DEFAULTS)
        self.config["engine"]["checkpoint"] = str(self.root / "tts-model")
        self.config["verification"]["model"] = str(self.root / "asr-model")
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="served-series")
        self.config["render"].update(work_dir=str(self.root / "work"), output_dir=str(self.root / "output"),
                                     max_attempts=2, ffmpeg=FFMPEG, require_cover=False)
        self.config["quality"] = validate_policy({})
        self.config["_config_path"] = str(self.root / "epub-tts-narrator.toml")
        self.transcripts = {}
        self.voice_id = self.bundle["cast"]["voices"][0]["id"]

    def session(self):
        session = CastingSession(self.bundle, self.config, notify=lambda _: None,
                                 verifier_factory=lambda *_a, **_k: Verifier(self.transcripts))
        self.addCleanup(session.close)
        return session

    def test_cast_designs_a_voice_on_the_shared_worker_and_never_loads_its_own_model(self):
        engine = ServeEngine(self.transcripts)
        port, _ = start_server(self, engine)
        with patch("epub_tts_narrator.renderer.engines.create_engine", return_value=ConfiguredEngine()), \
                patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine",
                      side_effect=lambda config, notify=None: client_for(port)) as resolve:
            selected = self.session().generate(self.voice_id)
        self.assertEqual(len(engine.designs), 1)
        self.assertEqual(resolve.call_count, 1)
        self.assertEqual(selected["voice_id"], self.voice_id)
        self.assertIs(selected["creation"]["description_applied"], True)

    def test_without_auto_start_the_cast_tool_keeps_its_own_engine(self):
        self.config["server"]["auto_start"] = False
        own = ConfiguredEngine()
        with patch("epub_tts_narrator.renderer.engines.create_engine", return_value=own), \
                patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine") as resolve:
            self.assertIs(self.session()._get_engine(), own)
        resolve.assert_not_called()

    def test_an_explicit_engine_factory_wins(self):
        own = ConfiguredEngine()
        session = CastingSession(self.bundle, self.config, engine_factory=lambda _settings: own,
                                 notify=lambda _: None)
        self.addCleanup(session.close)
        with patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine") as resolve:
            self.assertIs(session._get_engine(), own)
        resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
