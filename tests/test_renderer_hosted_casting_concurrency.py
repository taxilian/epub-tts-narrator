"""ElevenLabs voices generate several at once, each hosted designer up to its own limit (offline fakes only)."""

import base64
from collections import defaultdict
from copy import deepcopy
import math
from pathlib import Path
import struct
import tempfile
import threading
import unittest

from audition_fixtures import prepare_bundle
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.casting_batch import GenerationPool, concurrency
from epub_tts_narrator.renderer.common import read_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.elevenlabs_voice_design import ElevenLabsVoiceDesigner
from epub_tts_narrator.renderer.quality import validate_policy
from test_renderer_voice_design_integration import (
    EXAMPLE, FFMPEG, FFPROBE, ReferencePlaybackEngine, TranscriptVerifier,
)


WAIT_SECONDS = 5
VOICES = ("voice_mara", "voice_lena")


class GatedElevenLabs:
    """Offline ElevenLabs preview service: the first ``hold`` designs wait until that many are in flight."""

    def __init__(self, fixture, hold):
        self.fixture, self.hold = fixture, hold
        self.lock = threading.Lock()
        self.together = threading.Event()
        self.active = self.most = self.posts = 0
        self.designers = []

    def factory(self, settings):
        self.fixture.assertEqual(settings["type"], "elevenlabs")
        designer = ElevenLabsVoiceDesigner(**{key: value for key, value in settings.items() if key != "type"})
        designer._post = self.post

        def no_network(*_args, **_kwargs):
            raise AssertionError("an offline test reached the ElevenLabs network path")
        designer._send = no_network
        self.designers.append(designer)
        return designer

    def post(self, payload):
        with self.lock:
            self.posts += 1
            number = self.posts
            self.active += 1
            self.most = max(self.most, self.active)
            if self.active >= self.hold:
                self.together.set()
        try:
            if number <= self.hold:
                self.together.wait(WAIT_SECONDS)
            pcm = struct.pack("<" + "h" * 24000, *[
                round(4000 * math.sin(2 * math.pi * (200 + number * 100) * n / 24000)) for n in range(24000)])
            return {"text": payload["text"], "previews": [{
                "audio_base_64": base64.b64encode(pcm).decode(), "media_type": "audio/pcm",
                "generated_voice_id": f"fixture_preview_{number}",
            }]}
        finally:
            with self.lock:
                self.active -= 1


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class ElevenLabsConcurrencyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        export_bundle(read_json(EXAMPLE / "reviewed.json"), self.root / "book")
        self.bundle = prepare_bundle(load_bundle(self.root / "book"))
        self.config = deepcopy(DEFAULTS)
        self.config["engine"]["checkpoint"] = str(self.root / "drama-model")
        self.config["verification"]["model"] = str(self.root / "asr-model")
        self.config["voice_design"]["type"] = "elevenlabs"
        self.config["elevenlabs"]["api_key"] = "fixture-elevenlabs-secret"
        self.config["casting"]["reference_clips"] = 1
        self.config["render"].update(max_attempts=3, ffmpeg=FFMPEG, ffprobe=FFPROBE or "ffprobe")
        self.config["quality"] = validate_policy({})
        self.script = ("The lantern will guide our journey home. We can take the longer path "
                       "through the hills and reach the bridge before the storm comes.")
        self.transcripts = defaultdict(lambda: self.script)

    def session(self, remote):
        engine = ReferencePlaybackEngine(self.transcripts)
        verifier = TranscriptVerifier(self.transcripts)
        session = CastingSession(
            self.bundle, self.config, engine_factory=lambda _: engine,
            verifier_factory=lambda *_args, **_kwargs: verifier,
            designer_factory=remote.factory, notify=lambda _message: None)
        self.addCleanup(session.close)
        for voice_id in VOICES:
            session.update_prompt(voice_id, f"A clear adult voice for {voice_id} with a steady, warm pace.",
                                  self.script)
        return session

    def test_bulk_elevenlabs_casting_overlaps_up_to_its_own_limit(self):
        self.config["casting"].update(elevenlabs_concurrency=2, gemini_concurrency=1)
        remote = GatedElevenLabs(self, hold=2)
        session = self.session(remote)

        results = session.ensure_ready_many(list(VOICES))

        self.assertTrue(all(row["selected"] is not None and row["error"] is None for row in results))
        self.assertEqual(remote.most, 2, "ElevenLabs voices were generated one at a time")
        self.assertEqual(len(remote.designers), 2)  # one private designer per worker

    def test_a_limit_of_one_keeps_elevenlabs_casting_serial(self):
        self.config["casting"].update(elevenlabs_concurrency=1, gemini_concurrency=8)
        remote = GatedElevenLabs(self, hold=0)
        session = self.session(remote)

        results = session.ensure_ready_many(list(VOICES))

        self.assertTrue(all(row["selected"] is not None for row in results))
        self.assertEqual(remote.most, 1)

    def test_an_elevenlabs_pool_overlaps_single_requests_and_leaves_the_session_s_designer_alone(self):
        self.config["voice_design"] = {"type": "engine"}  # the session's own designer is local
        remote = GatedElevenLabs(self, hold=2)
        session = self.session(remote)
        before = deepcopy(session.config["voice_design"])
        pool = GenerationPool(session, 2, designer="elevenlabs")
        pool.open()
        try:
            self.assertEqual(session.config["voice_design"], before)
            outcomes = {}

            def run(voice_id):
                outcomes[voice_id] = pool.regenerate(voice_id)
            threads = [threading.Thread(target=run, args=(voice_id,)) for voice_id in VOICES]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(2 * WAIT_SECONDS)
        finally:
            pool.close()
        self.assertEqual(session.config["voice_design"], before)
        self.assertEqual(set(outcomes), set(VOICES))
        self.assertTrue(all(row["creation"]["designer"]["engine"] == "elevenlabs_voice_design"
                            for row in outcomes.values()))
        self.assertEqual(remote.most, 2, "Voices asked for one at a time were generated serially")


class ConcurrencySettingTests(unittest.TestCase):
    def test_each_hosted_designer_reads_its_own_limit_and_others_run_alone(self):
        config = {"casting": {"gemini_concurrency": 2, "elevenlabs_concurrency": 5}}
        self.assertEqual(concurrency(config, "gemini"), 2)
        self.assertEqual(concurrency(config, "elevenlabs"), 5)
        self.assertEqual(concurrency(config, "engine"), 1)
        self.assertEqual(concurrency({"casting": {}}, "elevenlabs"), 1)


if __name__ == "__main__":
    unittest.main()
