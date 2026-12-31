"""A fresh analysis must reach casting without a separate prompt/sample repair.

The model and audio are fixtures: this tests workflow plumbing and continuity,
not whether a generative model follows acoustic directions perceptually.
"""

from epub_tts_narrator.renderer import stored_audio as kept_audio
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.voice_prompts import audiobook_voice_prompt
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.series import load_registry, save_registry
from test_contracts import valid_document
from narrator_fixtures import FakeClient, analyze
from test_renderer_voice_design_integration import (
    FFMPEG, FFPROBE, ReferenceDesigner, TranscriptVerifier,
)


DESCRIPTION = (
    "Female, an adult low alto voice has warm chest resonance, a slight rasp, and crisp consonants."
    " She speaks with a steady conversational cadence."
)
EVIDENCE_QUOTE = "her voice always had a rough edge"
SCRIPT = (
    "“We should take the lantern with us before we leave, because the narrow path "
    "along the water will be difficult to see after sunset. Stay close, and keep "
    "your hand on the rail until we reach the bridge.”"
)


class FreshSeriesClient(FakeClient):
    """Design Mara's voice in full; in a later book she is recognized by what she is called."""

    context = {"Mara": "Mara, the lighthouse keeper"}

    def answer_narrator_voices(self, payload):
        answer = super().answer_narrator_voices(payload)
        for row, asked in zip(answer["v"], payload["voices"]):
            if asked[1] == "Mara":
                row[1:] = [DESCRIPTION, "crisp consonants, steady cadence",
                           "timbre=a slight rasp;pitch=low alto;articulation=crisp consonants;"
                           "pace=steady conversational cadence"]
        return answer


@unittest.skipUnless(FFMPEG, "FFmpeg is required for the fresh series casting test")
class FreshSeriesCastingTests(unittest.TestCase):
    def test_normal_analysis_generates_each_voice_and_sequel_reuses_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            registry_path = root / "series.json"
            source = deepcopy(valid_document()["source"])
            source["blocks"][0]["text"] = "Mara said softly, " + SCRIPT
            source["blocks"][1]["text"] = (
                "Mara, the lighthouse keeper, knew that " + EVIDENCE_QUOTE + ". The lamp had burned above the "
                "harbor for forty years, and every evening the boats came home along the same line of light."
            )
            registry = load_registry(registry_path)
            self.assertEqual(registry["books"], [])
            first_client = FreshSeriesClient()
            first = analyze(source, first_client, root / "cache-1", series_registry=registry)
            self.assertEqual(validate_document(first), [])
            self.assertTrue(first["readiness"]["ready"])
            self.assertEqual([call[1].get("mode", "attribute") for call in first_client.calls],
                             ["narrator_prep", "narrator_markup", "narrator_voices"])
            save_registry(registry_path, registry, first)
            registry = load_registry(registry_path)
            self.assertEqual(len(registry["books"]), 1)
            export_bundle(first, root / "bundle-1")
            first_bundle = load_bundle(root / "bundle-1")

            character = first_bundle["cast"]["characters"][0]
            voice_id = character["voice_id"]
            narrator = next(role for role in first_bundle["cast"]["roles"]
                            if role["id"] == "narrator_main")
            self.assertIsNone(narrator["character_id"])
            self.assertNotEqual(narrator["voice_id"], voice_id)
            profile = next(voice for voice in first_bundle["cast"]["voices"]
                           if voice["id"] == voice_id)
            self.assertEqual(profile["description"], DESCRIPTION)
            self.assertEqual(profile["traits"][-1]["name"], "pace")
            dialogue = next(segment for segment in first["segments"] if segment["kind"] == "dialogue")
            self.assertEqual(dialogue["delivery"]["direction"], "soft and quiet")

            config = deepcopy(DEFAULTS)
            config["engine"]["checkpoint"] = str(root / "drama-model")
            config["verification"]["model"] = str(root / "asr-model")
            config["voice_design"]["type"] = "engine"
            config["voices"].update(directory=str(root / "voices"), series_id=registry["series_id"])
            config["render"].update(work_dir=str(root / "work-1"), output_dir=str(root / "output-1"),
                                    ffmpeg=FFMPEG, ffprobe=FFPROBE or "ffprobe")
            config["quality"] = validate_policy({})
            transcripts = {}
            engine = ReferenceDesigner(transcripts)
            verifier = TranscriptVerifier(transcripts)
            with closing(CastingSession(first_bundle, config, engine_factory=lambda _: engine,
                                        verifier_factory=lambda *args, **kwargs: verifier,
                                        notify=lambda _: None)) as session:
                self.assertFalse(session.store.directory.exists())
                # No prepare_samples(), update_prompt(), manual aliases, or
                # explicit acceptance occurs anywhere in this workflow.
                generated = session.generate_missing()
                self.assertEqual(len(generated), 2)
                self.assertEqual(len(engine.calls), 2)
                self.assertEqual(len(verifier.calls), 2)
                call = next(call for call in engine.calls if call["text"] == SCRIPT[1:-1])
                self.assertEqual(call["prompt"], audiobook_voice_prompt(DESCRIPTION))
                for trait in profile["traits"]:
                    self.assertIn(trait["value"], call["prompt"])
                self.assertNotIn(EVIDENCE_QUOTE, call["prompt"])
                self.assertNotIn("softly", call["prompt"])
                self.assertEqual(first_bundle["source"]["blocks"][0]["text"], "Mara said softly, " + SCRIPT)
                self.assertNotEqual(call["text"], config["voices"]["reference_text"])
                selected = session.store.load(voice_id)
                selected_bytes = kept_audio.read_bytes(selected["reference_audio"])
                self.assertEqual(selected["creation"]["sample_source"]["kind"], "book_excerpt")
                self.assertEqual(selected["creation"]["sample_source"]["book_id"], source["book"]["id"])
                hashes = {row["voice_id"]: row["selected"]["asset_hash"] for row in session.rows()}
                self.assertNotEqual(hashes[narrator["voice_id"]], hashes[voice_id])
                self.assertTrue(all(row["selected"] is not None for row in session.rows()))

            sequel_source = deepcopy(source)
            sequel_source["book"].update(id="book2", title="The Keeper Returns")
            sequel_source["blocks"][0]["text"] = (
                "Mara said softly, “When we return to the lighthouse tomorrow, I will "
                "show you the old maps that explain how the ships found their way home.”"
            )
            sequel = analyze(sequel_source, FreshSeriesClient(), root / "cache-2",
                             series_registry=registry)
            self.assertEqual(validate_document(sequel), [])
            self.assertTrue(sequel["readiness"]["ready"])
            self.assertEqual(sequel["cast"]["characters"][0]["id"], character["id"])
            self.assertEqual(sequel["cast"]["characters"][0]["voice_id"], voice_id)
            inherited = next(voice for voice in sequel["cast"]["voices"] if voice["id"] == voice_id)
            self.assertEqual(inherited["description"], DESCRIPTION)
            self.assertEqual([(trait["name"], trait["value"]) for trait in inherited["traits"]],
                             [(trait["name"], trait["value"]) for trait in profile["traits"]])
            self.assertTrue(all(not trait["evidence"] for trait in inherited["traits"]))
            save_registry(registry_path, registry, sequel)
            self.assertEqual(len(load_registry(registry_path)["books"]), 2)
            export_bundle(sequel, root / "bundle-2")
            sequel_bundle = load_bundle(root / "bundle-2")
            config["render"].update(work_dir=str(root / "work-2"), output_dir=str(root / "output-2"))

            def no_model(*args, **kwargs):
                self.fail("A later book must reuse the selected reference without loading models")

            with closing(CastingSession(sequel_bundle, config, engine_factory=no_model,
                                        verifier_factory=no_model, designer_factory=no_model,
                                        notify=lambda _: None)) as session:
                self.assertEqual(session.generate_missing(), [])
                for row in session.rows():
                    self.assertEqual(row["selected"]["asset_hash"], hashes[row["voice_id"]])
                self.assertEqual(session.store.load(voice_id)["reference_text"], SCRIPT[1:-1])
                self.assertEqual(kept_audio.read_bytes(session.store.load(voice_id)["reference_audio"]), selected_bytes)
            self.assertEqual(len(engine.calls), 2)
            self.assertEqual(len(verifier.calls), 2)


if __name__ == "__main__":
    unittest.main()
