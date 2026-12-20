"""Gemini casting concurrency is bounded file configuration."""

from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.renderer.config import load_config


class CastingConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "renderer.toml"
        self.base = '[engine]\ncheckpoint="./tts-model"\n[verification]\nmodel="./asr-model"\n'

    def load(self, text=""):
        self.path.write_text(self.base + text)
        return load_config(self.path)

    def test_each_hosted_designer_s_concurrency_defaults_to_four(self):
        config = self.load()
        self.assertEqual(config["casting"]["gemini_concurrency"], 4)
        self.assertEqual(config["casting"]["elevenlabs_concurrency"], 4)

    def test_each_hosted_designer_s_concurrency_accepts_integer_bounds_on_its_own(self):
        for key, other in (("gemini_concurrency", "elevenlabs_concurrency"),
                           ("elevenlabs_concurrency", "gemini_concurrency")):
            for value in (1, 2, 8):
                with self.subTest(key=key, value=value):
                    config = self.load(f"[casting]\n{key}={value}\n")
                    self.assertEqual(config["casting"][key], value)
                    self.assertEqual(config["casting"][other], 4)

    def test_each_hosted_designer_s_concurrency_rejects_nonintegers_and_out_of_range_values(self):
        for key in ("gemini_concurrency", "elevenlabs_concurrency"):
            for value in (0, -1, 9, "true", "1.0", '"4"', "[]"):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, f"casting.{key}"):
                    self.load(f"[casting]\n{key}={value}\n")

    def test_reference_clips_default_to_three_and_accept_one_through_three(self):
        self.assertEqual(self.load()["casting"]["reference_clips"], 3)
        for value in (1, 2, 3):
            with self.subTest(value=value):
                self.assertEqual(self.load(f"[casting]\nreference_clips={value}\n")["casting"]["reference_clips"], value)

    def test_reference_clips_reject_nonintegers_and_out_of_range_values(self):
        for value in (0, 4, "true", "2.0", '"3"'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "casting.reference_clips"):
                self.load(f"[casting]\nreference_clips={value}\n")

    def test_elevenlabs_designs_with_voice_design_v4_unless_set_and_refuses_what_v4_does_not_take(self):
        self.assertEqual(self.load()["elevenlabs"]["model"], "eleven_ttv_v4")
        for text, message in (("guidance_scale=8.0\n", "2.5 through 7.5"),
                              ("loudness=0.5\n", "loudness is not supported")):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    self.load("[elevenlabs]\n" + text)
                config = self.load('[elevenlabs]\nmodel="eleven_ttv_v3"\n' + text)
                self.assertEqual(config["elevenlabs"]["model"], "eleven_ttv_v3")
        with self.assertRaisesRegex(ValueError, "eleven_ttv_v4, eleven_ttv_v3 or eleven_multilingual_ttv_v2"):
            self.load('[elevenlabs]\nmodel="eleven_ttv_v5"\n')


if __name__ == "__main__":
    unittest.main()
