"""A short opening label reaches Drama 3 with a full stop, and nothing else about the line changes."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from epub_tts_narrator.renderer.continuity import ChapterContinuity
from epub_tts_narrator.renderer.engines import HistorySynthesis
from epub_tts_narrator.renderer.opening_label import with_full_stops
from epub_tts_narrator.renderer.speech_identity import generation_identity
from test_renderer_speech_identity import paragraph_request, reference, speech_request


class WordingTests(unittest.TestCase):
    def test_short_opening_labels_end_with_a_full_stop(self):
        for text, sent in {
            "<|speaker:0|> Key Information: You can renew.": "<|speaker:0|> Key Information. You can renew.",
            "<|speaker:0|> [General American accent][calm] 2: Ask.": "<|speaker:0|> [General American accent][calm] 2. Ask.",
            "<|speaker:0|> Bob: Hey, are you there?": "<|speaker:0|> Bob. Hey, are you there?",
            "<|speaker:0|> “One: we wait.”": "<|speaker:0|> “One. we wait.”",
            "<|speaker:0|> Question T 5 A 0 5: What is it?": "<|speaker:0|> Question T 5 A 0 5. What is it?",
            "<|speaker:0|> <whisper>Bob: Hey.</whisper>": "<|speaker:0|> <whisper>Bob. Hey.</whisper>",
            "<|speaker:0|> <|phoneme_start|>M IH1 L AH0<|phoneme_end|>: Hey.":
                "<|speaker:0|> <|phoneme_start|>M IH1 L AH0<|phoneme_end|>. Hey.",
            "<|speaker:0|> Bob: Hey.\n<|speaker:1|> Milla: Hello.": "<|speaker:0|> Bob. Hey.\n<|speaker:1|> Milla. Hello.",
        }.items():
            with self.subTest(text=text):
                self.assertEqual(with_full_stops(text), sent)
                self.assertEqual(with_full_stops(sent), sent)

    def test_other_colons_are_sent_as_written(self):
        for text in ("<|speaker:0|> The answer he finally gave was this: run.",
                     "<|speaker:0|> Well, one: we wait.",
                     "<|speaker:0|> He left. Bob: Hey.",
                     "<|speaker:0|> Meet at 10:30 tonight.",
                     "<|speaker:0|> Key Information:",
                     "<|speaker:0|> He said:\n<|speaker:1|> Run.",
                     "<|speaker:0|> [calm: low] We wait."):
            with self.subTest(text=text):
                self.assertEqual(with_full_stops(text), text)


class Recorder(HistorySynthesis):
    def _generate_wire(self, text, references, history, output_path, *, seed, **options):
        self.sent = text, [words for words, _codes in history]
        return {"synthesis_text": text}, [[1]] * 10, 1024


class SendingTests(unittest.TestCase):
    def test_the_line_and_the_earlier_lines_it_hears_are_sent_with_full_stops(self):
        voice = reference()
        chapter = ChapterContinuity({"engine": "fixture"}, {voice["voice_id"]: voice})
        chapter.entries = [{"path": "first", "pinnable": True, "voices": [voice["voice_id"]], "position": None,
                            "marker": {"speakers": [voice["asset_hash"]],
                                       "text": "<|speaker:0|> Key Information: Ten years."},
                            "identity": {"label": "first"}}]
        engine = Recorder()
        with (tempfile.TemporaryDirectory() as folder,
              patch("epub_tts_narrator.renderer.continuity_codes.load_codes", return_value={"codes": [[1]] * 10}),
              chapter.transaction(speech_request(voice))):
            metadata = engine.synthesize("Key Information: You can renew.", voice, Path(folder) / "new-line.wav", seed=7)
        self.assertEqual(engine.sent, ("<|speaker:0|> Key Information. You can renew.",
                                       ["<|speaker:0|> Key Information. Ten years."]))
        # The take's codes say what was sent; its own text is still the line's.
        self.assertEqual(metadata["generated_codes"]["text"], "<|speaker:0|> Key Information. You can renew.")
        self.assertEqual(metadata["synthesis_text"], "Key Information: You can renew.")


class SavedTakeTests(unittest.TestCase):
    def test_takes_sent_either_way_stand_for_the_same_paragraph(self):
        voice = reference()
        request = paragraph_request([("Key Information: You can renew, ", voice, ""), ("twice.", voice, "")])
        voices = {voice["asset_hash"]: voice}
        plain = generation_identity(request, voices)
        self.assertIn("Key Information: ", plain["text"])
        for recorded in (plain["text"], with_full_stops(plain["text"])):
            with self.subTest(recorded=recorded):
                self.assertEqual(generation_identity(request, voices, engine_metadata={"synthesis_text": recorded}), plain)
        with self.assertRaises(ValueError):
            generation_identity(request, voices, engine_metadata={
                "synthesis_text": plain["text"].replace("Key Information: ", "")})


if __name__ == "__main__":
    unittest.main()
