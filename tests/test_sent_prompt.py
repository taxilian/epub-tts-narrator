"""What Drama 3 was given for a take: the literal prompt, rebuilt from the take's own records."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from epub_tts_narrator.renderer import sent_prompt
from epub_tts_narrator.renderer.common import write_json
from epub_tts_narrator.renderer.continuity_codes import history_digest

SEMANTIC_START = 1_000_000


class FakeTokenizer:
    """One id per character, so prompt rows decode back to the exact strings."""

    def encode(self, text):
        return SimpleNamespace(ids=[ord(character) for character in text])


def decode(rows, labels):
    """The prompt's text, with each run of audio rows shown as its label (looked up by frame count)."""
    out, frames = [], 0
    for row in rows:
        if row[0] >= SEMANTIC_START:
            frames += 1
            continue
        if frames:
            out.append(f"«audio: {labels[frames]}»")
            frames = 0
        out.append(chr(row[0]))
    if frames:
        out.append(f"«audio: {labels[frames]}»")
    return "".join(out)


class LayoutMatchesTheRuntime(unittest.TestCase):
    def test_literals_are_the_vendored_runtimes(self):
        from drama3_mlx import prompt
        for name in ("TTS_INSTRUCTION", "REFERENCE_INSTRUCTION", "MESSAGE_END", "GENERATION_START",
                     "UNICODE_WHITE_SPACE"):
            self.assertEqual(getattr(sent_prompt, name), getattr(prompt, name), name)
        self.assertEqual(sent_prompt.SPEAKER_TAG.pattern, prompt.SPEAKER_TAG_PATTERN.pattern)

    def test_directing_prompt_is_the_one_build_prompt_makes(self):
        import numpy as np
        from drama3_mlx.prompt import build_prompt
        config = SimpleNamespace(audio_decoder=SimpleNamespace(num_codebooks=2, vocab_size=10),
                                 semantic_start_token_id=SEMANTIC_START)
        labels = {3: "reference", 4: "first turn", 5: "latest turn"}
        codes = {name: np.zeros((2, frames), dtype=np.int64) for frames, name in labels.items()}
        reference = ("<|speaker:0|> The blood is shared between us.", "reference")
        history = [("<|speaker:0|> [Scandinavian accent][shouting] Run!", "first turn"),
                   ("<|speaker:0|> [Scandinavian accent][low][grim] Five times.", "latest turn")]
        text = "<|speaker:0|> [Scandinavian accent][quiet][uncertain] Where do we go?"
        rows = build_prompt(text, FakeTokenizer(), config, [reference[0]], [codes[reference[1]]],
                            [(words, codes[name]) for words, name in history])
        ours = sent_prompt.directing_segments(
            text, [(reference[0], sent_prompt.Audio(reference[1]))],
            [(words, sent_prompt.Audio(name)) for words, name in history])
        rendered = "".join(part if isinstance(part, str) else f"«audio: {part.label}»" for part in ours)
        self.assertEqual(rendered, decode(rows.tolist(), labels))


class DescribeTakes(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.clips = self.root / "clips"
        self.reference = {"kind": "reference", "reference_sha256": "r" * 64,
                          "reference_text": "The blood is shared between us."}

    def clip(self, name, *, text, spoken, history=(), history_turns=None, history_sha256=None, codes=None,
             segment_id="b1:0:5", attempt=1):
        directory = self.clips / name
        directory.mkdir(parents=True)
        codes = codes or [[1, 2], [3, 4]]
        codes_name = f"{name}-codes"
        write_json(directory / f"{codes_name}.codes.json",
                   {"version": 2, "codebook_size": 10, "text": text, "speakers": ["asset-milla"], "codes": codes})
        kept = [(turn["text"], turn["codes"]) for turn in history]
        write_json(directory / "accepted.json", {
            "attempt": attempt,
            "request": {"kind": "speech", "voice_asset_hash": "asset-milla",
                        "engine": {"sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30}},
                        "chunk": {"segment": {"id": segment_id, "voice_id": "voice-milla"}, "spoken_text": spoken},
                        "continuity": {"takes": [{"request_hash": turn["name"],
                                                  "codes_sha256": f"{turn['name']}-codes"} for turn in history]},
                        "synthesis_identity": {"voice": self.reference}},
            "engine_metadata": {"backend": "mlx", "render_worker": "local", "seed": 7, "duration_seconds": 1.5,
                                "history_turns": len(kept) if history_turns is None else history_turns,
                                "history_available": len(history),
                                "history_sha256": history_sha256 or history_digest(kept),
                                "continuity_codes": {"file": f"{codes_name}.codes.json"}}})
        return {"name": name, "text": text, "codes": codes}

    def test_a_history_turn_kept_in_a_split_passages_part_is_shown(self):
        # Given a line whose earlier history turn is the take of one part of a split passage.
        first = self.clip("first", text="<|speaker:0|> [Scandinavian accent][shouting] Run!", spoken="Run!",
                          segment_id="b0:0:4")
        (self.clips / "split-passage" / "parts").mkdir(parents=True)
        (self.clips / "first").rename(self.clips / "split-passage" / "parts" / "first")
        self.clip("line", text="<|speaker:0|> [Scandinavian accent][quiet] Where do we go?", spoken="Where do we go?",
                  history=[first])
        described = sent_prompt.describe(self.clips / "line", voice_names={"voice-milla": "Milla"})
        # Then the turn is found where the render keeps it, not shown as unavailable.
        self.assertEqual(described["history_heard"], 1)
        self.assertIn('«audio: take of b0:0:4 "Run!", Milla, 1.5 s»', described["prompt"])

    def test_prompt_shows_reference_history_and_line_with_their_audio(self):
        first = self.clip("first", text="<|speaker:0|> [Scandinavian accent][shouting] Run!", spoken="Run!",
                          segment_id="b0:0:4")
        latest = self.clip("latest", text="<|speaker:0|> [Scandinavian accent][low] Five times.",
                           spoken="Five times.", segment_id="b2:0:11", codes=[[5], [6]])
        self.clip("line", text="<|speaker:0|> [Scandinavian accent][quiet] Where do we go?", spoken="Where do we go?",
                  history=[first, latest])

        described = sent_prompt.describe(self.clips / "line", voice_names={"voice-milla": "Milla"})

        self.assertTrue(described["confirmed"])
        self.assertEqual(described["history_heard"], 2)
        self.assertEqual(described["prompt"], (
            "<|im_start|>system\nconvert the provided text to speech reference to the following:"
            "\n\n[Reference 1]\nText: <|speaker:0|> The blood is shared between us.\n"
            "Speech: «audio: Milla's reference recording»<|im_end|>\n"
            "<|im_start|>user\n<|speaker:0|> [Scandinavian accent][shouting] Run!<|im_end|>\n"
            "<|im_start|>assistant\n<|voice|>«audio: take of b0:0:4 \"Run!\", Milla, 1.5 s»<|im_end|>\n"
            "<|im_start|>user\n<|speaker:0|> [Scandinavian accent][low] Five times.<|im_end|>\n"
            "<|im_start|>assistant\n<|voice|>«audio: take of b2:0:11 \"Five times.\", Milla, 1.5 s»<|im_end|>\n"
            "<|im_start|>user\n<|speaker:0|> [Scandinavian accent][quiet] Where do we go?<|im_end|>\n"
            "<|im_start|>assistant\n<|voice|>"))
        self.assertEqual(described["wire"], {
            "text": "<|speaker:0|> [Scandinavian accent][quiet] Where do we go?",
            "history": [(first["text"], first["codes"]), (latest["text"], latest["codes"])],
            "sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30}})
        self.assertEqual([(turn["where"], Path(turn["clip"]).name, turn["codes_file"]) for turn in described["heard"]],
                         [("b0:0:4", "first", "first-codes.codes.json"),
                          ("b2:0:11", "latest", "latest-codes.codes.json")])
        text = "\n".join(sent_prompt.lines(described))
        self.assertIn("seed 7; temperature 0.7, top_p 0.7, top_k 30", text)
        self.assertIn("history turns heard: 2 of 2", text)
        self.assertIn("Confirmed against the take's recorded history digest.", text)

    def test_a_voice_sent_as_its_clips_shows_each_clip_as_its_own_reference(self):
        self.reference = {**self.reference, "sent_as_clips": {"version": 1, "scripts": [
            "The blood is shared.", "Between us.", "Always."]}}
        self.clip("line", text="<|speaker:0|> [Scandinavian accent] Where do we go?", spoken="Where do we go?")
        described = sent_prompt.describe(self.clips / "line", voice_names={"voice-milla": "Milla"})
        self.assertIn("[Reference 1]\nText: <|speaker:0|> The blood is shared.\n"
                      "Speech: «audio: Milla's reference clip 1 of 3»", described["prompt"])
        self.assertIn("[Reference 3]\nText: <|speaker:0|> Always.\nSpeech: «audio: Milla's reference clip 3 of 3»",
                      described["prompt"])
        self.assertNotIn("reference recording", described["prompt"])

    def test_a_prompt_that_dropped_the_latest_turn_shows_only_the_first(self):
        first = self.clip("first", text="<|speaker:0|> Run!", spoken="Run!")
        latest = self.clip("latest", text="<|speaker:0|> Five times.", spoken="Five times.", codes=[[5], [6]])
        self.clip("line", text="<|speaker:0|> Where?", spoken="Where?", history=[first, latest], history_turns=1,
                  history_sha256=history_digest([(first["text"], first["codes"])]))

        described = sent_prompt.describe(self.clips / "line")

        self.assertTrue(described["confirmed"])
        self.assertEqual(described["history_heard"], 1)
        self.assertIn("Run!", described["prompt"])
        self.assertNotIn("Five times.", described["prompt"])

    def test_an_earlier_line_s_opening_label_is_shown_as_it_was_sent(self):
        # Labels are sent with a full stop; a take made before that heard the colon.
        first = self.clip("first", text="<|speaker:0|> Bob: Run!", spoken="Bob: Run!")
        reworded = "<|speaker:0|> Bob. Run!"
        self.clip("now", text="<|speaker:0|> Where?", spoken="Where?", history=[first],
                  history_sha256=history_digest([(reworded, first["codes"])]))
        self.clip("before", text="<|speaker:0|> Where?", spoken="Where?", history=[first])
        for name, words in (("now", reworded), ("before", first["text"])):
            with self.subTest(name=name):
                described = sent_prompt.describe(self.clips / name)
                self.assertTrue(described["confirmed"])
                self.assertEqual(described["wire"]["history"], [(words, first["codes"])])

    def test_records_that_do_not_match_are_never_shown_as_confirmed(self):
        first = self.clip("first", text="<|speaker:0|> Run!", spoken="Run!")
        self.clip("line", text="<|speaker:0|> Where?", spoken="Where?", history=[first], history_sha256="0" * 64)

        described = sent_prompt.describe(self.clips / "line")

        self.assertFalse(described["confirmed"])
        self.assertIn("Not confirmed: The recorded history digest matches none", "\n".join(sent_prompt.lines(described)))

    def test_a_take_without_its_own_generation_says_so(self):
        directory = self.clips / "joined"
        directory.mkdir(parents=True)
        write_json(directory / "accepted.json", {"request": {}, "engine_metadata": {}})
        with self.assertRaisesRegex(sent_prompt.Unavailable, "not one Drama 3 generation"):
            sent_prompt.describe(directory)
        with self.assertRaisesRegex(sent_prompt.Unavailable, "no accepted take"):
            sent_prompt.describe(self.clips / "missing")


if __name__ == "__main__":
    unittest.main()
