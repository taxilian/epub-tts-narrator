"""The beat experiment: where beats start, what each arm's takes hear, and which of the book's takes are current."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import beat_experiment as experiment
finally:
    sys.path.remove(str(SCRIPTS))


def paragraphs(spec, *, chars=150, teller="narrator"):
    """``"NNDD"``: N narration alone, D a paragraph with a spoken line; H a heading, S a separator."""
    result = []
    for index, kind in enumerate(spec):
        text = {"H": "CHAPTER TWO", "S": "* * *"}.get(kind, f"words {index}")
        result.append({"block": f"b{index:03d}", "text": text, "chars": 10 if kind in "HS" else chars,
                       "dialogue": kind == "D", "narration_voice": None if kind in "DS" else teller})
    return result


class BeatStarts(unittest.TestCase):
    def test_a_run_of_the_other_kind_starts_a_beat_and_a_single_paragraph_does_not(self):
        starts = experiment.beat_starts(paragraphs("NNDNNDDNNN"), cap=0)
        self.assertEqual(starts, {"b000": "chapter start", "b005": "conversation", "b007": "narration"})

    def test_the_first_long_run_sets_the_beats_kind_without_starting_another(self):
        # A heading, one dialogue paragraph, one of narration, then a conversation: one beat.
        starts = experiment.beat_starts(paragraphs("HDNDDDD"), cap=0)
        self.assertEqual(starts, {"b000": "chapter start"})

    def test_headings_separators_and_a_new_teller_start_beats(self):
        found = experiment.beat_starts(paragraphs("NNNHNNSNN"), cap=0)
        self.assertEqual(found, {"b000": "chapter start", "b003": "heading", "b007": "separator"})
        other = paragraphs("NNNN")
        for paragraph in other[2:]:
            paragraph["narration_voice"] = "first person"
        self.assertEqual(experiment.beat_starts(other, cap=0), {"b000": "chapter start", "b002": "teller"})

    def test_a_long_beat_is_cut_at_the_next_paragraph(self):
        # 150 characters is 10 seconds: past 25 seconds, the fourth paragraph starts a beat.
        starts = experiment.beat_starts(paragraphs("NNNNNNN"), cap=25)
        self.assertEqual(starts, {"b000": "chapter start", "b003": "length", "b006": "length"})

    def test_beat_numbers_follow_the_starts(self):
        items = paragraphs("NNDD")
        self.assertEqual(experiment.beat_numbers(items, {"b000": "x", "b002": "y"}),
                         {"b000": 0, "b001": 0, "b002": 1, "b003": 1})


class Streams(unittest.TestCase):
    def setUp(self):
        # Two voices over three paragraphs; paragraph b001 starts a new beat.
        self.takes = [{"key": key, "voice_id": voice, "block": block, "render": True}
                      for key, voice, block in [("n1", "N", "b000"), ("m1", "M", "b000"), ("n2", "N", "b000"),
                                                ("n3", "N", "b001"), ("m2", "M", "b001"), ("n4", "N", "b002")]]
        self.takes.insert(2, {"key": "kept", "voice_id": "N", "block": "b000"})
        self.beat_of = {"b000": 0, "b001": 1, "b002": 1}

    def heard(self, arm):
        calls = {}

        def render(take, heard):
            calls[take["key"]] = [text for text, _codes in heard]
            return {"text": take["key"], "codes": [[0]], "audio": take["key"]}
        chosen = experiment.run_chapter(arm, self.takes, self.beat_of, render=render)
        return calls, chosen

    def test_one_stream_per_voice_per_chapter(self):
        calls, chosen = self.heard("chapter")
        self.assertEqual(calls, {"n1": [], "m1": [], "n2": ["n1"], "n3": ["n1", "n2"], "m2": ["m1"],
                                 "n4": ["n1", "n3"]})
        self.assertNotIn("kept", chosen)

    def test_every_voice_starts_again_at_its_first_take_in_a_new_beat(self):
        calls, chosen = self.heard("beats")
        self.assertEqual(calls, {"n1": [], "m1": [], "n2": ["n1"], "n3": [], "m2": [], "n4": ["n3"]})
        self.assertEqual([key for key, value in chosen.items() if value["new_stream"]], ["n1", "m1", "n3", "m2"])


class CurrentTakes(unittest.TestCase):
    def test_only_the_takes_the_chapter_checkpoint_published_in_reading_order(self):
        with tempfile.TemporaryDirectory() as folder:
            clips = Path(folder) / "clips"

            def clip(name, chunk_id, sha, sequence, start=0, chapter="ch0001"):
                directory = clips / name
                directory.mkdir(parents=True)
                (directory / "take.wav").write_bytes(b"audio")
                segment = {"id": f"b{sequence}:0:9", "block_id": f"b{sequence}", "voice_id": "N",
                           "chapter_id": chapter, "sequence": sequence, "break_after": "paragraph"}
                (directory / "accepted.json").write_text(json.dumps({
                    "audio_file": "take.wav", "audio_sha256": sha,
                    "engine_metadata": {"continuity_codes": {"file": "codes.json"}},
                    "request": {"chunk": {"chunk_id": chunk_id, "segment": segment, "spoken_start": start,
                                          "spoken_text": "x" * 30},
                                "synthesis_identity": {"voice": {"reference_sha256": "ref"}}}}))
            clip("second", "c2", "s2", 2)
            clip("first", "c1", "s1", 1)
            clip("old-take-of-first", "c1", "stale", 1)
            clip("other-chapter", "c9", "s9", 1, chapter="ch0002")
            checkpoint = {"acceptance": [{"chunk_id": "c1", "audio_sha256": "s1"},
                                         {"chunk_id": "c2", "audio_sha256": "s2"}]}
            takes = experiment.current_takes(folder, "ch0001", checkpoint)
            self.assertEqual([take["clip"] for take in takes], [str(clips / "first"), str(clips / "second")])
            # The take's whole voice conditioning, so a voice of clips is compared as its clips.
            self.assertEqual(takes[0]["voice_identity"], {"reference_sha256": "ref"})
            self.assertTrue(takes[0]["single"])
            checkpoint["acceptance"].append({"chunk_id": "c3", "audio_sha256": "s3"})
            with self.assertRaisesRegex(ValueError, "1 of the chapter's 3 published takes"):
                experiment.current_takes(folder, "ch0001", checkpoint)

    def test_a_take_kept_as_flac_is_found_by_its_flac(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "clips" / "only"
            directory.mkdir(parents=True)
            (directory / "take.flac").write_bytes(b"fLaC")  # the record names take.wav; the disk keeps its FLAC
            segment = {"id": "b1:0:9", "block_id": "b1", "voice_id": "N", "chapter_id": "ch0001", "sequence": 1}
            (directory / "accepted.json").write_text(json.dumps({
                "audio_file": "take.wav", "audio_sha256": "s1",
                "request": {"chunk": {"chunk_id": "c1", "segment": segment, "spoken_text": "x"}}}))
            takes = experiment.current_takes(folder, "ch0001", {"acceptance": [{"chunk_id": "c1", "audio_sha256": "s1"}]})
            self.assertEqual(takes[0]["audio"], str(directory / "take.flac"))


class Blind(unittest.TestCase):
    def test_order_is_fixed_per_folder_and_key(self):
        self.assertEqual(experiment.hidden_first("/a", "k"), experiment.hidden_first("/a", "k"))
        self.assertEqual(len({experiment.hidden_first("/a", f"k{index}") for index in range(20)}), 2)


if __name__ == "__main__":
    unittest.main()
