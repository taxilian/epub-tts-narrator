"""Lines different characters say at once are mixed over the line before them (renderer/line_overlap)."""

from pathlib import Path
import shutil
import tempfile
import unittest

from epub_tts_narrator.renderer.assembly import compose_chapter
from epub_tts_narrator.renderer.line_overlap import INTERRUPT_SECONDS, joins, validate
from test_renderer_assembly import clip, make_wav

RATE = 44100


def lines(root, *speakers):
    """One clip per (segment id, role, kind), each its own half-second take, in order."""
    clips = []
    for number, (identifier, role, kind) in enumerate(speakers):
        path = make_wav(root / f"line-{number}-take.wav", frames=RATE // 2)
        clips.append(clip(path, identifier=identifier, role_id=role, kind=kind, voice_id=f"voice_{role}",
                          block_id=f"b{number}"))
    return clips


class OverlapJoinTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_a_line_said_over_the_one_before_joins_it_in_one_run(self):
        clips = lines(self.root, ("a", "mara", "dialogue"), ("b", "lena", "dialogue"), ("c", "narrator", "narration"))
        marked, problems = joins(clips, {"b": "interrupt"}, RATE)
        self.assertEqual(problems, {})
        self.assertEqual(marked[0]["overlap_join"], {"run": "overlap-0", "index": 0, "count": 2, "overlap": 0.0})
        self.assertEqual(marked[1]["overlap_join"], {"run": "overlap-0", "index": 1, "count": 2, "overlap": 0.5,
                                                     "max_frames": round(INTERRUPT_SECONDS * RATE)})
        self.assertNotIn("overlap_join", marked[2])
        self.assertNotIn("overlap_join", clips[1], "the plan's clips are not changed in place")
        together, _ = joins(clips, {"b": "together"}, RATE)
        self.assertEqual(together[1]["overlap_join"]["overlap"], 1.0)
        self.assertNotIn("max_frames", together[1]["overlap_join"])
        self.assertEqual(joins(clips, {}, RATE), (clips, {}))

    def test_a_line_after_narration_is_joined_as_usual_and_the_log_is_told(self):
        clips = lines(self.root, ("a", "narrator", "narration"), ("b", "lena", "dialogue"))
        marked, problems = joins(clips, {"b": "interrupt"}, RATE)
        self.assertEqual(problems, {"the passage just before it is not another spoken line": 1})
        self.assertFalse(any("overlap_join" in item for item in marked))

    def test_a_chapter_carries_only_known_modes(self):
        self.assertEqual(validate(None), {})
        self.assertEqual(validate({"b": "together"}), {"b": "together"})
        with self.assertRaises(ValueError):
            validate({"b": "shout"})


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg integration")
class OverlapMixTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def compose(self, overlaps):
        clips = lines(self.root, ("a", "mara", "dialogue"), ("b", "lena", "dialogue"), ("c", "narrator", "narration"))
        marked, _ = joins(clips, overlaps, RATE)
        composed = compose_chapter(marked, self.root / f"chapter-{len(overlaps)}-overlap-test.wav",
                                   sample_rate=RATE, normalize_pauses=False)
        return {timing["segment_id"]: timing for timing in composed["segments"]}

    def test_an_interruption_starts_before_the_line_it_cuts_into_ends(self):
        apart = self.compose({})
        self.assertGreater(apart["b"]["chapter_start_frame"], apart["a"]["chapter_end_frame"], "a pause between")
        cut = self.compose({"b": "interrupt"})
        self.assertLess(cut["b"]["chapter_start_frame"], cut["a"]["chapter_end_frame"])
        # Half of a half-second line: under the half-second an interruption may reach back.
        self.assertEqual(cut["b"]["overlaps_previous"], RATE // 4)
        self.assertGreater(cut["c"]["chapter_start_frame"], cut["b"]["chapter_end_frame"],
                           "the narration after them follows as usual")

    def test_lines_said_together_start_at_the_same_moment(self):
        together = self.compose({"b": "together"})
        self.assertEqual(together["b"]["chapter_start_frame"], together["a"]["chapter_start_frame"])
        self.assertEqual(together["b"]["overlaps_previous"],
                         together["a"]["chapter_end_frame"] - together["a"]["chapter_start_frame"])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg integration")
class OverlapRenderTests(unittest.TestCase):
    """An overlap puts only its chapter together again, from the takes it already has."""

    from test_renderer_voice_sound import VoiceSoundRenderTests
    render = VoiceSoundRenderTests.render
    checkpoint = VoiceSoundRenderTests.checkpoint

    def setUp(self):
        self.VoiceSoundRenderTests.setUp(self)

    def with_overlap(self, document, mode):
        from copy import deepcopy
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.renderer.bundle import load_bundle
        revised = deepcopy(document)
        before, line = revised["segments"][1], revised["segments"][2]
        before.update(kind="dialogue", role_id="mara", voice_id="v1")
        line["overlap"] = {"mode": mode, "basis": "user", "evidence": []}
        export_bundle(revised, self.root / f"{mode}-bundle")
        return load_bundle(self.root / f"{mode}-bundle"), line["id"]

    def test_an_interruption_recomposes_its_chapter_from_the_same_takes(self):
        from copy import deepcopy
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
        from epub_tts_narrator.renderer.common import read_json
        plain = deepcopy(self.document)
        plain["segments"][1].update(kind="dialogue", role_id="mara", voice_id="v1")
        export_bundle(plain, self.root / "plain-bundle")
        self.bundle = load_bundle(self.root / "plain-bundle")
        self.render()
        speech, checks = len(self.engine.speech_calls), len(self.verifier.calls)
        first, second = self.checkpoint(1).read_bytes(), self.checkpoint(2).read_bytes()
        apart = {row["segment_id"]: row for row in read_json(self.root / "output" / "sync.json")["segments"]}
        cut, line_id = self.with_overlap(self.document, "interrupt")
        before_plan, plan = make_plan(self.bundle, self.config), make_plan(cut, self.config)
        self.assertEqual([chapter["chunks"] for chapter in plan["chapters"]],
                         [chapter["chunks"] for chapter in before_plan["chapters"]],
                         "the line's chunk (and so its request and grouping) is unchanged")
        self.assertEqual(plan["chapters"][0]["line_overlaps"], {line_id: "interrupt"})
        self.assertNotIn("line_overlaps", plan["chapters"][1])
        self.bundle = cut

        result = self.render()

        self.assertEqual(result["status"], "complete")
        self.assertEqual((len(self.engine.speech_calls), len(self.verifier.calls)), (speech, checks))
        self.assertNotEqual(self.checkpoint(1).read_bytes(), first)
        self.assertEqual(self.checkpoint(2).read_bytes(), second)
        timings = {row["segment_id"]: row for row in read_json(self.root / "output" / "sync.json")["segments"]}
        earlier = self.document["segments"][1]["id"]
        self.assertGreater(apart[line_id]["chapter_start_frame"], apart[earlier]["chapter_end_frame"])
        self.assertLess(timings[line_id]["chapter_start_frame"], timings[earlier]["chapter_end_frame"])
        self.assertIn("overlaps_previous", timings[line_id])


if __name__ == "__main__":
    unittest.main()
