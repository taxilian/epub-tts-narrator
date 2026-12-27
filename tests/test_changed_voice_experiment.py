"""The changed-voice experiment: one model at a time, what each arm is sent, how takes are measured and picked, the blind page."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import changed_voice_experiment as experiment
    import accent_experiment  # noqa: F401  (the script imports its shared helpers where used)
    import compare_reference_clips  # noqa: F401
finally:
    sys.path.remove(str(SCRIPTS))

PYTHON = "/x/.venv-renderer/bin/python -m "


def write_wave(path, value=1000, frames=2400):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(value.to_bytes(2, "little", signed=True) * frames)
    return path


def voice(folder, recipe="older", **changes):
    return {"name": f"Mara {recipe}", "folder": str(folder), "recipe": recipe, "change": "Older, deeper",
            "accent": "Welsh accent", "cue": "Welsh accent; Older, deeper", "script": "We leave at first light.",
            "base": [], "today": [], "lines": [{"segment_id": "s1", "text": "One."}, {"segment_id": "s2", "text": "Two."}],
            **changes}


class OneModelAtATime(unittest.TestCase):
    def test_a_running_server_or_render_counts_and_cast_and_web_do_not(self):
        listing = "\n".join([f"  11 {PYTHON}epub_tts_narrator.renderer serve --port 8080",
                             f"12 {PYTHON}epub_tts_narrator.renderer render runs/book",
                             f"13 {PYTHON}epub_tts_narrator.renderer cast runs/book",
                             f"14 {PYTHON}epub_tts_narrator.renderer web --share",
                             "15 /y/env/bin/python scripts/changed_voice_experiment.py zonos --output x",
                             "16 tmux new python -m epub_tts_narrator.renderer serve"])
        self.assertEqual([pid for pid, _kind in experiment.model_processes(listing)], [11, 12, 15])
        self.assertEqual([pid for pid, _kind in experiment.model_processes(listing, own={15})], [11, 12])

    def test_a_model_step_refuses_beside_another_model_unless_told(self):
        with mock.patch.object(experiment, "running_models", return_value=[(11, "renderer serve")]):
            with self.assertRaisesRegex(ValueError, r"pid 11"):
                experiment.require_free_mac(argparse.Namespace(beside_other_models=False))
            experiment.require_free_mac(argparse.Namespace(beside_other_models=True))


class Plan(unittest.TestCase):
    def test_a_voice_names_its_book_id_and_recipe(self):
        self.assertEqual(experiment.parse_voice("runs/a:b:voice_1:older"),
                         {"book": "runs/a:b", "voice_id": "voice_1", "recipe": "older"})
        for wrong in ("runs/a:voice_1", "runs/a:voice_1:drunk", ":voice_1:older"):
            with self.subTest(wrong), self.assertRaises(ValueError):
                experiment.parse_voice(wrong)

    def test_lines_are_the_voices_own_near_fourteen_words_in_book_order(self):
        def row(name, words, role="mara", **extra):
            return {"id": name, "role_id": role, "text": " ".join(["word"] * words), **extra}
        rows = [row("far", 25), row("near", 15), row("other", 14, role="tom"), row("short", 3),
                row("together", 14, simultaneous_speakers=["mara", "tom"]), row("exact", 14, spoken_text="as spoken")]
        self.assertEqual(experiment.choose_lines(rows, {"mara"}, 2),
                         [{"segment_id": "near", "text": rows[1]["text"]}, {"segment_id": "exact", "text": "as spoken"}])

    def test_the_accent_is_what_the_cue_holds_besides_the_change(self):
        self.assertEqual(experiment.accent_part("Welsh accent; Older, deeper", "Older, deeper"), "Welsh accent")
        self.assertEqual(experiment.accent_part("Older, deeper", "Older, deeper"), "")

    def test_a_copied_recording_is_kept_as_flac_and_the_book_is_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            source = write_wave(Path(folder) / "book" / "Mara-reference.wav")
            before = source.read_bytes()
            copy = experiment.copy_clip(source, Path(folder) / "out", "base-recording", "Mara older")
            self.assertEqual([path.suffix for path in (Path(folder) / "out").iterdir()], [".flac"])
            self.assertEqual(experiment.audio_hash(copy), experiment.audio_hash(source))
            self.assertEqual(source.read_bytes(), before)
            write_wave(source, value=5)
            with self.assertRaisesRegex(ValueError, "another recording"):
                experiment.copy_clip(source, Path(folder) / "out", "base-recording", "Mara older")


class Requests(unittest.TestCase):
    def test_every_dose_is_inside_the_range_zyphra_calls_safe(self):
        safe = {"identity.age": 2, "pitch.pitch": 2, "texture.deep": 4, "texture.husky": 4, "texture.raspy": 4,
                "texture.soft": 4, "delivery.whisper": 1.5, "delivery.tempo": 2, "disfluency.disfluent": 8,
                "expressive.expressive": 8}
        for name, recipe in experiment.RECIPES.items():
            for strength in ("mild", "strong"):
                for control, dose in recipe[strength].items():
                    with self.subTest(recipe=name, control=control):
                        self.assertLessEqual(abs(dose), safe[control])

    def test_the_unchanged_clip_is_sent_no_controls_and_the_others_their_recipe(self):
        item = voice("unused", "hoarse")
        plain, strong = (experiment.zonos_request(item, arm, 7) for arm in ("plain", "strong"))
        self.assertNotIn("controls", plain)
        self.assertEqual(strong["controls"], experiment.RECIPES["hoarse"]["strong"])
        self.assertEqual({key: value for key, value in strong.items() if key != "controls"}, plain)
        self.assertEqual((plain["speaker_mode"], plain["text"], plain["seed"]), ("embedding", item["script"], 7))

    def test_every_arm_of_a_line_shares_its_seed_and_only_new_alone_drops_the_change(self):
        jobs = experiment.line_requests(voice("unused"), {}, "strong", 2, 42)
        self.assertEqual(len(jobs), 2 * 2 * 4)
        by_take = {}
        for arm, number, seed, direction in jobs:
            by_take.setdefault((number, seed), {})[arm] = direction
        self.assertEqual(len(by_take), 4)
        for directions in by_take.values():
            self.assertEqual(directions, {"today": "Welsh accent; Older, deeper", "new-tags": "Welsh accent; Older, deeper",
                                          "new-alone": "Welsh accent", "shifted": "Welsh accent; Older, deeper"})

    def test_retries_of_one_take_never_use_the_next_takes_seed(self):
        seeds = sorted({seed for _arm, _number, seed, _direction in
                        experiment.line_requests(voice("unused"), {}, "strong", 3, 42)})
        self.assertGreaterEqual(min(later - sooner for sooner, later in zip(seeds, seeds[1:])), experiment.ATTEMPTS)

    def test_a_recipe_without_a_pitch_has_no_shifted_arm(self):
        self.assertNotIn("shifted", experiment.arms_of(voice("unused", "hoarse")))

    def test_several_book_clips_stay_separate_references(self):
        clips = [{"audio": f"/x/{name}.wav", "text": name, "sha256": name} for name in ("a", "b")]
        self.assertEqual([clip["reference_text"] for clip in experiment.book_reference(clips)["clips"]], ["a", "b"])
        single = experiment.book_reference(clips[:1])
        self.assertNotIn("clips", single)
        self.assertEqual(single["reference_text"], "a")

    def test_one_embedding_from_several_clips_keeps_their_length_and_ignores_loudness_of_one(self):
        import numpy as np
        mean = experiment.mean_embedding([[3.0, 0.0], [0.0, 5.0]])
        self.assertAlmostEqual(float(np.linalg.norm(mean)), 4.0, places=5)
        self.assertAlmostEqual(float(mean[0]), float(mean[1]), places=5)


class Measuring(unittest.TestCase):
    def test_word_error_ignores_case_and_punctuation_and_counts_each_wrong_word(self):
        self.assertEqual(experiment.word_error("Don\u2019t go, Mara.", "don't go mara"), 0.0)
        self.assertEqual(experiment.word_error("one two three four", "one too three"), 0.5)
        self.assertEqual(experiment.word_error("one two", "one two three four"), 1.0)

    def test_the_pick_has_its_words_right_and_is_the_typical_take_not_the_least_changed(self):
        def take(key, wrong, likeness):
            return {"key": key, "word_error": wrong, "likeness": likeness}
        wrong = take("wrong", 0.3, 0.9)
        takes = [take("least-changed", 0.0, 0.97), wrong, take("most-changed", 0.02, 0.8), take("typical", 0.04, 0.93)]
        self.assertEqual(experiment.pick(takes)["key"], "typical")
        self.assertEqual(experiment.pick([wrong, take("worse", 0.4, 0.95)])["key"], "wrong")

    def test_averages_leave_out_takes_without_a_measurable_pitch(self):
        self.assertEqual(experiment.average([100, None, 200]), 150)
        self.assertIsNone(experiment.average([None]))


class Page(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        folder = self.root / "mara-older"
        base = write_wave(folder / "base.wav")
        today = write_wave(folder / "today.wav")
        item = voice(folder, base=[{"audio": str(base), "text": "x", "sha256": "x"}],
                     today=[{"audio": str(today), "text": "x", "sha256": "x"}])
        for arm in experiment.CLIP_ARMS:
            write_wave(experiment.clip_path(item, arm, 42))
        for arm in ("today", "new-tags"):
            path = write_wave(folder / "drama3-lines" / f"take-{arm}.wav")
            path.with_suffix(".json").write_text(json.dumps(
                {"arm": arm, "key": f"line-1-seed-1042-{arm}", "text": "</script><b>One & two."}))
        (folder / "drama3-lines" / "none.json").write_text(json.dumps({"arm": "shifted", "key": "k", "failed": "no take"}))
        (self.root / "experiment.json").write_text(json.dumps({"version": 1, "voices": [item]}))
        self.picks = {item["name"]: {arm: f"{arm}-seed-42" for arm in experiment.CLIP_ARMS}}
        (self.root / "picks.json").write_text(json.dumps(self.picks))
        self.item = item

    def test_the_order_hides_the_arms_but_stays_the_same(self):
        items = [{"id": f"item-{number}"} for number in range(6)]
        first = experiment.blind(self.root, items)
        self.assertEqual(first, experiment.blind(self.root, list(reversed(items))))
        self.assertEqual([item["letter"] for item in first], list("ABCDEF"))

    def test_a_line_groups_its_arms_and_leaves_out_takes_that_failed(self):
        items = experiment.page_items(self.item, self.picks)
        self.assertEqual({clip["arm"] for clip in items["clips"]}, {"today", *experiment.CLIP_ARMS})
        self.assertEqual([[take["arm"] for take in group] for group in items["lines"]], [["new-tags", "today"]])

    def test_the_page_plays_every_item_without_naming_its_arm_beside_it(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(experiment.main(["page", "--output", str(self.root)]), 0)
        page = (self.root / "index.html").read_text()
        body = page.split("<script>")[0]
        self.assertEqual(body.count("<audio"), 1 + 4 + 2)
        for label in experiment.LABELS.values():
            self.assertNotIn(label, body)
        self.assertNotIn("</script><b>", page)
        self.assertEqual(body.count("data-value="), 6 * 11)

    def test_a_step_without_a_plan_says_so(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch("sys.stderr", new_callable=io.StringIO) as errors:
            self.assertEqual(experiment.main(["page", "--output", empty]), 1)
            self.assertIn("plan step", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
