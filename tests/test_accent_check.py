"""The local accent check: each take against windows of its own reference, never an accent by name."""

from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import accent_check as check
    import accent_experiment as experiment
finally:
    sys.path.remove(str(SCRIPTS))

from epub_tts_narrator.renderer.common import write_json


def window(seconds, variety, english=0.999):
    return {"seconds": seconds, "variety": variety, "languages": {"en": english, "sv": 1 - english}}


# A reference the classifier puts on "england" (whatever its real accent), at two lengths.
WINDOWS = [window(2, {"england": 0.96, "canada": 0.04}), window(2, {"england": 0.98, "canada": 0.02}),
           window(6, {"england": 0.5, "canada": 0.5})]


class Scores(unittest.TestCase):
    def test_a_take_is_kept_when_it_lands_where_its_reference_lands_whatever_the_class_names(self):
        kept = check.score({"seconds": 2.2, "variety": {"england": 0.9, "canada": 0.1},
                            "languages": {"en": 0.99}}, WINDOWS)
        lost = check.score({"seconds": 2.2, "variety": {"england": 0.02, "canada": 0.98},
                            "languages": {"en": 0.9999}}, WINDOWS)
        self.assertEqual(kept["verdict"], "kept")
        self.assertEqual(lost["verdict"], "lost")
        self.assertGreater(kept["foreign"], lost["foreign"])
        # The same reference, cut into another class: the verdicts follow the reference, not a label.
        renamed = [dict(item, variety={"us" if label == "england" else "indian": value
                                       for label, value in item["variety"].items()}) for item in WINDOWS]
        self.assertEqual(check.score({"seconds": 2.2, "variety": {"us": 0.9, "indian": 0.1},
                                      "languages": {"en": 0.99}}, renamed)["verdict"], "kept")

    def test_a_take_is_compared_with_reference_windows_of_about_its_own_length(self):
        take = {"seconds": 7.0, "variety": {"england": 0.5, "canada": 0.5}, "languages": {"en": 0.999}}
        self.assertEqual(check.score(take, WINDOWS)["match"], 1.0)
        self.assertLess(check.score(dict(take, seconds=1.8), WINDOWS)["match"], 0.9)
        self.assertEqual([item["seconds"] for item in check.nearest_windows(WINDOWS, 0.5)], [2, 2])

    def test_the_cut_off_is_a_setting(self):
        take = {"seconds": 2, "variety": {"england": 0.3, "canada": 0.7}, "languages": {"en": 0.999}}
        self.assertEqual(check.score(take, WINDOWS, min_match=0.5)["verdict"], "kept")
        self.assertEqual(check.score(take, WINDOWS, min_match=0.9)["verdict"], "lost")

    def test_marks_are_compared_by_how_many_each_keeps_and_how_well_the_scores_separate_them(self):
        scores = {"a": {"match": 0.9, "foreign": 1.0, "verdict": "kept"},
                  "b": {"match": 0.2, "foreign": -1.0, "verdict": "lost"},
                  "c": {"match": 0.8, "foreign": -0.5, "verdict": "kept"}}
        result = check.compare_with_marks(scores, {"a": "clear", "b": "no", "c": "other", "unscored": "no"})
        self.assertEqual(result["kept"], {"clear": [1, 1], "faint": [0, 0], "other": [1, 1], "no": [0, 1]})
        self.assertEqual(result["match"]["clear over none"], 1.0)
        self.assertEqual(result["match"]["clear over other"], 1.0)
        self.assertIsNone(result["match"]["faint over none"])


class Windows(unittest.TestCase):
    def test_each_clip_is_cut_into_half_overlapping_windows_of_every_length_it_holds(self):
        import numpy as np
        seen = []

        def features(audio):
            seen.append(len(audio))
            return {"seconds": 0, "variety": {}, "languages": {}}
        windows = check.reference_windows([np.zeros(int(4.5 * check.RATE), dtype=np.float32)], features)
        lengths = sorted({item["seconds"] for item in windows})
        self.assertEqual(lengths, [1.5, 2, 3, 4])
        self.assertEqual(sum(item["seconds"] == 3 for item in windows), 2)
        self.assertEqual(sum(item["seconds"] == 1.5 for item in windows), 5)
        self.assertTrue(all(size <= 4 * check.RATE for size in seen))


class Cache(unittest.TestCase):
    def test_features_are_kept_per_audio_and_dropped_when_the_models_change(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "features.json"
            calls = []
            first = check.FeatureCache(path, {"variety": "a"})
            first.get("take:1", lambda: calls.append(1) or {"x": 1})
            first.save()
            again = check.FeatureCache(path, {"variety": "a"})
            self.assertEqual(again.get("take:1", lambda: calls.append(2) or {"x": 2}), {"x": 1})
            other = check.FeatureCache(path, {"variety": "b"})
            self.assertEqual(other.get("take:1", lambda: calls.append(3) or {"x": 3}), {"x": 3})
            self.assertEqual(calls, [1, 3])


class ExperimentTakes(unittest.TestCase):
    def test_an_experiment_folder_gives_every_render_and_book_take_under_its_mark_key(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            book = folder / "fixture-book-take.wav"
            book.write_bytes(b"x")
            plan = {"name": "Fixture", "voice_id": "voice_1", "variants": ["no-history"], "workers": ["local"],
                    "seeds": 2, "lines": [{"book_audio": str(book), "heard": [{"audio": str(book)}, {"audio": None}]}]}
            write_json(folder / "plan.json", plan)
            rendered = experiment.render_path(folder, "Fixture", {"variant": "no-history", "number": 1}, "local", 2)
            rendered.parent.mkdir(parents=True)
            rendered.write_bytes(b"x")
            voice_id, takes = check.experiment_takes(folder)
            self.assertEqual(voice_id, "voice_1")
            self.assertEqual(sorted(takes), ["book|book|1|1", "heard|book|1|1", "no-history|local|1|2"])
            self.assertEqual(check.summary({key: {"verdict": "kept"} for key in takes} | {"b1:0:3": {"verdict": "lost"}}),
                             {"book": (1, 1), "heard": (1, 1), "no-history": (1, 1), "book takes": (0, 1)})

    def test_a_render_kept_as_flac_is_found_and_read_through_its_logical_wav(self):
        import wave
        from epub_tts_narrator.renderer.stored_audio import audio_hash, locate, store
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            write_json(folder / "plan.json", {"name": "Fixture", "voice_id": "voice_1", "variants": ["no-history"],
                                              "workers": ["local"], "seeds": 1, "lines": [{}]})
            rendered = experiment.render_path(folder, "Fixture", {"variant": "no-history", "number": 1}, "local", 1)
            rendered.parent.mkdir(parents=True)
            with wave.open(str(rendered), "wb") as target:
                target.setnchannels(1), target.setsampwidth(2), target.setframerate(16000)
                target.writeframes(b"\x00\x10" * 1600)
            checksum = audio_hash(rendered)
            store(rendered)
            self.assertEqual(locate(rendered).suffix, ".flac")
            _voice_id, takes = check.experiment_takes(folder)
            self.assertEqual(takes, {"no-history|local|1|1": str(rendered)})
            self.assertEqual(audio_hash(takes["no-history|local|1|1"]), checksum)
            audio = check.load_audio(takes["no-history|local|1|1"])
            self.assertEqual(len(audio), 1600)
            self.assertAlmostEqual(float(audio[800]), 4096 / 32768, places=3)


if __name__ == "__main__":
    unittest.main()
