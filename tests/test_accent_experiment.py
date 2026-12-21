"""The accent experiment: each variant's wire text, the requests, resumable renders and the page."""

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import accent_experiment as experiment
finally:
    sys.path.remove(str(SCRIPTS))

from epub_tts_narrator.renderer.common import read_json
from epub_tts_narrator.renderer.engines import EngineError

ACCENT = "Scandinavian accent"
TEXT = "<|speaker:0|> [Scandinavian accent][quiet][uncertain] Where do we go? [laughs] Nowhere."


class VariantTexts(unittest.TestCase):
    def test_each_variant_moves_only_the_opening_tags(self):
        cases = {
            "as-rendered": TEXT,
            "accent-last": "<|speaker:0|> [quiet][uncertain][Scandinavian accent] Where do we go? [laughs] Nowhere.",
            "accent-only": "<|speaker:0|> [Scandinavian accent] Where do we go? [laughs] Nowhere.",
            "one-bracket": "<|speaker:0|> [Scandinavian accent, quiet, uncertain] Where do we go? [laughs] Nowhere.",
            "strong-accent": ("<|speaker:0|> [quiet][uncertain][speaking with a strong Scandinavian accent] "
                              "Where do we go? [laughs] Nowhere."),
            "strong-only": "<|speaker:0|> [speaking with a strong Scandinavian accent] Where do we go? [laughs] Nowhere.",
        }
        for variant, expected in cases.items():
            with self.subTest(variant):
                self.assertEqual(experiment.variant_text(TEXT, variant, ACCENT), expected)

    def test_a_line_needs_its_accent_a_delivery_tag_and_a_few_words(self):
        self.assertTrue(experiment.eligible(TEXT, ACCENT))
        self.assertFalse(experiment.eligible("<|speaker:0|> [Scandinavian accent] Where do we go?", ACCENT))
        self.assertFalse(experiment.eligible("<|speaker:0|> [quiet][uncertain] Where do we go?", ACCENT))
        self.assertFalse(experiment.eligible("<|speaker:0|> [Scandinavian accent][sharp] No!", ACCENT))


def line(number):
    return {"segment": f"b{number}:0:5", "clip": "", "chapter": "ch0001", "words": f"Line {number}.",
            "accent": ACCENT, "text": TEXT, "history": [("<|speaker:0|> [Scandinavian accent] Run!", [[1, 2], [3, 4]])],
            "sampling": {"temperature": 0.95, "top_p": 0.8}, "confirmed": True, "book_audio": None}


class Requests(unittest.TestCase):
    def test_only_the_book_prompt_and_batched_keep_history_and_sampling_variants_set_their_own(self):
        built = experiment.requests([line(1)], ["as-rendered", "batched", "no-history", "accent-last",
                                                "engine-sampling", "card-sampling", "strong-card", "accented-history",
                                                "plain-history", "other-reference"],
                                    accented_history=[("<|speaker:0|> [Scandinavian accent] Yes.", [[5], [6]])],
                                    plain_history=[("<|speaker:0|> [Scandinavian accent] No.", [[7], [8]])],
                                    engine_sampling={"temperature": 0.7, "top_p": 0.7, "top_k": 30})
        by_variant = {request["variant"]: request for request in built}
        self.assertEqual(len(by_variant["as-rendered"]["history"]), 1)
        self.assertEqual(by_variant["batched"]["history"], by_variant["as-rendered"]["history"])
        self.assertEqual(by_variant["no-history"]["history"], [])
        self.assertEqual(by_variant["no-history"]["text"], TEXT)
        self.assertIn("[uncertain][Scandinavian accent] Where", by_variant["accent-last"]["text"])
        self.assertEqual(by_variant["engine-sampling"]["sampling"], {"temperature": 0.7, "top_p": 0.7, "top_k": 30})
        self.assertEqual(by_variant["card-sampling"]["sampling"], {"temperature": 1.0, "top_p": 0.9, "top_k": 30})
        self.assertEqual(by_variant["strong-card"]["sampling"], {"temperature": 1.0, "top_p": 0.9, "top_k": 30})
        self.assertEqual(by_variant["strong-card"]["text"], experiment.variant_text(TEXT, "strong-accent", ACCENT))
        self.assertEqual(by_variant["strong-card"]["history"], [])
        self.assertEqual(by_variant["accented-history"]["history"][0][0], "<|speaker:0|> [Scandinavian accent] Yes.")
        self.assertEqual(by_variant["plain-history"]["history"][0][0], "<|speaker:0|> [Scandinavian accent] No.")
        self.assertEqual(by_variant["plain-history"]["text"], TEXT)
        self.assertEqual(by_variant["other-reference"]["reference"], "other")
        self.assertEqual(by_variant["accent-last"]["sampling"], {"temperature": 0.95, "top_p": 0.8})


    def test_history_variants_drop_the_latest_turn_or_hear_a_reference_clip(self):
        first = ("<|speaker:0|> [Scandinavian accent] First.", [[1], [2]])
        latest = ("<|speaker:0|> [Scandinavian accent][quiet] Latest.", [[3], [4]])
        two = dict(line(1), history=[first, latest])
        one = dict(line(2), history=[first])
        none = dict(line(3), history=[])
        turn = experiment.sample_turns({"text": "A clip of the voice.", "codes": [[9], [9]]})
        built = experiment.requests([two, one, none], ["first-take-only", "sample-history", "sample-then-latest"],
                                    sample_turn=turn)
        got = {(request["variant"], request["number"]): [text for text, _codes in request["history"]]
               for request in built}
        clip = "<|speaker:0|> [Scandinavian accent] A clip of the voice."
        self.assertEqual(got[("first-take-only", 1)], [first[0]])
        self.assertEqual(got[("first-take-only", 3)], [])
        self.assertEqual(got[("sample-history", 1)], [clip])
        self.assertEqual(got[("sample-then-latest", 1)], [clip, latest[0]])
        self.assertEqual(got[("sample-then-latest", 2)], [clip, first[0]])
        self.assertEqual(got[("sample-then-latest", 3)], [clip])
        self.assertTrue(all(request["text"] == TEXT for request in built))

    def test_a_trusted_take_replaces_the_latest_turn_and_keeps_the_pinned_one(self):
        first = ("<|speaker:0|> [Scandinavian accent] First.", [[1], [2]])
        latest = ("<|speaker:0|> [Scandinavian accent][quiet] Latest.", [[3], [4]])
        trusted = ("<|speaker:0|> [Scandinavian accent] Trusted.", [[5], [6]])
        lines = [dict(line(1), history=[first, latest]), dict(line(2), history=[first]), dict(line(3), history=[])]
        built = experiment.requests(lines, ["trusted-latest"], accented_history=[trusted])
        got = {request["number"]: [text for text, _codes in request["history"]] for request in built}
        self.assertEqual(got, {1: [first[0], trusted[0]], 2: [trusted[0]], 3: [trusted[0]]})


    def test_history_accent_only_keeps_the_heard_audio_and_drops_every_delivery_tag(self):
        first = ("<|speaker:0|> [Scandinavian accent][warm][casual] First. [laughs] Yes.", [[1], [2]])
        older = ("<|speaker:0|> [brisk] Older, from before the accent cue.", [[3], [4]])
        built = experiment.requests([dict(line(1), history=[first, older])], ["history-accent-only", "as-rendered"])
        by_variant = {request["variant"]: request for request in built}
        stripped = by_variant["history-accent-only"]
        self.assertEqual(stripped["text"], "<|speaker:0|> [Scandinavian accent] Where do we go? [laughs] Nowhere.")
        self.assertEqual(stripped["history"], [("<|speaker:0|> [Scandinavian accent] First. [laughs] Yes.", [[1], [2]]),
                                               ("<|speaker:0|> Older, from before the accent cue.", [[3], [4]])])
        self.assertEqual(stripped["sampling"], by_variant["as-rendered"]["sampling"])
        self.assertEqual(by_variant["as-rendered"]["history"], [first, older])
        self.assertEqual(experiment.book_direction(TEXT, ACCENT), ["quiet", "uncertain"])

    def test_a_line_is_judged_against_its_paragraph_and_the_two_before_it_in_its_chapter(self):
        blocks = [{"id": f"b{n}", "chapter_id": "ch1" if n < 2 else "ch2", "text": f"Paragraph {n}."} for n in range(6)]
        self.assertEqual(experiment.scene_of(blocks, "b4"), ["Paragraph 2.", "Paragraph 3.", "Paragraph 4."])
        self.assertEqual(experiment.scene_of(blocks, "b2"), ["Paragraph 2."])
        self.assertEqual(experiment.scene_of(blocks, "missing"), [])


class ReferenceClips(unittest.TestCase):
    def test_a_joined_reference_is_cut_at_its_runs_of_exact_silence(self):
        import wave
        from array import array
        from epub_tts_narrator.renderer.reference_clips import join_wavs
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = []
            for index, length in enumerate((300, 500, 200)):
                # Short quiet stretches (exact zeros shorter than the pause) stay inside a clip.
                samples = array("h", [((n % 7) + 1) * (index + 1) if n % 50 else 0 for n in range(length)])
                path = folder / f"fixture-clip-{index}.wav"
                with wave.open(str(path), "wb") as target:
                    target.setnchannels(1); target.setsampwidth(2); target.setframerate(1000)
                    target.writeframes(samples.tobytes())
                paths.append(path)
            joined = join_wavs(paths, folder / "fixture-joined-reference.wav", pause_seconds=0.05)
            record = {"reference_audio": str(joined), "reference_text": "One. Two. Three.",
                      "creation": {"reference_clip_pause_seconds": 0.05,
                                   "reference_clips": [{"reference_text": "One."}, {"reference_text": "Two."},
                                                       {"reference_text": "Three."}]}}
            clips, rate = experiment.reference_clips(record)
            self.assertEqual(rate, 1000)
            self.assertEqual([text for text, _start, _end in clips], ["One.", "Two.", "Three."])
            # The later clips open with a zero sample, which joins the pause before them.
            self.assertEqual([end - start for _text, start, end in clips], [300, 500 - 1, 200 - 1])
            single = dict(record, creation={})
            self.assertEqual(experiment.reference_clips(single)[0], [("One. Two. Three.", 0, 1100)])
            with self.assertRaisesRegex(ValueError, "4 clips"):
                experiment.reference_clips(dict(record, creation=dict(
                    record["creation"], reference_clips=record["creation"]["reference_clips"] + [{"reference_text": "Four."}])))


    def test_a_voices_clips_are_cut_into_separate_references_kept_and_cut_again_for_a_new_recording(self):
        import wave
        from array import array
        from epub_tts_narrator.renderer.reference_clips import join_wavs
        from epub_tts_narrator.renderer.stored_audio import audio_hash, audio_present
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = []
            for index, length in enumerate((300, 500)):
                path = folder / f"fixture-clip-{index}.wav"
                with wave.open(str(path), "wb") as target:
                    target.setnchannels(1); target.setsampwidth(2); target.setframerate(1000)
                    target.writeframes(array("h", [(n % 7) + 1 for n in range(length)]).tobytes())
                paths.append(path)
            joined = join_wavs(paths, folder / "fixture-joined-reference.wav", pause_seconds=0.05)
            record = {"reference_audio": str(joined), "reference_text": "One. Two.", "reference_sha256": "a" * 64,
                      "creation": {"reference_clip_pause_seconds": 0.05,
                                   "reference_clips": [{"reference_text": "One."}, {"reference_text": "Two."}]}}
            root = folder / "experiment"
            self.assertIsNone(experiment.separate_clips(dict(record, creation={}), root, "Teemo"))
            dry = experiment.separate_clips(record, root, "Teemo", write=False)
            self.assertEqual([clip["reference_sha256"] for clip in dry], [None, None])
            self.assertFalse((root / "separate-clips").exists())
            clips = experiment.separate_clips(record, root, "Teemo")
            self.assertEqual([clip["reference_text"] for clip in clips], ["One.", "Two."])
            self.assertTrue(all(audio_present(clip["reference_audio"]) for clip in clips))
            self.assertEqual([audio_hash(clip["reference_audio"]) for clip in clips],
                             [clip["reference_sha256"] for clip in clips])
            self.assertFalse(any(path.suffix == ".wav" for path in (root / "separate-clips").iterdir()),
                             "clips are kept as FLAC")
            self.assertEqual(experiment.separate_clips(record, root, "Teemo"), clips)
            # The separate clips are their own reference identity, so their takes never pose as the joined ones.
            self.assertNotEqual(experiment.reference_identity(clips), record["reference_sha256"])
            with self.assertRaisesRegex(ValueError, "do not join"):
                experiment.separate_clips(dict(record, reference_text="One. Changed."), root, "Teemo")


class HeardTakes(unittest.TestCase):
    def test_a_heard_take_is_the_one_heard_only_while_its_codes_are_still_the_accepted_ones(self):
        from epub_tts_narrator.renderer.common import write_json
        clip = Path(tempfile.mkdtemp())
        (clip / "take.wav").write_bytes(b"audio")
        write_json(clip / "accepted.json", {"audio_file": "take.wav",
                                            "engine_metadata": {"continuity_codes": {"file": "abc.codes.json"}}})
        turn = {"where": "b0:0:4", "clip": str(clip), "codes_file": "abc.codes.json"}
        self.assertEqual(experiment.heard_take(turn), {"segment": "b0:0:4", "audio": str(clip / "take.wav"), "same": True})
        self.assertFalse(experiment.heard_take({**turn, "codes_file": "older.codes.json"})["same"])


class FakeEngine:
    def __init__(self, fail=False):
        self.calls, self.fail, self.lock = [], fail, threading.Lock()

    def synthesize_fish(self, text, voices, output, *, seed, history=()):
        from epub_tts_narrator.renderer.request_sampling import current_sampling
        with self.lock:
            self.calls.append({"text": text, "seed": seed, "history": list(history), "voices": voices,
                               "sampling": current_sampling()})
        if self.fail:
            raise EngineError("worker said no")
        Path(output).write_bytes(f"audio {text} {seed}".encode())
        return {"history_turns": len(history), "finish_reason": "eos", "duration_seconds": 1.0}


class Renders(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.references = {"own": {"kind": "reference", "reference_audio": "/voice.wav", "reference_text": "Hi.",
                                   "reference_sha256": "r" * 64}}
        self.requests = experiment.requests([line(1), line(2)], ["as-rendered", "batched", "accent-only"])

    def test_every_variant_uses_the_same_seeds_on_every_worker_and_a_rerun_reuses_them(self):
        engines = {"local": FakeEngine(), "second-mac": FakeEngine()}
        experiment.render_all(engines, self.root, "Milla", self.requests, self.references, seeds=2, seed_base=1729,
                              notify=lambda _message: None)

        for engine in engines.values():
            self.assertEqual(len(engine.calls), 12)
            seeds = {(call["text"], len(call["history"]), call["seed"]) for call in engine.calls}
            self.assertEqual({seed for *_rest, seed in seeds}, {2729, 2829, 3729, 3829})
            self.assertTrue(all(call["voices"][0]["speaker"] == 0 for call in engine.calls))
            self.assertTrue(all(call["sampling"] == {"temperature": 0.95, "top_p": 0.8} for call in engine.calls))
        self.assertEqual(sorted(call["seed"] for call in engines["local"].calls),
                         sorted(call["seed"] for call in engines["second-mac"].calls))

        again = {"local": FakeEngine(), "second-mac": FakeEngine()}
        experiment.render_all(again, self.root, "Milla", self.requests, self.references, seeds=2, seed_base=1729,
                              notify=lambda _message: None)
        self.assertEqual(again["local"].calls + again["second-mac"].calls, [])

        # The saved plan keeps a line's history turn count, not its codes.
        plan = {"name": "Milla", "voice_id": "voice-milla", "lines": [{**{key: value for key, value in line(number).items() if key != "history"},
                                            "history_turns": 1} for number in (1, 2)]}
        page = experiment.write_index(self.root, plan, self.requests, ["local", "second-mac"], 2).read_text()
        self.assertEqual(page.count("<audio"), 2 * 3 * 2 * 2)
        self.assertIn("As sent, decoded together", page)
        self.assertIn('id="speed"', page)  # 1x/2x listening for every player
        self.assertIn("playbackRate", page)
        self.assertIn("[Scandinavian accent] Where do we go?", page)
        # Every take (and the book's, when it has audio) can be marked accented or not; the marks are tallied per variant.
        self.assertEqual(page.count("class='marks'"), 2 * 3 * 2 * 2)  # these lines have no book audio
        self.assertIn("data-key='accent-only|second-mac|2|2'", page)
        # A take is marked clear, faint, another accent or none; an older page's plain "accent" waits to be sorted.
        self.assertEqual(page.count("data-value='other'"), page.count("class='marks'"))
        self.assertEqual(page.count("data-value='faint'"), page.count("class='marks'"))
        self.assertIn('mark === "yes" ? "marked accent before: which?"', page)
        self.assertIn('"accent-marks:voice-milla:"', page)
        # Each take's delivery is marked too, kept apart from its accent mark, and tallied in its own table.
        self.assertEqual(page.count("class='dmarks'"), page.count("class='marks'"))
        self.assertEqual(page.count("data-value='flat'"), page.count("class='marks'"))
        self.assertIn("id='dtally'", page)
        self.assertIn('STORE + ":delivery"', page)
        self.assertIn("The book's direction: <b>quiet, uncertain</b>", page)
        scened = {**plan, "lines": [{**plan["lines"][0], "scene": ["Before <it>.", "The line's paragraph."]},
                                    plan["lines"][1]]}
        scened_page = experiment.write_index(self.root, scened, self.requests, ["local"], 2).read_text()
        self.assertIn("<p class='before'>Before &lt;it&gt;.</p>", scened_page)
        self.assertIn("<p class='paragraph'>The line&#x27;s paragraph.</p>", scened_page)

        # The book's takes a line heard as history can be heard and marked too; a take redone since says so.
        heard_audio = self.root / "heard-take.flac"
        heard_audio.write_bytes(b"audio")
        heard = {**plan, "lines": [{**plan["lines"][0], "heard": [
            {"segment": "b0:0:4", "audio": str(heard_audio), "same": True},
            {"segment": "b0:9:12", "audio": str(heard_audio), "same": False}]}, plan["lines"][1]]}
        page = experiment.write_index(self.root, heard, self.requests, ["local", "second-mac"], 2).read_text()
        self.assertIn("data-key='heard|book|1|2'", page)
        self.assertIn("Heard as history, turn 2", page)
        self.assertEqual(page.count("the line heard the earlier one"), 1)

        # A named follow-up run keeps its marks apart from the first run's, which used the same line numbers.
        follow_up = experiment.write_index(self.root, {**plan, "run": "follow-up"}, self.requests,
                                           ["local", "second-mac"], 2).read_text()
        self.assertIn('"accent-marks:voice-milla::follow-up"', follow_up)

    def test_shared_workers_make_each_take_once_with_as_many_in_flight_as_each_batches(self):
        class Slow(FakeEngine):
            def __init__(self):
                super().__init__()
                self.active = self.most = 0

            def synthesize_fish(self, *args, **kwargs):
                with self.lock:
                    self.active += 1
                    self.most = max(self.most, self.active)
                time.sleep(0.02)
                try:
                    return super().synthesize_fish(*args, **kwargs)
                finally:
                    with self.lock:
                        self.active -= 1

        engines = {"local": Slow(), "second-mac": Slow()}
        experiment.render_shared(engines, self.root, "Milla", self.requests, self.references, seeds=2, seed_base=1729,
                                 rows={"local": 3, "second-mac": 2}, notify=lambda _message: None)
        calls = engines["local"].calls + engines["second-mac"].calls
        self.assertEqual(len(calls), 12)  # 2 lines x 3 variants x 2 seeds, each once
        self.assertEqual(len(list((self.root / "renders").rglob("*.json"))), 12)
        self.assertEqual({path.parent.name for path in (self.root / "renders").rglob("*.json")}, {experiment.SHARED})
        self.assertEqual({call["seed"] for call in calls}, {2729, 2829, 3729, 3829})  # the seeds render_all uses
        self.assertLessEqual(engines["local"].most, 3)
        self.assertLessEqual(engines["second-mac"].most, 2)
        self.assertGreater(engines["local"].most + engines["second-mac"].most, 2)  # requests were sent together
        made_by = {read_json(path)["worker"] for path in (self.root / "renders").rglob("*.json")}
        self.assertLessEqual(made_by, {"local", "second-mac"})

        again = {"local": Slow(), "second-mac": Slow()}
        experiment.render_shared(again, self.root, "Milla", self.requests, self.references, seeds=2, seed_base=1729,
                                 rows={"local": 1, "second-mac": 1}, notify=lambda _message: None)
        self.assertEqual(again["local"].calls + again["second-mac"].calls, [])

        plan = {"name": "Milla", "voice_id": "voice-milla", "lines": [{**{key: value for key, value in line(number).items() if key != "history"},
                                            "history_turns": 1} for number in (1, 2)]}
        page = experiment.write_index(self.root, plan, self.requests, [experiment.SHARED], 2).read_text()
        self.assertEqual(page.count("<audio"), 2 * 3 * 2)
        self.assertNotIn("not rendered", page)

    def test_separate_variants_send_every_clip_as_one_voices_references_and_otherwise_match_their_base(self):
        clips = [{"kind": "reference", "reference_audio": f"/clip-{n}.wav", "reference_text": f"Clip {n}.",
                  "reference_sha256": str(n) * 64} for n in (1, 2, 3)]
        references = {**self.references, "separate": clips}
        built = experiment.requests([line(1)], ["as-rendered", "separate-as-rendered",
                                                "accent-only", "separate-accent-only"])
        by_variant = {request["variant"]: request for request in built}
        for base in ("as-rendered", "accent-only"):
            separate = by_variant["separate-" + base]
            self.assertEqual((separate["text"], separate["history"], separate["sampling"]),
                             (by_variant[base]["text"], by_variant[base]["history"], by_variant[base]["sampling"]))
            self.assertEqual((separate["reference"], by_variant[base]["reference"]), ("separate", "own"))
        engine = FakeEngine()
        experiment.render_all({"local": engine}, self.root, "Teemo", built, references, seeds=1, seed_base=7,
                              notify=lambda _message: None)
        sent = {(call["text"], len(call["history"]), len(call["voices"])) for call in engine.calls}
        self.assertEqual(len(sent), 4)
        for call in engine.calls:
            if len(call["voices"]) == 3:
                self.assertEqual([(voice["reference_text"], voice["speaker"]) for voice in call["voices"]],
                                 [("Clip 1.", 0), ("Clip 2.", 0), ("Clip 3.", 0)])
        page = experiment.write_index(self.root, {"name": "Teemo", "voice_id": "voice-teemo", "lines": [
            {**{key: value for key, value in line(1).items() if key != "history"}, "history_turns": 1}]},
            built, ["local"], 1).read_text()
        self.assertIn("clips as separate references", page)

    def test_a_failed_render_is_shown_and_tried_again_on_the_next_run(self):
        experiment.render_all({"local": FakeEngine(fail=True)}, self.root, "Milla", self.requests[:1],
                              self.references, seeds=1, seed_base=1, notify=lambda _message: None)
        plan = {"name": "Milla", "voice_id": "voice-milla", "lines": [line(1)]}
        self.assertIn("seed 1 failed", experiment.write_index(self.root, plan, self.requests[:1], ["local"], 1)
                      .read_text())

        engine = FakeEngine()
        experiment.render_all({"local": engine}, self.root, "Milla", self.requests[:1], self.references, seeds=1,
                              seed_base=1, notify=lambda _message: None)
        self.assertEqual(len(engine.calls), 1)
        output = experiment.render_path(self.root, "Milla", self.requests[0], "local", 1)
        self.assertIn("audio_sha256", read_json(output.with_suffix(".json")))
        self.assertTrue(output.is_file())

    def test_a_float_engine_take_is_kept_as_16_bit_flac_reused_and_linked_from_the_page(self):
        import numpy as np
        import soundfile
        from epub_tts_narrator.renderer.stored_audio import audio_hash, locate

        class FloatEngine(FakeEngine):
            def synthesize_fish(self, text, voices, output, *, seed, history=()):
                with self.lock:
                    self.calls.append({"text": text, "seed": seed})
                soundfile.write(output, np.full(2400, 0.25, dtype=np.float32), 24000, subtype="FLOAT")
                return {"history_turns": len(history), "finish_reason": "eos", "duration_seconds": 0.1}

        experiment.render_all({"local": FloatEngine()}, self.root, "Milla", self.requests[:1], self.references,
                              seeds=1, seed_base=1, notify=lambda _message: None)
        output = experiment.render_path(self.root, "Milla", self.requests[0], "local", 1)
        self.assertFalse(output.exists())
        self.assertEqual(locate(output).suffix, ".flac")
        self.assertEqual(soundfile.info(locate(output)).subtype, "PCM_16")
        self.assertEqual(read_json(output.with_suffix(".json"))["audio_sha256"], audio_hash(output))
        self.assertEqual(list(self.root.rglob("*.wav")), [])
        again = FloatEngine()
        experiment.render_all({"local": again}, self.root, "Milla", self.requests[:1], self.references,
                              seeds=1, seed_base=1, notify=lambda _message: None)
        self.assertEqual(again.calls, [])
        plan = {"name": "Milla", "voice_id": "voice-milla", "lines": [line(1)]}
        page = experiment.write_index(self.root, plan, self.requests[:1], ["local"], 1).read_text()
        self.assertIn(f"{output.stem}.flac'", page)
        self.assertNotIn("not rendered", page)


if __name__ == "__main__":
    unittest.main()
