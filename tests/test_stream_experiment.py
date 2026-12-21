"""The stream experiment: what each arm's lines hear, how it chooses and restarts, the joined run and resumable renders."""

from pathlib import Path
import sys
import tempfile
import unittest
import wave

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import stream_experiment as experiment
    import accent_experiment  # noqa: F401  (the script imports its shared helpers where used)
finally:
    sys.path.remove(str(SCRIPTS))

GATE = {"match": 0.5, "foreign": 0.5}


def lines(count):
    return [{"key": f"b{index:03d}@0", "text": f"line {index}", "sampling": {}} for index in range(1, count + 1)]


class FakeRender:
    """Records what each take heard; a take's score comes from ``scores[(line, candidate, fresh)]``."""

    def __init__(self, scores=None):
        self.calls, self.scores = [], scores or {}

    def __call__(self, index, item, heard, candidate, fresh):
        self.calls.append((index, candidate, fresh, [text for text, _codes in heard]))
        name = f"{item['key']}/{candidate}{'f' if fresh else ''}"
        return {"text": name, "codes": [[index]], "audio": name, "fresh": fresh,
                "score": self.scores.get((index, candidate, fresh), {"match": 0.9, "foreign": 1.0})}


def score(take):
    return take["score"]


class Streams(unittest.TestCase):
    def test_history_is_the_streams_first_and_latest_take(self):
        takes = [{"text": name, "codes": [[number]]} for number, name in enumerate("abc")]
        self.assertEqual(experiment.history([]), [])
        self.assertEqual(experiment.history(takes[:1]), [("a", [[0]])])
        self.assertEqual(experiment.history(takes), [("a", [[0]]), ("c", [[2]])])

    def test_one_take_hears_its_own_earlier_takes_and_starts_without_history(self):
        render = FakeRender()
        chosen = experiment.run_arm("one-take", lines(3), render=render, score=None, candidates=4, gate=GATE)
        self.assertEqual([call[3] for call in render.calls],
                         [[], ["b001@0/0"], ["b001@0/0", "b002@0/0"]])
        self.assertEqual([line["new_stream"] for line in chosen], [True, False, False])

    def test_split_at_starts_a_new_stream_at_the_chosen_line(self):
        render = FakeRender()
        chosen = experiment.run_arm("split-at", lines(4), render=render, score=None, candidates=4, gate=GATE,
                                    split_at={"b003@0"})
        self.assertEqual([call[3] for call in render.calls],
                         [[], ["b001@0/0"], [], ["b003@0/0"]])
        self.assertEqual([line["new_stream"] for line in chosen], [True, False, True, False])

    def test_best_keeps_the_top_ranked_candidate_and_the_next_line_hears_it(self):
        render = FakeRender({(0, 2, False): {"match": 0.95, "foreign": 2.0}})
        chosen = experiment.run_arm("best", lines(2), render=render, score=score, candidates=3, gate=GATE)
        self.assertEqual(chosen[0]["audio"], "b001@0/2")
        self.assertEqual(len(chosen[0]["candidates"]), 3)
        self.assertEqual({tuple(call[3]) for call in render.calls if call[0] == 1}, {("b001@0/2",)})

    def test_best_split_restarts_without_history_when_no_candidate_passes(self):
        lost = {"match": 0.9, "foreign": -0.5}
        scores = {(1, candidate, False): lost for candidate in range(2)}
        scores[(1, 1, True)] = {"match": 0.8, "foreign": 1.2}
        scores[(1, 0, True)] = {"match": 0.3, "foreign": 3.0}  # higher rank, but fails the gate
        render = FakeRender(scores)
        chosen = experiment.run_arm("best-split", lines(3), render=render, score=score, candidates=2, gate=GATE)
        self.assertEqual(chosen[1]["audio"], "b002@0/1f")
        self.assertTrue(chosen[1]["new_stream"])
        self.assertEqual(chosen[1]["history_turns"], 0)
        fresh = [call for call in render.calls if call[2]]
        self.assertEqual([(call[0], call[3]) for call in fresh], [(1, []), (1, [])])
        # The next line hears only the new stream.
        self.assertEqual({tuple(call[3]) for call in render.calls if call[0] == 2}, {("b002@0/1f",)})

    def test_best_split_keeps_the_stream_when_a_candidate_passes(self):
        render = FakeRender()
        chosen = experiment.run_arm("best-split", lines(2), render=render, score=score, candidates=2, gate=GATE)
        self.assertFalse(chosen[1]["new_stream"])
        self.assertFalse(any(call[2] for call in render.calls))

    def test_a_line_without_history_keeps_the_best_candidate_that_passes(self):
        render = FakeRender({(0, 0, False): {"match": 0.3, "foreign": 3.0}, (0, 1, False): {"match": 0.7, "foreign": 0.6}})
        chosen = experiment.run_arm("best", lines(1), render=render, score=score, candidates=2, gate=GATE)
        self.assertEqual(chosen[0]["audio"], "b001@0/1")

    def test_best_restart_starts_a_new_stream_at_the_chosen_line_and_when_lost(self):
        lost = {"match": 0.9, "foreign": -0.5}
        render = FakeRender({(3, 0, False): lost, (3, 1, False): lost})
        chosen = experiment.run_arm("best-restart", lines(4), render=render, score=score, candidates=2, gate=GATE,
                                    split_at={"b002@0"})
        self.assertEqual([line["new_stream"] for line in chosen], [True, True, False, True])
        self.assertEqual({tuple(call[3]) for call in render.calls if call[0] == 1}, {()})
        self.assertEqual(chosen[3]["history_turns"], 0)


class Joining(unittest.TestCase):
    def takes(self):
        return [
            {"key": "b1@0", "segment": "b1", "voice_id": "n", "audio": "n1", "break_after": "none", "single": True},
            {"key": "b1@40", "segment": "b1", "voice_id": "m", "audio": "m1", "break_after": "paragraph", "single": True},
            {"key": "b2@0", "segment": "b2", "voice_id": "n", "audio": "n2", "break_after": "paragraph", "single": True},
            {"key": "b3@0", "segment": "b3", "voice_id": "m", "audio": "m2", "break_after": "paragraph", "single": True},
        ]

    def test_the_arms_takes_replace_the_voices_and_others_keep_the_books(self):
        parts = experiment.timeline(self.takes(), "b1@40", "b3@0", {"b1@40": "x1", "b3@0": "x2"})
        self.assertEqual([(key, audio) for key, audio, _pause in parts],
                         [("b1@40", "x1"), ("b2@0", "n2"), ("b3@0", "x2")])
        self.assertEqual(parts[0][2], experiment.PARAGRAPH_PAUSE)

    def test_a_voices_lines_are_its_single_takes_from_the_start(self):
        found = experiment.voice_lines(self.takes(), "m", start="b3")
        self.assertEqual([item["key"] for item in found], ["b3@0"])
        with self.assertRaises(ValueError):
            experiment.voice_lines(self.takes(), "m", start="b2")

    def test_the_join_starts_each_take_after_the_ones_before_and_their_pauses(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, frames in (("one", 8000), ("two", 4000)):
                path = Path(folder) / f"{name}-fixture-take.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setnchannels(1), audio.setsampwidth(2), audio.setframerate(8000)
                    audio.writeframes(b"\0\0" * frames)
                paths.append(path)
            starts = experiment.join([("a", paths[0], 0.5), ("b", paths[1], 0.25)],
                                     Path(folder) / "joined" / "fixture-joined-run.flac")
            self.assertEqual(starts, {"a": 0.0, "b": 1.5})

    def test_which_restart_excerpt_comes_first_is_fixed_per_folder_and_line(self):
        self.assertEqual(experiment.blind_order("/a", "b1@0"), experiment.blind_order("/a", "b1@0"))
        orders = {experiment.blind_order("/a", f"b{index}@0") for index in range(20)}
        self.assertEqual(orders, {True, False})


class Rendering(unittest.TestCase):
    def test_a_take_of_the_same_request_is_reused_with_its_codes(self):
        class Engine:
            calls = 0

            def synthesize_fish(self, text, voices, output, *, seed, history):
                Engine.calls += 1
                with wave.open(str(output), "wb") as audio:
                    audio.setnchannels(1), audio.setsampwidth(2), audio.setframerate(8000)
                    audio.writeframes(b"\1\0" * 800)
                return {"codes": [[1, 2], [3, 4]], "codebook_size": 4096, "synthesis_text": text,
                        "duration_seconds": 0.1}

        item = {"key": "b1@0", "text": "<|speaker:0|> [quiet] hello there", "sampling": {}}
        reference = {"reference_sha256": "r" * 64}
        with tempfile.TemporaryDirectory() as folder:
            first = experiment.render_take(Engine(), folder, "Milla", item, [("t", [[0]])], seed=7, reference=reference)
            again = experiment.render_take(Engine(), folder, "Milla", item, [("t", [[0]])], seed=7, reference=reference)
            other = experiment.render_take(Engine(), folder, "Milla", item, [], seed=7, reference=reference)
        self.assertEqual(Engine.calls, 2)
        self.assertEqual(again["codes"], [[1, 2], [3, 4]])
        self.assertEqual(again["audio"], first["audio"])
        self.assertNotEqual(other["audio"], first["audio"])
        self.assertIn("Milla", Path(first["audio"]).name)

    def test_a_float_take_is_kept_as_16_bit_flac_joined_from_it_and_linked_from_the_page(self):
        import numpy as np
        import soundfile
        from epub_tts_narrator.renderer.stored_audio import audio_hash, locate

        class Engine:
            calls = 0

            def synthesize_fish(self, text, voices, output, *, seed, history):
                Engine.calls += 1
                soundfile.write(output, np.full(800, 0.25, dtype=np.float32), 8000, subtype="FLOAT")
                return {"codes": [[1, 2]], "codebook_size": 4096, "duration_seconds": 0.1}

        item = {"key": "b1@0", "text": "<|speaker:0|> hello there", "sampling": {}}
        reference = {"reference_sha256": "r" * 64}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            take = experiment.render_take(Engine(), root, "Milla", item, [], seed=7, reference=reference)
            audio = Path(take["audio"])
            self.assertFalse(audio.exists())
            self.assertEqual(locate(audio).suffix, ".flac")
            self.assertEqual(soundfile.info(locate(audio)).subtype, "PCM_16")
            self.assertEqual(take["audio_sha256"], audio_hash(audio))
            self.assertEqual(list(root.rglob("*.wav")), [])
            again = experiment.render_take(Engine(), root, "Milla", item, [], seed=7, reference=reference)
            self.assertEqual((Engine.calls, again["audio"]), (1, take["audio"]))
            joined = root / "joined" / "fixture-joined-run.flac"
            self.assertEqual(experiment.join([("b1@0", audio, 0.0)], joined), {"b1@0": 0.0})
            line = {"key": "b1@0", "audio": take["audio"], "new_stream": True}
            plan = {"name": "Milla", "chapter": "c1", "lines": ["b1@0"], "arms": ["one-take"], "restarts": [],
                    "run_id": "fixture", "results": {"one-take": {"joined": str(joined), "lines": [line]}}}
            page = experiment.write_index(root, plan).read_text()
            from urllib.parse import quote
            self.assertIn(f'src="renders/{quote(audio.stem)}.flac"', page)
            # Every player can be listened to at 2x (button or ">"), pitch kept.
            self.assertIn('id="speed"', page)
            self.assertIn("playbackRate", page)
            self.assertIn("preservesPitch", page)

    def test_a_clip_voice_reaches_the_engine_as_one_voice_with_its_clips_and_each_clip_binds_the_take(self):
        class Engine:
            def __init__(self):
                self.voices = []

            def synthesize_fish(self, text, voices, output, *, seed, history):
                self.voices.append(voices)
                with wave.open(str(output), "wb") as audio:
                    audio.setnchannels(1), audio.setsampwidth(2), audio.setframerate(8000)
                    audio.writeframes(b"\1\0" * 800)
                return {"codes": [[1]], "codebook_size": 4096, "synthesis_text": text, "duration_seconds": 0.1}

        item = {"key": "b1@0", "text": "<|speaker:0|> [New York accent] hello there", "sampling": {}}
        one = {"kind": "reference", "reference_sha256": "j" * 64, "reference_text": "One. Two."}
        clips = {"kind": "reference", "clips": [{"reference_sha256": "a" * 64, "reference_text": "One."},
                                                {"reference_sha256": "b" * 64, "reference_text": "Two."}]}
        rescripted = {**clips, "clips": [clips["clips"][0], {**clips["clips"][1], "reference_text": "Three."}]}
        engine = Engine()
        with tempfile.TemporaryDirectory() as folder:
            whole = experiment.render_take(engine, folder, "Teemo", item, [], seed=7, reference=one)
            parts = experiment.render_take(engine, folder, "Teemo", item, [], seed=7, reference=clips)
            again = experiment.render_take(engine, folder, "Teemo", item, [], seed=7, reference=clips)
            other = experiment.render_take(engine, folder, "Teemo", item, [], seed=7, reference=rescripted)
        self.assertEqual(len(engine.voices), 3)
        self.assertEqual(engine.voices[0], [{**one, "speaker": 0}])
        # The engine expands the clips, in order, each its own reference with the voice's speaker.
        self.assertEqual(engine.voices[1], [{**clips, "speaker": 0}])
        self.assertNotEqual(parts["audio"], whole["audio"])
        self.assertEqual(again["audio"], parts["audio"])
        self.assertNotEqual(other["audio"], parts["audio"])

    def test_streams_take_a_free_slot_never_more_than_a_worker_decodes_at_once(self):
        import threading
        import time
        slots = experiment.Slots({"local": 2, "second-mac": 1})
        busy, most, lock = {"local": 0, "second-mac": 0}, {"local": 0, "second-mac": 0}, threading.Lock()

        def job(_number):
            worker = slots.take()
            with lock:
                busy[worker] += 1
                most[worker] = max(most[worker], busy[worker])
            time.sleep(0.01)
            with lock:
                busy[worker] -= 1
            slots.give(worker)

        threads = [threading.Thread(target=job, args=(number,)) for number in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(most, {"local": 2, "second-mac": 1})

    def test_an_arm_is_named_by_its_stream_only_when_there_are_several(self):
        key = experiment.arm_key("one-take", 2, streams=3)
        self.assertEqual(key, "one-take:s2")
        self.assertEqual(experiment.arm_key("one-take", 1, streams=1), "one-take")
        self.assertEqual(experiment.arm_label(key), experiment.LABELS["one-take"] + " (stream 2)")

    def test_a_run_of_several_streams_shows_each_line_sent_and_heard_with_every_streams_take_side_by_side(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results = {}
            for stream in (1, 2):
                key = experiment.arm_key("one-take", stream, streams=2)
                takes = []
                for index in range(3):
                    audio = root / "renders" / f"fixture-{stream}-{index}.wav"
                    audio.parent.mkdir(parents=True, exist_ok=True)
                    with wave.open(str(audio), "wb") as handle:
                        handle.setnchannels(1), handle.setsampwidth(2), handle.setframerate(8000)
                        handle.writeframes(b"\1\0" * 80)
                    (audio.with_suffix(".json")).write_text(
                        '{"text": "<|speaker:0|> [New York accent] line %d"}' % (index + 1), encoding="utf-8")
                    takes.append({"key": f"b{index}@0", "audio": str(audio), "new_stream": index == 0,
                                  "history_turns": min(index, 2)})
                results[key] = {"lines": takes, "joined": str(takes[0]["audio"])}
            plan = {"name": "Teemo", "chapter": "ch0017", "lines": ["b0@0", "b1@0", "b2@0"], "arms": list(results),
                    "restarts": [], "run_id": "fixture", "results": results, "directions": "current",
                    "reference_clips": 3, "streams": 2}
            page = experiment.write_index(root, plan).read_text()
            one_clip = experiment.write_index(root, {**plan, "reference_clips": 1}).read_text()
        self.assertIn("What was done", page)
        self.assertIn("[New York accent] line 3", page)  # the text the take was sent
        self.assertIn("Heard as history: nothing: only the references.", page)
        self.assertIn("Heard as history: its stream's new takes of line 1 and line 2.", page)
        self.assertIn("the voice&#x27;s 3 clips, each its own [Reference N] block, in order", page)
        self.assertIn("the voice&#x27;s one recording, as one reference", one_clip)
        self.assertNotIn("separate", page)
        self.assertNotIn("joined recording", page)
        self.assertEqual(page.count("<audio"), 2 * 3 + 2)  # every take, then every stream's whole run
        self.assertIn('data-key="one-take:s2|b2@0"', page)  # marks keep their keys

if __name__ == "__main__":
    unittest.main()
