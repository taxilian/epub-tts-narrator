"""The accent experiment: each variant's wire text, the requests, resumable renders and the page."""

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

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


def write_clip(path, length, rate=1000):
    """A short 16-bit mono fixture recording, kept as the voice store keeps one."""
    import wave
    from array import array
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1); target.setsampwidth(2); target.setframerate(rate)
        target.writeframes(array("h", [(n % 7) + 1 for n in range(length)]).tobytes())
    return path


def clip_voice(folder, lengths=(300, 500, 200)):
    """A loaded voice of several clips (``VoiceStore.load``): each clip its own file with its script."""
    from epub_tts_narrator.renderer.stored_audio import audio_hash
    clips = []
    for number, length in enumerate(lengths, 1):
        path = write_clip(Path(folder) / f"fixture-reference-clip-{number}-of-{len(lengths)}.wav", length)
        clips.append({"reference_audio": str(path), "reference_file": path.name,
                      "reference_sha256": audio_hash(path), "reference_text": f"Clip {number}."})
    return {"kind": "reference", "voice_id": "voice-teemo", "clips": clips}


class ReferenceClips(unittest.TestCase):
    def test_each_clip_is_its_own_stored_file_read_whole_and_one_recording_is_one_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            voice = clip_voice(folder)
            clips = experiment.reference_clips(voice)
            self.assertEqual([(clip["text"], clip["audio"], clip["reference_sha256"]) for clip in clips],
                             [(stored["reference_text"], stored["reference_audio"], stored["reference_sha256"])
                              for stored in voice["clips"]])
            self.assertEqual([experiment.clip_seconds(clip["audio"]) for clip in clips], [0.3, 0.5, 0.2])
            one = {"kind": "reference", "reference_audio": voice["clips"][0]["reference_audio"],
                   "reference_text": "One recording.", "reference_sha256": voice["clips"][0]["reference_sha256"]}
            self.assertEqual(experiment.reference_clips(one), [
                {"text": "One recording.", "audio": one["reference_audio"], "reference_sha256": one["reference_sha256"]}])

    def test_a_sample_clip_is_encoded_from_its_own_file_and_kept_by_its_checksum(self):
        encoded = []

        def fake_encode(path, checkpoint):
            encoded.append(str(path))
            return [[len(encoded)]]
        with tempfile.TemporaryDirectory() as folder, patch.object(experiment, "encode_audio", fake_encode):
            voice = clip_voice(folder)
            root = Path(folder) / "experiment"
            dry = experiment.sample_clip(voice, 2, root, "Teemo", "checkpoint", may_encode=lambda: True, encode=False)
            self.assertEqual((dry["codes"], dry["text"], dry["audio"]), (None, "Clip 2.", voice["clips"][1]["reference_audio"]))
            self.assertFalse(root.exists())
            clip = experiment.sample_clip(voice, 2, root, "Teemo", "checkpoint", may_encode=lambda: True)
            self.assertEqual(encoded, [voice["clips"][1]["reference_audio"]])
            self.assertEqual((clip["audio"], clip["seconds"], clip["codes"]), (voice["clips"][1]["reference_audio"], 0.5, [[1]]))
            # Nothing of the voice's audio is copied: the page plays the clip's own file.
            self.assertEqual(sorted(path.name for path in root.rglob("*")), ["reference-clip-2.codes.json", "sample-clips"])
            self.assertEqual(experiment.sample_clip(voice, 2, root, "Teemo", "checkpoint", may_encode=lambda: True), clip)
            self.assertEqual(len(encoded), 1)
            # A clip recorded again is encoded again.
            changed = {**voice, "clips": [voice["clips"][0], {**voice["clips"][1], "reference_sha256": "f" * 64}]}
            experiment.sample_clip(changed, 2, root, "Teemo", "checkpoint", may_encode=lambda: True)
            self.assertEqual(len(encoded), 2)
            with self.assertRaisesRegex(ValueError, "Drama 3 model is running"):
                experiment.sample_clip(voice, 1, root, "Teemo", "checkpoint", may_encode=lambda: False)
            with self.assertRaisesRegex(ValueError, "3 reference clip"):
                experiment.sample_clip(voice, 4, root, "Teemo", "checkpoint", may_encode=lambda: True)

    def test_a_clip_voice_reaches_the_engine_with_its_clips_and_binds_each_clips_file_and_script(self):
        with tempfile.TemporaryDirectory() as folder:
            voice = {**clip_voice(folder), "creation": {"designer": "fixture"}, "asset_hash": "x"}
            reference = experiment.reference_of(voice)
            self.assertEqual(reference, {"kind": "reference", "clips": voice["clips"]})
            self.assertNotIn("reference_audio", reference)
            rescripted = {**reference, "clips": [*reference["clips"][:2], {**reference["clips"][2], "reference_text": "Other."}]}
            self.assertNotEqual(experiment.reference_identity(rescripted), experiment.reference_identity(reference))
            one = {"kind": "reference", "reference_audio": "/voice.wav", "reference_text": "Hi.", "reference_sha256": "r" * 64}
            self.assertEqual(experiment.reference_of({**one, "creation": {}}), one)
            self.assertEqual(experiment.reference_identity(one), "r" * 64)

    def test_a_book_take_counts_as_made_from_another_recording_unless_its_conditioning_is_the_voices_now(self):
        from epub_tts_narrator.renderer.speech_identity import voice_conditioning_identity
        with tempfile.TemporaryDirectory() as folder:
            voice = clip_voice(folder)

            def take(identity):
                return {"request": {"synthesis_identity": {"voice": identity}}}
            self.assertFalse(experiment.made_from_another(take(voice_conditioning_identity(voice)), voice))
            joined = {"kind": "reference", "reference_sha256": "a" * 64, "reference_text": "Clip 1. Clip 2. Clip 3."}
            self.assertTrue(experiment.made_from_another(take(joined), voice))
            self.assertFalse(experiment.made_from_another({"request": {}}, voice))
            # Clips cut exactly from that joined recording: a take made from them sent apart is the voice's own,
            # one made from the joined recording sent whole is not.
            split = {**voice, "creation": {"split_from": {"exact": True, "reference_sha256": "a" * 64,
                                                          "reference_text": joined["reference_text"]}}}
            self.assertFalse(experiment.made_from_another(take(voice_conditioning_identity(split)), split))
            self.assertTrue(experiment.made_from_another(take(joined), split))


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

    def test_every_variant_sends_a_clip_voice_as_its_clips_and_none_is_a_joined_or_separate_form(self):
        self.assertFalse([variant for variant in experiment.VARIANTS if "separate" in variant])
        with tempfile.TemporaryDirectory() as folder:
            voice = experiment.reference_of(clip_voice(folder))
            built = experiment.requests([line(1)], ["as-rendered", "accent-only"])
            engine = FakeEngine()
            experiment.render_all({"local": engine}, self.root, "Teemo", built, {"own": voice}, seeds=1, seed_base=7,
                                  notify=lambda _message: None)
        self.assertEqual(len(engine.calls), 2)
        for call in engine.calls:
            # One voice, speaker 0, carrying every clip in order: the engine sends each as its own reference.
            self.assertEqual(call["voices"], [{**voice, "speaker": 0}])
            self.assertEqual([clip["reference_text"] for clip in call["voices"][0]["clips"]],
                             ["Clip 1.", "Clip 2.", "Clip 3."])
        page = experiment.write_index(self.root, {"name": "Teemo", "voice_id": "voice-teemo", "lines": [
            {**{key: value for key, value in line(1).items() if key != "history"}, "history_turns": 1}]},
            built, ["local"], 1).read_text()
        self.assertNotIn("separate", page)
        self.assertNotIn("joined", page)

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
