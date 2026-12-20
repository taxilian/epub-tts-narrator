"""Crowd murmur: proposed from narration, built from verified takes, unintelligible, mixed under a span."""

from array import array
from copy import deepcopy
import math
from pathlib import Path
import shutil
import tempfile
import unittest
import wave

from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.group_proposals import propose_groups
from epub_tts_narrator.renderer import murmur
from test_character_merge import build


def murmur_document():
    document = build("murmur", "Murmur", [("mara", "Mara", ()), ("eunuchs", "eunuch chorus", ())], [
        [("“Welcome,” ", "eunuchs"), ("the chorus replied in unison.", None)],
        [("Behind them the eunuchs knelt, murmuring their praises.", None)],
        [("Mara walked on. ", None), ("“Quickly,” ", "mara"), ("she said.", None)],
        [("The halls were quiet.", None)],
        [("Somewhere a door closed.", None)],
    ])
    return document


class MurmurFormatTests(unittest.TestCase):
    def test_a_murmur_names_a_group_and_a_later_segment_of_the_same_chapter(self):
        document = murmur_document()
        row = next(item for item in document["segments"] if item["id"] == "b2:0")
        row["murmur"] = {"group": "eunuchs", "until": "b3:2", "shape": "fade", "basis": "explicit",
                         "evidence": [{"block_id": "b2", "quote": "murmuring their praises"}]}
        self.assertEqual(validate_document(document), [])
        for change, message in (({"until": "b1:0"}, "later one"), ({"group": "nobody"}, "character"),
                                ({"shape": "roar"}, "shape"), ({"evidence": []}, "evidence"),
                                ({"from_line": "b2:0"}, "spoken segment")):
            broken = deepcopy(document)
            next(item for item in broken["segments"] if item["id"] == "b2:0")["murmur"].update(change)
            with self.subTest(change=change):
                self.assertTrue(any(message in error for error in validate_document(broken)),
                                validate_document(broken))


class MurmurProposalTests(unittest.TestCase):
    def test_narration_that_says_a_groups_voices_keep_sounding_proposes_a_span(self):
        candidate, changes = propose_groups(murmur_document())
        self.assertEqual(validate_document(candidate), [])
        row = next(item for item in candidate["segments"] if item["id"] == "b2:0")
        self.assertEqual((row["murmur"]["group"], row["murmur"]["basis"]), ("eunuchs", "explicit"))
        self.assertEqual(row["murmur"]["evidence"][0]["quote"], "Behind them the eunuchs knelt, murmuring their praises.")
        self.assertIn(row["murmur"]["until"], {"b3:2", "b4:0", "b5:0"})
        self.assertTrue(any("murmur" in change for change in changes))
        again, more = propose_groups(candidate)
        self.assertEqual(more, [], "idempotent")

    def test_a_murmur_a_person_removed_is_never_proposed_again(self):
        from epub_tts_narrator.attribution_edits import edit_murmur
        candidate, _ = propose_groups(murmur_document())
        start = next(index for index, row in enumerate(candidate["segments"]) if "murmur" in row)
        candidate["segments"][start] = edit_murmur(candidate["segments"][start], remove=True)
        again, _ = propose_groups(candidate)
        self.assertFalse(any("murmur" in row for row in again["segments"]))

    def test_a_groups_own_tag_and_a_single_speakers_sound_are_no_murmur(self):
        document = build("murmur", "Murmur", [("eunuchs", "eunuch chorus", ())], [
            [("“Welcome,” ", "eunuchs"), ("the chorus replied in unison.", None)],
            [("“Praise her,” ", "eunuchs"), ("the eunuchs murmured.", None)],
            [("The leader of the eunuchs began chanting.", None)],
            [("Far overhead the trees murmured to each other.", None)]])
        candidate, _ = propose_groups(document)
        self.assertFalse(any("murmur" in row for row in candidate["segments"]))


class MurmurBedTests(unittest.TestCase):
    def test_a_run_of_three_heard_murmur_words_makes_a_bed_intelligible(self):
        texts = ["Keep your voice down, they can hear us."]
        self.assertEqual(murmur.heard_run("mumble your voice down mumble".split(), texts), 3)
        self.assertEqual(murmur.heard_run("mumble keep mumble hear".split(), texts), 1)

    def test_loops_are_deterministic_full_length_and_levelled(self):
        rate = 8000
        tone = array("h", (round(4000 * math.sin(2 * math.pi * 200 * index / rate)) for index in range(rate)))
        loop = murmur.build_loop([[tone], [tone, tone]], "key", rate, 2800.0)
        self.assertEqual(len(loop), int(murmur.LOOP_SECONDS * rate))
        self.assertEqual(loop, murmur.build_loop([[tone], [tone, tone]], "key", rate, 2800.0))
        self.assertNotEqual(loop, murmur.build_loop([[tone], [tone, tone]], "other", rate, 2800.0))

    def test_mixing_under_a_span_changes_no_frames_and_ducks_under_speech(self):
        rate = 8000
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        chapter = work / "chapter.wav"
        speech = [round(6000 * math.sin(2 * math.pi * 300 * index / rate)) for index in range(rate)]
        samples = array("h", speech + [0] * rate)
        with wave.open(str(chapter), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(samples.tobytes())
        folder = work / "murmurs" / "k"
        folder.mkdir(parents=True)
        bed = array("h", [2000] * (rate // 2))
        murmur._write(folder / "murmur-bed.wav", bed, rate)
        from epub_tts_narrator.renderer.stored_audio import audio_hash
        from epub_tts_narrator.renderer.common import write_json
        write_json(folder / "bed.json", {"status": "ok", "audio_file": "murmur-bed.wav",
                                         "audio_sha256": audio_hash(folder / "murmur-bed.wav")})
        segments = [{"segment_id": "a", "chapter_start_frame": 0, "chapter_end_frame": rate},
                    {"segment_id": "b", "chapter_start_frame": rate, "chapter_end_frame": 2 * rate}]
        murmurs = [{"start": "a", "until": "b", "group": "g", "shape": "steady", "level": "low",
                    "bed": {"key": "k", "audio_sha256": audio_hash(folder / "murmur-bed.wav")}}]
        applied = murmur.apply_beds(chapter, segments, murmurs, work, rate)
        self.assertEqual(applied[0]["chapter_end_frame"], 2 * rate)
        with wave.open(str(chapter), "rb") as stream:
            self.assertEqual(stream.getnframes(), 2 * rate)
            mixed = array("h", stream.readframes(stream.getnframes()))
        under_speech = abs(mixed[rate // 2] - samples[rate // 2])
        in_silence = abs(mixed[rate + rate // 2])
        self.assertGreater(in_silence, 0, "the murmur is heard where nobody speaks")
        self.assertLess(under_speech, in_silence, "and ducks under speech")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg integration")
class MurmurWorkflowTests(unittest.TestCase):
    """Cast makes a group's murmur bed (and is where a failing one is looked into); render only uses it."""

    def setUp(self):
        from test_renderer_ensembles import EnsembleWorkflowTests, ensemble_bundle
        from test_renderer_simultaneous import LaneEngine, LaneVerifier
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = ensemble_bundle(self.root, {"members": ["voice_chorus_1", "voice_chorus_2"], "mode": "unison",
                                                  "basis": "user"})
        tag = next(row for chapter in self.bundle["chapters"] for row in chapter["rows"]
                   if row["text"] == " the chorus said in unison.")
        tag["murmur"] = {"group": "chorus", "until": tag["id"], "shape": "steady", "basis": "user"}
        self.config = EnsembleWorkflowTests.config(type("Fixture", (), {"root": self.root})())

        class MurmurEngine(LaneEngine):
            fail = None  # None, "engine" (no audio: Drama 3 stopped) or "words" (audio that says something else)

            def synthesize(self, text, voice, path, *, seed, direction=""):
                if self.fail == "engine" and text in murmur.SENTENCES:
                    from epub_tts_narrator.renderer.engines import EngineError
                    raise EngineError("Drama 3 did not finish the text: 'silence'")
                return super().synthesize(text, voice, path, seed=seed, direction=direction)

        class MurmurVerifier(LaneVerifier):
            mishear = False

            def transcribe(self, path):
                if "murmur-bed" in str(path):
                    return {"text": "mm hm", "segments": []}
                from test_renderer_simultaneous import pcm_key
                key = pcm_key(path)
                if self.mishear and self.fixture_transcripts.get(key) in murmur.SENTENCES:
                    self.failed_voice = self.engine.performers.get(key)  # heard saying other words
                try:
                    return super().transcribe(path)
                finally:
                    self.failed_voice = None
        self.engine = MurmurEngine()
        self.verifier = MurmurVerifier(self.engine)
        from epub_tts_narrator.renderer.workflow import create_voices
        create_voices(self.bundle, self.config, self.engine, self.verifier, notify=lambda _: None)

    def render(self):
        from epub_tts_narrator.renderer.common import read_json
        from epub_tts_narrator.renderer.workflow import render
        notes = []
        render(self.bundle, self.config, self.engine, self.verifier, notify=notes.append)
        composed = [read_json(path) for path in (self.root / "work" / "chapters").glob("*/chapter.json")]
        return notes, [record for record in composed if record["identity"].get("murmurs")]

    def session(self):
        from epub_tts_narrator.renderer.casting import CastingSession
        session = CastingSession(self.bundle, self.config, engine_factory=lambda _: self.engine,
                                 verifier_factory=lambda *args, **kwargs: self.verifier, notify=lambda _: None)
        self.addCleanup(session.close)
        return session

    def test_render_never_makes_a_murmur_and_says_to_make_it_in_cast(self):
        from epub_tts_narrator.renderer.bundle import make_plan
        self.assertEqual(make_plan(self.bundle, self.config)["collective_voices"]["murmurs"], 1)
        self.engine.speech_calls.clear()
        notes, mixed = self.render()
        self.assertEqual(mixed, [], "the passage renders without its murmur")
        self.assertFalse({call["text"] for call in self.engine.speech_calls} & set(murmur.SENTENCES),
                         "render recorded no murmur line")
        self.assertTrue(any("is not made yet" in note and "make it in cast" in note for note in notes))
        self.assertFalse((self.root / "work" / "murmurs").exists())

    def test_a_render_stops_before_any_chapter_when_a_voice_has_no_recording(self):
        from epub_tts_narrator.renderer.workflow import RenderBlocked, render
        shutil.rmtree(self.root / "voices")
        self.engine.speech_calls.clear()
        with self.assertRaises(RenderBlocked) as stopped:
            render(self.bundle, self.config, self.engine, self.verifier, notify=lambda _: None)
        self.assertIn("make them in cast", str(stopped.exception))
        self.assertIn("chorus", str(stopped.exception))
        self.assertEqual(self.engine.speech_calls, [], "no voice designed and no chapter started")

    def test_cast_makes_the_bed_shows_it_and_the_next_render_mixes_it(self):
        session = self.session()
        row = next(row for row in session.rows() if row["voice_id"] == "voice_chorus")
        self.assertEqual([bed["status"] for bed in row["murmurs"]], ["missing"])
        beds = session.make_murmur("voice_chorus")
        self.assertEqual([bed["status"] for bed in beds], ["ok"])
        self.assertTrue(Path(beds[0]["audio_file"]).name.startswith("murmur-bed-chorus-"))
        self.assertTrue(beds[0]["audio_file"].exists(), "the loop itself can be played")
        self.assertEqual(len(beds[0]["lines"]), 3 * 4, "four lines for each of the three voices")
        _, mixed = self.render()
        self.assertEqual(len(mixed), 1, "the chapter was composed with the bed cast made")
        self.assertEqual(mixed[0]["identity"]["murmurs"][0]["bed"]["key"], beds[0]["key"])

    def test_a_failing_murmur_is_recorded_with_its_error_and_takes_and_a_remake_gives_new_takes(self):
        self.engine.fail = "engine"
        session = self.session()
        beds = session.make_murmur("voice_chorus")
        self.assertEqual(beds[0]["status"], "failed")
        self.assertIn("did not finish the text", beds[0]["error"])
        failed = next(line for line in beds[0]["lines"] if len(line["rounds"]) == 2)
        self.assertEqual(len(failed["rounds"]), 2, "its saved round, then one more with new seeds")
        takes = session.murmur_takes("voice_chorus")
        self.assertTrue(any(entry["review"].attempts() for entry in takes), "every attempt and its error listed")
        # The failure leaves the passage without its murmur; nothing is refused for good.
        notes, mixed = self.render()
        self.assertEqual(mixed, [])
        self.assertTrue(any("could not be made" in note and "make it in cast" in note for note in notes))
        # Remade with new takes once the cause is gone.
        self.engine.fail = None
        beds = session.make_murmur("voice_chorus", fresh=True)
        self.assertEqual(beds[0]["status"], "ok")
        self.assertEqual(len(beds[0]["lines"][0]["rounds"]), 3, "a remake starts a new round of takes")
        _, mixed = self.render()
        self.assertEqual(len(mixed), 1)

    def test_a_take_a_person_chooses_in_cast_makes_the_bed(self):
        self.verifier.mishear = True
        session = self.session()
        beds = session.make_murmur("voice_chorus")
        self.assertEqual(beds[0]["status"], "failed")
        self.assertIn("text_mismatch", beds[0]["error"])
        entry = session.murmur_takes("voice_chorus")[0]
        take = entry["review"].takes()[0]
        self.assertFalse(take["passed"])
        entry["review"].accept(take["attempt"])
        # Only the first line has a chosen take; the bed still waits on the others.
        self.assertEqual(session.make_murmur("voice_chorus")[0]["status"], "failed")
        while True:
            pending = [entry for entry in session.murmur_takes("voice_chorus")
                       if not any(row["accepted"] for row in entry["review"].takes())]
            if not pending:
                break
            pending[-1]["review"].accept(pending[-1]["review"].takes()[0]["attempt"])
            if session.make_murmur("voice_chorus")[0]["status"] == "ok":
                break
        self.assertEqual(session.murmurs("voice_chorus")[0]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
