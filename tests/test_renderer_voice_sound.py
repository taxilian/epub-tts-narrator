"""A voice's own sound (voice_sound.py): effects, spaces, inheritance, composition, rendering and pitch."""

import contextlib
import json
from copy import deepcopy
import math
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

from epub_tts_narrator.renderer import voice_sound
from epub_tts_narrator.renderer.book_context import resolve_book_config
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.voice_sound import (
    EFFECTS, SPACES, apply_sound, attach, clip_spans, graph, normalized, recipe, save_voice_sound,
    validate_setting, voice_sounds, words)
from shared_fixtures import pcm_hash
import test_book_context

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def tone_wav(path, pieces, rate=44100):
    """``pieces``: ``[(seconds, frequency or None)]``: tones and silences, 16-bit mono."""
    data = bytearray()
    for seconds, frequency in pieces:
        for index in range(round(seconds * rate)):
            value = 0 if frequency is None else round(9000 * math.sin(2 * math.pi * frequency * index / rate))
            data += struct.pack("<h", value)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(data))
    return path


def voice_wav(path, rate=44100):
    """A speech-like take: two syllables of a voice's pitch (140 then 220 Hz) and its harmonics up to 5 kHz."""
    data = bytearray()
    for seconds, pitch in ((0.6, 140), (0.3, None), (0.6, 220)):
        count = round(seconds * rate)
        for index in range(count):
            if pitch is None:
                data += struct.pack("<h", 0)
                continue
            envelope = math.sin(math.pi * index / count) ** 0.5
            value = sum(math.sin(2 * math.pi * pitch * k * index / rate) / k for k in range(1, int(5000 / pitch) + 1))
            data += struct.pack("<h", round(4000 * envelope * value))
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(data))
    return path


def samples(path):
    from array import array
    from epub_tts_narrator.renderer.stored_audio import open_wave
    with open_wave(path) as audio:
        return array("h", audio.readframes(audio.getnframes()))


def rms(values):
    return math.sqrt(sum(value * value for value in values) / max(1, len(values)))


class VoiceSoundSettingTests(unittest.TestCase):
    def test_a_sound_is_an_effect_with_a_strength_and_a_space_and_nothing_else(self):
        validate_setting({})
        validate_setting({"effect": "robot", "strength": "light", "space": "hall"})
        for bad in ({"effect": "kazoo"}, {"strength": "light"}, {"effect": "robot", "strength": "max"},
                    {"space": "garage"}, {"effect": "robot", "pitch": 3}, "robot", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_setting(bad)

    def test_the_default_strength_has_one_spelling_and_the_words_say_what_it_is(self):
        self.assertEqual(normalized({"effect": "robot", "strength": "strong"}), {"effect": "robot"})
        self.assertEqual(recipe({"effect": "robot", "strength": "strong"}), recipe({"effect": "robot"}))
        self.assertEqual(words({}), "none")
        self.assertEqual(words({"effect": "ghostly", "strength": "light", "space": "vast"}),
                         "Ghostly (light), in a vast space")
        self.assertEqual(words({"space": "hall"}), "In a hall")

    def test_every_requested_effect_and_space_is_offered(self):
        for name in ("digital", "synthetic", "robot", "doubled", "ghostly", "monstrous", "in_head",
                     "through_wall", "old_recording", "megaphone", "radio", "phone", "helmet", "pa", "underwater"):
            self.assertIn(name, EFFECTS)
        self.assertEqual(set(SPACES), {"small_room", "hall", "vast"})

    def test_the_voice_sound_comes_before_the_lines_equipment_in_the_graph(self):
        text = graph({"effect": "ghostly"}, "radio", rate=44100, frames=100)
        self.assertLess(text.index("flanger"), text.index("highpass=f=450"))
        self.assertTrue(text.endswith("atrim=end_sample=100,aformat=sample_fmts=s16:channel_layouts=mono[out]"))
        self.assertNotEqual(recipe({"effect": "ghostly"}, "radio"), recipe({"effect": "ghostly"}))
        with self.assertRaisesRegex(ValueError, "No voice effect"):
            graph({})

    def test_the_plan_carries_sounds_only_in_chapters_whose_voices_have_one(self):
        def chunk(voice, text="Hello."):
            return {"chunk_id": voice + text, "silent_control": False, "spoken_text": text,
                    "segment": {"id": voice, "voice_id": voice, "role_id": voice, "text": text}}
        plan = {"chapters": [{"id": "c1", "chunks": [chunk("narrator"), chunk("system")]},
                             {"id": "c2", "chunks": [chunk("narrator")]}]}
        sounds = {"system": {"effect": "digital"}}
        attached = attach(plan, sounds)
        self.assertEqual(attached["chapters"][0]["voice_effects"], {"system": {"effect": "digital"}})
        self.assertIs(attached["chapters"][1], plan["chapters"][1], "a chapter without the voice is untouched")
        self.assertIs(attach(plan, {}), plan)


class VoiceSoundInheritanceTests(unittest.TestCase):
    make_book = test_book_context.BookContextTests.make_book

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.first = self.make_book("first")
        self.second = self.make_book("second", self.first)

    def test_a_sound_saved_in_an_earlier_book_is_inherited_until_a_later_book_chooses_its_own(self):
        books = [load_bundle(path) for path in (self.first, self.second)]
        configs = [resolve_book_config(book, deepcopy(DEFAULTS)) for book in books]
        voice_id = books[0]["cast"]["characters"][0]["voice_id"]
        self.assertEqual(voice_sounds(books[1], configs[1]), {})
        save_voice_sound(books[0], configs[0], voice_id, {"effect": "robot", "strength": "strong"})
        self.assertEqual(read_json(self.first / "voice-effects.json")["effects"], {voice_id: {"effect": "robot"}})
        self.assertEqual(voice_sounds(books[1], configs[1]), {voice_id: {"effect": "robot"}})
        # The later book's own "none" clears it there only.
        save_voice_sound(books[1], configs[1], voice_id, {})
        self.assertEqual(voice_sounds(books[1], configs[1]), {})
        self.assertEqual(voice_sounds(books[1], configs[1], include_cleared=True), {voice_id: {}})
        self.assertEqual(voice_sounds(books[0], configs[0]), {voice_id: {"effect": "robot"}})
        # Removing the later book's own choice inherits again.
        save_voice_sound(books[1], configs[1], voice_id, None)
        self.assertEqual(voice_sounds(books[1], configs[1]), {voice_id: {"effect": "robot"}})
        with self.assertRaisesRegex(ValueError, "not in the bundle cast"):
            save_voice_sound(books[0], configs[0], "nobody", {"space": "hall"})
        with self.assertRaisesRegex(ValueError, "Unknown space"):
            save_voice_sound(books[0], configs[0], voice_id, {"space": "garage"})


@unittest.skipUnless(FFMPEG, "FFmpeg is required for voice effects")
class VoiceSoundAudioTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.take = tone_wav(self.root / "take.wav", [(0.6, 220), (0.3, None), (0.6, 330)])

    def test_every_effect_and_space_keeps_the_takes_place_and_loudness_rings_on_after_it_and_leaves_it_dry(self):
        self.take = voice_wav(self.root / "voice-like-take.wav")
        before = pcm_hash(self.take)
        dry = samples(self.take)
        rings = {"ghostly", "in_head", "through_wall", "helmet", "pa", "underwater"}
        settings = ([{"effect": name} for name in EFFECTS] + [{"space": name} for name in SPACES]
                    + [{"effect": "robot", "strength": "light", "space": "hall"}])
        for index, setting in enumerate(settings):
            with self.subTest(setting=setting):
                target = self.root / f"wet-{index}.wav"
                apply_sound(self.take, target, setting, ffmpeg=FFMPEG, sample_rate=44100)
                wet = samples(target)
                tail = voice_sound.tail_frames(setting, None, 44100)
                self.assertEqual(len(wet), len(dry) + tail, "the take, then what its sound rings on with")
                self.assertEqual(bool(tail), bool(setting.get("space")) or setting.get("effect") in rings)
                self.assertNotEqual(wet[:len(dry)], dry)
                # As loud as the dry voice, unless the effect is heard further off (a wall: 9 dB quieter).
                level = -9.0 if setting.get("effect") == "through_wall" else 0.0
                self.assertEqual(voice_sound.sound_level_db(setting), level)
                self.assertAlmostEqual(20 * math.log10(rms(wet[:len(dry)]) / rms(dry)), level, delta=0.6)
                if tail:
                    self.assertGreater(rms(wet[len(dry):]), 0, "a reverb rings on past the take")
        self.assertEqual(pcm_hash(self.take), before, "the take itself stays dry")

    def test_a_phone_a_radio_and_a_wall_cut_what_lies_outside_what_they_pass(self):
        """Steep bands, not FFmpeg's single gentle filters, which left speech almost as it was."""
        take = voice_wav(self.root / "voice-like-band-take.wav")

        def power(values, frequency):  # Goertzel: one frequency's power over the first syllable (140 Hz pitch)
            coefficient, previous, before = 2 * math.cos(2 * math.pi * frequency / 44100), 0.0, 0.0
            for value in values[:round(0.6 * 44100)]:
                previous, before = value + coefficient * previous - before, previous
            return previous ** 2 + before ** 2 - coefficient * previous * before

        dry = samples(take)
        for name, kept, cut in (("phone", 1400, [140, 4200]), ("radio", 1400, [140, 4200]),
                                ("through_wall", 280, [1400, 4200])):
            with self.subTest(effect=name):
                target = self.root / f"band-{name}.wav"
                apply_sound(take, target, {"effect": name}, ffmpeg=FFMPEG, sample_rate=44100)
                wet = samples(target)
                for frequency in cut:
                    # How much further down than the band it passes this frequency now is, in dB.
                    drop = 10 * math.log10((power(dry, frequency) / power(dry, kept))
                                           / max(power(wet, frequency) / power(wet, kept), 1e-12))
                    self.assertGreater(drop, 20, f"{frequency} Hz is cut, not merely a little quieter")

    def test_the_same_sound_makes_the_same_audio(self):
        first, second = self.root / "one.wav", self.root / "two.wav"
        for target in (first, second):
            apply_sound(self.take, target, {"effect": "old_recording", "space": "hall"}, ffmpeg=FFMPEG,
                        sample_rate=44100)
        self.assertEqual(samples(first), samples(second))

    def paragraph_clip(self, words_timed=True):
        turns = []
        for index, (voice, text) in enumerate((("narrator", "Low tone. "), ("system", "High tone."))):
            turns.append({"chunk_id": f"turn{index}", "spoken_text": text, "spoken_start": 0,
                          "spoken_end": len(text), "source_ranges": [],
                          "segment": {"id": f"s{index}", "voice_id": voice, "role_id": voice, "text": text}})
        clip = {"chunk_id": "group", "wav_path": str(self.take), "spoken_text": "Low tone. High tone.",
                "segment": {"id": "paragraph:group", "voice_id": None, "role_id": None},
                "paragraph_turns": turns}
        timing = {"expected_text": clip["spoken_text"], "words": [
            {"word": "Low", "start": 0.0, "end": 0.3}, {"word": "tone.", "start": 0.3, "end": 0.6},
            {"word": "High", "start": 0.9, "end": 1.2}, {"word": "tone.", "start": 1.2, "end": 1.5}]}
        return clip, ({"group": timing} if words_timed else {})

    def test_a_paragraph_take_is_cut_between_turns_in_the_pause_and_only_the_effected_turn_changes(self):
        clip, timings = self.paragraph_clip()
        spans, problem = clip_spans(clip, {"system": {"effect": "robot"}}, timings)
        self.assertIsNone(problem)
        self.assertEqual([span[2] for span in spans], [{}, {"effect": "robot"}])
        cut = spans[0][1]
        self.assertTrue(round(0.6 * 44100) <= cut <= round(0.9 * 44100), "the cut lies in the pause")
        target = self.root / "split.wav"
        voice_sound.apply_spans(self.take, target, spans, ffmpeg=FFMPEG, sample_rate=44100, directory=self.root)
        dry, wet = samples(self.take), samples(target)
        self.assertEqual(len(wet), len(dry))
        self.assertEqual(wet[:round(0.6 * 44100)], dry[:round(0.6 * 44100)], "the narrator's turn is as recorded")
        self.assertNotEqual(wet[round(0.95 * 44100):], dry[round(0.95 * 44100):])

    def test_a_turns_reverb_rings_on_under_the_next_turn(self):
        clip, timings = self.paragraph_clip()
        spans, _ = clip_spans(clip, {"narrator": {"space": "vast"}}, timings)
        target = self.root / "ringing.wav"
        voice_sound.apply_spans(self.take, target, spans, ffmpeg=FFMPEG, sample_rate=44100, directory=self.root)
        dry, wet = samples(self.take), samples(target)
        self.assertEqual(len(wet), len(dry) + voice_sound.tail_frames({"space": "vast"}, None, 44100))
        second = slice(round(0.95 * 44100), len(dry))
        self.assertNotEqual(wet[second], dry[second], "the vast space is heard under the dry turn after it")
        self.assertLess(abs(20 * math.log10(rms(wet[second]) / rms(dry[second]))), 3,
                        "the turn after it stays itself, with the reverb under it")

    def test_a_paragraph_take_whose_turn_change_cannot_be_placed_keeps_its_recorded_sound(self):
        clip, _ = self.paragraph_clip(words_timed=False)
        self.assertEqual(clip_spans(clip, {"system": {"effect": "robot"}}, {}),
                         ([], "the take has no word timings to find where its voices change"))
        # Turns that share one sound need no cut.
        spans, problem = clip_spans(clip, {"system": {"space": "hall"}, "narrator": {"space": "hall"}}, {})
        self.assertEqual((spans, problem), ([(0, None, {"space": "hall"})], None))

    def test_voices_heard_together_with_different_sounds_keep_their_recorded_sound(self):
        clip = {"chunk_id": "joint", "wav_path": str(self.take), "spoken_text": "Hello.",
                "segment": {"id": "s", "voice_id": None, "role_id": None, "text": "Hello.",
                            "simultaneous_speakers": [{"role_id": "a", "voice_id": "va"},
                                                      {"role_id": "b", "voice_id": "vb"}]}}
        self.assertEqual(clip_spans(clip, {"va": {"effect": "robot"}})[1],
                         "its voices are heard together and have different effects")
        self.assertEqual(clip_spans(clip, {"va": {"effect": "robot"}, "vb": {"effect": "robot"}}),
                         ([(0, None, {"effect": "robot"})], None))


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg and ffprobe are required")
class VoiceSoundChapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        from test_renderer_loudness import signal
        self.take = signal(self.root / "speech.wav", 1800)
        from test_renderer_assembly import clip
        self.clips = [clip(self.take)]
        self.book = {"id": "book-id", "title": "A Book", "authors": ["An Author"]}

    def prepare(self, chapter):
        from epub_tts_narrator.renderer.chapter_cache import prepare_chapter
        return prepare_chapter(
            dict(chapter, _ordinal=1, _total_chapters=1), self.clips, self.root / "chapters", book=self.book,
            render_settings={"sample_rate": 44100, "normalize_loudness": True, "ffmpeg": FFMPEG,
                             "ffprobe": FFPROBE}, context={"plan": "p"}, notify=lambda _: None)

    def test_a_sound_changes_the_chapters_audio_and_identity_but_not_its_timeline_or_the_take(self):
        chapter = {"id": "chapter-0001", "title": "One", "number": 1, "script_path": "chapters/0001.jsonl"}
        before = pcm_hash(self.take)
        dry = self.prepare(chapter)
        other_voice = self.prepare(dict(chapter, voice_effects={"someone_else": {"effect": "robot"}}))
        self.assertEqual(other_voice["cache_key"], dry["cache_key"], "a sound of a voice not heard changes nothing")
        wet = self.prepare(dict(chapter, voice_effects={"voice_1": {"effect": "robot", "space": "small_room"}}))
        self.assertNotEqual(wet["cache_key"], dry["cache_key"])
        self.assertEqual(wet["frames"], dry["frames"])
        self.assertEqual([(row["chapter_start_frame"], row["chapter_end_frame"]) for row in wet["segments"]],
                         [(row["chapter_start_frame"], row["chapter_end_frame"]) for row in dry["segments"]])
        self.assertNotEqual(pcm_hash(wet["wav_path"]), pcm_hash(dry["wav_path"]))
        self.assertEqual(pcm_hash(self.take), before)
        # The space rings on into the pause after the line, which is silent without it.
        end = dry["segments"][-1]["chapter_end_frame"]
        self.assertGreater(dry["frames"], end, "the chapter ends with a pause")
        self.assertEqual(set(samples(dry["wav_path"])[end:]), {0})
        hall = self.prepare(dict(chapter, voice_effects={"voice_1": {"space": "hall"}}))
        self.assertEqual(hall["frames"], dry["frames"])
        self.assertGreater(rms(samples(hall["wav_path"])[end:]), 0)
        # A line the text puts in a hall sounds the same as a voice in one, and never touches the take.
        line = self.prepare(dict(chapter, line_spaces={"b1:0:6": "hall"}))
        self.assertEqual((line["cache_key"] != dry["cache_key"], line["frames"]), (True, dry["frames"]))
        self.assertEqual(samples(line["wav_path"]), samples(hall["wav_path"]))
        self.assertEqual(self.prepare(dict(chapter, line_spaces={"another:0:5": "hall"}))["cache_key"],
                         dry["cache_key"], "a space on a line not in the chapter changes nothing")
        self.assertEqual(pcm_hash(self.take), before)


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg and ffprobe are required")
class VoiceSoundRenderTests(unittest.TestCase):
    """Choosing a sound puts only the chapters the voice speaks in together again, from their takes."""

    def setUp(self):
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.renderer.quality import validate_policy
        from audition_fixtures import prepare_document
        from test_chapter_export import chapter_document
        from test_renderer_workflow import FixtureEngine, FixtureVerifier
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.work = self.root / "work"
        document = prepare_document(chapter_document([
            ("CHAPTER ONE", "heading", "p"),
            ("Let us leave before the morning bell.", "narration", "p"),
            ("The boat is already waiting for us.", "dialogue", "p"),
            ("CHAPTER TWO", "heading", "p"),
            ("At dawn the boat returned safely to shore.", "narration", "p"),
        ]))
        document["segments"][2].update(role_id="mara", voice_id="v1")
        self.document = document
        export_bundle(document, self.root / "bundle")
        self.bundle = load_bundle(self.root / "bundle")
        self.config = deepcopy(DEFAULTS)
        self.config["engine"]["checkpoint"] = str(self.root / "unused-tts")
        self.config["verification"]["model"] = str(self.root / "unused-asr")
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="sound-fixture")
        self.config["render"].update(work_dir=str(self.work), output_dir=str(self.root / "output"), max_attempts=2,
                                     ffmpeg=FFMPEG, ffprobe=FFPROBE, require_cover=False, ending=False, opening=False)
        self.config["quality"] = validate_policy({})
        self.engine = FixtureEngine({})
        self.verifier = FixtureVerifier(self.engine.fixture_transcripts)
        self.messages = []

    def render(self):
        from shared_fixtures import render_after_casting as render
        return render(self.bundle, self.config, self.engine, self.verifier, notify=self.messages.append)

    def checkpoint(self, number):
        return self.work / "completed-chapters" / f"chapter-{number:04d}.json"

    def test_a_sound_recomposes_only_its_chapters_from_their_takes_with_no_new_speech(self):
        self.render()
        speech, checks = len(self.engine.speech_calls), len(self.verifier.calls)
        first, second = self.checkpoint(1).read_bytes(), self.checkpoint(2).read_bytes()
        config = resolve_book_config(self.bundle, self.config)
        save_voice_sound(self.bundle, config, "v1", {"effect": "radio", "space": "hall"})

        result = self.render()

        self.assertEqual(result["status"], "complete")
        self.assertEqual((len(self.engine.speech_calls), len(self.verifier.calls)), (speech, checks),
                         "no take is rendered or checked again")
        self.assertNotEqual(self.checkpoint(1).read_bytes(), first, "the chapter v1 speaks in is put together again")
        self.assertEqual(self.checkpoint(2).read_bytes(), second, "the other chapter is kept as it was")
        # Taking the sound away again restores the first chapter exactly as it was.
        save_voice_sound(self.bundle, config, "v1", None)
        self.render()
        self.assertEqual(len(self.engine.speech_calls), speech)
        restored, before = read_json(self.checkpoint(1)), json.loads(first)
        self.assertEqual({key: restored.get(key) for key in before if key != "created_at"},
                         {key: value for key, value in before.items() if key != "created_at"},
                         "with the sound gone the chapter is the one it was")


    def test_a_space_the_text_gives_a_line_recomposes_its_chapter_from_the_same_takes(self):
        from epub_tts_narrator.cli import export_bundle
        self.render()
        speech, checks = len(self.engine.speech_calls), len(self.verifier.calls)
        first, second = self.checkpoint(1).read_bytes(), self.checkpoint(2).read_bytes()
        line = self.document["segments"][2]
        spaced = deepcopy(self.document)
        spaced["segments"][2]["voice_space"] = {"space": "vast", "evidence": [
            {"block_id": line["block_id"], "quote": line["text"]}]}
        export_bundle(spaced, self.root / "spaced-bundle")
        before = self.bundle
        self.bundle = load_bundle(self.root / "spaced-bundle")
        from epub_tts_narrator.renderer.bundle import make_plan
        plain, with_space = make_plan(before, self.config), make_plan(self.bundle, self.config)
        self.assertEqual([chapter["chunks"] for chapter in with_space["chapters"]],
                         [chapter["chunks"] for chapter in plain["chapters"]],
                         "the line's chunk (and so its request and grouping) is unchanged")
        self.assertEqual(with_space["chapters"][0]["line_spaces"], {line["id"]: "vast"})
        self.assertNotIn("line_spaces", with_space["chapters"][1])

        result = self.render()

        self.assertEqual(result["status"], "complete")
        self.assertEqual((len(self.engine.speech_calls), len(self.verifier.calls)), (speech, checks))
        self.assertNotEqual(self.checkpoint(1).read_bytes(), first)
        self.assertEqual(self.checkpoint(2).read_bytes(), second)


class ListeningTakeTests(unittest.TestCase):
    """The effects dialog listens to a take the voice speaks as it is now, never one from a recording it no longer has."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def take(self, name, asset, seconds, *, paragraph=False, voice="v1"):
        clip = self.work / "clips" / name
        clip.mkdir(parents=True)
        audio = f"attempt-001-{name}-{voice}-take.wav"
        tone_wav(clip / audio, [(0.2, 220)])
        segment = {"voice_id": voice}
        request = ({"kind": "paragraph_speech", "voice_assets": {voice: asset},
                    "chunk": {"paragraph_turns": [{"segment": segment}]}} if paragraph
                   else {"kind": "speech", "voice_asset_hash": asset, "chunk": {"segment": segment}})
        write_json(clip / "accepted.json", {"request": request, "audio_file": audio,
                                            "report": {"metrics": {"duration_seconds": seconds}}})
        return str(clip / audio)

    def test_only_takes_spoken_from_the_voices_current_recording_are_listened_to(self):
        from epub_tts_narrator.renderer.voice_sound import listening_take
        old, new = "a" * 64, "b" * 64
        self.take("old-line", old, 8.0)  # the length the dialog prefers, but from the recording before
        self.take("old-paragraph", old, 6.0, paragraph=True)
        self.assertIsNone(listening_take(self.work, "v1", new), "no take speaks the new recording yet")
        current = self.take("new-line", new, 2.0)
        self.assertEqual(listening_take(self.work, "v1", new), current)
        paragraph = self.take("new-paragraph", new, 5.0, paragraph=True)
        self.assertEqual(listening_take(self.work, "v1", new), paragraph)
        self.take("other-voice", new, 6.0, voice="v2")
        self.assertEqual(listening_take(self.work, "v1", new), paragraph)


@unittest.skipUnless(FFMPEG, "FFmpeg is required for fixture voice normalization")
class ShiftPitchTests(unittest.TestCase):
    """Any voice of its own gets a pitch: its recording shifted, verified and accepted as a take."""

    def setUp(self):
        import test_book_voice_workflow as book_fixtures
        self.fixture = book_fixtures.BookFixture("run")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.first = self.fixture.publish(1)
        self.second = self.fixture.publish(2, self.first)
        self.narrator = next(role["voice_id"] for role in self.first["cast"]["roles"] if role["id"] == "narrator_main")
        transcripts = self.fixture.transcripts

        def transform(source, target, semitones, median=None):
            # The fixture's recordings have no voiced speech (test_voice_pitch tests the transform itself):
            # a quieter copy stands in, which the fixture recognizer hears as the same words.
            data = samples(source)
            with wave.open(str(source)) as audio:
                rate = audio.getframerate()
            from array import array
            shifted = array("h", (value // 2 for value in data))
            with wave.open(str(target), "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                audio.writeframes(shifted.tobytes())
            transcripts[pcm_hash(target)] = transcripts[pcm_hash(source)]
        patcher = patch("epub_tts_narrator.renderer.pitch_shift._transform", transform)
        patcher.start()
        self.addCleanup(patcher.stop)

    def row(self, session, voice_id):
        return next(row for row in session.rows() if row["voice_id"] == voice_id)

    def test_a_voice_is_shifted_from_its_unshifted_recording_and_zero_accepts_that_one_again(self):
        with contextlib.closing(self.fixture.session(self.first)) as session:
            session.generate_missing()
            original = session.store.load(self.narrator)
            session.shift_pitch(self.narrator, -3)
            lowered = session.store.load(self.narrator)
            self.assertNotEqual(lowered["asset_hash"], original["asset_hash"])
            self.assertEqual(lowered["creation"]["pitch_shift"]["semitones"], -3)
            self.assertEqual(lowered["creation"]["pitch_shift"]["source"]["asset_hash"], original["asset_hash"])
            self.assertEqual(lowered["creation"]["pitch_shift"]["source"]["reference_sha256"], original["reference_sha256"])
            self.assertEqual(self.row(session, self.narrator)["recording_pitch"], -3)
            # A second shift starts from the unshifted recording again, never from the shifted one.
            session.shift_pitch(self.narrator, 2)
            raised = session.store.load(self.narrator)
            self.assertEqual(raised["creation"]["pitch_shift"]["source"]["asset_hash"], original["asset_hash"])
            with self.assertRaisesRegex(ValueError, "already 2 semitones higher"):
                session.shift_pitch(self.narrator, 2)
            session.shift_pitch(self.narrator, 0)
            self.assertEqual(session.store.load(self.narrator)["asset_hash"], original["asset_hash"])
            self.assertEqual(self.row(session, self.narrator)["recording_pitch"], 0)
            with self.assertRaisesRegex(ValueError, "up to 12"):
                session.shift_pitch(self.narrator, 13)

    def test_an_earlier_books_voice_becomes_this_books_own_and_zero_inherits_it_again(self):
        with contextlib.closing(self.fixture.session(self.first)) as session:
            session.generate_missing()
            original = session.store.load(self.narrator)
        with contextlib.closing(self.fixture.session(self.second)) as session:
            self.assertTrue(session.store.load(self.narrator)["inherited"])
            session.shift_pitch(self.narrator, 4)
            own = session.store.load(self.narrator)
            self.assertFalse(own["inherited"])
            self.assertTrue(own["creation"]["pitch_shift"]["source"]["inherited"])
            session.shift_pitch(self.narrator, -2)  # again from the earlier book's recording
            self.assertEqual(session.store.load(self.narrator)["creation"]["pitch_shift"]["source"]["asset_hash"],
                             original["asset_hash"])
            session.shift_pitch(self.narrator, 0)
            back = session.store.load(self.narrator)
            self.assertTrue(back["inherited"])
            self.assertEqual(back["asset_hash"], original["asset_hash"])
        with contextlib.closing(self.fixture.session(self.first)) as session:
            self.assertEqual(session.store.load(self.narrator)["asset_hash"], original["asset_hash"],
                             "the earlier book keeps its own recording")

    def test_a_shared_voice_or_one_without_a_recording_is_refused(self):
        with contextlib.closing(self.fixture.session(self.first)) as session:
            with self.assertRaisesRegex(ValueError, "accept one first"):
                session.shift_pitch(self.narrator, -2)
            session.generate_missing()
            character = self.first["cast"]["characters"][0]["voice_id"]
            session.share_voice(self.narrator, character)
            with self.assertRaisesRegex(ValueError, "stop sharing"):
                session.shift_pitch(self.narrator, -2)


if __name__ == "__main__":
    unittest.main()
