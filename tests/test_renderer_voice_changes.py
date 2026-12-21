"""A character's changed voice is cloned from its main voice; equipment effects stay presets."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from epub_tts_narrator.contracts import VOICE_EFFECT_PRESETS
from epub_tts_narrator.renderer.voice_bindings import canonical_aliases
from epub_tts_narrator.renderer.voice_effects import CHAINS, recipe

from audition_fixtures import give_lines, prepare_bundle, prepare_document
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.common import read_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.workflow import RenderBlocked, ensure_voice
from test_renderer_default_designer import GeminiDesigner
from test_renderer_voice_design_integration import (
    EXAMPLE, FFMPEG, FFPROBE, ReferencePlaybackEngine, TranscriptVerifier,
)


def cast(*, derived=True):
    voices = [{"id": "v_jon", "description": "Jon.", "traits": []},
              {"id": "v_jon_alt", "description": "Jon, other role.", "traits": []}]
    if derived:
        voices[1]["derived_from"] = {"voice_id": "v_jon", "kind": "age", "instruction": "older",
                                     "evidence": [{"block_id": "b1", "quote": "older"}]}
    return {"characters": [{"id": "c_jon", "name": "Jon", "voice_id": "v_jon"}],
            "roles": [{"id": "jon", "kind": "dialogue", "character_id": "c_jon", "voice_id": "v_jon"},
                      {"id": "jon_older", "kind": "dialogue", "character_id": "c_jon", "voice_id": "v_jon_alt"}],
            "voices": voices}


class VoiceChangeTests(unittest.TestCase):
    def test_a_derived_voice_is_not_aliased_to_its_base_voice(self):
        self.assertEqual(canonical_aliases(cast()), {})
        # An ordinary alternate role voice still shares the character's reference.
        self.assertEqual(canonical_aliases(cast(derived=False)), {"v_jon_alt": "v_jon"})

    def test_voice_descriptions_never_carry_a_minor_age_or_a_sexual_reading(self):
        from epub_tts_narrator.renderer.voice_prompts import designer_prompt, safe_voice_description
        cases = {
            "Young boy's voice, about 11, clear light treble, curious.": "Light, bright male voice, clear light treble, curious.",
            "Teen boy, about 14, warm cracking-light baritone.": "Male, warm cracking-light baritone.",
            "Boyish, mid-high, clear, earnest.": "Light, bright, mid-high, clear, earnest.",
            "A mischievous twelve-year-old girl with a lisp.": "A mischievous female with a lisp.",
            "An adult performer voicing a 9-year-old girl: bright, quick.": "A voice actor voicing a female: bright, quick.",
            "A child, soft.": "A character, soft.",
            "Sultry contralto, smoky and slow, mid-30s.": "Contralto, smoky and slow, mid-30s.",
            # Adults keep their ages and plain descriptions.
            "Gravelly old man, about 70, slow and wry.": "Gravelly old man, about 70, slow and wry.",
            "A confident adult female voice, 12 years a sailor.": "A confident adult female voice, 12 years a sailor.",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(safe_voice_description(text), expected)
        gemini = {"engine": "gemini_voice_design", "model": "fixture"}
        self.assertEqual(designer_prompt("Boy, about 9, piping.", {"engine": "elevenlabs"}), "Boy, about 9, piping.")
        self.assertEqual(designer_prompt("Boy, about 9, piping.", gemini), "Male, piping.")

    def test_a_clone_is_asked_for_in_the_line_form_accent_first_then_each_part_of_the_change(self):
        from epub_tts_narrator.renderer.performance_compiler import direction_tags
        from epub_tts_narrator.renderer.workflow import derived_direction
        derived = {"instruction": "Male, light bright high placement, quick eager vowels. A slightly breathless rush."}
        direction = derived_direction(derived, accent="thick Yorkshire accent")
        self.assertEqual(direction_tags(direction),
                         "[thick Yorkshire accent][Male][light bright high placement][quick eager vowels]"
                         "[A slightly breathless rush]", "a description never becomes one long bracket")
        edited = derived_direction(derived, "Dragon-man Battleform: deeper, growling, toothy")
        self.assertEqual(direction_tags(edited), "[Dragon-man Battleform: deeper][growling][toothy]")

    def test_every_contract_preset_has_a_versioned_chain(self):
        self.assertEqual(set(CHAINS), set(VOICE_EFFECT_PRESETS))
        self.assertNotEqual(recipe("radio"), recipe("phone"))
        with self.assertRaises(ValueError):
            recipe("chorus")


class DirectedPlaybackEngine(ReferencePlaybackEngine):
    def synthesize(self, text, voice, path, *, seed, direction=""):
        result = super().synthesize(text, voice, path, seed=seed, direction=direction)
        self.speech_calls[-1]["direction"] = direction
        return result


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class DerivedVoiceCastingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        document = prepare_document(read_json(EXAMPLE / "reviewed.json"))
        export_bundle(document, self.root / "book")
        self.bundle = prepare_bundle(load_bundle(self.root / "book"))
        cast = self.bundle["cast"]
        mara = next(role for role in cast["roles"] if role["voice_id"] == "voice_mara")
        block = self.bundle["source"]["blocks"][0]
        evidence = {"block_id": block["id"], "text": block["text"]}
        cast["voices"].append({"id": "voice_mara_young", "description": "Mara as a small girl.", "traits": [],
                               "derived_from": {"voice_id": "voice_mara", "kind": "age",
                                                "instruction": "a small girl, high and light",
                                                "evidence": [{"block_id": evidence["block_id"],
                                                              "quote": evidence["text"]}]}})
        cast["roles"].append({"id": "mara_young", "kind": "dialogue", "character_id": mara["character_id"],
                              "voice_id": "voice_mara_young", "description": "Mara, young."})
        give_lines(self.bundle, "voice_mara_young")  # a changed voice exists for the lines it speaks
        self.config = deepcopy(DEFAULTS)
        self.config["engine"]["checkpoint"] = str(self.root / "drama-model")
        self.config["verification"]["model"] = str(self.root / "asr-model")
        self.config["gemini"]["api_key"] = "test-only-api-key"
        self.config["render"].update(max_attempts=1, ffmpeg=FFMPEG, ffprobe=FFPROBE or "ffprobe", require_cover=False)
        self.config["quality"] = validate_policy({})
        self.transcripts = {}
        self.engine = DirectedPlaybackEngine(self.transcripts)
        self.designer = GeminiDesigner(self.transcripts)
        self.verifier = TranscriptVerifier(self.transcripts)

    def session(self):
        session = CastingSession(self.bundle, self.config, engine_factory=lambda _: self.engine,
                                 verifier_factory=lambda *_args, **_kwargs: self.verifier,
                                 designer_factory=lambda _settings: self.designer, notify=lambda _: None)
        self.addCleanup(session.close)
        return session

    def test_the_cast_menu_clones_a_changed_voice_from_its_cast_base_voice(self):
        session = self.session()
        with self.assertRaisesRegex(RenderBlocked, "cast voice_mara first"):
            session.ensure_ready("voice_mara_young")
        base = session.ensure_ready("voice_mara")
        designed = len(self.designer.calls)
        young = session.ensure_ready("voice_mara_young")
        # Cloned by the book engine from Mara's own recording, never designed afresh.
        self.assertEqual(len(self.designer.calls), designed)
        self.assertEqual(self.engine.speech_calls[-1]["voice_id"], "voice_mara")
        # The direction is storytelling wording, never a child's age or a word for a child.
        self.assertEqual(self.engine.speech_calls[-1]["direction"], "A female, high and light")
        self.assertEqual(young["creation"]["method"], "derived_clone")
        self.assertEqual(young["creation"]["derived_from"]["reference_sha256"], base["reference_sha256"])
        row = next(row for row in session.rows() if row["voice_id"] == "voice_mara_young")
        # Named by its state; the cast screen's status says what it was cloned from.
        self.assertEqual(row["label"], "Mara (age: a small girl, high and light)")
        self.assertEqual(row["derived_from"]["voice_id"], "voice_mara")
        self.assertEqual(row["prompt"], "a small girl, high and light")   # the clone direction E edits
        self.assertFalse(row["clone_stale"])

    def test_an_edited_clone_direction_is_what_the_clone_uses(self):
        session = self.session()
        session.ensure_ready("voice_mara")
        session.update_prompt("voice_mara_young", "softer, brighter, quicker")
        young = session.regenerate("voice_mara_young")
        self.assertEqual(self.engine.speech_calls[-1]["direction"], "Softer, brighter, quicker")
        self.assertEqual(young["creation"]["derived_from"]["direction"], "Softer, brighter, quicker")
        # Re-casting the main voice marks the clone as made from an older recording.
        session.regenerate("voice_mara")
        row = next(row for row in session.rows() if row["voice_id"] == "voice_mara_young")
        self.assertTrue(row["clone_stale"])
        # Refreshing descriptions never replaces a clone's direction.
        with self.assertRaisesRegex(ValueError, "cloned voices keep their directions"):
            session.refresh_prompts(voice_ids=["voice_mara_young"])

    def test_a_pitched_change_is_cloned_from_the_base_recording_shifted_and_a_person_sets_the_pitch(self):
        # The fixture engine's recordings have no voiced speech; test_voice_pitch tests the transform itself.
        import shutil
        patcher = patch("epub_tts_narrator.renderer.pitch_shift._transform",
                        lambda source, target, semitones, median=None: shutil.copyfile(source, target))
        patcher.start()
        self.addCleanup(patcher.stop)
        voice = next(row for row in self.bundle["cast"]["voices"] if row["id"] == "voice_mara_young")
        voice["derived_from"]["pitch"] = 3
        session = self.session()
        base = session.ensure_ready("voice_mara")
        young = session.ensure_ready("voice_mara_young")
        call = self.engine.speech_calls[-1]
        # Drama 3 copies pitch from the recording, so the clone hears a shifted copy of Mara's own recording.
        self.assertEqual(call["voice_id"], "voice_mara")
        self.assertNotEqual(call["reference_audio"], base["reference_audio"])
        self.assertTrue(Path(call["reference_audio"]).name.endswith("-reference-raised-3-semitones.wav"))
        self.assertNotEqual(call["asset_hash"], base["asset_hash"])
        self.assertEqual(young["creation"]["derived_from"]["pitch"], 3)
        self.assertEqual(young["creation"]["derived_from"]["reference_sha256"], base["reference_sha256"])
        row = next(row for row in session.rows() if row["voice_id"] == "voice_mara_young")
        self.assertEqual(row["pitch"], 3)
        self.assertFalse(row["pitch_stale"])
        # A person's pitch replaces the analysis's for the next clone; 0 clones from the recording itself.
        session.update_prompt("voice_mara_young", pitch=0)
        row = next(row for row in session.rows() if row["voice_id"] == "voice_mara_young")
        self.assertEqual((row["pitch"], row["pitch_stale"]), (0, True))
        again = session.regenerate("voice_mara_young")
        self.assertEqual(self.engine.speech_calls[-1]["reference_audio"], base["reference_audio"])
        self.assertEqual(again["creation"]["derived_from"]["pitch"], 0, "a person's 0 is kept as their choice")
        self.assertFalse(next(row for row in session.rows() if row["voice_id"] == "voice_mara_young")["pitch_stale"])
        with self.assertRaisesRegex(ValueError, "Only a changed voice"):
            session.update_prompt("voice_mara", pitch=-2)
        with self.assertRaisesRegex(ValueError, "from -12 to 12"):
            session.update_prompt("voice_mara_young", pitch=13)

    def test_an_unpitched_clone_asks_for_exactly_what_it_did_before(self):
        session = self.session()
        base = session.ensure_ready("voice_mara")
        young = session.ensure_ready("voice_mara_young")
        self.assertEqual(self.engine.speech_calls[-1]["reference_audio"], base["reference_audio"])
        self.assertNotIn("pitch", young["creation"]["derived_from"])
        self.assertIsNone(next(row for row in session.rows() if row["voice_id"] == "voice_mara_young")["pitch"])

    def test_the_clone_speaks_with_its_accent_cue_and_recloning_starts_from_the_change(self):
        from epub_tts_narrator.renderer.speech_traits import save_accent
        session = self.session()
        save_accent(self.bundle, session.config, "voice_mara", "thick Scottish accent")
        session.ensure_ready("voice_mara")
        young = session.ensure_ready("voice_mara_young")
        self.assertEqual(self.engine.speech_calls[-1]["direction"], "thick Scottish accent; A female, high and light")
        self.assertEqual(young["creation"]["derived_from"]["instruction"], "a small girl, high and light")
        for draft in (session.store.directory / "casting-drafts").glob("*.json"):
            draft.unlink()  # as when render, not the cast menu, made the clone
        fresh = self.session()
        row = next(row for row in fresh.rows() if row["voice_id"] == "voice_mara_young")
        self.assertEqual(row["prompt"], "a small girl, high and light", "the change, never the voice's description")

    def test_every_line_of_a_derived_voice_opens_with_its_accent_and_its_change(self):
        from epub_tts_narrator.renderer.performance_compiler import direction_tags
        from epub_tts_narrator.renderer.speech_traits import save_accent
        from epub_tts_narrator.renderer.workflow import line_cues
        session = self.session()
        save_accent(self.bundle, session.config, "voice_mara", "thick Scottish accent")
        cues = line_cues(self.bundle, session.config, store=session.store)
        self.assertEqual(cues["voice_mara"], "thick Scottish accent", "the original voice is not changed")
        self.assertEqual(direction_tags(cues["voice_mara_young"]),
                         "[thick Scottish accent][A female][high and light]")
        # A voice sharing the derived voice's recording is that voice; only its accent cue may differ.
        save_accent(self.bundle, session.config, "voice_lena", "light Irish accent")
        session.share_voice("voice_lena", "voice_mara_young")
        cues = line_cues(self.bundle, session.config, store=session.store)
        self.assertEqual(direction_tags(cues["voice_lena"]), "[light Irish accent][A female][high and light]")

    def test_rendering_creates_the_base_voice_first_and_then_clones_from_it(self):
        session = self.session()
        profile = next(voice for voice in self.bundle["cast"]["voices"] if voice["id"] == "voice_mara_young")
        config = deepcopy(session.config)
        with patch("epub_tts_narrator.renderer.voice_design.create_designer", return_value=self.designer):
            young = ensure_voice(session.store, "voice_mara_young", profile, self.engine, self.verifier,
                                 config, config["render"]["work_dir"], bundle=self.bundle, notify=lambda _: None)
        base = session.store.load("voice_mara")
        self.assertIsNotNone(base)
        self.assertEqual(len(self.designer.calls), 1)
        self.assertEqual(young["creation"]["derived_from"]["reference_sha256"], base["reference_sha256"])


if __name__ == "__main__":
    unittest.main()
