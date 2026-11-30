"""A person makes one voice by cloning another voice's recording with their own direction (cast K)."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from audition_fixtures import prepare_bundle, prepare_document
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer import voice_clones
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.cast_tui_model import detail_sections, voice_status
from epub_tts_narrator.renderer.casting import CastingSession
from epub_tts_narrator.renderer.common import read_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.speech_traits import accent_cues, save_accent
from test_renderer_default_designer import GeminiDesigner
from test_renderer_voice_changes import DirectedPlaybackEngine
from test_renderer_voice_design_integration import EXAMPLE, FFMPEG, FFPROBE, TranscriptVerifier


@unittest.skipUnless(FFMPEG, "FFmpeg is required for casting integration")
class PersonCloneTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        export_bundle(prepare_document(read_json(EXAMPLE / "reviewed.json")), self.root / "book")
        self.bundle = prepare_bundle(load_bundle(self.root / "book"))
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

    def row(self, session, voice_id):
        return next(row for row in session.rows() if row["voice_id"] == voice_id)

    def test_a_voice_cloned_from_another_is_made_from_its_recording_with_the_persons_direction(self):
        session = self.session()
        mara = session.ensure_ready("voice_mara")
        session.ensure_ready("voice_lena")  # Lena's own designed voice, in use until her clone is accepted
        designed = len(self.designer.calls)
        session.clone_voice("voice_lena", "voice_mara", "  the same voice, older and   rougher ")
        row = self.row(session, "voice_lena")
        self.assertEqual(row["derived_from"]["voice_id"], "voice_mara")
        self.assertEqual(row["prompt"], "the same voice, older and rougher", "the direction g clones with; e edits it")
        status, note = voice_status(row)
        self.assertEqual(status, "derived")
        self.assertIn("g clones it", note)
        derived = next(text for title, text, _ in detail_sections(row, session.rows(), status, note)
                       if title == "Derived from")
        self.assertIn("Mara", derived)

        clone = session.regenerate("voice_lena")
        self.assertEqual(len(self.designer.calls), designed, "cloned by the book engine, not designed")
        self.assertEqual(self.engine.speech_calls[-1]["voice_id"], "voice_mara")
        self.assertEqual(self.engine.speech_calls[-1]["direction"], "The same voice, older and rougher")
        self.assertEqual(clone["creation"]["derived_from"]["reference_sha256"], mara["reference_sha256"])
        self.assertEqual(clone["creation"]["method"], "derived_clone")
        saved = read_json(self.root / "book" / "voice-clones.json")["clones"]
        self.assertEqual(saved, {"voice_lena": {"voice_id": "voice_mara",
                                                "instruction": "the same voice, older and rougher"}})
        # The analysis is never changed; a new session reads the choice back.
        self.assertNotIn("derived_from", next(voice for voice in load_bundle(self.root / "book")["cast"]["voices"]
                                              if voice["id"] == "voice_lena"))
        self.assertEqual(self.row(self.session(), "voice_lena")["derived_from"]["basis"], "user")

    def test_a_clone_takes_its_base_voices_accent_unless_a_person_chose_its_own(self):
        session = self.session()
        save_accent(self.bundle, session.config, "voice_mara", "a thick Scottish accent")
        session.clone_voice("voice_lena", "voice_mara", "younger and quicker")
        self.assertEqual(accent_cues(self.bundle, session.config)["voice_lena"], "a thick Scottish accent")
        save_accent(self.bundle, session.config, "voice_lena", "a light Irish accent")
        self.assertEqual(accent_cues(self.bundle, session.config)["voice_lena"], "a light Irish accent")

    def test_stopping_a_clone_designs_the_voice_from_its_own_description_again(self):
        session = self.session()
        session.ensure_ready("voice_mara")
        session.clone_voice("voice_lena", "voice_mara", "younger")
        session.stop_cloning("voice_lena")
        row = self.row(session, "voice_lena")
        self.assertIsNone(row["derived_from"])
        self.assertNotEqual(row["prompt"], "younger")
        self.assertEqual(read_json(self.root / "book" / "voice-clones.json")["clones"], {})
        with self.assertRaisesRegex(ValueError, "not cloned by a person"):
            session.stop_cloning("voice_lena")

    def test_a_clone_chain_or_a_voice_cloned_from_itself_is_refused(self):
        session = self.session()
        with self.assertRaisesRegex(ValueError, "different voice"):
            session.clone_voice("voice_lena", "voice_lena", "older")
        session.clone_voice("voice_lena", "voice_mara", "older")
        with self.assertRaisesRegex(ValueError, "Lena's voice is itself cloned from Mara's"):
            session.clone_voice("voice_mara", "voice_lena", "younger")
        with self.assertRaisesRegex(ValueError, "at most 240"):
            session.clone_voice("voice_lena", "voice_mara", "x" * 241)
        with self.assertRaisesRegex(ValueError, "at most 240"):
            session.clone_voice("voice_lena", "voice_mara", "   ")

    def test_a_shared_voice_starts_with_its_targets_accent_and_can_be_given_its_own(self):
        session = self.session()
        save_accent(self.bundle, session.config, "voice_mara", "Texan accent")
        result = session.share_voice("voice_lena", "voice_mara")
        self.assertEqual((result["accent"], result["accent_kept"]), ("Texan accent", False))
        self.assertEqual(accent_cues(self.bundle, session.config)["voice_lena"], "Texan accent")
        save_accent(self.bundle, session.config, "voice_lena", "light Irish accent")
        self.assertEqual(accent_cues(self.bundle, session.config)["voice_lena"], "light Irish accent",
                         "still its own choice after sharing")
        self.assertEqual(accent_cues(self.bundle, session.config)["voice_mara"], "Texan accent")
        session.stop_sharing("voice_lena")
        again = session.share_voice("voice_lena", "voice_mara")
        self.assertEqual((again["accent"], again["accent_kept"]), ("light Irish accent", True),
                         "an accent a person chose is kept")

    def test_a_shared_voice_must_stop_sharing_before_it_is_cloned(self):
        session = self.session()
        session.share_voice("voice_lena", "voice_mara")
        with self.assertRaisesRegex(ValueError, "stop sharing it"):
            voice_clones.check_clone(self.bundle, session.config, "voice_lena", "voice_mara",
                                     canonical_id=session.store.canonical_id)


if __name__ == "__main__":
    unittest.main()
