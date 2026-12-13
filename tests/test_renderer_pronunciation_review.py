"""Real pronunciation decisions, saved voices, audio caches, and terminal flow."""

from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from epub_tts_narrator.name_pronunciations import book_occurrences
from epub_tts_narrator.pronunciations import load_pronunciations, save_candidates, set_pronunciation
from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.common import digest, file_hash, read_json, write_json
from epub_tts_narrator.renderer.engines import prepare_synthesis
from epub_tts_narrator.renderer.name_pronunciation_tool import sentence_controls, test_sentence
from epub_tts_narrator.renderer.pronunciation_review import (
    PronunciationReviewSession, _sample_bounds, run_pronunciation_review,
)
from shared_fixtures import renderer_config
from test_renderer_workflow import FixtureEngine, write_tone


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "last-lantern" / "bundle"
HAS_FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


class PreviewEngine(FixtureEngine):
    capabilities = dict(FixtureEngine.capabilities, structured_performance=True)

    def __init__(self):
        super().__init__({})
        self.calls = []
        self.closed = False

    def create_voice(self, *args, **kwargs):
        raise AssertionError("Pronunciation review must never create voices")

    def synthesize(self, text, voice, path, *, seed, direction="", performance=None, traits=""):
        prepared, compiled, metadata = prepare_synthesis(text, direction, performance=performance, traits=traits)
        self.calls.append({"text": text, "compiled": compiled, "voice": deepcopy(voice),
                           "seed": seed, "performance": deepcopy(performance), "direction": direction})
        self._write(compiled, path, seed)
        return metadata

    def close(self):
        self.closed = True


class PronunciationReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copytree(EXAMPLE, self.root / "book")
        self.bundle = load_bundle(self.root / "book")
        self.config = renderer_config(self.root, series_id="pronunciation-review")
        self.config["engine"]["type"] = "fixture"
        self.config["engine"]["options"] = {"api_key": "DO_NOT_ECHO"}
        self.engine = PreviewEngine()
        self.factory = Mock(return_value=self.engine)
        self.resolved = resolve_book_config(self.bundle, self.config)
        self.store = voice_store(self.bundle, self.resolved)
        self.reference = self.root / "reference.wav"
        write_tone(self.reference)
        for profile in self.bundle["cast"]["voices"]:
            if self.store.load(profile["id"]) is None:
                self.store.publish(profile["id"], profile, self.reference, "An existing character voice.",
                                   self.engine.identity, {"passed": True}, {})
        set_pronunciation(self.bundle["directory"], self.bundle, "Mara", status="pending")
        self.output = []
        self.proposal = Mock(return_value={"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        self.session = PronunciationReviewSession(self.bundle, self.config, engine_factory=self.factory,
                                                 store=self.store, notify=self.output.append)
        self.addCleanup(self.session.close)

    def args(self, action="review", **kwargs):
        return SimpleNamespace(action=action, word=None, say_as=None, phonemes=None, **kwargs)

    def command(self, action="list", *, word=None, say_as=None, phonemes=None, **kwargs):
        args = SimpleNamespace(action=action, word=word, say_as=say_as, phonemes=phonemes)
        return run_pronunciation_review(self.bundle, self.config, args, engine_factory=self.factory,
                                        store=self.store, output=self.output.append, **kwargs)

    def candidate(self, *, proposal=None, kind="name"):
        entry = {key: value for key, value in load_pronunciations(self.bundle["directory"], group_cases=False)[0].items()
                 if key not in {"origin_directory", "inherited", "proposal_origin_directory"}}
        entry.update(kind=kind, status="pending")
        entry.pop("pronunciation", None)
        if proposal is not None:
            entry["proposal"] = proposal
        save_candidates(self.bundle["directory"], self.bundle, [entry])

    def legacy_drafts(self, entries):
        self.session.directory.mkdir(parents=True, exist_ok=True)
        write_json(self.session.directory / "drafts.json", {
            "format": "epub-tts-pronunciation-drafts", "version": 1,
            "book_id": self.bundle["source"]["book"]["id"],
            "entries": entries, "sha256": digest(entries)})

    def test_capitalization_variants_share_a_review_row_and_cli_word_filter(self):
        set_pronunciation(self.bundle["directory"], self.bundle, "Lantern", status="pending")
        before = Path(self.bundle["directory"], "pronunciations.json").read_bytes()
        upper, lower = self.session.rows("Lantern"), self.session.rows("lantern")
        self.assertEqual(upper, lower)
        self.assertEqual(set(upper[0]["variants"]), {"Lantern", "lantern"})
        self.command("list", word="lantern")
        self.assertTrue(any("1 pending / 1 total" in line for line in self.output))
        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), before)
        self.factory.assert_not_called()

    def test_review_opening_never_generates_suggestions_or_audio_for_capitalization_groups(self):
        set_pronunciation(self.bundle["directory"], self.bundle, "Lantern", status="pending")
        before = Path(self.bundle["directory"], "pronunciations.json").read_bytes()
        player = SimpleNamespace(stop=Mock())

        self.command("review", input_fn=Mock(return_value="q"), player=player)

        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), before)
        self.assertEqual(len(self.session.rows()), 2)
        self.assertTrue(all("proposal" not in row and "draft" not in row for row in self.session.rows()))
        self.factory.assert_not_called()
        self.proposal.assert_not_called()
        self.assertEqual(self.engine.calls, [])
        player.stop.assert_called_once()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_hidden_variant_draft_preserves_exact_preview_and_confirmation_receipt(self):
        set_pronunciation(self.bundle["directory"], self.bundle, "Lantern", status="pending")
        choice = {"alphabet": "cmu_arpabet", "value": "L AE1 N T ER0 N"}
        self.legacy_drafts({"lantern": choice})
        preview = self.session.audition("lantern", choice)
        self.session.mark_played(preview)
        row = self.session.rows("Lantern")[0]
        self.assertEqual(row["word"], "lantern")
        self.assertEqual(row["draft"], choice)
        self.session.confirm(row)
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.session._drafts(), {})
        for spelling in ("Lantern", "lantern"):
            self.assertEqual(self.session.rows(spelling)[0]["pronunciation"], choice)

    def test_conflicting_legacy_drafts_remain_visible_until_an_explicit_choice(self):
        set_pronunciation(self.bundle["directory"], self.bundle, "Lantern", status="pending")
        first = {"alphabet": "cmu_arpabet", "value": "L AE1 N T ER0 N"}
        second = {"alphabet": "cmu_arpabet", "value": "L AA1 N T ER0 N"}
        self.legacy_drafts({"Lantern": first, "lantern": second})
        rows = [row for row in self.session.rows() if row["word"].lower() == "lantern"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["case_conflict"] for row in rows))
        self.assertEqual(self.session.rows("Lantern")[0]["draft"], first)
        self.assertEqual(self.session.rows("lantern")[0]["draft"], second)
        self.session.edit("Lantern", second)
        rows = self.session.rows("lantern")
        self.assertEqual(rows[0]["draft"], second)
        self.assertEqual(set(rows[0]["variants"]), {"Lantern", "lantern"})
        self.assertEqual(self.session._drafts(), {"Lantern": second})

    def test_explicit_cli_decisions_clear_all_variant_drafts(self):
        choice = {"alphabet": "cmu_arpabet", "value": "L AE1 N T ER0 N"}
        for action in ("set", "ignore", "reset"):
            with self.subTest(action=action):
                set_pronunciation(self.bundle["directory"], self.bundle, "Lantern", status="pending")
                self.legacy_drafts({"lantern": choice})
                self.command(action, word="Lantern", **({"phonemes": choice["value"]} if action == "set" else {}))
                self.assertEqual(self.session._drafts(), {})
        self.factory.assert_not_called()

    def test_previews_open_with_the_cue_a_render_sends_never_the_longer_speech_traits(self):
        # Given a voice whose person-set speech traits name an accent beside other habits.
        from epub_tts_narrator.renderer.speech_traits import save_speech_traits
        from epub_tts_narrator.renderer.workflow import line_cues
        sample = self.session._sample("Mara")
        traits = "Light Japanese-influenced English; deliberate articulation"
        for pronunciation in (None, {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"}):
            for method in (self.session.audition, self.session.audition_isolated):
                with self.subTest(pronunciation=pronunciation, method=method.__name__):
                    save_speech_traits(self.bundle, self.resolved, sample["voice_id"], "")
                    with patch.object(self.session, "_preview_cache") as preview:
                        method("Mara", pronunciation)
                        before = deepcopy(preview.call_args.args[4])
                        save_speech_traits(self.bundle, self.resolved, sample["voice_id"], traits)
                        method("Mara", pronunciation)
                        options, request = preview.call_args.args[3:5]
                    # Then the preview opens with exactly what every rendered line of the voice opens with:
                    # its accent cue, not the traits' other habits, which a render never sends.
                    cue = line_cues(self.bundle, self.resolved)[sample["voice_id"]]
                    self.assertEqual(cue, "Light Japanese-influenced English accent")
                    sent = options.get("traits", "") + options.get("direction", "")
                    self.assertTrue(sent.startswith(cue))
                    self.assertNotIn("deliberate articulation", sent)
                    self.assertNotEqual(before, request)
                    self.assertEqual(before["voice"], request["voice"])

    def test_listing_and_authoritative_edits_never_initialize_an_engine(self):
        self.command()
        self.assertTrue(any("Mara" in line and "pending" in line for line in self.output))
        self.command("set", word="Mara", phonemes="M AA1 R AH0")
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["pronunciation"]["value"], "M AA1 R AH0")
        self.command("ignore", word="Mara")
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["status"], "ignored")
        self.command("reset", word="Mara")
        self.assertEqual(load_pronunciations(self.bundle["directory"]), [])
        self.factory.assert_not_called()
        self.proposal.assert_not_called()

    def test_saved_audition_draft_survives_restart_without_becoming_render_policy(self):
        correction = {"alphabet": "respelling", "value": "Mahrah"}
        self.session.edit("Mara", correction)
        restarted = PronunciationReviewSession(self.bundle, self.config)
        self.assertEqual(restarted.rows()[0]["draft"], correction)
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["status"], "pending")
        self.factory.assert_not_called()

    def test_cli_decision_clears_older_preview_draft(self):
        self.session.edit("Mara", {"alphabet": "respelling", "value": "Mahrah"})
        self.command("set", word="Mara", phonemes="M EH1 R AH0")
        self.assertNotIn("draft", self.session.rows()[0])
        self.assertEqual(self.session.rows()[0]["pronunciation"]["value"], "M EH1 R AH0")

    def test_default_is_not_confirmed_as_a_correction_without_explicit_ignore(self):
        with self.assertRaisesRegex(ValueError, "keep the default"):
            self.session.confirm(self.session.rows()[0])
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["status"], "pending")

    def test_invalid_action_arguments_fail_without_models_or_registry_edits(self):
        before = Path(self.bundle["directory"], "pronunciations.json").read_bytes()
        for args in (dict(action="set"), dict(action="set", word="Mara"),
                     dict(action="set", word="Mara", say_as="Mahrah", phonemes="M AA1 R AH0"),
                     dict(action="ignore", word="Mara", say_as="Mahrah"),
                     dict(action="set", word="Mara", say_as="<whisper>bad</whisper>")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.command(**args)
        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), before)
        self.factory.assert_not_called()

    def test_missing_saved_voice_never_loads_model_or_creates_one(self):
        empty = voice_store(self.bundle, dict(self.resolved, voices=dict(self.resolved["voices"], directory=str(self.root / "empty-voices"))))
        session = PronunciationReviewSession(self.bundle, self.config, engine_factory=self.factory, store=empty)
        with self.assertRaisesRegex(ValueError, "existing saved voice"):
            session.audition("Mara")
        self.factory.assert_not_called()

    def test_sample_context_is_exact_bounded_and_never_cuts_the_target_word(self):
        text = "Before " * 100 + "Qarm " + "after " * 100
        first = text.index("Qarm")
        start, end = _sample_bounds(text, first, first + 4)
        self.assertLessEqual(end - start, 360)
        self.assertLessEqual(start, first)
        self.assertGreaterEqual(end, first + 4)
        self.assertTrue(text[start:end].startswith("Before"))
        self.assertFalse(text[end - 1].isspace())

    def test_review_prompt_is_not_preceded_by_preview_work_and_quit_stops_player(self):
        player = SimpleNamespace(stop=Mock())

        def quit_without_preparation(_):
            self.assertEqual(self.engine.calls, [])
            self.assertEqual(self.session.rows()[0]["status"], "pending")
            self.assertNotIn("proposal", self.session.rows()[0])
            self.assertNotIn("draft", self.session.rows()[0])
            return "q"

        self.command("review", input_fn=quit_without_preparation, player=player)

        self.factory.assert_not_called()
        self.proposal.assert_not_called()
        self.assertEqual(list(self.session.directory.rglob("preview.json")), [])
        player.stop.assert_called_once()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_readable_hint_is_saved_and_auditioned_literally_without_model_conversion(self):
        original = {"alphabet": "respelling", "value": "Mahrah"}
        set_pronunciation(self.bundle["directory"], self.bundle, "Mara", original)
        before = Path(self.bundle["directory"], "pronunciations.json").read_bytes()
        commands = iter(["e 1 Mairah", "q"])

        self.command("review", input_fn=lambda _: next(commands), player=SimpleNamespace(stop=Mock()),
                     playback_fn=Mock())

        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), before)
        self.assertEqual(self.session.rows()[0]["draft"], {"alphabet": "respelling", "value": "Mairah"})
        self.assertIn("Mairah", self.engine.calls[0]["compiled"])
        self.assertNotIn("M AA1 R AH0", self.engine.calls[0]["compiled"])
        self.proposal.assert_not_called()

    def test_confirmed_respelling_is_preserved_without_proactive_conversion(self):
        original = {"alphabet": "respelling", "value": "Mahrah"}
        set_pronunciation(self.bundle["directory"], self.bundle, "Mara", original)
        self.assertEqual(self.session.selection(self.session.rows()[0]), original)
        self.proposal.assert_not_called()

    def test_pending_word_kinds_stay_unprepared_until_explicit_manual_selection(self):
        from epub_tts_narrator.pronunciations import KINDS, reset_pronunciation
        for kind in sorted(KINDS):
            with self.subTest(kind=kind):
                reset_pronunciation(self.bundle["directory"], "Mara")
                set_pronunciation(self.bundle["directory"], self.bundle, "Mara", status="pending")
                self.candidate(kind=kind)

                row = self.session.rows()[0]

                self.assertEqual(row["status"], "pending")
                self.assertNotIn("proposal", row)
                self.assertNotIn("draft", row)
                self.assertIsNone(self.session.selection(row))
                self.assertEqual(self.session.description(row), "default pronunciation")
        self.proposal.assert_not_called()
        self.assertEqual(self.engine.calls, [])
        self.factory.assert_not_called()

    def test_review_preserves_confirmed_defaults_drafts_and_literal_descriptions(self):
        cmu = self.proposal.return_value
        self.session.edit("Mara", cmu)
        set_pronunciation(self.bundle["directory"], self.bundle, "Lena", cmu)
        set_pronunciation(self.bundle["directory"], self.bundle, "lantern", status="ignored")
        set_pronunciation(self.bundle["directory"], self.bundle, "warm",
                          {"alphabet": "respelling", "value": "worrm"})
        registry = Path(self.bundle["directory"], "pronunciations.json")
        drafts = self.session.directory / "drafts.json"
        before = registry.read_bytes(), drafts.read_bytes()

        self.command("review", input_fn=Mock(return_value="q"), player=SimpleNamespace(stop=Mock()))

        self.assertEqual((registry.read_bytes(), drafts.read_bytes()), before)
        rows = {row["word"]: row for row in self.session.rows()}
        self.assertIsNone(self.session.selection(rows["Lantern"]))
        self.assertEqual(self.session.selection(rows["warm"]), {"alphabet": "respelling", "value": "worrm"})
        self.assertEqual(self.session.description(rows["Lantern"]), "default pronunciation")
        self.assertEqual(self.session.description(rows["warm"]), "say as worrm")
        self.proposal.assert_not_called()
        self.assertEqual(self.engine.calls, [])
        self.factory.assert_not_called()

    def test_default_description_never_generates_an_estimate_or_changes_a_choice(self):
        choice = {"alphabet": "cmu_arpabet", "value": "M EH1 R AH0"}
        set_pronunciation(self.bundle["directory"], self.bundle, "Mara", choice)
        row = self.session.rows()[0]
        registry = Path(self.bundle["directory"], "pronunciations.json")
        before = registry.read_bytes()

        self.assertEqual(self.session.description(row), "CMU phonemes M EH1 R AH0")
        self.assertEqual(self.session.description(row, None), "default pronunciation")

        self.proposal.assert_not_called()
        self.assertEqual(registry.read_bytes(), before)
        self.assertFalse((self.session.directory / "drafts.json").exists())
        self.assertFalse((self.session.directory / "cmu-estimates.json").exists())
        self.factory.assert_not_called()

    def test_legacy_estimate_files_are_not_read_or_refreshed(self):
        self.session.directory.mkdir(parents=True, exist_ok=True)
        path = self.session.directory / "cmu-estimates.json"
        path.write_bytes(b"legacy data is not a current manual choice")
        before = path.read_bytes()

        self.assertEqual(self.session.description(self.session.rows()[0], None), "default pronunciation")

        self.assertEqual(path.read_bytes(), before)
        self.proposal.assert_not_called()
        self.factory.assert_not_called()

    def test_review_restart_needs_no_proposal_provider_and_does_not_generate_audio(self):
        set_pronunciation(self.bundle["directory"], self.bundle, "Lena", status="pending")
        self.proposal.side_effect = AssertionError("proposal provider must not be used")
        prompt = Mock(return_value="q")

        for _ in range(2):
            self.command("review", input_fn=prompt, player=SimpleNamespace(stop=Mock()))

        self.assertEqual(prompt.call_count, 2)
        self.factory.assert_not_called()
        self.assertEqual(self.engine.calls, [])
        self.assertTrue(all(row["status"] == "pending" for row in self.session.rows()))
        self.assertTrue(all("proposal" not in row for row in self.session.rows()))

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_explicit_play_generates_only_the_requested_excerpt(self):
        playback = Mock()

        self.command("play", word="Mara", phonemes="M AA1 R AH0",
                     player=SimpleNamespace(stop=Mock()), playback_fn=playback)

        playback.assert_called_once()
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.session.rows()[0]["status"], "pending")
        self.assertNotIn("proposal", self.session.rows()[0])
        self.assertNotIn("draft", self.session.rows()[0])
        self.proposal.assert_not_called()
        purposes = [read_json(path)["purpose"] for path in self.session.directory.rglob("preview.json")]
        self.assertEqual(purposes, ["unverified_pronunciation_listening_preview"])

    def test_unspoken_word_remains_manually_editable_without_preview_preparation(self):
        set_pronunciation(self.bundle["directory"], self.bundle, "Lena", status="pending")
        for chapter in self.bundle["chapters"]:
            chapter["rows"] = [row for row in chapter["rows"] if "Lena" not in row["text"]]
        choice = {"alphabet": "cmu_arpabet", "value": "L IY1 N AH0"}

        self.session.edit("Lena", choice)
        prompt = Mock(return_value="q")
        self.command("review", word="Mara", input_fn=prompt, player=SimpleNamespace(stop=Mock()))

        prompt.assert_called_once()
        self.assertEqual(self.session.rows("Lena")[0]["draft"], choice)
        self.assertEqual(self.session.rows("Lena")[0]["status"], "pending")
        self.factory.assert_not_called()
        self.assertEqual(self.engine.calls, [])

    def test_single_word_keep_default_needs_no_estimate_or_audio(self):
        self.candidate(proposal=self.proposal.return_value)
        self.proposal.side_effect = AssertionError("CMU estimates are retired")
        commands = iter(["i 1", "q"])

        self.command("review", word="Mara", input_fn=lambda _: next(commands), player=SimpleNamespace(stop=Mock()))

        self.assertEqual(self.session.rows()[0]["status"], "ignored")
        self.assertNotIn("draft", self.session.rows()[0])
        self.factory.assert_not_called()
        self.assertEqual(self.engine.calls, [])

    def test_set_readable_correction_saves_literal_respelling_without_engine_or_provider(self):
        playback = Mock()

        self.command("set", word="Mara", say_as="Mahrah",
                     player=SimpleNamespace(stop=Mock()), playback_fn=playback)

        row = load_pronunciations(self.bundle["directory"])[0]
        self.assertEqual(row["status"], "confirmed")
        self.assertEqual(row["pronunciation"], {"alphabet": "respelling", "value": "Mahrah"})
        self.assertNotIn("draft", self.session.rows()[0])
        playback.assert_not_called()
        self.factory.assert_not_called()
        self.proposal.assert_not_called()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_pending_name_proposal_plays_exact_phones_and_only_then_confirms(self):
        proposed = self.proposal.return_value
        self.candidate(proposal=proposed)
        commands = iter(["l", "c 1", "1", "c 1", "q"])
        self.command("review", input_fn=lambda _: next(commands), player=SimpleNamespace(stop=Mock()), playback_fn=Mock())
        self.assertTrue(any("guessed; not verified" in line for line in self.output))
        self.assertTrue(any("Play this exact pronunciation" in line for line in self.output))
        self.assertEqual(len(self.engine.calls), 1)
        self.assertIn("<|phoneme_start|>M AA1 R AH0<|phoneme_end|>", self.engine.calls[0]["compiled"])
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["pronunciation"], proposed)
        self.proposal.assert_not_called()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_pending_name_without_choice_plays_default_only_after_explicit_selection(self):
        self.candidate()
        commands = iter(["1", "q"])

        self.command("review", input_fn=lambda _: next(commands), player=SimpleNamespace(stop=Mock()), playback_fn=Mock())

        self.proposal.assert_not_called()
        self.assertEqual(len(self.engine.calls), 1)
        self.assertNotIn("<|phoneme_start|>", self.engine.calls[0]["compiled"])
        self.assertNotIn("proposal", self.session.rows()[0])
        self.assertNotIn("draft", self.session.rows()[0])
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["status"], "pending")

    def test_set_readable_correction_persists_literal_choice_across_restart(self):
        self.command("set", word="Mara", say_as="Mahrah", player=SimpleNamespace(stop=Mock()), playback_fn=Mock())

        restarted = PronunciationReviewSession(self.bundle, self.config, engine_factory=self.factory, store=self.store)
        self.addCleanup(restarted.close)
        row = restarted.rows()[0]
        self.assertEqual(row["status"], "confirmed")
        self.assertEqual(row["pronunciation"], {"alphabet": "respelling", "value": "Mahrah"})
        self.assertNotIn("draft", row)
        self.proposal.assert_not_called()
        self.assertEqual(self.engine.calls, [])
        self.factory.assert_not_called()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_play_readable_correction_auditions_literal_without_saving_when_player_fails(self):
        before = Path(self.bundle["directory"], "pronunciations.json").read_bytes()

        with self.assertRaisesRegex(ValueError, "playback failed"):
            self.command("play", word="Mara", say_as="Mahrah", player=SimpleNamespace(stop=Mock()),
                         playback_fn=Mock(side_effect=ValueError("playback failed")))

        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), before)
        self.assertNotIn("draft", self.session.rows()[0])
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["status"], "pending")
        self.assertEqual(len(self.engine.calls), 1)
        self.assertIn("Mahrah", self.engine.calls[0]["compiled"])
        self.assertNotIn("<|phoneme_start|>", self.engine.calls[0]["compiled"])
        self.proposal.assert_not_called()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_confirmation_rejects_unplayed_new_draft_and_new_voice_without_generating(self):
        proposed = self.proposal.return_value
        self.session.edit("Mara", proposed)
        preview = self.session.audition("Mara", proposed)
        with self.assertRaisesRegex(ValueError, "Play this exact pronunciation"):
            self.session.confirm(self.session.rows()[0])
        self.session.mark_played(preview)
        changed = {"alphabet": "cmu_arpabet", "value": "M EH1 R AH0"}
        self.session.edit("Mara", changed)
        with self.assertRaisesRegex(ValueError, "Play this exact pronunciation"):
            self.session.confirm(self.session.rows()[0])
        self.session.edit("Mara", proposed)
        selected = self.session._sample("Mara")
        profile = next(item for item in self.bundle["cast"]["voices"] if item["id"] == selected["voice_id"])
        candidate = self.store.publish_candidate(profile["id"], profile, self.reference, "A different reference transcript.",
                                                 self.engine.identity, {"passed": True}, {}, candidate_id="a" * 32)
        self.store.select_candidate(profile["id"], candidate["candidate_id"], selected["voice"]["asset_hash"])
        with self.assertRaisesRegex(ValueError, "Play this exact pronunciation"):
            self.session.confirm(self.session.rows()[0])
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["status"], "pending")

    def test_sample_checks_each_selected_voice_once_per_request_not_once_per_occurrence(self):
        row = self.bundle["chapters"][0]["rows"][1]
        self.bundle["chapters"][0]["rows"].extend([deepcopy(row) for _ in range(10)])
        with patch.object(self.store, "load", wraps=self.store.load) as load:
            self.session._sample("Mara")
            self.assertEqual(load.call_count, 1)
            self.session._sample("Mara")
            self.assertEqual(load.call_count, 2)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_multiword_overlap_in_one_occurrence_does_not_poison_other_choices(self):
        row = self.bundle["chapters"][0]["rows"][1]
        text = "Mara Vale stood. Mara waited."
        row["text"] = text
        row["end"] = row["start"] + len(text)
        row["speech_normalization"] = {"version": 1, "edits": [
            {"start": 0, "end": len("Mara Vale"), "original": "Mara Vale",
             "replacement": "Mahra Vale", "direction": "Read the name smoothly.", "reason": "Blend the name."}]}
        preview = self.session.audition("Mara", {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        self.assertEqual(preview["purpose"], "unverified_pronunciation_listening_preview")
        self.assertIn("M AA1 R AH0", self.engine.calls[-1]["compiled"])
        self.assertEqual(len(row["speech_normalization"]["edits"]), 1)  # canonical row untouched
        from epub_tts_narrator.renderer.pronunciation_runtime import merge_row_pronunciations
        entries = {"Mara": {"word": "Mara", "status": "confirmed",
                            "pronunciation": {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"}}}
        with self.assertRaisesRegex(ValueError, "multiword"):
            merge_row_pronunciations(row, None, entries)  # production mapping guard stays strict

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_all_overlap_word_previews_exact_word_with_the_saved_voice(self):
        row = self.bundle["chapters"][0]["rows"][1]
        text = "My name is Mara Vale here."
        row["text"] = text
        row["end"] = row["start"] + len(text)
        row["speech_normalization"] = {"version": 1, "edits": [
            {"start": len("My name is "), "end": len("My name is Mara Vale"),
             "original": "Mara Vale", "replacement": "Mahra Vale",
             "direction": "Read the name smoothly.", "reason": "Blend the name."}]}
        before = deepcopy(row["speech_normalization"])
        preview = self.session.audition("Mara", {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        self.assertEqual(preview["request"]["word"], "Mara")
        self.assertEqual(self.engine.calls[-1]["voice"]["asset_hash"],
                         self.store.load(row["voice_id"])["asset_hash"])
        self.assertIn("Mara", self.engine.calls[-1]["text"])
        self.assertIn("M AA1 R AH0", self.engine.calls[-1]["compiled"])
        self.assertEqual(row["speech_normalization"], before)  # canonical row untouched

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_excerpt_preview_omits_only_target_overlapping_analyzer_edits(self):
        row = self.bundle["chapters"][0]["rows"][1]
        text = "My name is Mara Vale here. Zorble came."
        row["text"] = text
        row["end"] = row["start"] + len(text)
        row["speech_normalization"] = {"version": 1, "edits": [
            {"start": len("My name is "), "end": len("My name is Mara Vale"),
             "original": "Mara Vale", "replacement": "Mahra Vale",
             "direction": "Read the name smoothly.", "reason": "Blend the name."},
            {"start": text.index("Zorble"), "end": text.index("Zorble") + len("Zorble"),
             "original": "Zorble", "replacement": "Zorbul",
             "direction": "Read it plainly.", "reason": "Approved spelling."}]}
        from epub_tts_narrator.spoken_text import build_spoken
        row["spoken_text"] = build_spoken(row)[0]  # analyzer-saved derived form must not stale the copy
        self.session.audition("Mara", {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        synthesized = self.engine.calls[-1]["text"]
        self.assertIn("Zorbul", synthesized)      # unrelated approved edit preserved
        self.assertIn("Mara Vale", synthesized)   # target-overlapping edit omitted on the copy
        self.assertNotIn("Mahra", synthesized)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_isolated_preview_constructs_word_control_without_source_mapping(self):
        row = self.bundle["chapters"][0]["rows"][1]
        text = "My name is Mara Vale here."
        row["text"] = text
        row["end"] = row["start"] + len(text)
        row["speech_normalization"] = {"version": 1, "edits": [
            {"start": len("My name is "), "end": len("My name is Mara Vale"),
             "original": "Mara Vale", "replacement": "Mahra Vale",
             "direction": "Read the name smoothly.", "reason": "Blend the name."}]}
        preview = self.session.audition_isolated("Mara", {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        self.assertEqual(preview["purpose"], "unverified_pronunciation_isolated_preview")
        self.assertEqual(preview["request"]["text"], "Mara")
        self.assertEqual(self.engine.calls[-1]["text"], "Mara")
        self.assertIn("M AA1 R AH0", self.engine.calls[-1]["compiled"])

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_preview_uses_original_voice_exact_context_and_real_compiler_then_caches_only_flac(self):
        reference_hash = file_hash(self.reference)
        baseline = self.session.audition("Mara")
        corrected = self.session.audition("Mara", {"alphabet": "respelling", "value": "Mahrah"})
        self.assertEqual(len(self.engine.calls), 2)
        self.assertEqual(self.engine.calls[0]["text"], self.engine.calls[1]["text"])
        self.assertIn("Mara", self.engine.calls[0]["compiled"])
        self.assertIn("Mahrah", self.engine.calls[1]["compiled"])
        self.assertEqual(self.engine.calls[0]["voice"]["asset_hash"], self.engine.calls[1]["voice"]["asset_hash"])
        self.assertEqual(file_hash(self.reference), reference_hash)
        self.assertNotEqual(baseline["path"], corrected["path"])
        self.assertTrue(Path(corrected["path"]).is_file())
        self.assertEqual(list(self.session.directory.rglob("*.wav")), [])
        self.assertEqual(self.session.audition("Mara", {"alphabet": "respelling", "value": "Mahrah"}), corrected)
        self.assertEqual(len(self.engine.calls), 2)
        self.assertFalse(self.engine.voice_calls)
        self.assertEqual(corrected["purpose"], "unverified_pronunciation_listening_preview")
        self.assertNotIn("DO_NOT_ECHO", Path(corrected["path"]).with_name("preview.json").read_text())

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_name_test_sentence_finds_saved_voice_when_command_spelling_differs_in_case(self):
        # Observed with a book whose registry defines "milekey" exactly as typed
        # while every script row spells "Milekey": the name test sentence (the
        # confirmed reading and the B default reading) must audition a real
        # saved voice of a row that speaks the name, in any capitalization.
        sentence = test_sentence("mara", book_occurrences(self.bundle["source"], "mara"))
        controls = sentence_controls("mara", sentence, "M AA1 R AH0")
        confirmed = self.session.audition_sentence("mara", sentence, controls,
                                                   pronunciation={"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        self.assertEqual(confirmed["context"]["voice_id"], "voice_mara")
        self.assertIsNotNone(self.store.load("voice_mara"))
        self.assertEqual(confirmed["purpose"], "unverified_name_pronunciation_test")
        self.assertIn("<|phoneme_start|>M AA1 R AH0<|phoneme_end|>", self.engine.calls[-1]["compiled"])
        self.assertIn("<|phoneme_start|>M AA1 R AH0 Z<|phoneme_end|>", self.engine.calls[-1]["compiled"])
        default = self.session.audition_sentence("mara", sentence, [])
        self.assertEqual(default["context"]["voice_id"], "voice_mara")
        self.assertEqual(self.engine.calls[-1]["compiled"].count("<|phoneme_start|>"), 0)
        self.assertFalse(self.engine.voice_calls)

    def test_name_sentence_case_insensitivity_stays_opt_in_for_ordinary_words(self):
        # Ordinary word previews keep exact-case matching so a capitonym never
        # auditions another capitalization's context; only the name test
        # sentence asks for case-insensitive candidates.
        with self.assertRaisesRegex(ValueError, "No spoken excerpt"):
            self.session.audition("mara")
        self.factory.assert_not_called()
        self.assertEqual([item["voice_id"] for item in self.session._occurrences("Mara")], ["voice_mara"])

    def test_name_test_sentence_finds_a_name_typed_with_another_apostrophe(self):
        # Observed in a book that spells "Ce’Nedra" with a typographic
        # apostrophe while the person typed "Ce'Nedra": the name test sentence
        # must still find the saved voices that speak it.
        for chapter in self.session.bundle["chapters"]:
            for row in chapter["rows"]:
                for field in ("text", "spoken_text"):
                    if field in row:
                        row[field] = row[field].replace("Mara", "M’ra")  # same length: offsets stay valid
        found = self.session._occurrences("m'ra", case_insensitive=True)
        self.assertEqual([item["voice_id"] for item in found], ["voice_mara"])
        self.assertEqual(self.session._occurrences("M'ra"), [])  # ordinary previews stay exact

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_preview_names_identify_word_voice_and_artifact_stage(self):
        # Given an explicit listening preview for a saved character voice.
        preview = self.session.audition("Mara")
        path = Path(preview["path"])
        state = read_json(path.with_name("preview.json"))

        # Then every newly created stage has a contextual recorded basename.
        voice_id = self.engine.calls[0]["voice"]["voice_id"]
        for field, suffix, role in (("audio_file", ".flac", "listening-preview"),
                                    ("raw_file", ".wav", "raw-preview"),
                                    ("normalized_file", ".wav", "normalized-preview")):
            with self.subTest(field=field):
                self.assertIn("Mara", state[field])
                self.assertIn(voice_id, state[field])
                self.assertIn(role, state[field])
                self.assertTrue(state[field].endswith(suffix))
        self.assertEqual(path.name, state["audio_file"])
        self.assertNotEqual(path.name, "sample.flac")

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_legacy_ready_preview_and_playback_receipt_remain_valid(self):
        # Given an old ready FLAC and preview state without filename fields.
        current = self.session.audition("Mara")
        path = Path(current["path"])
        legacy = path.with_name("sample.flac")
        path.rename(legacy)
        state_path = path.with_name("preview.json")
        state = read_json(state_path)
        for field in ("audio_file", "raw_file", "normalized_file"):
            state.pop(field)
        write_json(state_path, state)
        registry = Path(self.bundle["directory"], "pronunciations.json").read_bytes()
        calls = len(self.engine.calls)

        # When reopening and marking the old exact preview as played.
        resumed = self.session.audition("Mara", cached_only=True)
        receipt = self.session.mark_played(resumed)

        # Then no synthesis or registry rewrite occurs, and the old name remains authoritative.
        self.assertEqual(Path(resumed["path"]), legacy)
        self.assertEqual(receipt["audio_sha256"], state["audio_sha256"])
        self.assertEqual(len(self.engine.calls), calls)
        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), registry)
        self.assertNotIn("audio_file", read_json(state_path))

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_interrupted_compression_reuses_completed_speech_on_resume(self):
        with patch("epub_tts_narrator.renderer.chapter_executor._flac_master", side_effect=RuntimeError("encoder interrupted")):
            with self.assertRaisesRegex(RuntimeError, "encoder interrupted"):
                self.session.audition("Mara")
        self.assertEqual(len(self.engine.calls), 1)
        state_path = next(self.session.directory.rglob("preview.json"))
        state = read_json(state_path)
        self.assertEqual(state["status"], "generated")
        raw = state_path.with_name(state["raw_file"])
        raw.rename(state_path.with_name("raw.wav"))
        state_path.with_name(state["normalized_file"]).unlink()
        for field in ("audio_file", "raw_file", "normalized_file"):
            state.pop(field)
        write_json(state_path, state)

        resumed = self.session.audition("Mara")

        self.assertEqual(resumed["status"], "ready")
        self.assertEqual(len(self.engine.calls), 1)
        self.assertIn("normalized-preview", resumed["normalized_file"])
        self.assertIn("listening-preview", resumed["audio_file"])
        self.assertNotEqual(resumed["audio_file"], "sample.flac")
        self.assertEqual(list(self.session.directory.rglob("*.wav")), [])

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_corrected_preview_sanitizes_bracketed_delivery_like_normal_rendering(self):
        for chapter in self.bundle["chapters"]:
            for row in chapter["rows"]:
                row["delivery"] = {"direction": "Emphasize [Mara] with awe.", "evidence": []}
        self.session.audition("Mara", {"alphabet": "respelling", "value": "Mahrah"})
        self.assertEqual(self.engine.calls[0]["direction"], "Emphasize (Mara) with awe.")
        self.assertIn("Mahrah", self.engine.calls[0]["compiled"])

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_interrupted_synthesis_discards_only_its_uncheckpointed_partial_file(self):
        def interrupted(text, voice, path, **kwargs):
            Path(path).write_bytes(b"partial encoder output")
            raise RuntimeError("generation interrupted")
        with patch.object(self.engine, "synthesize", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "generation interrupted"):
                self.session.audition("Mara")
        pending = read_json(next(self.session.directory.rglob("preview.json")))
        self.assertEqual(pending["status"], "pending")
        self.assertNotIn("raw_sha256", pending)
        self.assertEqual(self.session.audition("Mara")["status"], "ready")
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.engine.calls[0]["seed"], pending["take_seed"])
        self.assertFalse(list(self.session.directory.rglob("*.wav")))

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_changed_preview_does_not_silently_regenerate_or_change_voice(self):
        preview = self.session.audition("Mara")
        Path(preview["path"]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "preview changed"):
            self.session.audition("Mara")
        self.assertEqual(len(self.engine.calls), 1)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_number_immediately_plays_edit_auditions_and_only_confirm_changes_registry(self):
        self.candidate(proposal={"alphabet": "cmu_arpabet", "value": "M EH1 R AH0"})
        commands = iter(["1", "e 1 Mahrah", "c 1", "b 1", "q"])
        player = SimpleNamespace(stop=Mock())
        played = []
        self.command("review", input_fn=lambda _: next(commands), player=player,
                     playback_fn=lambda _, path: played.append(path))
        self.assertEqual(len(played), 3)
        self.assertNotEqual(played[0], played[2])
        self.assertNotEqual(played[0], played[1])
        self.assertEqual(len(self.engine.calls), 3)
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["pronunciation"],
                         {"alphabet": "respelling", "value": "Mahrah"})
        self.proposal.assert_not_called()
        self.assertIn("Mahrah", self.engine.calls[1]["compiled"])
        self.assertNotIn("<|phoneme_start|>", self.engine.calls[1]["compiled"])
        self.assertTrue(self.engine.closed)
        player.stop.assert_called_once()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_play_action_previews_unsaved_override_without_changing_registry(self):
        player = SimpleNamespace(stop=Mock())
        playback = Mock()
        before = Path(self.bundle["directory"], "pronunciations.json").read_bytes()
        self.command("play", word="Mara", phonemes="M AA1 R AH0", player=player, playback_fn=playback)
        playback.assert_called_once()
        self.assertIn("<|phoneme_start|>M AA1 R AH0<|phoneme_end|>", self.engine.calls[0]["compiled"])
        self.assertEqual(Path(self.bundle["directory"], "pronunciations.json").read_bytes(), before)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_optional_phoneme_menu_edits_audition_before_explicit_confirmation(self):
        commands = iter(["p 1 M AA1 R AH0", "c 1", "q"])
        played = []
        self.command("review", input_fn=lambda _: next(commands), player=SimpleNamespace(stop=Mock()),
                     playback_fn=lambda _, path: played.append(path))
        self.assertEqual(len(played), 1)
        self.assertEqual(load_pronunciations(self.bundle["directory"])[0]["pronunciation"],
                         {"alphabet": "cmu_arpabet", "value": "M AA1 R AH0"})
        self.assertIn("<|phoneme_start|>", self.engine.calls[0]["compiled"])

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_silent_preview_is_audited_and_next_explicit_play_uses_a_new_take(self):
        seeds = []
        def silence(text, voice, path, **kwargs):
            seeds.append(kwargs["seed"])
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                audio.writeframes(b"\0\0" * 44100)
        with patch.object(self.engine, "synthesize", side_effect=silence) as synthesize:
            with self.assertRaisesRegex(ValueError, "silent.*Play again"):
                self.session.audition("Mara")
            synthesize.assert_called_once()
        state_path = next(self.session.directory.rglob("preview.json"))
        state = read_json(state_path)
        self.assertEqual(state["status"], "rejected")
        self.assertEqual(state["take"], 1)
        self.assertEqual(state["rejections"][0]["raw_sha256"], file_hash(state_path.with_name(state["raw_file"])))
        self.assertEqual(state["rejections"][0]["normalized_sha256"],
                         file_hash(state_path.with_name(state["normalized_file"])))
        self.assertIn("silent", state["rejections"][0]["reason"])
        self.assertFalse(list(self.session.directory.rglob("*.flac")))
        resumed = self.session.audition("Mara")
        self.assertEqual(resumed["status"], "ready")
        self.assertEqual(resumed["take"], 2)
        self.assertEqual(self.engine.calls[0]["seed"], seeds[0] + 1)
        self.assertEqual(resumed["rejections"], state["rejections"])
        self.assertEqual(self.session.audition("Mara"), resumed)
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(list(self.session.directory.rglob("*.wav")), [])

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_modified_rejected_audio_is_retained_instead_of_overwritten_on_retry(self):
        with patch("epub_tts_narrator.renderer.pronunciation_review._preview_audio", side_effect=ValueError("invalid preview")):
            with self.assertRaisesRegex(ValueError, "Play again"):
                self.session.audition("Mara")
        state_path = next(self.session.directory.rglob("preview.json"))
        state = read_json(state_path)
        raw = state_path.with_name(state["raw_file"])
        original_raw = raw.read_bytes()
        normalized = state_path.with_name(state["normalized_file"])
        normalized.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed.*retained"):
            self.session.audition("Mara")
        self.assertEqual(raw.read_bytes(), original_raw)
        self.assertEqual(normalized.read_bytes(), b"changed")
        self.assertEqual(len(self.engine.calls), 1)

    def test_auto_start_builds_the_default_engine_through_the_resolver(self):
        self.config["server"]["auto_start"] = True
        engine = Mock()
        with patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine",
                   return_value=engine) as resolve:
            session = PronunciationReviewSession(self.bundle, self.config)
            self.assertIs(session._default_engine(), engine)
        resolve.assert_called_once()
        self.assertIs(resolve.call_args.args[0], session.settings)
        self.assertIs(resolve.call_args.kwargs["notify"], session.notify)

    def test_without_auto_start_the_default_engine_builds_the_configured_engine_directly(self):
        self.config["server"]["auto_start"] = False
        built = Mock()
        with patch("epub_tts_narrator.renderer.engines.create_engine", return_value=built) as create, \
             patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine") as resolve:
            session = PronunciationReviewSession(self.bundle, self.config)
            self.assertIs(session._default_engine(), built)
        create.assert_called_once_with(session.settings["engine"])
        resolve.assert_not_called()

    def test_an_explicit_engine_factory_wins_even_with_auto_start(self):
        self.config["server"]["auto_start"] = True
        built = Mock()
        factory = Mock(return_value=built)
        with patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine") as resolve, \
             patch("epub_tts_narrator.renderer.engines.create_engine") as create:
            session = PronunciationReviewSession(self.bundle, self.config, engine_factory=factory)
            self.assertIs(session._default_engine(), built)
        factory.assert_called_once_with(session.settings["engine"])
        resolve.assert_not_called()
        create.assert_not_called()

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe required")
    def test_auto_start_routes_audition_previews_through_the_resolver(self):
        self.config["server"]["auto_start"] = True
        resolved_engine = PreviewEngine()
        with patch("epub_tts_narrator.renderer.auto_serve.resolve_small_job_engine",
                   return_value=resolved_engine) as resolve:
            session = PronunciationReviewSession(self.bundle, self.config, store=self.store,
                                                 notify=self.output.append)
            preview = session.audition_isolated("Mara")
        resolve.assert_called_once()
        self.assertEqual(len(resolved_engine.calls), 1)
        self.assertEqual(resolved_engine.calls[0]["text"], "Mara")
        self.assertEqual(preview["purpose"], "unverified_pronunciation_isolated_preview")
        self.assertEqual(Path(preview["path"]).suffix, ".flac")


if __name__ == "__main__":
    unittest.main()
