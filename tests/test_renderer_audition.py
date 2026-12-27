"""Terminal casting behavior and playback boundaries without audio hardware."""

from copy import deepcopy
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from epub_tts_narrator.renderer.audition import AudioPlayer, _cell_width, _menu_lines, run_casting
from epub_tts_narrator.renderer.cli import main
from epub_tts_narrator.renderer.config import load_config
from epub_tts_narrator.renderer.diagnostics import safe_error_text
from epub_tts_narrator.renderer.model_setup import ModelSetupError
from epub_tts_narrator.renderer.workflow import VerificationUnavailable
from epub_tts_narrator.renderer.voices import VoiceStore
from epub_tts_narrator.cli import export_bundle
from test_contracts import valid_document
from audition_fixtures import prepare_document


class SessionDouble:
    def __init__(self):
        self.config = {"engine": {"type": "drama3_mlx"}}
        self.events = []
        self.data = [
            {"voice_id": "v1", "characters": ["Mara"], "roles": ["mara"],
             "prompt": "A gentle voice.", "reference_text": "Hello there.", "speech_traits": "A light accent.",
             "selected": None, "candidates": []},
            {"voice_id": "vn", "characters": [], "roles": ["narrator"],
             "prompt": "A measured voice.", "reference_text": "Hello there.", "speech_traits": "Measured cadence.",
             "selected": None, "candidates": []},
        ]
        self.generation_error = None

    def rows(self):
        return deepcopy(self.data)

    def row(self, voice_id):
        return next(row for row in self.data if row["voice_id"] == voice_id)

    def canonical(self, voice_id):
        return self.row(voice_id).get("canonical_voice_id", voice_id)

    def begin_regeneration(self, voice_ids):
        canonical = list(dict.fromkeys(self.canonical(voice_id) for voice_id in voice_ids))
        self.events.append(("begin_regeneration", canonical))
        for voice_id in canonical:
            row = self.row(voice_id)
            row["selected"] = None
            row["regeneration"] = {"state": "pending", "error": None}
            for candidate in row["candidates"]:
                candidate["selected"] = False

    def generate(self, voice_id):
        self.events.append(("generate", voice_id))
        if self.generation_error:
            error, self.generation_error = self.generation_error, None
            raise error
        row = self.row(voice_id)
        candidate = {
            "candidate_id": f"{voice_id}-take-{len(row['candidates']) + 1}",
            "reference_audio": f"/fixtures/{voice_id}-{len(row['candidates']) + 1}.wav",
            "reference_text": row["reference_text"],
            "description_applied": False,
            "creation": {"requested_description": row["prompt"]},
        }
        row["candidates"].append(candidate)
        return deepcopy(candidate)

    def update_prompt(self, voice_id, **values):
        self.events.append(("edit", voice_id, dict(values)))
        self.row(voice_id).update(values)

    def share_voice(self, source_id, target_id):
        self.events.append(("share", source_id, target_id))
        source, target = self.row(source_id), self.row(target_id)
        source["canonical_voice_id"] = self.canonical(target_id)
        source["selected"] = deepcopy(target["selected"])
        return {"affected_voice_ids": [source_id]}

    def accept(self, voice_id, candidate_id):
        self.events.append(("accept", voice_id, candidate_id))
        row = self.row(voice_id)
        row["selected"] = next(candidate for candidate in row["candidates"]
                               if candidate["candidate_id"] == candidate_id)
        for candidate in row["candidates"]:
            candidate["selected"] = candidate["candidate_id"] == candidate_id
        row.pop("regeneration", None)
        return deepcopy(row["selected"])

    def ensure_ready(self, voice_id):
        self.events.append(("ensure_ready", voice_id))
        row = self.row(voice_id)
        if row.get("regeneration"):
            raise RuntimeError("Voice requires explicit regeneration")
        if row["selected"]:
            return deepcopy(row["selected"])
        candidate = row["candidates"][-1] if row["candidates"] else self.generate(voice_id)
        return self.accept(voice_id, candidate["candidate_id"])

    def regenerate(self, voice_id, *, voice_designer=None):
        if voice_designer is not None:
            self.events.append(("designer", voice_designer))
        self.events.append(("regenerate", voice_id))
        canonical = self.canonical(voice_id)
        try:
            candidate = self.generate(canonical)
            return self.accept(canonical, candidate["candidate_id"])
        except Exception as exc:
            row = self.row(canonical)
            if row.get("regeneration"):
                row["regeneration"] = {"state": "failed", "error": safe_error_text(exc)}
            raise

    def generate_missing(self):
        return [self.ensure_ready(row["voice_id"]) for row in self.data
                 if row["selected"] is None]

    def _many(self, voice_ids, *, regenerate=False):
        representatives = {}
        for voice_id in voice_ids:
            representatives.setdefault(self.canonical(voice_id), voice_id)
        if regenerate:
            self.begin_regeneration(voice_ids)
        results = []
        for canonical, voice_id in representatives.items():
            selected, error = None, None
            try:
                selected = self.regenerate(voice_id) if regenerate else self.ensure_ready(voice_id)
            except (ModelSetupError, VerificationUnavailable):
                raise
            except (ValueError, RuntimeError, OSError) as exc:
                error = exc
            results.append({"voice_id": voice_id, "canonical_voice_id": canonical,
                            "selected": selected, "error": error})
        return results

    def ensure_ready_many(self, voice_ids):
        return self._many(voice_ids)

    def regenerate_many(self, voice_ids):
        return self._many(voice_ids, regenerate=True)


class SharedSessionDouble(SessionDouble):
    """Expose two roles for one reference, plus a separate same-named character."""

    def __init__(self):
        super().__init__()
        canonical = self.row("v1")
        canonical["label"] = "Mara"
        canonical["canonical_voice_id"] = "v1"
        narrator = self.row("vn")
        narrator["label"] = "Mara (narration)"
        narrator["canonical_voice_id"] = "v1"
        other = dict(deepcopy(canonical), voice_id="v2", canonical_voice_id="v2")
        self.data = [narrator, canonical, other]
        for voice_id in ("v1", "v2"):
            self.ensure_ready(voice_id)
        self.events.clear()
        self.close = Mock()

    def canonical(self, voice_id):
        return self.row(voice_id).get("canonical_voice_id", voice_id)

    def rows(self):
        rows = super().rows()
        for row in rows:
            canonical = self.row(self.canonical(row["voice_id"]))
            for key in ("selected", "candidates", "prompt", "reference_text", "regeneration"):
                row[key] = deepcopy(canonical.get(key))
        return rows

    def ensure_ready(self, voice_id):
        return super().ensure_ready(self.canonical(voice_id))

    def update_prompt(self, voice_id, **values):
        self.events.append(("edit", voice_id, dict(values)))
        self.row(self.canonical(voice_id)).update(values)

    def regenerate(self, voice_id, *, voice_designer=None):
        return super().regenerate(voice_id, voice_designer=voice_designer)


class PlayerDouble:
    def __init__(self):
        self.played = []
        self.playing = False
        self.stop_count = 0

    def start(self, path):
        self.played.append(path)
        self.playing = True

    def stop(self):
        self.playing = False
        self.stop_count += 1

    def poll(self):
        return self.playing


class CastingMenuLayoutTests(unittest.TestCase):
    def rows(self, count=27):
        template = SessionDouble().rows()[0]
        return [dict(deepcopy(template), voice_id=f"voice-{number}",
                     characters=[f"Character {number}"], selected={"reference_audio": "fixture.wav"})
                for number in range(1, count + 1)]

    def test_wide_terminal_shows_every_number_in_multiple_columns(self):
        rows = self.rows()
        lines = _menu_lines(rows, 120)
        self.assertLess(len(lines), len(rows))
        numbers = [int(match) for line in lines for match in re.findall(r"\b(\d+)\. ", line)]
        self.assertEqual(sorted(numbers), list(range(1, 28)))
        self.assertEqual(len(numbers), len(set(numbers)))
        self.assertTrue(all(_cell_width(line) <= 120 for line in lines))
        for row in rows:
            self.assertIn(row["characters"][0], "\n".join(lines))

    def test_narrow_terminal_wraps_full_names_and_status_without_losing_numbers(self):
        rows = self.rows(2)
        long_name = "AnExtraordinarilyLongCharacterNameThatMustRemainAvailable"
        rows[0]["characters"] = [long_name]
        rows[0]["selected"] = None
        rows[0]["regeneration"] = {"state": "failed", "error": "The complete reason remains readable."}
        lines = _menu_lines(rows, 25)
        self.assertTrue(all(_cell_width(line) <= 25 for line in lines))
        self.assertIn(long_name, "".join("".join(line.split()) for line in lines))
        combined = " ".join(" ".join(lines).split())
        self.assertIn("FAILED — no active voice", combined)
        self.assertIn("The complete reason remains readable.", combined)
        self.assertIn("2. Character 2", combined)

    def test_layout_accounts_for_wide_unicode_names_and_terminal_control_data(self):
        rows = self.rows(10)
        rows[0]["characters"] = ["長い名前の登場人物" * 4 + "\x1b[2J\nEnding"]
        for width in (24, 80, 120):
            with self.subTest(width=width):
                lines = _menu_lines(rows, width)
                self.assertTrue(all(_cell_width(line) <= width for line in lines))
                self.assertNotIn("\x1b", "\n".join(lines))
                self.assertIn("Ending", "\n".join(lines))

    def test_sharing_and_inherited_status_remain_visible_in_columns(self):
        rows = self.rows(12)
        rows[0]["canonical_voice_id"] = rows[1]["voice_id"]
        rows[0]["selected"]["inherited"] = True
        output = " ".join(" ".join(line[:38] for line in _menu_lines(rows, 80)).split())
        self.assertIn("shares Character 2", output)
        self.assertIn("inherited", output)


class CastingTerminalTests(unittest.TestCase):
    def setUp(self):
        self.session = SessionDouble()
        self.player = PlayerDouble()
        self.output = []
        self.prompts = []
        self.enterContext(patch("epub_tts_narrator.renderer.audition.shutil.get_terminal_size",
                                return_value=os.terminal_size((80, 24))))

    def playback(self, player, path):
        player.start(path)
        # The terminal helper consumes a stop key (or natural completion).
        # Returning here must redisplay the only menu, with no extra input.
        player.stop()

    def run_ui(self, *answers, playback_fn=None):
        pending = iter(answers)

        def answer(prompt):
            self.prompts.append(prompt)
            try:
                value = next(pending)
            except StopIteration:
                raise EOFError from None
            if isinstance(value, BaseException):
                raise value
            return value

        run_casting(self.session, self.player, input_fn=answer, output=self.output.append,
                    playback_fn=playback_fn or self.playback)

    def ready(self):
        for row in self.session.rows():
            self.session.ensure_ready(row["voice_id"])
        self.session.events.clear()

    def test_startup_prepares_book_script_before_generation_and_g_shows_it(self):
        script = "The river rose around the bridge while we waited for the others."

        def prepare():
            self.session.events.append(("prepare_samples",))
            row = self.session.row("v1")
            row["reference_text"] = script
            row["sample_source"] = {"kind": "book_excerpt", "chapter_title": "Chapter 4"}

        self.session.prepare_samples = prepare
        self.run_ui("g1", "", "", "", "", "q")
        self.assertEqual(self.session.events[0], ("prepare_samples",))
        self.assertEqual(self.session.row("v1")["candidates"][0]["reference_text"], script)
        self.assertEqual(self.session.row("v1")["selected"]["reference_text"], script)
        self.assertIn("Sample script: " + script, self.output)
        self.assertIn("From: Chapter 4", self.output)

    def test_fallback_script_is_explained_without_an_extra_menu_step(self):
        self.ready()
        self.session.row("v1")["sample_source"] = {"kind": "fallback"}
        self.run_ui("g1", "", "", "", "", "q")
        self.assertTrue(any("Fallback script:" in line for line in self.output))
        self.assertEqual(len(self.prompts), 6)

    def test_regeneration_edits_vocal_traits_with_description_and_script(self):
        self.ready()
        self.run_ui("G1", "A warm voice.", "A new script.", "Soft Irish accent; measured pace.", "", "q")
        self.assertIn(("edit", "v1", {"prompt": "A warm voice.", "reference_text": "A new script.",
                                     "speech_traits": "Soft Irish accent; measured pace."}), self.session.events)
        self.assertIn("Vocal traits: A light accent.", self.output)
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])

    def test_e_edits_only_traits_without_generating_or_replacing_sample(self):
        self.ready()
        selected = deepcopy(self.session.row("v1")["selected"])
        self.run_ui("E 1", "", "", "Rounded vowels; deliberate cadence.", "", "q")
        self.assertEqual(self.session.events, [
            ("edit", "v1", {"speech_traits": "Rounded vowels; deliberate cadence."})])
        self.assertEqual(self.session.row("v1")["selected"], selected)
        self.assertEqual(self.player.played, [])
        self.assertTrue(any("saved sample is unchanged" in line and "next render" in line for line in self.output))

    def test_e_without_number_uses_last_voice_and_dash_clears_traits(self):
        self.ready()
        self.run_ui("2", "E", "", "", "-", "", "q")
        self.assertIn(("edit", "vn", {"speech_traits": ""}), self.session.events)
        self.assertEqual(self.session.row("vn")["speech_traits"], "")
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav"])

    def test_e_can_edit_description_and_script_without_regeneration(self):
        self.ready()
        self.run_ui("e", "1", "A clear voice.", "My new script.", "", "", "q")
        self.assertEqual(self.session.events, [
            ("edit", "v1", {"prompt": "A clear voice.", "reference_text": "My new script."})])
        self.assertEqual(self.player.played, [])

    def test_empty_edit_and_cancelled_selection_do_not_write_changes(self):
        self.ready()
        before = deepcopy(self.session.data)
        self.run_ui("e", "", "E1", "", "", "", "", "q")
        self.assertEqual(self.session.events, [])
        self.assertEqual(self.session.data, before)

    def test_d_shares_target_without_regenerating_then_source_plays_target_sample(self):
        self.ready()
        target = deepcopy(self.session.row("vn")["selected"])
        self.run_ui("D 1 2", "1", "q")
        self.assertEqual(self.session.events, [("share", "v1", "vn")])
        self.assertEqual(self.session.row("v1")["selected"], target)
        self.assertEqual(self.player.played, [target["reference_audio"]])
        self.assertTrue(any("now shares narrator" in line for line in self.output))
        self.assertIn("shares narrator", "\n".join(self.output))

    def test_d_prompts_for_missing_target_and_defaults_source_to_last_played(self):
        self.ready()
        self.run_ui("1", "D", "2", "q")
        self.assertEqual(self.session.events, [("share", "v1", "vn")])
        self.assertTrue(any("Target number" in prompt for prompt in self.prompts))

    def test_d_can_prompt_for_both_numbers_or_cancel_without_mutation(self):
        self.ready()
        self.run_ui("D", "", "D 1", "", "D", "1", "2", "q")
        self.assertEqual(self.session.events, [("share", "v1", "vn")])

    def test_invalid_duplicate_choices_and_backend_failure_keep_menu_usable(self):
        self.ready()
        before = deepcopy(self.session.data)
        with patch.object(self.session, "share_voice", side_effect=ValueError("Cannot share that voice")) as share:
            self.run_ui("D 0 2", "D 1 99", "D 1 1", "D 1 2 3", "D 1 2", "1", "q")
        share.assert_called_once_with("v1", "vn")
        self.assertEqual(self.session.data, before)
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])
        self.assertTrue(any("Cannot share that voice" in line for line in self.output))

    def test_d_reports_other_linked_roles_redirected_by_backend(self):
        self.session = SharedSessionDouble()
        with patch.object(self.session, "share_voice", return_value={
                "affected_voice_ids": ["v1", "vn"]}) as share:
            self.run_ui("D 2 3", "q")
        share.assert_called_once_with("v1", "v2")
        self.assertIn("Also updated linked roles: Mara (narration).", self.output)

    def test_e_explains_shared_description_and_character_specific_traits_before_editing(self):
        self.session = SharedSessionDouble()
        self.run_ui("E 1", "", "", "", "", "q")
        notice = next(line for line in self.output if "Description and script edits affect the shared voice" in line)
        self.assertIn("used by Mara", notice)
        self.assertIn("Vocal traits apply only to this character", notice)
        self.assertLess(self.output.index(notice), self.output.index("Voice prompt: A gentle voice."))
        self.assertEqual(self.session.events, [])

    def test_g_on_canonical_voice_warns_that_existing_aliases_regenerate_together(self):
        self.session = SharedSessionDouble()
        self.run_ui("G 2", "", "", "", "q")
        self.assertTrue(any("Regeneration updates every linked role" in line for line in self.output))
        self.assertEqual([event for event in self.session.events if event[0] == "regenerate"],
                         [("regenerate", "v1")])

    def test_number_plays_immediately_then_returns_to_menu_without_extra_steps(self):
        self.ready()
        self.run_ui("1", "2", "Q")
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav", "/fixtures/vn-1.wav"])
        self.assertEqual(len(self.prompts), 3)
        self.assertFalse(self.player.playing)
        self.assertTrue(all(row["selected"] is not None for row in self.session.data))
        menus = [line for line in self.output if "Voice casting" in line]
        self.assertGreaterEqual(len(menus), 3)
        self.assertNotIn("[a]", "\n".join(self.output).lower())
        self.assertNotIn("needs acceptance", "\n".join(self.output).lower())

    def test_generate_edits_both_fields_once_and_automatically_selects_and_plays(self):
        self.ready()
        self.run_ui("G1", "A warm, older voice.", "The river is quiet.", "", "", "q")
        row = self.session.row("v1")
        self.assertEqual(len(row["candidates"]), 2)
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])
        self.assertEqual(row["candidates"][0]["reference_text"], "Hello there.")
        self.assertEqual(row["candidates"][0]["creation"]["requested_description"], "A gentle voice.")
        self.assertEqual(row["selected"]["reference_text"], "The river is quiet.")
        self.assertEqual(row["selected"]["creation"]["requested_description"], "A warm, older voice.")
        self.assertEqual(row["selected"]["candidate_id"], "v1-take-2")
        self.assertEqual([event for event in self.session.events if event[0] == "edit"], [
            ("edit", "v1", {"prompt": "A warm, older voice.", "reference_text": "The river is quiet."}),
        ])
        self.assertEqual([event for event in self.session.events if event[0] == "regenerate"],
                         [("regenerate", "v1")])
        self.assertEqual(len(self.prompts), 6)
        self.assertFalse(self.player.playing)

    def test_plain_g_asks_for_character_and_blank_edits_keep_current_text(self):
        self.ready()
        self.run_ui("g", "2", "", "", "", "", "q")
        row = self.session.row("vn")
        self.assertEqual(row["selected"]["candidate_id"], "vn-take-2")
        self.assertEqual(row["selected"]["reference_text"], "Hello there.")
        self.assertEqual(self.player.played, ["/fixtures/vn-2.wav"])
        self.assertFalse(any(event[0] == "edit" for event in self.session.events))
        self.assertEqual(len(self.prompts), 7)

    def test_plain_g_defaults_to_last_played_character(self):
        self.ready()
        self.run_ui("2", "G", "", "", "", "", "q")
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav", "/fixtures/vn-2.wav"])
        self.assertEqual([event for event in self.session.events if event[0] == "regenerate"],
                         [("regenerate", "vn")])
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")
        self.assertEqual(len(self.prompts), 7)

    def test_g_with_spaced_number_edits_only_provided_field(self):
        self.ready()
        self.run_ui("G 1", "", "A new sample.", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "edit"], [
            ("edit", "v1", {"reference_text": "A new sample."}),
        ])
        self.assertEqual(self.session.row("v1")["selected"]["creation"]["requested_description"],
                         "A gentle voice.")
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])

    def test_gg_selects_gemini_inside_menu_and_edits_selects_and_plays(self):
        self.ready()
        original_config = deepcopy(self.session.config)
        self.run_ui("GG 1", "A bright voice.", "A different sample.", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "gemini")])
        self.assertEqual(self.session.row("v1")["selected"]["reference_text"], "A different sample.")
        self.assertEqual(self.session.row("v1")["selected"]["creation"]["requested_description"],
                         "A bright voice.")
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])
        self.assertEqual(self.session.config, original_config)
        self.assertEqual(len(self.prompts), 6)
        self.assertTrue(any("GG [number]" in line and "Gemini" in line for line in self.output))

    def test_cancel_at_each_edit_field_discards_staged_changes_without_regeneration(self):
        for command in ("E 2", "G 2", "GG 2", "G11 2"):
            for field in range(3):
                for cancel in ("b", "/cancel", KeyboardInterrupt()):
                    with self.subTest(command=command, field=field, cancel=cancel):
                        self.session = SessionDouble()
                        self.ready()
                        before = deepcopy(self.session.data)
                        self.run_ui(command, *(["Unsaved edit"] * field), cancel, "q")
                        self.assertEqual(self.session.data, before)
                        self.assertEqual(self.session.events, [])

    def test_cancel_wrong_gemini_voice_then_regenerate_correct_voice(self):
        self.ready()
        wrong = deepcopy(self.session.row("vn"))
        self.run_ui("GG 2", "Unsaved wrong prompt", "/cancel", "GG 1", "", "", "", "q")
        self.assertEqual(self.session.row("vn"), wrong)
        self.assertEqual([event for event in self.session.events if event[0] == "regenerate"],
                         [("regenerate", "v1")])
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])

    def test_compact_gg_then_g_choose_gemini_then_local(self):
        self.ready()
        self.run_ui("gg1", "", "", "", "", "G 1", "", "", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "gemini"), ("designer", "local")])
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav", "/fixtures/v1-3.wav"])

    def test_g11_edits_generates_and_plays_without_changing_default(self):
        self.ready()
        original_config = deepcopy(self.session.config)
        self.run_ui("G11 1", "A warm, clear voice.", "A different sample.", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "elevenlabs")])
        self.assertEqual(self.session.row("v1")["selected"]["reference_text"], "A different sample.")
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])
        self.assertEqual(self.session.config, original_config)
        self.assertTrue(any("G11 [number]" in line and "ElevenLabs" in line for line in self.output))

    def test_plain_g11_uses_last_voice_and_does_not_parse_as_local_voice_eleven(self):
        self.ready()
        self.run_ui("2", "G11", "", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "elevenlabs")])
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav", "/fixtures/vn-2.wav"])

    def test_g11_without_last_voice_asks_for_number(self):
        self.ready()
        self.run_ui("g11", "2", "", "", "", "q")
        self.assertEqual(self.player.played, ["/fixtures/vn-2.wav"])
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "elevenlabs")])

    def test_compact_g11_and_existing_g_commands_choose_each_provider(self):
        self.ready()
        self.run_ui("g111", "", "", "", "", "gg1", "", "", "", "", "g1", "", "", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "elevenlabs"), ("designer", "gemini"), ("designer", "local")])

    def test_each_local_designer_has_its_own_command(self):
        self.ready()
        edits = ("", "", "", "")
        self.run_ui("gq1", *edits, "GF 1", *edits, "gm1", *edits, "GZ 1", *edits, "q")
        self.assertEqual([event[1] for event in self.session.events if event[0] == "designer"],
                         ["qwen3", "fireredtts3", "moss", "zonos3"])
        self.assertTrue(any("GQ [number]: with Qwen3-TTS" in line for line in self.output))

    def test_local_voice_eleven_uses_space_and_invalid_g11_number_never_generates(self):
        self.ready()
        for number in range(3, 12):
            row = deepcopy(self.session.data[0])
            row["voice_id"] = f"v{number}"
            self.session.data.append(row)
        self.run_ui("G11 0", "G11 99", "G 11", "", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "local")])
        self.assertEqual([event for event in self.session.events if event[0] == "regenerate"],
                         [("regenerate", "v11")])

    def test_failed_g11_preserves_existing_voice(self):
        self.ready()
        self.session.generation_error = RuntimeError("ElevenLabs API request failed")
        self.run_ui("G11 1", "", "", "", "", "1", "q")
        self.assertTrue(any("ElevenLabs API request failed" in line for line in self.output))
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])

    def test_plain_gg_defaults_to_last_played_character(self):
        self.ready()
        self.run_ui("2", "GG", "", "", "", "", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "designer"],
                         [("designer", "gemini")])
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav", "/fixtures/vn-2.wav"])
        self.assertEqual(len(self.prompts), 7)

    def test_invalid_gg_numbers_do_not_edit_or_generate(self):
        self.ready()
        self.run_ui("GG 0", "GG 99", "GGG 1", "1", "q")
        self.assertFalse(any(event[0] in {"edit", "regenerate", "designer"}
                             for event in self.session.events))
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])

    def test_failed_gg_keeps_existing_voice_and_returns_to_menu(self):
        self.ready()
        self.session.generation_error = RuntimeError("Gemini API request failed")
        self.run_ui("GG 1", "", "", "", "", "1", "q")
        self.assertTrue(any("Gemini API request failed" in line for line in self.output))
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])

    def test_shared_role_plays_immediately_and_g_updates_only_its_character(self):
        self.session = SharedSessionDouble()
        unrelated = deepcopy(self.session.row("v2"))
        self.run_ui("1", "G", "A clear voice.", "", "", "", "q")
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav", "/fixtures/v1-2.wav"])
        self.assertEqual([event for event in self.session.events if event[0] == "regenerate"],
                         [("regenerate", "vn")])
        rows = {row["voice_id"]: row for row in self.session.rows()}
        self.assertEqual(rows["vn"]["selected"], rows["v1"]["selected"])
        self.assertEqual(rows["v1"]["selected"]["candidate_id"], "v1-take-2")
        self.assertEqual(rows["vn"]["prompt"], "A clear voice.")
        self.assertEqual(self.session.row("v2"), unrelated)
        self.assertIn("shares Mara", "\n".join(self.output))
        self.assertTrue(any("Regeneration updates every linked role" in line
                            for line in self.output))
        self.assertEqual(len(self.prompts), 7)
        self.assertFalse(any("accept" in prompt.lower() or "confirm" in prompt.lower()
                             for prompt in self.prompts))

    def test_plain_g_without_last_character_can_cancel_with_blank(self):
        self.ready()
        self.run_ui("g", "", "1", "q")
        self.assertFalse(any(event[0] == "regenerate" for event in self.session.events))
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])
        self.assertEqual(len(self.prompts), 4)

    def test_failed_regeneration_preserves_current_voice_and_menu_remains_available(self):
        self.ready()
        self.session.generation_error = RuntimeError("The transcript did not match.")
        self.run_ui("G1", "", "", "", "", "1", "q")
        self.assertTrue(any("The transcript did not match." in line for line in self.output))
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])
        self.assertFalse(self.player.playing)

    def test_invalid_character_numbers_and_commands_leave_menu_usable(self):
        self.ready()
        self.run_ui("0", "99", "G 99", "unknown", "1", "q")
        self.assertEqual(self.player.played, ["/fixtures/v1-1.wav"])
        self.assertFalse(any(event[0] == "regenerate" for event in self.session.events))
        self.assertTrue(any("voice number from the menu" in line.lower()
                            for line in self.output))
        self.assertEqual(len(self.prompts), 6)

    def test_eof_stops_playback_and_keeps_generated_selected_voice(self):
        self.ready()
        self.run_ui("1")
        self.assertFalse(self.player.playing)
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")
        self.assertTrue(any("Casting closed" in line for line in self.output))

    def test_interrupt_stops_playback_and_keeps_current_voice(self):
        self.ready()

        def interrupted(player, path):
            player.start(path)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_ui("1", playback_fn=interrupted)
        self.assertFalse(self.player.playing)
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")

    def test_failed_playback_returns_to_menu_and_can_play_another_voice(self):
        self.ready()
        def failing_once(player, path):
            if path.endswith("v1-1.wav"):
                raise ValueError("Audio playback failed")
            self.playback(player, path)

        self.run_ui("1", "2", "q", playback_fn=failing_once)
        self.assertTrue(any("Audio playback failed" in line for line in self.output))
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav"])

    def test_n_saves_your_notes_and_revises_the_description_to_follow_them_only_on_yes(self):
        from epub_tts_narrator.renderer.description_revision_prompts import FOLLOW_NOTES
        saved, asked = [], []
        self.session.save_notes = lambda voice_id, record: saved.append((voice_id, record))

        class Requests:
            def run(self, system, payload, validate):
                asked.append(payload)
                return validate({"d": [["v1", "A cold, hollow female voice."]]})

        answers = iter(["N1", "Zandramas, the Child of Dark", "female", "Mallorea", "Revealed later.", "y", "y",
                        "q"])
        run_casting(self.session, self.player, input_fn=lambda prompt: next(answers), output=self.output.append,
                    playback_fn=self.playback, requests_factory=Requests)
        self.assertEqual(saved, [("v1", {"names": ["Zandramas", "the Child of Dark"], "gender": "female",
                                         "origin": "Mallorea", "notes": "Revealed later."})])
        self.assertEqual(asked[0]["instructions"], FOLLOW_NOTES)
        self.assertEqual(asked[0]["voices"][0][-1][0], ["Zandramas", "the Child of Dark"])
        self.assertIn(("edit", "v1", {"prompt": "A cold, hollow female voice."}), self.session.events)
        # B at a field leaves the notes as they were.
        saved.clear()
        self.run_ui("N1", "B", "q")
        self.assertEqual(saved, [])

    def test_w_opens_pronounce_for_a_name_on_this_terminal(self):
        self.ready()
        self.session.data[0]["pronunciations"] = {"Mara": "engine default", "Quill": "K W IH1 L"}
        self.session.bundle = {"directory": "/books/one"}
        ran = []
        answers = iter(["W1", "2", "W1", "Zandramas", "q"])
        run_casting(self.session, self.player, input_fn=lambda prompt: next(answers), output=self.output.append,
                    playback_fn=self.playback, run_external=lambda argv: ran.append(argv) or 0)
        self.assertEqual([argv[4:6] for argv in ran], [["/books/one", "Quill"], ["/books/one", "Zandramas"]])
        self.assertTrue(all(argv[-1] == "--plain" and "--voice-id" in argv for argv in ran))
        self.assertTrue(any("Quill — K W IH1 L" in line for line in self.output))

    def test_metadata_cannot_write_terminal_escape_sequences(self):
        self.session.row("v1")["characters"] = ["Mara\x1b[2J"]
        self.run_ui("q")
        self.assertNotIn("\x1b", "\n".join(self.output))

    def test_startup_generates_nothing_and_says_how_to(self):
        def first_input(prompt):
            self.assertFalse(any(event[0] in {"generate", "ensure_ready", "regenerate"}
                                 for event in self.session.events))
            return "q"

        run_casting(self.session, self.player, input_fn=first_input, output=self.output.append,
                    playback_fn=self.playback)
        self.assertTrue(any("Nothing is generated until you ask" in line for line in self.output))
        self.assertTrue(all(row["selected"] is None for row in self.session.data))

    def test_b_generates_every_voice_without_an_accepted_take_after_confirming(self):
        self.run_ui("B", "U", "n", "q")
        self.assertFalse(any(event[0] == "generate" for event in self.session.events))
        self.run_ui("B", "U", "y", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "generate"],
                         [("generate", "v1"), ("generate", "vn")])
        self.assertTrue(all(row["selected"] is not None for row in self.session.data))

    def test_b_generates_the_numbered_voices_with_the_chosen_designer(self):
        self.ready()
        self.run_ui("B", "2", "g", "y", "q")
        self.assertEqual([event for event in self.session.events if event[0] in {"designer", "regenerate"}],
                         [("designer", "gemini"), ("regenerate", "vn")])
        self.assertTrue(any("replaced by the new one" in line for line in self.output))

    def test_b_waits_until_the_voices_accents_are_decided(self):
        self.session.bundle = {"directory": "/book", "cast": {}, "source": {}}
        with patch("epub_tts_narrator.renderer.accent_readiness.undecided", return_value=["v1"]):
            self.run_ui("B", "M", "q")
        self.assertFalse(any(event[0] in {"generate", "regenerate"} for event in self.session.events))
        self.assertTrue(any("Decide accents first" in line and "Use A" in line for line in self.output))

    def test_external_verification_outage_stops_preparing_more_voices_but_keeps_menu(self):
        from epub_tts_narrator.renderer.workflow import VerificationUnavailable
        self.session.generation_error = VerificationUnavailable("JEV confirmation unavailable; saved audio retained.")
        self.run_ui("B", "U", "y", "q")
        self.assertEqual([event for event in self.session.events if event[0] == "generate"],
                         [("generate", "v1")])
        self.assertTrue(any("Voice preparation paused" in line for line in self.output))
        self.assertTrue(any("Voice casting" in line for line in self.output))
        self.assertIsNone(self.session.row("vn")["selected"])

    def test_b_reuses_active_voices_and_selects_saved_pending_sample_without_generation(self):
        self.session.generate("v1")
        self.session.accept("v1", "v1-take-1")
        self.session.generate("vn")
        self.session.events.clear()
        with patch.object(self.session, "generate", side_effect=AssertionError("Loaded model")):
            self.run_ui("B", "U", "y", "q")
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-1")
        self.assertEqual(self.session.row("vn")["selected"]["candidate_id"], "vn-take-1")
        self.assertFalse(any(event[0] == "generate" for event in self.session.events))

    def test_all_twenty_six_pending_samples_become_active_with_b(self):
        template = self.session.data[0]
        self.session.data = [dict(deepcopy(template), voice_id=f"voice-{index}",
                                  characters=[f"Character {index}"])
                             for index in range(26)]
        for row in self.session.data:
            self.session.generate(row["voice_id"])
        self.session.events.clear()
        with patch.object(self.session, "generate", side_effect=AssertionError("Loaded model")):
            self.run_ui("B", "U", "y", "q")
        self.assertEqual(sum(row["selected"] is not None for row in self.session.data), 26)
        self.assertEqual(sum(event[0] == "accept" for event in self.session.events), 26)

    def test_repeated_launch_preserves_active_voices_without_regeneration(self):
        self.run_ui("q")
        initial = deepcopy(self.session.data)
        self.session.events.clear()
        self.run_ui("q")
        self.assertEqual(self.session.data, initial)
        self.assertFalse(any(event[0] in {"generate", "accept", "regenerate"}
                             for event in self.session.events))

    def test_failed_bulk_voice_does_not_prevent_playback_or_regeneration(self):
        self.session.generation_error = RuntimeError("The transcript did not match.")
        self.run_ui("B", "U", "y", "2", "G1", "", "", "", "q")
        self.assertTrue(any("The transcript did not match." in line for line in self.output))
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav", "/fixtures/v1-1.wav"])
        self.assertTrue(all(row["selected"] is not None for row in self.session.data))

    def test_number_for_voice_with_no_sample_does_not_start_playback(self):
        self.session.generation_error = RuntimeError("The transcript did not match.")
        self.run_ui("B", "U", "y", "1", "2", "q")
        self.assertEqual(self.player.played, ["/fixtures/vn-1.wav"])
        self.assertIsNone(self.session.row("v1")["selected"])
        self.assertTrue(any("sample" in line.lower() and "G" in line for line in self.output))


    def test_failed_bulk_voice_stays_failed_on_menu_restart_without_adopting_old_sample(self):
        self.ready()
        self.session.begin_regeneration(["v1"])
        self.session.generation_error = RuntimeError("Voice prompt was blocked by safety policies.")
        with self.assertRaises(RuntimeError):
            self.session.regenerate("v1")
        self.session.events.clear()
        self.run_ui("1", "q")
        menu = "\n".join(self.output)
        self.assertIn("1/2 ready", menu)
        self.assertIn("FAILED", menu)
        self.assertIn("Voice prompt was blocked by safety policies.", menu)
        self.assertEqual(self.player.played, [])
        self.assertIsNone(self.session.row("v1")["selected"])
        self.assertFalse(any(event[0] in {"generate", "ensure_ready", "accept"}
                             for event in self.session.events))

    def test_pending_bulk_voice_is_visible_without_automatic_retry(self):
        self.ready()
        self.session.begin_regeneration(["v1"])
        self.session.events.clear()
        self.run_ui("q")
        self.assertTrue(any("Mara" in line and "regenerat" in line.lower() for line in self.output))
        self.assertFalse(any(event[0] in {"generate", "ensure_ready", "accept"}
                             for event in self.session.events))
        self.assertIsNone(self.session.row("v1")["selected"])

    def test_gg_repairs_failed_bulk_voice_and_clears_failed_menu_status(self):
        self.ready()
        self.session.begin_regeneration(["v1"])
        self.session.generation_error = RuntimeError("A bad previous voice.")
        with self.assertRaises(RuntimeError):
            self.session.regenerate("v1")
        self.session.events.clear()
        self.run_ui("GG 1", "A better voice.", "", "", "q")
        self.assertEqual(self.session.row("v1")["selected"]["candidate_id"], "v1-take-2")
        self.assertIsNone(self.session.row("v1").get("regeneration"))
        self.assertEqual(self.player.played, ["/fixtures/v1-2.wav"])
        self.assertIn(("designer", "gemini"), self.session.events)
        final_menu = "\n".join(self.output).rsplit("Voice casting", 1)[-1]
        self.assertIn("2/2 ready", final_menu)
        self.assertNotIn("FAILED", final_menu)


class CastingCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config_path = self.root / "renderer.toml"
        self.base_config = (
            '[engine]\ncheckpoint="./tts-model"\n'
            '[verification]\nmodel="./asr-model"\n'
            '[voices]\nseries_id="test-series"\n'
        )
        self.config_path.write_text(self.base_config)
        self.bundle = self.root / "bundle"
        export_bundle(prepare_document(valid_document()), self.bundle)

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(["cast", str(self.bundle), "--config", str(self.config_path), *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def publish_fixture(self):
        # Playback is mocked; the bytes are only an immutable asset-store fixture.
        sample = self.root / "fixture.wav"
        sample.write_bytes(b"test-only voice asset")
        store = VoiceStore(self.root / "voices", "test-series")
        lock = store.lock()
        try:
            return store.publish("v1", valid_document()["cast"]["voices"][1], sample,
                                 "Hello there.", {"engine": "fixture", "model": "fixture"},
                                 {"passed": True}, {"description_applied": False})
        finally:
            lock.rmdir()

    def test_a_voice_without_lines_in_the_book_is_refused_by_name(self):
        document = valid_document()
        cast = document["cast"]
        cast["characters"].append({"id": "c-named", "name": "Orrin", "aliases": [], "description": "Only named.",
                                   "evidence": [{"block_id": "b1", "quote": "Mara"}], "voice_id": "v-named"})
        cast["roles"].append({"id": "r-named", "kind": "dialogue", "character_id": "c-named", "voice_id": "v-named",
                              "description": "Orrin's lines."})
        cast["voices"].append({"id": "v-named", "description": "A dry tenor.", "traits": []})
        self.bundle = self.root / "named-only-bundle"
        export_bundle(prepare_document(document), self.bundle)
        with patch("epub_tts_narrator.renderer.casting.CastingSession") as session:
            code, output, error = self.run_cli("--action", "generate", "--voice-id", "v-named")
        self.assertEqual(code, 2)  # the renderer CLI reports a ValueError this way
        self.assertIn("has no lines in this book", error + output)
        session.assert_not_called()

    def test_list_never_initializes_tts_or_verifier_and_creates_no_store(self):
        with patch("epub_tts_narrator.renderer.engines.create_engine") as engine, \
                patch("epub_tts_narrator.renderer.verification.create_verifier") as verifier:
            code, output, error = self.run_cli("--action", "list")
        self.assertEqual(code, 0, error)
        self.assertEqual({row["voice_id"] for row in json.loads(output)}, {"vn", "v1"})
        engine.assert_not_called()
        verifier.assert_not_called()
        self.assertFalse((self.root / "voices").exists())

    def test_play_existing_asset_never_initializes_models(self):
        saved = self.publish_fixture()
        with patch("epub_tts_narrator.renderer.engines.create_engine") as engine, \
                patch("epub_tts_narrator.renderer.verification.create_verifier") as verifier, \
                patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player:
            code, output, error = self.run_cli("--action", "play", "--voice-id", "v1")
        self.assertEqual(code, 0, error)
        engine.assert_not_called()
        verifier.assert_not_called()
        player.return_value.start.assert_called_once_with(saved["reference_audio"])
        player.return_value.wait.assert_called_once_with()
        player.return_value.stop.assert_called_once_with()
        self.assertIn("legacy", output)

    def test_generate_action_immediately_selects_replacement_without_accept_step(self):
        session = SessionDouble()
        session.ensure_ready("v1")
        session.events.clear()
        session.close = Mock()
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session):
            code, output, error = self.run_cli("--action", "generate", "--voice-id", "v1")
        self.assertEqual(code, 0, error)
        self.assertEqual(session.row("v1")["selected"]["candidate_id"], "v1-take-2")
        self.assertEqual([event for event in session.events if event[0] == "regenerate"],
                         [("regenerate", "v1")])
        self.assertNotIn("accept it", output)
        session.close.assert_called_once_with()

    def test_trait_only_cli_edit_saves_or_clears_without_initializing_models(self):
        for value in ("Light Italian accent; steady cadence.", ""):
            with self.subTest(value=value):
                session = SessionDouble()
                session.close = Mock()
                with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session), \
                        patch("epub_tts_narrator.audition_scripts.ensure_bundle_scripts") as scripts:
                    code, output, error = self.run_cli(
                        "--action", "edit", "--voice-id", "v1", "--speech-traits", value)
                self.assertEqual(code, 0, error)
                self.assertEqual(session.events, [("edit", "v1", {"speech_traits": value})])
                scripts.assert_not_called()
                self.assertIn("Vocal traits and accent cues apply to the next render", output)
                session.close.assert_called_once_with()

    def test_generate_cli_applies_traits_before_regeneration(self):
        session = SessionDouble()
        session.close = Mock()
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session):
            code, _, error = self.run_cli(
                "--action", "generate", "--voice-id", "v1", "--speech-traits", "Deliberate cadence.")
        self.assertEqual(code, 0, error)
        self.assertEqual(session.events[0], ("edit", "v1", {"speech_traits": "Deliberate cadence."}))
        self.assertEqual(session.events[1], ("regenerate", "v1"))

    def test_generate_missing_action_activates_pending_and_new_samples(self):
        session = SessionDouble()
        session.generate("v1")
        session.events.clear()
        session.close = Mock()
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session):
            code, output, error = self.run_cli("--action", "generate-missing")
        self.assertEqual(code, 0, error)
        self.assertTrue(all(row["selected"] is not None for row in session.data))
        self.assertEqual([event for event in session.events if event[0] == "generate"],
                         [("generate", "vn")])
        self.assertNotIn("awaiting acceptance", output)
        session.close.assert_called_once_with()

    def test_regenerate_all_replaces_each_canonical_voice_once_and_selects_it(self):
        session = SharedSessionDouble()
        originals = {voice_id: deepcopy(session.row(voice_id)["selected"])
                     for voice_id in ("v1", "v2")}
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session), \
                patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player:
            code, output, error = self.run_cli("--action", "regenerate-all")
        self.assertEqual(code, 0, error)
        self.assertEqual([event for event in session.events if event[0] == "regenerate"],
                         [("regenerate", "vn"), ("regenerate", "v2")])
        # The alias appears before its canonical row. The separate character
        # has the same display name, but must still get its own new reference.
        rows = {row["voice_id"]: row for row in session.rows()}
        self.assertEqual(rows["vn"]["selected"], rows["v1"]["selected"])
        self.assertEqual(rows["v1"]["selected"]["candidate_id"], "v1-take-2")
        self.assertEqual(rows["v2"]["selected"]["candidate_id"], "v2-take-2")
        for voice_id in ("v1", "v2"):
            self.assertEqual(rows[voice_id]["candidates"][0]["reference_audio"],
                             originals[voice_id]["reference_audio"])
        self.assertIn("Regenerated 2 shared character voices.", output)
        self.assertIn("WARNING: regenerate-all", error)
        self.assertIn("This run targets 2 distinct voices.", error)
        # Group only canonical IDs: the different Mara must never be presented
        # as a linked role, even though its display name matches exactly.
        self.assertEqual([line for line in error.splitlines() if line.startswith("  ")],
                         ["  Mara (narration); Mara"])
        self.assertNotIn("WARNING:", output)
        self.assertNotIn("accept", output.lower())
        player.return_value.start.assert_not_called()
        player.return_value.stop.assert_called_once_with()
        session.close.assert_called_once_with()

    def test_regenerate_all_flushes_scope_warning_before_first_generation_without_prompt(self):
        class FlushTrackingStream(io.StringIO):
            def __init__(self):
                super().__init__()
                self.flushed = []

            def flush(self):
                self.flushed.append(self.getvalue())
                super().flush()

        session = SharedSessionDouble()
        regenerate = session.regenerate
        stdout, stderr = io.StringIO(), FlushTrackingStream()

        def check_warning_then_regenerate(voice_id):
            if not any(event[0] == "regenerate" for event in session.events):
                self.assertTrue(all(row["selected"] is None for row in session.rows()))
                self.assertEqual([event for event in session.events if event[0] == "begin_regeneration"],
                                 [("begin_regeneration", ["v1", "v2"])])
            self.assertEqual(len(stderr.flushed), 1)
            warning = stderr.flushed[0]
            self.assertIn("shared series voice library", warning)
            self.assertIn("Future renders of every book or role sharing these voice IDs", warning)
            self.assertIn("Previous samples remain as history only", warning)
            self.assertIn("existing audiobook audio is not rewritten", warning)
            self.assertIn("  Mara (narration); Mara", warning)
            return regenerate(voice_id)

        session.regenerate = check_warning_then_regenerate
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session), \
                patch("builtins.input") as user_input, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(["cast", str(self.bundle), "--config", str(self.config_path),
                         "--action", "regenerate-all"])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(len([event for event in session.events if event[0] == "regenerate"]), 2)
        user_input.assert_not_called()

    def test_regenerate_all_warns_about_series_scope_without_local_aliases(self):
        session = SessionDouble()
        session.close = Mock()
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session):
            code, output, error = self.run_cli("--action", "regenerate-all")
        self.assertEqual(code, 0, error)
        self.assertIn("WARNING: regenerate-all", error)
        self.assertIn("shared series voice library", error)
        self.assertIn("Sharing may extend beyond this bundle.", error)
        self.assertNotIn("Linked roles in this book", error)
        self.assertNotIn("WARNING:", output)
        self.assertEqual([event for event in session.events if event[0] == "regenerate"],
                         [("regenerate", "v1"), ("regenerate", "vn")])

    def test_regenerate_all_continues_after_failure_leaving_failed_voice_unselected(self):
        session = SharedSessionDouble()
        original = deepcopy(session.row("v1"))
        session.generation_error = RuntimeError("Transcript mismatch.\x1b[2J")
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session), \
                patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player:
            code, output, error = self.run_cli("--action", "regenerate-all")
        self.assertEqual(code, 2)
        self.assertIn("1 voices failed regeneration", error)
        self.assertIn("no active voice", error.lower())
        self.assertIsNone(session.row("v1")["selected"])
        self.assertEqual(session.row("v1")["regeneration"]["state"], "failed")
        self.assertIn("Transcript mismatch", session.row("v1")["regeneration"]["error"])
        self.assertEqual(session.row("v1")["candidates"][0]["reference_audio"],
                         original["selected"]["reference_audio"])
        self.assertEqual(session.row("v2")["selected"]["candidate_id"], "v2-take-2")
        self.assertEqual([event for event in session.events if event[0] == "regenerate"],
                         [("regenerate", "vn"), ("regenerate", "v2")])
        self.assertIn("Could not regenerate Mara (narration)", output)
        self.assertNotIn("\x1b", output)
        self.assertNotIn("Regenerated 2", output)
        player.return_value.stop.assert_called_once_with()
        session.close.assert_called_once_with()

    def test_default_play_does_not_use_old_candidate_after_failed_bulk_recast(self):
        session = SharedSessionDouble()
        session.begin_regeneration(["v1"])
        session.generation_error = RuntimeError("Replacement was rejected")
        with self.assertRaises(RuntimeError):
            session.regenerate("v1")
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session), \
                patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player:
            code, _, error = self.run_cli("--action", "play", "--voice-id", "vn")
        self.assertEqual(code, 2)
        self.assertIn("regenerat", error.lower())
        player.return_value.start.assert_not_called()
        session.close.assert_called_once_with()

    def test_regenerate_all_interrupt_stops_batch_and_closes_resources(self):
        session = SharedSessionDouble()
        session.generation_error = KeyboardInterrupt()
        with patch("epub_tts_narrator.renderer.casting.CastingSession", return_value=session), \
                patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player:
            code, _, _ = self.run_cli("--action", "regenerate-all")
        self.assertEqual(code, 130)
        for row in session.rows():
            self.assertIsNone(row["selected"])
            self.assertIn(row["regeneration"]["state"], {"pending", "failed"})
        self.assertEqual([event for event in session.events if event[0] == "regenerate"],
                         [("regenerate", "vn")])
        player.return_value.stop.assert_called_once_with()
        session.close.assert_called_once_with()

    def test_invalid_action_arguments_fail_before_session_or_model(self):
        cases = [
            (["--action", "generate"], "--voice-id"),
            (["--action", "play"], "--voice-id"),
            (["--action", "accept", "--voice-id", "v1"], "--candidate-id"),
            (["--action", "list", "--candidate-id", "abc"], "--candidate-id"),
            (["--action", "edit", "--voice-id", "v1"], "--prompt-file"),
            (["--action", "list", "--prompt-file", "missing.txt"], "--prompt-file"),
            (["--action", "interactive", "--voice-id", "v1"], "--voice-id"),
            (["--action", "generate-missing", "--voice-id", "v1"], "--voice-id"),
            (["--action", "regenerate-all", "--voice-id", "v1"], "--voice-id"),
            (["--action", "regenerate-all", "--candidate-id", "abc"], "--candidate-id"),
            (["--action", "regenerate-all", "--prompt-file", "missing.txt"], "--prompt-file"),
            (["--action", "list", "--speech-traits", "A light accent."], "--speech-traits"),
            (["--action", "interactive", "--speech-traits", ""], "--speech-traits"),
        ]
        for args, message in cases:
            with self.subTest(args=args), patch("epub_tts_narrator.renderer.casting.CastingSession") as session, \
                    patch("epub_tts_narrator.audition_scripts.ensure_bundle_scripts",
                          side_effect=AssertionError("Invalid arguments must not prepare audition scripts")):
                code, _, error = self.run_cli(*args)
                self.assertEqual(code, 2)
                self.assertIn(message, error)
                session.assert_not_called()

    def test_unknown_voice_fails_without_loading_models(self):
        with patch("epub_tts_narrator.renderer.engines.create_engine") as engine, \
                patch("epub_tts_narrator.renderer.verification.create_verifier") as verifier:
            code, _, error = self.run_cli("--action", "play", "--voice-id", "unknown")
        self.assertEqual(code, 2)
        self.assertIn("Voice ID is not in the bundle cast", error)
        engine.assert_not_called()
        verifier.assert_not_called()

    def test_unknown_candidate_is_not_played(self):
        self.publish_fixture()
        with patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player:
            code, _, error = self.run_cli(
                "--action", "play", "--voice-id", "v1", "--candidate-id", "f" * 32,
            )
        self.assertEqual(code, 2)
        self.assertIn("No matching voice sample", error)
        player.return_value.start.assert_not_called()

    def test_player_config_rejects_shell_string_and_invalid_argv(self):
        for player in ('"afplay sample.wav"', "[]", '[""]', '["afplay", 5]',
                       '["afplay", ""]', '["afplay", "\\u0000"]'):
            with self.subTest(player=player):
                self.config_path.write_text(self.base_config + f"[casting]\nplayer={player}\n")
                with self.assertRaisesRegex(ValueError, "casting.player"):
                    load_config(self.config_path)

    def test_player_configuration_comes_only_from_file(self):
        self.config_path.write_text(
            self.base_config + '[casting]\nplayer=["custom-player", "--quiet"]\n')
        with patch.dict("os.environ", {"AUDIOBOOK_PLAYER": "wrong-player", "CASTING_PLAYER": "wrong-player"}):
            config = load_config(self.config_path)
        self.assertEqual(config["casting"]["player"], ["custom-player", "--quiet"])

    def test_cli_interrupt_closes_session_and_player(self):
        with patch("epub_tts_narrator.renderer.casting.CastingSession") as session, \
                patch("epub_tts_narrator.renderer.audition.AudioPlayer") as player, \
                patch("epub_tts_narrator.renderer.audition.run_casting", side_effect=KeyboardInterrupt):
            session.return_value.rows.return_value = []
            code, _, _ = self.run_cli()
        self.assertEqual(code, 130)
        player.return_value.stop.assert_called_once_with()
        session.return_value.close.assert_called_once_with()


class AudioPlayerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.sample = Path(self.temp.name) / "a $(touch unwanted); voice.wav"
        self.sample.write_bytes(b"fixture")

    def process(self, *, status=None):
        process = Mock()
        process.poll.return_value = status
        process.returncode = 0 if status is None else status
        process.wait.return_value = process.returncode
        return process

    def test_playback_passes_literal_argv_and_never_uses_a_shell(self):
        process = self.process()
        player = AudioPlayer(["afplay", "--rate", "1"])
        with patch("epub_tts_narrator.renderer.audition.shutil.which", return_value="/usr/bin/afplay"), \
                patch("epub_tts_narrator.renderer.audition.subprocess.Popen", return_value=process) as popen:
            player.start(self.sample)
        args, kwargs = popen.call_args
        self.assertEqual(args[0], ["/usr/bin/afplay", "--rate", "1", str(self.sample.resolve())])
        self.assertIs(kwargs["shell"], False)
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
        errors = kwargs["stderr"]
        player.stop()
        self.assertTrue(errors.closed)
        self.assertIsNone(player.process)

    def test_starting_new_playback_stops_old_process_first(self):
        first, second = self.process(), self.process()
        player = AudioPlayer(["afplay"])
        events = []
        first.terminate.side_effect = lambda: events.append("stop-first")

        def launch(*args, **kwargs):
            events.append("start")
            return first if len(events) == 1 else second

        with patch("epub_tts_narrator.renderer.audition.shutil.which", return_value="/usr/bin/afplay"), \
                patch("epub_tts_narrator.renderer.audition.subprocess.Popen", side_effect=launch):
            player.start(self.sample)
            player.start(self.sample)
        self.assertEqual(events, ["start", "stop-first", "start"])
        first.wait.assert_called_once_with(timeout=2)
        self.assertIs(player.process, second)
        player.stop()

    def test_unresponsive_process_is_killed_and_cleanup_is_idempotent(self):
        process = self.process()
        process.wait.side_effect = [subprocess.TimeoutExpired("afplay", 2), 0]
        player = AudioPlayer(["afplay"])
        with patch("epub_tts_narrator.renderer.audition.shutil.which", return_value="/usr/bin/afplay"), \
                patch("epub_tts_narrator.renderer.audition.subprocess.Popen", return_value=process):
            player.start(self.sample)
        errors = player.errors
        player.stop()
        player.stop()
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)
        self.assertTrue(errors.closed)
        self.assertIsNone(player.process)
        self.assertIsNone(player.errors)

    def test_missing_player_fails_with_configuration_help(self):
        player = AudioPlayer(["missing-player"])
        with patch("epub_tts_narrator.renderer.audition.shutil.which", return_value=None), \
                patch("epub_tts_narrator.renderer.audition.subprocess.Popen") as popen:
            with self.assertRaisesRegex(ValueError, "casting.player"):
                player.start(self.sample)
        popen.assert_not_called()
        self.assertIsNone(player.errors)

    def test_process_launch_error_closes_error_stream(self):
        errors = io.BytesIO()
        player = AudioPlayer(["afplay"])
        with patch("epub_tts_narrator.renderer.audition.shutil.which", return_value="/usr/bin/afplay"), \
                patch("epub_tts_narrator.renderer.audition.tempfile.TemporaryFile", return_value=errors), \
                patch("epub_tts_narrator.renderer.audition.subprocess.Popen", side_effect=OSError("launch failed")):
            with self.assertRaisesRegex(OSError, "launch failed"):
                player.start(self.sample)
        self.assertTrue(errors.closed)
        self.assertIsNone(player.process)
        self.assertIsNone(player.errors)

    def test_playback_failure_reports_sanitized_error_and_releases_process(self):
        process = self.process(status=3)
        player = AudioPlayer(["afplay"])
        with patch("epub_tts_narrator.renderer.audition.shutil.which", return_value="/usr/bin/afplay"), \
                patch("epub_tts_narrator.renderer.audition.subprocess.Popen", return_value=process):
            player.start(self.sample)
        errors = player.errors
        errors.write(b"bad audio \x1b[2J")
        with self.assertRaisesRegex(ValueError, "Audio playback failed") as raised:
            player.poll()
        self.assertNotIn("\x1b", str(raised.exception))
        self.assertTrue(errors.closed)
        self.assertIsNone(player.process)
        self.assertFalse(player.poll())
