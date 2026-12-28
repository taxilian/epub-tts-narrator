"""The cast's and the accent review's actions as flows (``cast_flows``, ``accent_flows``), stepped without a screen."""

import unittest
from unittest.mock import patch

from epub_tts_narrator import ui_flows
from epub_tts_narrator.renderer import accent_flows, cast_flows
from epub_tts_narrator.renderer.cast_tui_model import CastController
from cast_tui_fixtures import FakePlayer, FakeSession, take, voice_row


def target(voice_id=None, take=None, job=None):
    return {"voice_id": voice_id, "take": take, "job": job}


class CastFlowTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.controller = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()
        self.missing = {}  # local models that are not on this Mac, for ``changed``

    def begin(self, flow_id, **where):
        return ui_flows.begin(cast_flows.FLOWS[flow_id].flow, self.controller, target(**where))

    def test_every_flow_has_the_cast_screens_key(self):
        keys = {spec.id: spec.keys for spec in cast_flows.FLOWS.values()}
        self.assertEqual(keys["generate"], "g")
        self.assertEqual(keys["bulk"], "B,M")
        self.assertEqual(keys["merge"], "J")
        self.assertEqual(keys["follow_notes"], "", "asked after notes are saved, never by a key")

    def test_generate_asks_the_designer_then_queues_nothing_until_it_runs(self):
        flow, ask = self.begin("generate", voice_id="v-ben")
        self.assertIsInstance(ask, ui_flows.Choice)
        self.assertEqual(ask.title, "Generate a new voice for Ben")
        self.assertEqual([option.value for option in ask.choices],
                         ["gemini", "local", "elevenlabs", "qwen3", "fireredtts3", "moss", "zonos3"],
                         "the configured designer first")
        ending = flow.answer("local")
        self.assertIsInstance(ending, ui_flows.Run)
        self.assertEqual(self.session.calls, [])
        ending.work()
        self.controller.jobs.wait_idle(5)
        self.assertEqual(self.session.calls, [("regenerate", ("v-ben",), {"voice_designer": "local"})])

    def changed(self, **fields):
        """Generating the changed voice, with ``fields`` of its row set."""
        self.controller.row("v-ava-old").update(fields)
        patcher = patch.object(cast_flows, "not_installed", lambda name, settings: self.missing.get(name))
        patcher.start()
        self.addCleanup(patcher.stop)
        return self.begin("generate", voice_id="v-ava-old")

    def finish(self, ending):
        self.assertIsInstance(ending, ui_flows.Run)
        self.assertEqual(self.session.calls, [], "nothing is saved or made before it runs")
        ending.work()
        self.controller.jobs.wait_idle(5)
        return [(name, kwargs) for name, _, kwargs in self.session.calls]

    def test_a_changed_voice_is_offered_only_what_can_start_from_a_recording(self):
        _, ask = self.changed()
        self.assertEqual(ask.title, "Make Ava (older) from Ava with")
        self.assertEqual([(option.value, option.label) for option in ask.choices],
                         [("drama3", "Drama 3"), ("zonos3_mini", "ZONOS3-Mini"), ("zonos3_small", "ZONOS3-Small")])

    def test_drama_3_asks_for_its_direction_and_pitch_every_time(self):
        flow, _ = self.changed(pitch=-2, tuning={"engine": "zonos3_mini", "values": {"age": 2}})
        ask = flow.answer("drama3")
        self.assertEqual((ask.kind, ask.initial), ("text", "A calm voice for Ava (older)."))
        ask = flow.answer("much older, frail")
        self.assertEqual((ask.kind, ask.initial), ("text", "-2"), "asked again, starting from the last pitch")
        flow.answer("-4")
        self.assertEqual(self.finish(flow.answer(True)), [
            ("update_prompt", {"pitch": -4, "tuning": "", "prompt": "much older, frail"}),
            ("regenerate", {"voice_designer": "local"})])

    def test_mini_opens_its_dials_at_the_last_settings(self):
        last = {"engine": "zonos3_mini", "values": {"age": 2}}
        flow, ask = self.changed(tuning=last, last_tunings={"zonos3_mini": last})
        self.assertEqual(ask.choices[0].value, "zonos3_mini", "the way it was last made comes first")
        ask = flow.answer("zonos3_mini")
        self.assertEqual((ask.kind, ask.what), ("open", "tuning"))
        draft = ask.args["draft"]
        self.assertEqual((draft.value("age"), draft.base), (2, "Ava"))
        draft.set("husky", 2)
        self.assertIsInstance(flow.answer(draft), ui_flows.Confirm, "its accepted take is replaced")
        self.assertEqual(self.finish(flow.answer(True)), [
            ("update_prompt", {"tuning": {"engine": "zonos3_mini", "values": {"age": 2, "husky": 2}}}),
            ("regenerate", {"voice_designer": "local"})])

    def test_every_script_a_zonos3_voice_reads_can_be_edited(self):
        self.session.next_clip_scripts = ["First.", "Second.", "Third."]
        self.assertEqual(self.begin("script", voice_id="v-ava-old")[1].kind, "text", "a Drama 3 clone reads one")
        self.controller.row("v-ava-old")["tuning"] = {"engine": "zonos3_mini", "values": {"age": 2}}
        ask = self.begin("script", voice_id="v-ava-old")[1]
        self.assertEqual((ask.kind, ask.what, ask.args["draft"].texts), ("open", "scripts", ["First.", "Second.", "Third."]))

    def test_small_asks_for_an_instruction_in_words(self):
        flow, _ = self.changed()
        ask = flow.answer("zonos3_small")
        self.assertEqual((ask.kind, ask.initial), ("text", "A calm voice for Ava (older)."))
        with self.assertRaisesRegex(ValueError, "Say how the voice should change"):
            ask.check("  ")
        ask = flow.answer("The same woman, thirty years older.")
        self.assertEqual(ask.choices[0].label, "As usual")
        flow.answer(1.0)
        self.assertEqual(self.finish(flow.answer(True))[0], ("update_prompt", {"tuning": {
            "engine": "zonos3_small", "values": {"instruction": "The same woman, thirty years older.", "variation": 1}}}))

    def test_a_model_that_is_not_installed_says_how_to_install_it(self):
        self.missing = {"zonos3": "ZONOS3-Small is not installed on this Mac:\nhf download it"}
        flow, ask = self.changed()
        self.assertEqual([option.label for option in ask.choices],
                         ["Drama 3", "ZONOS3-Mini", "ZONOS3-Small (not installed)"])
        ending = flow.answer("zonos3_small")
        self.assertIsInstance(ending, ui_flows.Refused)
        self.assertIn("ZONOS3-Small is not installed on this Mac", ending.reason)
        self.assertIn("hf download it", [text for _when, _severity, text in self.controller.messages])

    def test_a_changed_voice_needs_its_main_voice_first(self):
        _, ask = self.changed(base_clips=0)
        self.assertEqual([option.disabled for option in ask.choices], [False, True, True])
        self.assertIn("Ava has no voice yet", ask.choices[1].detail)

    def test_a_tuned_voice_has_no_pitch_shift_of_its_own(self):
        self.controller.row("v-ava-old").update(tuning={"engine": "zonos3_mini", "values": {"age": 2}})
        _, ending = self.begin("pitch", voice_id="v-ava-old")
        self.assertIsInstance(ending, ui_flows.Refused)
        self.assertIn("ZONOS3-Mini makes this voice", ending.reason)

    def test_a_designer_that_is_not_installed_says_how_to_install_it_and_generates_nothing(self):
        self.session.config["moss"] = {"checkpoint": "/nowhere/moss", "audio_tokenizer": "/nowhere/codec",
                                       "python": "/nowhere/bin/python"}
        for name in ("generate", "bulk"):
            with self.subTest(name):
                flow, ask = self.begin(name, voice_id="v-ben")
                while "locally with MOSS" not in "".join(str(option.label) for option in ask.choices):
                    ask = flow.answer(ask.choices[0].value)
                option = next(option for option in ask.choices if option.value == "moss")
                self.assertEqual(option.label, "Generate locally with MOSS-VoiceGenerator (not installed)")
                ending = flow.answer("moss")
                self.assertIsInstance(ending, ui_flows.Refused)
                self.assertIn("MOSS-VoiceGenerator is not installed on this Mac", ending.reason)
                messages = [text for _when, _severity, text in self.controller.messages]
                self.assertTrue(any(text.startswith("uv venv") for text in messages))
                self.assertTrue(any("hf download OpenMOSS-Team/MOSS-VoiceGenerator" in text for text in messages))
        self.assertEqual(self.session.calls, [])

    def test_generating_a_voice_with_an_accepted_take_is_confirmed(self):
        flow, ask = self.begin("generate", voice_id="v-ava")
        ask = flow.answer("gemini")
        self.assertIsInstance(ask, ui_flows.Confirm)
        self.assertIn("The accepted take is replaced", ask.message)
        self.assertIsInstance(flow.answer(True), ui_flows.Run)

    def test_accept_is_refused_on_an_earlier_books_character_in_the_cast_screens_words(self):
        earlier = dict(voice_row("v-hal", "Hal", candidates=[take("c-hal")]), earlier_book="Book 1")
        self.session.unused_rows = lambda: [earlier]
        self.controller.toggle_all()
        _, ending = self.begin("accept", voice_id="v-hal", take="c-hal")
        self.assertIsInstance(ending, ui_flows.Refused)
        self.assertEqual(ending.reason, cast_flows.earlier_words(self.controller.row("v-hal")))
        self.assertIn("open the cast of Book 1", ending.reason)
        self.assertFalse(cast_flows.FLOWS["accept"].available(self.controller, target("v-hal", "c-hal")))
        _, ending = self.begin("accept", voice_id="v-ava")
        self.assertEqual(ending.reason, "Highlight a take in the takes table (Tab) to accept it")

    def test_a_voice_that_may_be_noisy_says_so_in_the_list_and_its_details(self):
        from epub_tts_narrator.renderer.cast_tui_model import detail_sections, voice_status
        row = dict(self.controller.row("v-ava"), noise="it may have background noise (34 dB).")
        status, note = voice_status(row, {})
        self.assertEqual(status, "accepted")
        self.assertIn("may have background noise", note)
        self.assertIn(("Recording", "It may have background noise (34 dB).", "a"),
                      detail_sections(row, [row], status, note))

    def test_a_take_kept_again_as_a_choice_is_listed_once(self):
        kept = take("c-cole-kept")
        kept["creation"] = {**kept.get("creation", {}), "manual_acceptance": {"candidate_id": "c-cole-1"}}
        row = self.controller.row("v-cole")
        before = [item["candidate_id"] for item in cast_flows.candidate_rows(row)]
        row = dict(row, candidates=[*row["candidates"], kept])
        after = [item["candidate_id"] for item in cast_flows.candidate_rows(row)]
        self.assertIn("c-cole-1", before)
        self.assertEqual(sorted(after), sorted({*before, "c-cole-kept"} - {"c-cole-1"}))

    def test_accept_confirms_then_accepts(self):
        flow, ask = self.begin("accept", voice_id="v-cole", take="c-cole-1")
        self.assertTrue(ask.message.startswith("Accept take c-cole-1 as the voice of Cole?"))
        self.assertIn("kept as your choice", ask.message)
        flow.answer(True).work()
        self.controller.jobs.wait_idle(5)
        self.assertEqual(self.session.calls, [("accept", ("v-cole", "c-cole-1"), {})])

    def test_rename_checks_the_typed_name_with_the_planned_rename(self):
        checked = []

        def plan(row, name):
            checked.append(name)
            if name == "Ava":
                raise ValueError("Ava is another character's name: merge them instead (J)")
            return type("Plan", (), {"text": f"Ben becomes {name}."})()
        self.controller.blocked = lambda action, directories=None: None
        self.controller.rename_value = lambda row: "Ben"
        self.controller.rename_plan = plan
        self.controller.rename = lambda planned: ("renamed", planned.text)
        flow, ask = self.begin("rename", voice_id="v-ben")
        self.assertIsInstance(ask, ui_flows.Text)
        self.assertTrue(ask.single_line)
        with self.assertRaisesRegex(ValueError, "merge them instead"):
            flow.answer("Ava")
        ask = flow.answer("Benedict")
        self.assertEqual(ask.message, "Ben becomes Benedict.\n\nSave this name?")
        self.assertEqual(flow.answer(True).work(), ("renamed", "Ben becomes Benedict."))

    def test_rename_is_refused_while_jobs_run(self):
        self.controller.blocked = lambda action, directories=None: "Wait for the running and queued jobs to finish"
        _, ending = self.begin("rename", voice_id="v-ben")
        self.assertEqual(ending.reason, "Wait for the running and queued jobs to finish")

    def test_instructions_wait_for_the_model_then_open_the_revision_and_save_the_chosen(self):
        def revise(rows, text, on_ready):
            on_ready({"v-ben": ("A calm voice for Ben.", "A low voice for Ben."),
                      "v-cole": ("A calm voice for Cole.", "A low voice for Cole.")})
            return None
        self.controller.revise_descriptions = revise
        flow, ask = self.begin("instruct", voice_id="v-ben")
        self.assertEqual(ask.title, "Revise which voices?")
        ask = flow.answer("all")
        self.assertIsInstance(ask, ui_flows.Text)
        ask = flow.answer("Make them lower")
        self.assertIsInstance(ask, ui_flows.Wait)
        ask = flow.answer(ask.compute())
        self.assertIsInstance(ask, ui_flows.Open)
        self.assertEqual(ask.what, "revision")
        self.assertEqual(ask.args["changes"]["v-ben"], ["A calm voice for Ben.", "A low voice for Ben."])
        self.assertEqual(ask.args["names"]["v-cole"], "Cole")
        ending = flow.answer(["v-cole"])
        self.assertIsInstance(ending, ui_flows.Run)
        ending.work()
        self.controller.jobs.wait_idle(5)
        self.assertEqual(self.session.calls, [("update_prompt", ("v-cole",), {"prompt": "A low voice for Cole."})])

    def test_a_failed_revision_ends_quietly(self):
        self.controller.revise_descriptions = lambda rows, text, on_ready: self.controller.jobs.submit(
            "Revise", lambda: (_ for _ in ()).throw(ValueError("no model")))
        flow, ask = self.begin("instruct", voice_id="v-ben")
        flow.answer("this")
        ask = flow.answer("Lower")
        self.assertIsInstance(flow.answer(ask.compute()), ui_flows.Cancelled)

    def test_saved_notes_lead_to_the_follow_up_question(self):
        flow, ask = self.begin("notes", voice_id="v-ben")
        self.assertIsInstance(ask, ui_flows.Text)
        ending = flow.answer("origin: the northern hills")
        result = ending.work()
        self.assertIsInstance(result, ui_flows.Done)
        self.assertEqual(result.value["next"], "follow_notes")
        flow, ask = ui_flows.begin(cast_flows.FLOWS["follow_notes"].flow, self.controller, target("v-ben"),
                                   **result.value["args"])
        self.assertEqual(ask.title, "Revise the description?")

    def test_a_controller_error_is_said_as_a_refusal(self):
        _, ending = self.begin("play", voice_id="v-ben")
        self.assertEqual(ending.reason, "Ben has no voice yet: press g to generate it")
        _, ending = self.begin("generate")
        self.assertEqual(ending.reason, "Select a voice first")

    def test_a_take_plays_and_compare_switches_to_the_marked_one(self):
        flow, ask = self.begin("play", voice_id="v-ava", take="c-ava-1")
        self.assertEqual((ask.audio, ask.title), ("/voices/c-ava-1.wav", "Ava take c-ava-1"))
        _, ending = self.begin("compare", voice_id="v-ava", take="c-ava-1")
        self.assertEqual(ending.reason, "Mark another take of this voice with m first")
        _, ending = self.begin("mark", voice_id="v-ava")
        self.assertEqual(ending.reason, "Highlight a take in the takes table (Tab) to mark it")
        _, ending = self.begin("mark", voice_id="v-ava", take="c-ava-2")
        ending.work()
        self.assertEqual(self.controller.compare, ("v-ava", "c-ava-2"))
        flow, ask = ui_flows.begin(cast_flows.compare, self.controller, target("v-ava", "c-ava-1"),
                                   playing=("v-ava", "c-ava-1"))
        self.assertEqual(ask.audio, "/voices/c-ava-2.wav")
        self.assertEqual(self.controller.take_key(self.controller.row("v-ava"), ask.audio), ("v-ava", None),
                         "the accepted take is keyed as the accepted take")

    def test_effects_opens_its_editor_with_the_draft_and_saves_what_it_answers(self):
        flow, ask = self.begin("effects", voice_id="v-ava")
        self.assertEqual(ask.what, "effects")
        self.assertIsInstance(flow.answer(ask.args["draft"]), ui_flows.Run)
        flow, ask = self.begin("effects", voice_id="v-ava")
        self.assertIsInstance(flow.answer(None), ui_flows.Cancelled, "closed without saving")

    def test_the_line_driver_runs_clips(self):
        answers = iter(["2"])
        ending = ui_flows.line_flow(cast_flows.FLOWS["clips"].flow, self.controller, target("v-ben"),
                                    input_fn=lambda prompt: next(answers), print_fn=lambda *args: None)
        self.assertIsInstance(ending, ui_flows.Run)
        self.controller.jobs.wait_idle(5)
        self.assertEqual(self.session.calls, [("set_reference_clips", ("v-ben", 1), {})])

    def test_list_settings_change_on_the_controller(self):
        self.assertEqual(self.controller.cycle_status_filter(), "missing")
        self.assertTrue(self.controller.toggle_sort())
        self.assertFalse(self.controller.toggle_sort())



class _Trial:
    """What the ``try`` flow needs of a ``voice_trial.Trial``."""
    usable = True

    def __init__(self, name="Tried"):
        self.tried = {"name": name}


class TryVoiceTests(unittest.TestCase):
    """The ``try`` flow: which voice, which lines, and what "Use this voice" does; the trial itself is ``test_voice_trial``."""

    def setUp(self):
        self.session = FakeSession()
        self.controller = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()
        self.trials = []
        self.lines = [{"segment_id": f"s{number}", "chapter": 1, "text": f"Line {number}.",
                       "row": {"id": f"s{number}", "kind": "dialogue"}} for number in range(1, 46)]

        def voice_trial(row, source, segments):
            self.trials.append((row["voice_id"], source, list(segments), _Trial()))
            return self.trials[-1][3]
        self.controller.trial_lines = lambda **where: self.lines
        self.controller.voice_trial = voice_trial

    def begin(self, flow_id, **where):
        flow, ask = ui_flows.begin(cast_flows.FLOWS[flow_id].flow, self.controller, where)
        return flow, self.waited(flow, ask)

    @staticmethod
    def waited(flow, ask):
        while isinstance(ask, ui_flows.Wait):
            ask = flow.answer(ask.compute())
        return ask

    def answer(self, flow, value):
        return self.waited(flow, flow.answer(value))

    def test_a_take_is_tried_on_the_suggested_lines_and_accepted_as_accept_does(self):
        spare = next(item["candidate_id"] for item in cast_flows.candidate_rows(self.controller.row("v-ava"))
                     if not item["accepted"])
        flow, ask = self.begin("try_take", voice_id="v-ava", take=spare)
        self.assertEqual([option.value for option in ask.choices], ["suggested", "own", "other", "chapter"])
        ask = self.answer(flow, "suggested")
        self.assertIsInstance(ask, ui_flows.Open)
        voice_id, source, segments, trial = self.trials[0]
        self.assertEqual((voice_id, source["take"], len(segments), trial.usable), ("v-ava", spare, 6, True))
        self.assertEqual(self.session.calls, [], "trying it changes nothing")
        ending = self.answer(flow, "use")
        while not isinstance(ending, (ui_flows.Run, ui_flows.Done)):
            ending = self.answer(flow, True)
        ending.work()
        self.controller.jobs.wait_idle(5)
        self.assertIn(("accept", ("v-ava", spare), {}), self.session.calls)

    def test_closing_the_trial_leaves_everything(self):
        flow, _ = self.begin("try_take", voice_id="v-ava", take=cast_flows._accepted(self.controller.row("v-ava")))
        self.answer(flow, "suggested")
        self.assertFalse(self.trials[0][3].usable, "it is the character's voice already")
        self.assertIsInstance(self.answer(flow, None), ui_flows.Cancelled)
        self.assertEqual(self.session.calls, [])

    def test_y_asks_which_voice_with_the_highlighted_take_first(self):
        takes = [item["candidate_id"] for item in cast_flows.candidate_rows(self.controller.row("v-ava"))]
        _flow, ask = self.begin("try", voice_id="v-ava", take=takes[-1])
        self.assertEqual(ask.choices[0].value, ("take", takes[-1]))
        self.assertEqual([option.value[0] for option in ask.choices[-3:]], ["shared", "cast", "book"])

    def test_lines_chosen_on_the_read_page_are_not_asked_again(self):
        flow, ask = self.begin("try", voice_id="v-ava", segments=["s3", "s4"])
        ask = self.answer(flow, ask.choices[0].value)
        self.assertIsInstance(ask, ui_flows.Open)
        self.assertEqual(self.trials[0][2], ["s3", "s4"])
        _flow, ending = self.begin("try", voice_id="v-ava", segments=[line["segment_id"] for line in self.lines])
        self.assertEqual(ending.reason, "A trial speaks at most 40 lines; you chose 45", "said before a voice is asked for")

    def test_more_lines_than_a_trial_speaks_are_asked_again_with_those_kept(self):
        flow, _ = self.begin("try_take", voice_id="v-ava", take=cast_flows._accepted(self.controller.row("v-ava")))
        ask = self.answer(flow, "own")
        self.assertIsInstance(ask, ui_flows.Multi)
        every = [line["segment_id"] for line in self.lines]
        ask = self.answer(flow, every)
        self.assertTrue(ask.help.startswith("You chose 45."))
        self.assertEqual(list(ask.selected), every)
        self.assertIsInstance(self.answer(flow, ["s1"]), ui_flows.Open)

    def test_a_voice_that_cannot_be_tried_says_why(self):
        def refuse(*_):
            raise ValueError("That voice has no recording")
        self.controller.voice_trial = refuse
        flow, _ = self.begin("try_take", voice_id="v-ava", take=cast_flows._accepted(self.controller.row("v-ava")))
        ending = self.answer(flow, "suggested")
        self.assertIsInstance(ending, ui_flows.Refused)
        self.assertEqual(ending.reason, "That voice has no recording")

class AccentFlowTests(unittest.TestCase):
    def setUp(self):
        from test_renderer_accent_review import PlannerCase, split
        from epub_tts_narrator.renderer.accent_review import AccentController
        case = PlannerCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.planner = case.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        self.controller = AccentController(self.planner, describe_error=str)
        self.addCleanup(self.controller.close)

    def begin(self, flow_id, **target):
        return ui_flows.begin(accent_flows.FLOWS[flow_id].flow, self.controller, target)

    def first_plan(self):
        flow, ask = self.begin("first_plan")
        self.assertEqual(ask.title, "Instructions for the accent plan (optional)")
        flow.answer("").work()
        self.controller.jobs.wait_idle(5)

    def test_blank_uses_the_existing_instructions_and_says_which(self):
        self.assertIn("let the model decide from the book", self.begin("first_plan")[1].help)
        self.planner.series_text = "Inland folk sound Welsh"
        self.planner.series = {"the north": "Scottish accent"}
        ask = self.begin("first_plan")[1]
        self.assertIn("Leave it blank to use what you already have: your notes on voices and the accents earlier "
                      "books of the series settled (1 origin).", ask.help)
        self.assertEqual(ask.send, "Ask for the plan")

    def test_a_blank_revision_applies_them_to_the_plan_and_saves_no_instruction(self):
        from test_renderer_accent_review import split
        self.first_plan()
        requests = self.planner.requests()
        requests.answers.append(split(("the harbor", "Scottish"), ("inland", "Irish")))
        flow, ask = self.begin("instruct")
        self.assertIn("Leave it blank to place characters without an accent", ask.help)
        flow.answer("  ").work()
        self.controller.jobs.wait_idle(5)
        sent = requests.calls[-1][1]
        self.assertIn("Nothing new is asked for", sent["revise"])
        self.assertEqual(len(sent["plan"]), 2, "the current plan is changed, not replaced by a fresh one")
        self.assertEqual(self.planner.groups[1]["accent"], "Irish accent")
        self.assertEqual((self.planner.revisions, self.planner.explicit_guidance), ([], None))
        self.assertEqual(self.controller.jobs.jobs()[-1].label, "Apply the existing instructions to the plan")

    def test_a_group_is_needed_to_change_an_accent(self):
        self.first_plan()
        self.assertEqual(self.begin("accent", group="unassigned")[1].reason, "Highlight a group first")
        self.assertIn("decided elsewhere", self.begin("origin", group="kept:0")[1].reason)

    def test_an_accent_is_picked_from_the_list_or_typed(self):
        self.first_plan()
        flow, ask = self.begin("accent", group="0")
        self.assertEqual(ask.what, "accent_picker")
        self.assertEqual(ask.args["own_origin"], "the harbor")
        flow.answer("Edinburgh").work()
        self.assertEqual(self.planner.groups[0]["accent"], "Edinburgh accent")
        flow, ask = self.begin("accent", group="0")
        ask = flow.answer({"own": "heavy edinburgh"})
        self.assertIsInstance(ask, ui_flows.Text)
        self.assertEqual(ask.initial, "heavy edinburgh")
        flow.answer("heavy Edinburgh").work()
        self.assertEqual(self.planner.groups[0]["accent"], "heavy Edinburgh accent")

    def test_leaving_an_unsaved_plan_asks_save_discard_or_stay(self):
        self.assertEqual(self.begin("leave")[1].value, "leave", "nothing to save")
        self.first_plan()
        flow, ask = ui_flows.begin(accent_flows.leave, self.controller, {}, leave="show the cast")
        self.assertEqual([option.value for option in ask.choices], ["save", "discard", "stay"])
        self.assertIn("Discard the changes and show the cast", [option.label for option in ask.choices])
        self.assertIsInstance(flow.answer("stay"), ui_flows.Cancelled)
        flow, ask = self.begin("leave")
        self.assertEqual(flow.answer("discard").value, "discard")
        flow, ask = self.begin("leave")
        self.assertEqual(flow.answer("save").work().value, "saved")
        self.assertFalse(self.planner.dirty)

    def test_the_plan_is_drawn_from_words_with_tones(self):
        from epub_tts_narrator.renderer.accent_review import accent_options, group_detail, group_rows, plan_status
        self.first_plan()
        self.assertIn("2 group(s)", plan_status(self.controller))
        rows = group_rows(self.planner)
        self.assertEqual([key for key, _ in rows][:2], ["0", "1"])
        self.assertEqual(rows[0][1][0][0], ("Scottish", ""))
        detail = group_detail(self.controller, "0")
        self.assertEqual(detail["lines"][0], [("Scottish", "bold"), (" — the harbor", "")])
        self.assertTrue(detail["members"])
        options = accent_options("Scottish accent", self.planner.used_by(), "inland")
        scottish = next(row for row in options if row["value"] == "Scottish")
        self.assertTrue(scottish["current"])
        self.assertIn(("  used: the harbor", "warn"), scottish["label_pieces"])
        self.assertEqual(options[-1]["value"], "type-own")

    def test_saving_needs_a_plan_and_is_confirmed(self):
        self.assertEqual(self.begin("save")[1].reason, "There is no plan to save yet")
        self.first_plan()
        flow, ask = self.begin("save")
        self.assertEqual(ask.title, "Save accents")
        self.assertEqual(flow.answer(True).work().value, "saved")


if __name__ == "__main__":
    unittest.main()
