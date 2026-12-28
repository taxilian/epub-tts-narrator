"""Reviewing an accent plan: edits, model revisions, saving, the line loop and the full screen."""

import asyncio
from copy import deepcopy
import io
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from textual.widgets import DataTable, Input, TextArea

from audition_fixtures import prepare_bundle
from epub_tts_narrator.renderer import accent_assignment
from epub_tts_narrator.renderer.accent_assignment import assigned_accents, guidance, read_groups
from epub_tts_narrator.renderer.accent_review import AccentController, AccentPlanner, ask_line
from epub_tts_narrator.renderer.book_context import resolve_book_config
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen, TextEditScreen


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "last-lantern" / "bundle"


class Replies:
    """Answers requests in turn; each answer is a function of the payload. Records every request."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def run(self, system, payload, validate):
        self.calls.append((system, deepcopy(payload)))
        return validate(self.answers.pop(0)(payload))


def split(first, second, why="From the story"):
    """Voice v1 in one group, every other voice in another."""
    return lambda payload: {"g": [[first[0], first[1], why, ["v1"]],
                                  [second[0], second[1], why, [row[0] for row in payload["voices"][1:]]]]}


class PlannerCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "book"
        shutil.copytree(EXAMPLE, self.directory)
        self.bundle = prepare_bundle(load_bundle(self.directory))
        self.config = resolve_book_config(self.bundle, deepcopy(DEFAULTS))

    def planner(self, *answers, **kwargs):
        self.replies = Replies(*answers)
        return AccentPlanner(self.bundle, self.config, None, requests=self.replies, progress=lambda _: None,
                             **kwargs)


class PlannerTests(PlannerCase):
    def test_a_plan_can_be_edited_by_hand_and_nothing_is_saved_until_asked(self):
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        planner.propose()
        first, *others = planner.pending
        self.assertEqual(planner.accents()[first], "Scottish accent")
        planner.set_accent(0, "broad Yorkshire")
        planner.set_origin(0, "the fishing town")
        planner.set_why(0, "  Fishers   from the coast ")
        self.assertEqual(planner.groups[0]["why"], "Fishers from the coast")
        for bad in ("Mara", "heavy", ""):
            with self.subTest(accent=bad), self.assertRaises(ValueError):
                planner.set_accent(0, bad)
        self.assertFalse((self.directory / accent_assignment.ASSIGNMENTS_FILENAME).exists())
        planner.save()
        self.assertEqual(assigned_accents(self.bundle, self.config)[first], "broad Yorkshire accent")
        self.assertEqual(read_groups(self.directory, self.bundle["source"]["book"]["id"])[0]["origin"],
                         "the fishing town")

    def test_blank_instructions_are_none(self):
        planner = self.planner(instructions="  ")
        self.assertIsNone(planner.explicit_guidance)
        self.assertEqual(planner.existing(), "")

    def test_moving_a_character_to_another_group_or_a_new_one(self):
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        planner.propose()
        first, second = planner.pending[:2]
        planner.move(first, 1)
        self.assertEqual(len(planner.groups), 1)  # the emptied group is gone
        self.assertEqual(planner.accents()[first], "Welsh accent")
        planner.move(second, ("the mountains", "Irish"))
        self.assertEqual(planner.groups[-1]["names"], [planner.label(second)])
        self.assertEqual(planner.accents()[second], "Irish accent")
        with self.assertRaises(ValueError):
            planner.move(second, ("the mountains", "Mara"))

    def test_instructions_ask_the_model_to_revise_the_current_plan_and_become_guidance(self):
        # A book whose accent guidance was saved before series notes keeps adding to it until it is moved.
        accent_assignment.save_guidance(self.bundle, "The harbor towns are old.")
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")),
                               split(("the harbor", "Irish"), ("inland", "Welsh"), "Told to"))
        planner.propose()
        planner.revise("Harbor folk should sound Irish")
        system, payload = self.replies.calls[1]
        self.assertIn('"revise"', system)
        self.assertEqual(payload["revise"], "Harbor folk should sound Irish")
        self.assertEqual(payload["plan"][0][:2], ["the harbor", "Scottish accent"])
        self.assertEqual(planner.accents()[planner.pending[0]], "Irish accent")
        planner.save()
        self.assertEqual(guidance(self.bundle, self.config), "The harbor towns are old.\nHarbor folk should sound Irish")
        # A first request never carries revision wording.
        self.assertNotIn('"revise"', self.replies.calls[0][0])

    def test_the_guidance_is_never_cut_and_instructions_that_would_overfill_it_are_refused(self):
        series_rule = "The harbor towns are the series' oldest settlements."
        accent_assignment.save_guidance(self.bundle, series_rule + " " + "x" * (1940 - len(series_rule)))
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")),
                               split(("the harbor", "Irish"), ("inland", "Welsh"), "Told to"))
        planner.propose()
        planner.revise("Harbor folk should sound Irish")
        with self.assertRaisesRegex(ValueError, "never cut"):
            planner.revise("Inland folk should all sound Welsh, every one")
        self.assertEqual(len(self.replies.calls), 2)  # the refused revision asked nothing
        planner.save()
        saved = guidance(self.bundle, self.config)
        self.assertTrue(saved.startswith(series_rule))
        self.assertTrue(saved.endswith("\nHarbor folk should sound Irish"))

    def test_command_line_instructions_join_the_saved_guidance_instead_of_replacing_it(self):
        accent_assignment.save_guidance(self.bundle, "Harbor folk sound Irish")
        planner = self.planner(split(("the harbor", "Irish"), ("inland", "Welsh")),
                               instructions="Inland folk sound Welsh")
        planner.propose()
        self.assertEqual(self.replies.calls[0][1]["notes"], "Harbor folk sound Irish\nInland folk sound Welsh")
        planner.save()
        self.assertEqual(guidance(self.bundle, self.config), "Harbor folk sound Irish\nInland folk sound Welsh")

    def test_a_person_can_edit_the_guidance_and_it_is_saved_as_edited(self):
        accent_assignment.save_guidance(self.bundle, "Harbor folk sound Irish\nfix the accents\nfix the accents again")
        planner = self.planner(split(("the harbor", "Irish"), ("inland", "Welsh")))
        planner.propose()
        with self.assertRaises(ValueError):
            planner.set_guidance("x" * (accent_assignment.MAX_NOTES + 1))
        planner.set_guidance("  Harbor folk sound Irish \n")
        self.assertTrue(planner.dirty)
        planner.save()
        self.assertEqual(guidance(self.bundle, self.config), "Harbor folk sound Irish")

    def test_an_origin_the_series_decided_keeps_its_accent(self):
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        planner.series = {accent_assignment._origin_key("the harbor"): "Scottish accent"}
        planner.propose()
        with self.assertRaisesRegex(ValueError, "already has"):
            planner.set_accent(0, "Irish")
        planner.set_origin(0, "the far harbor")
        planner.set_accent(0, "Irish")


class KeptCharacterTests(PlannerCase):
    """Every character is listed, including those whose accent was decided elsewhere, and any can be moved."""

    def setUp(self):
        super().setUp()
        self.chosen, self.other = list(AccentPlanner(self.bundle, self.config, None, requests=Replies(),
                                                     progress=lambda _: None).entries)[:2]

    def choose(self, voice_id, cue):
        from epub_tts_narrator.renderer.speech_traits import save_accent
        save_accent(self.bundle, self.config, voice_id, cue)

    def test_kept_characters_are_listed_with_where_their_accent_came_from(self):
        self.choose(self.chosen, "Welsh accent")
        self.choose(self.other, "")  # "no accent" chosen in casting is a decision too
        planner = self.planner()
        self.assertEqual(planner.pending, [])
        kept = {group["accent"]: group for group in planner.kept_groups()}
        self.assertEqual(kept["Welsh accent"]["voice_ids"], [self.chosen])
        self.assertEqual(kept[""]["voice_ids"], [self.other])
        self.assertEqual(kept["Welsh accent"]["source"], "chosen")
        lines = []
        from epub_tts_narrator.renderer.accent_review import report
        report(planner, lines.append)
        self.assertIn(f"  kept: no accent (chosen in casting): {planner.label(self.other)}", lines)
        with self.assertRaisesRegex(ValueError, "decided elsewhere"):
            planner.propose()  # nothing to ask the model about

    def test_the_model_keeps_a_kept_accent_and_a_move_makes_it_this_books_choice(self):
        from epub_tts_narrator.renderer.speech_traits import accent_cues
        self.choose(self.chosen, "Welsh accent")
        planner = self.planner(lambda payload: {"g": [["the harbor", "Scottish", "From the story", ["v1"]]]})
        self.assertEqual(planner.pending, [self.other])
        planner.propose()
        self.assertEqual([row[2] for row in self.replies.calls[0][1]["fixed"]], ["Welsh accent"])
        planner.move(self.chosen, 0)
        self.assertEqual(planner.kept_groups(), [])
        planner.move(self.other, None)  # no accent
        self.assertEqual(planner.unassigned(), [self.other])
        planner.save()
        cues = accent_cues(self.bundle, self.config)
        self.assertEqual(cues[self.chosen], "Scottish accent")  # the casting choice is replaced, so it applies
        self.assertEqual(cues.get(self.other, ""), "")
        reopened = self.planner()
        reopened.load_saved()
        self.assertEqual([(g["accent"], g["voice_ids"]) for g in reopened.kept_groups()],
                         [("Scottish accent", [self.chosen])])
        self.assertEqual(reopened.unassigned(), [self.other])


class CarriedCharacterTests(PlannerCase):
    """An earlier book's characters of an origin this plan also has share its row, and never clash with it."""

    def test_earlier_characters_of_a_planned_origin_are_shown_in_its_group(self):
        planner = self.planner(split(("the harbor", "Irish"), ("inland", "Welsh")))
        planner.propose()
        planner.locked = {
            "earlier-1": {"accent": "Irish accent", "source": "inherited", "origin": "The Harbor"},
            "earlier-2": {"accent": "Scottish accent", "source": "inherited", "origin": "the mountains"},
            # Same origin words, another accent: not this group's people, so listed apart.
            "earlier-3": {"accent": "Welsh accent", "source": "inherited", "origin": "the harbor"},
        }
        harbor = next(index for index, group in enumerate(planner.groups) if group["origin"] == "the harbor")
        self.assertEqual(planner.carried(harbor), ["earlier-1"])
        self.assertEqual(sorted((g["origin"], g["voice_ids"][0]) for g in planner.kept_groups()),
                         [("the harbor", "earlier-3"), ("the mountains", "earlier-2")])
        # The group's own carried characters are no "same accent" warning; another origin's would be.
        self.assertEqual(planner.neighbours(str(harbor)), [])
        planner.locked["earlier-4"] = {"accent": "Irish accent", "source": "inherited", "origin": "the bogs"}
        self.assertEqual([(relation, group["origin"]) for relation, group in planner.neighbours(str(harbor))],
                         [("same", "the bogs")])
        planner.entries.update({voice_id: {"label": voice_id, "about": ""} for voice_id in planner.locked})
        lines = []
        from epub_tts_narrator.renderer.accent_review import report
        report(planner, lines.append)
        self.assertTrue(any(line.startswith("  Irish accent (the harbor)") and line.endswith("from earlier books: earlier-1")
                            for line in lines), lines)
        self.assertFalse(any("earlier-1" in line for line in lines if line.startswith("  kept:")))


class SavedPlanTests(PlannerCase):
    """A saved plan reopens for editing; the model is asked only when a person asks."""

    def save_plan(self):
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        planner.propose()
        planner.set_why(0, "Fishers")
        planner.set_accent(1, "soft Irish")
        planner.save()
        return planner

    def test_hand_edits_are_what_reopens(self):
        self.save_plan()
        reopened = self.planner()
        reopened.load_saved()
        self.assertEqual([(g["accent"], g["why"]) for g in reopened.groups],
                         [("Scottish accent", "Fishers"), ("soft Irish accent", "From the story")])

    def test_a_plan_saved_with_received_pronunciation_reads_as_plain_words(self):
        planner = self.planner(split(("the court", "Scottish"), ("inland", "Welsh")))
        planner.propose()
        planner.save()
        first = planner.pending[0]
        path = self.directory / accent_assignment.GROUPS_FILENAME
        path.write_text(path.read_text().replace("Scottish accent", "plummy Received Pronunciation accent"))
        accent_assignment.save_assignments(self.bundle, self.config, {first: "plummy Received Pronunciation accent"})
        from epub_tts_narrator.renderer.speech_traits import accent_cues
        self.assertEqual(accent_cues(self.bundle, self.config)[first], "plummy upper-class English accent")
        reopened = self.planner()
        reopened.load_saved()
        self.assertEqual(reopened.groups[0]["accent"], "plummy upper-class English accent")
        self.assertEqual(reopened.groups[0]["voice_ids"], [first])

    def test_the_saved_plan_reopens_without_a_request(self):
        saved = self.save_plan()
        reopened = self.planner()  # no replies: any request would fail
        self.assertTrue(reopened.load_saved())
        self.assertEqual(reopened.groups, saved.groups)
        self.assertEqual((reopened.dirty, reopened.unassigned()), (False, []))
        self.assertEqual(self.replies.calls, [])

    def test_a_character_added_since_is_left_without_an_accent(self):
        self.save_plan()
        newcomer = self.bundle["cast"]["voices"][0]["id"]
        groups = read_groups(self.directory, self.bundle["source"]["book"]["id"])
        for group in groups:
            if newcomer in group["voice_ids"]:
                position = group["voice_ids"].index(newcomer)
                del group["voice_ids"][position], group["names"][position]
        accent_assignment.save_groups(self.bundle, [g for g in groups if g["voice_ids"]], replace=True)
        accent_assignment.save_assignments(self.bundle, self.config, {newcomer: None})
        reopened = self.planner()
        self.assertTrue(reopened.load_saved())
        self.assertEqual(reopened.unassigned(), [newcomer])

    def test_accents_saved_before_groups_were_recorded_show_one_group_per_accent(self):
        first, *others = self.planner().pending
        accent_assignment.save_assignments(self.bundle, self.config, {first: "Welsh accent",
                                                                      **{v: "Irish accent" for v in others}})
        reopened = self.planner()
        self.assertTrue(reopened.load_saved())
        self.assertEqual(sorted((g["accent"], g["origin"]) for g in reopened.groups),
                         [("Irish accent", "(origin not recorded)"), ("Welsh accent", "(origin not recorded)")])

    def test_the_command_reports_a_saved_plan_without_asking_and_revises_only_when_told(self):
        self.save_plan()
        args = SimpleNamespace(instructions=None, apply=False, resume=None, keep=False, plain=True)
        silent = Replies()
        output = io.StringIO()
        with patch.object(accent_assignment, "_requests", return_value=silent), \
                patch.object(accent_assignment, "_book_cache", return_value=self.directory / ".cache"), \
                patch("sys.stdout", output), patch("sys.stderr", io.StringIO()):
            self.assertEqual(accent_assignment.run_accents_command(self.bundle, self.config, args, None), 0)
        self.assertEqual(silent.calls, [])
        self.assertIn("saved plan", output.getvalue())
        self.assertIn("why: Fishers", output.getvalue())
        revising = Replies(split(("the harbor", "Irish"), ("inland", "Welsh")))
        args = SimpleNamespace(instructions="Harbor folk are Irish", apply=True, resume=None, keep=False, plain=True)
        with patch.object(accent_assignment, "_requests", return_value=revising), \
                patch.object(accent_assignment, "_book_cache", return_value=self.directory / ".cache"), \
                patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
            accent_assignment.run_accents_command(self.bundle, self.config, args, None)
        self.assertEqual(revising.calls[0][1]["revise"], "Harbor folk are Irish")
        self.assertEqual(revising.calls[0][1]["plan"][0][2], "Fishers")


class LineTests(PlannerCase):
    def test_the_line_choice_reads_save_leave_or_instructions(self):
        for answers, expected in (([" a\n"], ("save", None)), (["L\n"], ("leave", None)),
                                  (["i make them Irish\n"], ("revise", "make them Irish")),
                                  (["I\n", "make them Irish\n"], ("revise", "make them Irish")),
                                  (["I\n", "\n"], ("revise", "")),   # blank: apply the existing instructions
                                  (["I\n", "", "l\n"], ("leave", None)),   # input ended: nothing was asked for
                                  (["?\n", "a\n"], ("save", None)), (["n\n"], ("new", None)),
                                  ([""], ("leave", None))):
            with self.subTest(answers=answers), patch("sys.stdout", io.StringIO()):
                lines = iter(answers)
                self.assertEqual(ask_line(lambda: next(lines), write=lambda _: None), expected)

    def test_a_terminal_can_revise_then_save(self):
        replies = Replies(split(("the harbor", "Scottish"), ("inland", "Welsh")),
                          split(("the harbor", "Irish"), ("inland", "Welsh")))
        answers = iter(["i harbor folk are Irish\n", "a\n"])
        terminal = SimpleNamespace(readline=lambda: next(answers), isatty=lambda: True)
        output = io.StringIO()
        output.isatty = lambda: True
        args = SimpleNamespace(instructions=None, apply=False, resume=None, keep=False, plain=True)
        with patch.object(accent_assignment, "_requests", return_value=replies), \
                patch.object(accent_assignment, "_book_cache", return_value=self.directory / ".cache"), \
                patch("sys.stdin", terminal), patch("sys.stdout", output), patch("sys.stderr", io.StringIO()):
            self.assertEqual(accent_assignment.run_accents_command(self.bundle, self.config, args, None), 0)
        self.assertEqual(replies.calls[1][1]["revise"], "harbor folk are Irish")
        first = next(iter(accent_assignment.voice_entries(self.bundle)))
        self.assertEqual(assigned_accents(self.bundle, self.config)[first], "Irish accent")
        self.assertIn("Saved accents", output.getvalue())


async def answer_first_plan(app, pilot, text=""):
    """The accent screen asks for optional instructions before its first plan: answer them."""
    for _ in range(20):
        if isinstance(app.screen, TextEditScreen):
            break
        await pilot.pause()
    assert isinstance(app.screen, TextEditScreen), app.screen
    app.screen.query_one("#editor", TextArea).text = text
    await pilot.press("ctrl+s")
    await pilot.pause()


class AccentAppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        case = PlannerCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case = case
        self.planner = case.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")),
                                    split(("the harbor", "Irish"), ("inland", "Welsh"), "Told to"))
        self.controller = AccentController(self.planner, describe_error=str)
        self.addCleanup(self.controller.close)
        from epub_tts_narrator.renderer.accent_tui import AccentApp
        self.app = AccentApp(self.controller, title="Fixture Book")

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    async def settle(self, pilot):
        self.controller.jobs.wait_idle(5)
        await pilot.pause()
        await pilot.pause()

    async def test_the_plan_opens_edits_revises_and_saves(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await answer_first_plan(self.app, pilot)
            await self.settle(pilot)
            groups = self.app.query_one("#groups", DataTable)
            self.assertEqual(groups.row_count, 2)
            self.assertIn("From the story", str(self.app.query_one("#detail").render()))
            # Edit the accent by hand: past the list, typing your own; an invented accent stays in the dialog.
            await pilot.press("a", *"soft irish")  # matches nothing listed, so only "type your own" remains
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, TextEditScreen)
            editor = self.app.screen.query_one("#editor", Input)
            editor.value = "Mara"
            await pilot.press("enter")
            self.assertIsInstance(self.app.screen, TextEditScreen)
            editor.value = "soft Irish"
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(self.planner.groups[0]["accent"], "soft Irish accent")
            # Instructions go back to the model, which revises the whole plan.
            await pilot.press("i")
            self.app.screen.query_one("#editor", TextArea).text = "Harbor folk are plain Irish"
            await pilot.press("ctrl+s")
            await self.settle(pilot)
            self.assertEqual(self.case.replies.calls[1][1]["revise"], "Harbor folk are plain Irish")
            self.assertEqual(self.planner.groups[0]["why"], "Told to")
            # Saving asks first.
            await pilot.press("s")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await pilot.pause()
            self.assertTrue(self.planner.saved)
            first = self.planner.pending[0]
            self.assertEqual(assigned_accents(self.case.bundle, self.case.config)[first], "Irish accent")

    async def test_a_saved_plan_opens_without_asking_the_model(self):
        self.planner.propose()
        self.planner.save()
        reopened = self.case.planner()  # no replies: any request would fail
        reopened.load_saved()
        controller = AccentController(reopened, describe_error=str)
        self.addCleanup(controller.close)
        from epub_tts_narrator.renderer.accent_tui import AccentApp
        app = AccentApp(controller, title="Fixture Book")
        async with app.run_test(size=(160, 45)) as pilot:
            controller.jobs.wait_idle(5)
            await pilot.pause()
            self.assertEqual(app.query_one("#groups", DataTable).row_count, 2)
            self.assertEqual(controller.jobs.jobs(), [])
            self.assertIn("saved", app.screen.sub_title)

    async def test_kept_characters_are_shown_and_can_be_given_no_accent(self):
        from epub_tts_narrator.renderer.speech_traits import save_accent
        kept = list(self.planner.entries)[-1]
        save_accent(self.case.bundle, self.case.config, kept, "Welsh accent")
        planner = self.case.planner(split(("the harbor", "Scottish"), ("inland", "Irish")))
        controller = AccentController(planner, describe_error=str)
        self.addCleanup(controller.close)
        from epub_tts_narrator.renderer.accent_tui import AccentApp, KEPT, NO_ACCENT
        app = AccentApp(controller, title="Fixture Book")
        async with app.run_test(size=(160, 45)) as pilot:
            await answer_first_plan(app, pilot)
            controller.jobs.wait_idle(5)
            await pilot.pause()
            await pilot.pause()
            groups = app.query_one("#groups", DataTable)
            keys = [row.value for row in groups.rows]
            self.assertIn(f"{KEPT}0", keys)
            await pilot.press("m")
            self.assertIsInstance(app.screen, ChoiceScreen)
            app.screen.dismiss(kept)
            await pilot.pause()
            app.screen.dismiss(NO_ACCENT)
            await pilot.pause()
            self.assertIn(kept, planner.unassigned())
            self.assertIn("unassigned", [row.value for row in groups.rows])
            self.assertNotIn(f"{KEPT}0", [row.value for row in groups.rows])

    async def test_moving_a_character_and_quitting_unsaved_asks_first(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await answer_first_plan(self.app, pilot)
            await self.settle(pilot)
            first = self.planner.pending[0]
            await pilot.press("m")
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            self.app.screen.dismiss(first)
            await pilot.pause()
            self.assertIsInstance(self.app.screen, ChoiceScreen)
            self.app.screen.dismiss(1)
            await pilot.pause()
            self.assertEqual(self.planner.accents()[first], "Welsh accent")
            await pilot.press("q")
            from epub_tts_narrator.tui_widgets import UnsavedChangesScreen
            self.assertIsInstance(self.app.screen, UnsavedChangesScreen)
            self.assertIn("save", [value for value, _ in self.app.screen.options])  # Save is offered here too.
            await pilot.press("escape")  # Stay.
            await pilot.pause()
            self.assertFalse(self.planner.saved)

    async def test_e_edits_the_guidance_the_plan_saves(self):
        accent_assignment.save_guidance(self.case.bundle, "Harbor folk sound Irish\nfollow the series")
        from epub_tts_narrator.renderer.accent_tui import AccentApp
        self.planner = self.case.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        self.controller = AccentController(self.planner, describe_error=str)
        self.addCleanup(self.controller.close)
        self.app = AccentApp(self.controller, title="Fixture Book")
        async with self.app.run_test(size=(160, 45)) as pilot:
            await answer_first_plan(self.app, pilot)
            await self.settle(pilot)
            await pilot.press("e")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, TextEditScreen)
            editor = self.app.screen.query_one("#editor", TextArea)
            self.assertEqual(editor.text, "Harbor folk sound Irish\nfollow the series")
            editor.text = "Harbor folk sound Irish"
            await pilot.press("ctrl+s")
            await pilot.pause()
            self.assertEqual(self.planner.guidance(), "Harbor folk sound Irish")
            self.planner.save()
            self.assertEqual(guidance(self.case.bundle, self.case.config), "Harbor folk sound Irish")

    async def test_instructions_typed_before_the_first_plan_shape_it_and_escape_asks_nothing(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            for _ in range(20):
                if isinstance(self.app.screen, TextEditScreen):
                    break
                await pilot.pause()
            await pilot.press("escape")
            await self.settle(pilot)
            self.assertEqual((self.case.replies.calls, self.planner.groups), ([], []))
            await pilot.press("n")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await answer_first_plan(self.app, pilot, "Harbor folk sound Irish")
            await self.settle(pilot)
            self.assertIn("Harbor folk sound Irish", self.case.replies.calls[0][1]["notes"])
            self.assertEqual(len(self.planner.groups), 2)
            self.planner.save()
            # A book without old guidance keeps lasting rules as voices notes: typed ones shape this plan only.
            self.assertEqual(guidance(self.case.bundle, self.case.config), "")
            self.assertFalse((Path(self.case.bundle["directory"]) / accent_assignment.GUIDANCE_FILENAME).exists())


if __name__ == "__main__":
    unittest.main()


class CastAccentViewTests(unittest.IsolatedAsyncioTestCase):
    """Cast and Accents are two views of one screen: v switches between them, keeping the plan; q quits."""

    def setUp(self):
        from cast_tui_fixtures import FakePlayer, FakeSession
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        case = PlannerCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case = case
        self.planner = case.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        self.session = FakeSession()
        self.cast = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(self.cast.close)
        self.opened = []

        def factory():
            controller = AccentController(self.planner, describe_error=str)
            self.addCleanup(controller.close)
            self.opened.append(controller)
            return controller
        self.cast.accent_factory = factory
        self.app = CastApp(self.cast, title="Fixture Book", startup=False)

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    async def settle(self, pilot):
        for _ in range(3):
            self.cast.jobs.wait_idle(5)
            for controller in self.opened:
                controller.jobs.wait_idle(5)
            await pilot.pause()

    async def open_plan(self, pilot):
        await pilot.press("v")
        await self.settle(pilot)
        await answer_first_plan(self.app, pilot)
        await self.settle(pilot)

    async def test_v_switches_to_the_plan_and_back_and_the_cast_keys_rest_meanwhile(self):
        from epub_tts_narrator.renderer.accent_tui import AccentScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.open_plan(pilot)
            screen = self.app.screen
            self.assertIsInstance(screen, AccentScreen)
            self.assertEqual(screen.query_one("#groups", DataTable).row_count, 2)  # the first plan was proposed
            # The cast's own keys do nothing here: g would generate a voice in the cast.
            await pilot.press("g")
            await pilot.pause()
            self.assertIs(self.app.screen, screen)
            self.assertFalse(any(call[0] == "regenerate" for call in self.session.calls))
            await pilot.press("s")
            self.assertIsInstance(self.app.screen, ConfirmScreen)
            await pilot.press("y")
            await self.settle(pilot)
            self.assertTrue(self.planner.saved)
            self.assertTrue(any("Saved the accent plan" in text for _, _, text in self.cast.messages))
            await pilot.press("v")
            await pilot.pause()
            self.assertNotIsInstance(self.app.screen, AccentScreen)
            self.assertEqual(self.app.query_one("#voices", DataTable).row_count, 7)
            await pilot.press("v")
            await pilot.pause()
            self.assertIs(self.app.screen, screen)  # the same view again, not read anew
            self.assertEqual(len(self.opened), 1)

    async def test_v_on_an_unsaved_plan_asks_and_escape_stays_on_it(self):
        from epub_tts_narrator.tui_widgets import ChoiceScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.open_plan(pilot)
            screen = self.app.screen
            self.assertTrue(self.planner.dirty)
            groups = [dict(group) for group in self.planner.groups]
            await pilot.press("v")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, ChoiceScreen, "unsaved changes are never left silently")
            await pilot.press("escape")
            await pilot.pause()
            self.assertIs(self.app.screen, screen)
            self.assertTrue(self.planner.dirty)
            self.assertEqual(self.planner.groups, groups)

    async def test_v_can_save_the_plan_on_the_way_to_the_cast(self):
        from epub_tts_narrator.renderer.accent_tui import AccentScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.open_plan(pilot)
            await pilot.press("v")
            await pilot.pause()
            await pilot.press("enter")  # Save the plan, then show the cast
            await self.settle(pilot)
            self.assertTrue(self.planner.saved)
            self.assertFalse(self.planner.dirty)
            self.assertNotIsInstance(self.app.screen, AccentScreen)
            self.assertTrue(any("Saved the accent plan" in text for _, _, text in self.cast.messages))

    async def test_v_can_discard_the_plan_and_the_saved_plan_is_read_again(self):
        from epub_tts_narrator.renderer.accent_tui import AccentScreen
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.open_plan(pilot)
            first = self.app.screen
            await pilot.press("v")
            await pilot.pause()
            await pilot.press("down", "enter")  # Discard the changes, then show the cast
            await self.settle(pilot)
            self.assertNotIsInstance(self.app.screen, AccentScreen)
            self.assertFalse(self.planner.saved)
            self.assertFalse(self.app.is_screen_installed(first))
            await pilot.press("v")
            await self.settle(pilot)
            self.assertEqual(len(self.opened), 2, "the plan is read again, without the discarded changes")

    async def test_an_untouched_plan_is_read_again_after_a_voice_changes(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.open_plan(pilot)
            await pilot.press("s")
            await pilot.press("y")
            await self.settle(pilot)
            first = self.app.screen
            await pilot.press("v")
            await pilot.pause()
            self.cast.voice_changes += 1
            await pilot.press("v")
            await self.settle(pilot)
            self.assertIsNot(self.app.screen, first)
            self.assertEqual(len(self.opened), 2)
            self.assertFalse(self.app.is_screen_installed(first))

    async def test_q_on_an_unsaved_plan_asks_then_quits_casting(self):
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.open_plan(pilot)
            from epub_tts_narrator.tui_widgets import UnsavedChangesScreen
            await pilot.press("q")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, UnsavedChangesScreen)
            await pilot.press("escape")  # Stay.
            await pilot.pause()
            self.assertTrue(self.app.is_running)
            await pilot.press("ctrl+q")
            await pilot.pause()
            self.assertIsInstance(self.app.screen, UnsavedChangesScreen)
            await pilot.press("d")  # Discard and quit.
            await pilot.pause()
            self.assertFalse(self.app.is_running)
        self.assertFalse(self.planner.saved)

    async def test_the_cast_opens_on_the_plan_while_accents_are_undecided(self):
        from epub_tts_narrator.renderer.accent_tui import AccentScreen
        self.cast.undecided_accents = lambda rows: ["Old Fisherman"]
        self.app.run_startup = True
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.settle(pilot)
            await answer_first_plan(self.app, pilot)
            await self.settle(pilot)
            self.assertIsInstance(self.app.screen, AccentScreen)
            self.assertTrue(any("no accent decided yet" in text for _, _, text in self.cast.messages))

    async def test_the_cast_opens_on_the_cast_when_every_accent_is_decided(self):
        self.cast.undecided_accents = lambda rows: []
        self.app.run_startup = True
        async with self.app.run_test(size=(160, 45)) as pilot:
            await self.settle(pilot)
            self.assertIsNone(self.app._accent_view())
            self.assertEqual(self.opened, [])


class CastLineMenuAccentTests(PlannerCase):
    """The cast line menu's A reviews this book's accents as lines, like accents BOOK --plain."""

    def test_a_proposes_a_plan_and_saves_it_on_a(self):
        from types import SimpleNamespace
        from epub_tts_narrator.renderer.audition import run_casting
        replies = Replies(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        session = SimpleNamespace(bundle=self.bundle, config=self.config, rows=lambda: [])
        player = SimpleNamespace(stop=lambda: None)
        answers, output = iter(["A", "A", "q"]), []
        with patch.object(accent_assignment, "_requests", return_value=replies), \
                patch.object(accent_assignment, "_book_cache", return_value=self.directory / ".cache"):
            run_casting(session, player, input_fn=lambda prompt: next(answers), output=output.append,
                        playback_fn=lambda *args: None)
        first = next(iter(accent_assignment.voice_entries(self.bundle)))
        self.assertEqual(assigned_accents(self.bundle, self.config)[first], "Scottish accent")
        self.assertTrue(any("Saved accents" in line for line in output))
