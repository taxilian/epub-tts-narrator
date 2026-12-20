"""Speaker groups heard together earlier in a chapter are offered again as ready-made choices."""

from copy import deepcopy
from io import StringIO
import re
import tempfile
import unittest

from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.speaker_decisions import prompt_speaker_decisions
from shared_fixtures import Terminal
from test_speaker_tui import journal, unsettled_lines


def with_orrin(document):
    """A third speaker, so groups can differ."""
    document["cast"]["characters"].append({"id": "c3", "name": "Orrin", "aliases": [], "description": "A third speaker.",
                                           "evidence": [], "voice_id": "v3"})
    document["cast"]["voices"].append({"id": "v3", "description": "Third voice.", "traits": []})
    document["cast"]["roles"].append({"id": "orrin", "kind": "dialogue", "voice_id": "v3", "character_id": "c3",
                                      "description": "Orrin speaking."})
    return document


def book(count, saved=()):
    """``count`` unassigned one-line paragraphs; ``saved`` maps a line number to the group the book already has there."""
    document = with_orrin(unsettled_lines(count))
    voices = {role["id"]: role["voice_id"] for role in document["cast"]["roles"]}
    for number, members in dict(saved).items():
        line = next(row for row in document["segments"] if row["id"] == f"line{number}")
        line.update(role_id=None, voice_id=None,
                    simultaneous_speakers=[{"role_id": role_id, "voice_id": voices[role_id]} for role_id in members])
        line["attribution"].update(basis="explicit", reason="They answered together.", candidates=[],
                                   review_required=False,
                                   evidence=[{"block_id": f"q{number}", "quote": f"Line {number}"}])
    return document


def in_second_chapter(document, number):
    """Move line ``number`` (the book's last paragraph) into a chapter of its own."""
    block_id = f"q{number}"
    document["source"]["chapters"][0]["block_ids"].remove(block_id)
    document["source"]["chapters"].append({"id": "ch2", "title": "Chapter Two", "source_href": "text/ch2.xhtml",
                                           "block_ids": [block_id]})
    next(block for block in document["source"]["blocks"] if block["id"] == block_id)["chapter_id"] = "ch2"
    return document


def said_together(document, number, tag="Mara and Lena shouted together."):
    """Line ``number`` becomes “Run!” with ``tag`` after it in its paragraph."""
    line = next(row for row in document["segments"] if row["id"] == f"line{number}")
    block = next(row for row in document["source"]["blocks"] if row["id"] == line["block_id"])
    block["text"] = "“Run!” " + tag
    line.update(text="“Run!”", end=len("“Run!”"))
    narrator = next(role for role in document["cast"]["roles"] if role["kind"] == "narration")
    rest = block["text"][line["end"]:]
    document["segments"].insert(document["segments"].index(line) + 1, {
        "id": f"tag{number}", "block_id": block["id"], "start": line["end"], "end": len(block["text"]), "text": rest,
        "kind": "narration", "role_id": narrator["id"], "voice_id": narrator["voice_id"],
        "delivery": {"direction": "", "evidence": []},
        "attribution": {"basis": "explicit", "reason": "Narration.", "evidence": [], "candidates": [],
                        "review_required": False}})
    return document


SCENE = "Mara glanced at Lena; both of them had said it."


class Reader:
    """The analysis model, offline: reads the scene as Mara and Lena saying the line together."""

    def __init__(self, quote="both of them had said it"):
        self.quote, self.calls = quote, []

    def complete(self, system, state):
        self.calls.append(state)
        names = [row["name"] for row in state["candidates"]]
        together = [names.index(name) for name in ("Mara", "Lena") if name in names]
        return {"ranking": list(range(len(names))), "together": together, "quote": self.quote}


def group_of(result, number):
    line = next(row for row in result["segments"] if row["id"] == f"line{number}")
    return [speaker["role_id"] for speaker in line.get("simultaneous_speakers") or []]


class ChooserGroupTests(unittest.TestCase):
    """``prompt_speaker_decisions`` with a chooser in place of the screen."""

    def decide(self, document, answers, **options):
        views = []

        def chooser(view):
            views.append(view)
            answer = answers.pop(0)
            return answer(view) if callable(answer) else answer
        result = prompt_speaker_decisions(document, chooser=chooser, **options)
        self.assertEqual(validate_document(result), [])
        return result, views

    def test_a_group_the_book_already_has_is_offered_and_saves_what_picking_it_by_hand_saves(self):
        document = book(2, {0: ["mara", "lena"]})
        offered, views = self.decide(document, [lambda view: {"action": "assign", "roles": view["groups"][0]["roles"]}])
        self.assertEqual(views[0]["groups"], [{"roles": ["mara", "lena"], "since": 1, "label": "Mara & Lena"}])
        by_hand, _ = self.decide(document, [{"action": "assign", "roles": ["mara", "lena"]}])
        self.assertEqual(offered, by_hand)
        self.assertEqual(group_of(offered, 1), ["mara", "lena"])

    def test_a_group_chosen_earlier_in_the_run_is_offered_and_back_and_resume_keep_working(self):
        document = book(3)
        with tempfile.TemporaryDirectory() as cache:
            first, views = self.decide(document, [
                {"action": "assign", "roles": ["lena", "mara"]},
                {"action": "back"},  # passage 2: back to passage 1, which is asked again
                {"action": "assign", "roles": ["orrin", "mara"]},
                lambda view: {"action": "assign", "roles": view["groups"][0]["roles"]},
                None], decisions_cache=cache)
            self.assertEqual(views[0]["groups"], [], "nothing was heard together before the first passage")
            self.assertEqual([group["roles"] for group in views[1]["groups"]], [["lena", "mara"]])
            self.assertEqual(views[2]["groups"], [], "the cleared answer is no longer offered")
            self.assertEqual([group["roles"] for group in views[3]["groups"]], [["orrin", "mara"]])
            self.assertEqual((group_of(first, 0), group_of(first, 1)), (["orrin", "mara"], ["orrin", "mara"]))
            decision = journal(cache)["decisions"][1]
            self.assertEqual((decision["selected_roles"], decision["simultaneous"]), (["orrin", "mara"], True))
            # Resuming replays both answers; the group is offered for the last passage too.
            resumed, later = self.decide(document, [{"action": "skip"}], decisions_cache=cache)
        self.assertEqual(group_of(resumed, 1), ["orrin", "mara"])
        self.assertEqual([group["roles"] for group in later[0]["groups"]], [["orrin", "mara"]])

    def test_each_group_is_offered_once_nearest_first_and_only_from_before_the_passage(self):
        document = book(6, {0: ["mara", "lena"], 1: ["orrin", "lena"], 2: ["lena", "mara"], 3: ["orrin", "lena"],
                            5: ["orrin", "mara"]})
        _, views = self.decide(document, [{"action": "skip"}])
        self.assertEqual([(group["roles"], group["since"]) for group in views[0]["groups"]],
                         [(["orrin", "lena"], 1), (["lena", "mara"], 2)])

    def test_no_group_is_offered_when_the_chapter_has_none(self):
        _, views = self.decide(book(2), [{"action": "skip"}, {"action": "skip"}])
        self.assertEqual([view["groups"] for view in views], [[], []])
        # A group from another chapter is not this chapter's.
        _, views = self.decide(in_second_chapter(book(2, {0: ["mara", "lena"]}), 1), [{"action": "skip"}])
        self.assertEqual(views[0]["groups"], [])


    def test_a_line_its_tag_says_several_speak_offers_the_named_speakers_together_first(self):
        # The speaker rules: the likely speakers may include several speaking together when the text shows it.
        document = said_together(book(1), 0)
        result, views = self.decide(document, [lambda view: {"action": "assign", "roles": view["groups"][0]["roles"]}])
        self.assertTrue(views[0]["together_first"])
        self.assertEqual(views[0]["groups"][0], {"roles": ["mara", "lena"], "since": 0, "named": True,
                                                 "label": "Mara & Lena"})
        self.assertEqual(group_of(result, 0), ["mara", "lena"])
        # One speaker in the tag: no group comes first.
        _, views = self.decide(said_together(book(1), 0, "Mara shouted."), [{"action": "skip"}])
        self.assertFalse(views[0]["together_first"])
        self.assertEqual(views[0]["groups"], [])

    def test_a_scene_the_model_reads_as_said_together_offers_that_group_first(self):
        document = said_together(book(1), 0, SCENE)
        _, views = self.decide(deepcopy(document), [{"action": "skip"}])
        self.assertFalse(views[0]["together_first"], "the tag alone does not say so")
        reader = Reader()
        result, views = self.decide(deepcopy(document), [lambda view: {"action": "assign", "roles": view["groups"][0]["roles"]}],
                                    model_client=reader)
        self.assertEqual(len(reader.calls), 1)
        self.assertTrue(views[0]["together_first"])
        self.assertEqual(views[0]["groups"][0], {"roles": ["mara", "lena"], "since": 0, "named": True, "read": True,
                                                 "label": "Mara & Lena"})
        self.assertEqual(group_of(result, 0), ["mara", "lena"])
        # Without the text's own words showing it, nothing is offered together.
        _, views = self.decide(deepcopy(document), [{"action": "skip"}], model_client=Reader("they spoke in unison"))
        self.assertFalse(views[0]["together_first"])


class LinePromptGroupTests(unittest.TestCase):
    def decide(self, document, answers, **options):
        output = StringIO()
        result = prompt_speaker_decisions(deepcopy(document), input_stream=Terminal(answers), output_stream=output, **options)
        self.assertEqual(validate_document(result), [])
        return result, output.getvalue()

    def test_a_group_has_its_own_number_after_the_likely_speakers(self):
        document = book(4, {0: ["mara", "lena"], 1: ["orrin", "lena"], 2: ["lena", "mara"]})
        _, shown = self.decide(document, "q\n")
        self.assertIn("Heard together earlier in this chapter", shown)
        self.assertEqual(len(re.findall(r"Mara & Lena — together|Lena & Mara — together", shown)), 1)
        numbers = {match[1]: int(match[0]) for match in re.findall(r"(\d+)\. (\w+ & \w+) — together", shown)}
        self.assertEqual(list(numbers), ["Lena & Mara", "Orrin & Lena"], "nearest first")
        self.assertEqual(numbers["Orrin & Lena"], numbers["Lena & Mara"] + 1)
        result, _ = self.decide(document, f"{numbers['Lena & Mara']}\n")
        self.assertEqual(group_of(result, 3), ["lena", "mara"])
        by_hand, _ = self.decide(document, "o\n" + ",".join(
            str(index) for index in self.everyone_numbers(document, ["lena", "mara"])) + "\n")
        self.assertEqual(result, by_hand)

    def everyone_numbers(self, document, role_ids):
        """Numbers of ``role_ids`` in the line prompt's list of every voice."""
        _, shown = self.decide(document, "o\nq\n")
        listing = shown.split("All voices, most recently heard first")[1]
        names = {"lena": "Lena", "mara": "Mara", "orrin": "Orrin"}
        return [int(re.search(rf"(\d+)\. {names[role_id]}\b", listing)[1]) for role_id in role_ids]

    def test_when_the_tag_says_several_speak_the_group_is_number_one_and_enter_chooses_it(self):
        document = said_together(book(1), 0)
        result, shown = self.decide(document, "\n")
        self.assertIn("The tag says several speak — together", shown)
        self.assertIn("1. Mara & Lena — together, named in its tag — best guess (Enter)", shown)
        self.assertIn("2. Mara", shown)
        self.assertEqual(group_of(result, 0), ["mara", "lena"])

    def test_a_group_the_model_reads_is_number_one_and_enter_chooses_it(self):
        result, shown = self.decide(said_together(book(1), 0, SCENE), "\n", model_client=Reader())
        self.assertIn("Asking the analysis model who is likely to speak", shown)
        self.assertIn("The scene reads as several saying it together", shown)
        self.assertIn("1. Mara & Lena — together, as the scene reads — best guess (Enter)", shown)
        self.assertEqual(group_of(result, 0), ["mara", "lena"])

    def test_no_group_is_listed_when_the_chapter_has_none(self):
        _, shown = self.decide(book(2), "q\n")
        self.assertNotIn("Heard together earlier", shown)


class SpeakerScreenGroupTests(unittest.IsolatedAsyncioTestCase):
    async def answer(self, *keys):
        from textual.app import App
        from epub_tts_narrator.speaker_decisions import _role_labels, passage_view
        from epub_tts_narrator.speaker_tui import SpeakerScreen
        document = book(4, {0: ["mara", "lena"], 1: ["orrin", "lena"]})
        characters = {row["id"]: row for row in document["cast"]["characters"]}
        labels = _role_labels(document["cast"]["roles"], characters, document["source"]["book"])
        view = passage_view(document, document["segments"][-1], number=1, total=2, labels=labels,
                            suggestions=[{"role_id": "mara", "reason": "Named in the tag."}],
                            roles=document["cast"]["roles"])
        answers = []

        class Host(App):
            def on_mount(self):
                self.push_screen(SpeakerScreen(view), answers.append)

        app = Host()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            for key in keys:
                await pilot.press(key)
                await pilot.pause()
        return answers

    async def test_a_group_its_tag_names_comes_first(self):
        from textual.app import App
        from epub_tts_narrator.speaker_decisions import _role_labels, passage_view
        from epub_tts_narrator.speaker_tui import SpeakerScreen
        document = said_together(book(1), 0)
        characters = {row["id"]: row for row in document["cast"]["characters"]}
        labels = _role_labels(document["cast"]["roles"], characters, document["source"]["book"])
        line = next(row for row in document["segments"] if row["id"] == "line0")
        view = passage_view(document, line, number=1, total=1, labels=labels,
                            suggestions=[{"role_id": "mara", "reason": "Named in the tag.", "tag": True},
                                         {"role_id": "lena", "reason": "Named in the tag.", "tag": True}],
                            roles=document["cast"]["roles"])
        answers = []

        class Host(App):
            def on_mount(self):
                self.push_screen(SpeakerScreen(view), answers.append)

        async with Host().run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
        self.assertEqual(answers, [{"action": "assign", "roles": ["mara", "lena"]}])

    async def test_a_group_heard_earlier_is_one_choice_below_the_likely_speakers(self):
        self.assertEqual(await self.answer("down", "enter"), [{"action": "assign", "roles": ["orrin", "lena"]}])
        self.assertEqual(await self.answer("down", "down", "enter"), [{"action": "assign", "roles": ["mara", "lena"]}])
        self.assertEqual(await self.answer("slash", *"mara lena", "enter"),
                         [{"action": "assign", "roles": ["mara", "lena"]}])


if __name__ == "__main__":
    unittest.main()
