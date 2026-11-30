"""Revising voice descriptions from a person's instructions: the request, the cast controller, and the screen."""

import asyncio
from copy import deepcopy
import threading
import unittest

from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.renderer.description_revision import BATCH, revise
from epub_tts_narrator.renderer.description_revision_prompts import CAST, CLONES, REVISE
from cast_tui_fixtures import FakePlayer, FakeSession


class FakeRequests:
    """Answers with ``reply(payload)``; records each request."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def run(self, system, payload, validate):
        self.calls.append((system, deepcopy(payload)))
        return validate(self.reply(payload))


def without_accent(payload):
    """Drops "with a ... accent" from every description that has one, as a model following the instructions would."""
    rows = []
    for short, _name, description, _accent in payload["voices"]:
        if " with a " in description:
            rows.append([short, description.split(" with a ")[0] + "."])
    return {"d": rows}


VOICES = [{"voice_id": "v-ava", "name": "Ava", "description": "A calm alto with a soft Irish accent.",
           "accent": "Yorkshire accent"},
          {"voice_id": "v-ben", "name": "Ben", "description": "A dry tenor.", "accent": ""}]


class ReviseTests(unittest.TestCase):
    def test_each_voice_goes_with_its_accent_cue_and_only_changed_descriptions_return(self):
        requests = FakeRequests(without_accent)
        result = revise(requests, VOICES, "Remove accent wording; the cue adds it")
        self.assertEqual(result, {"v-ava": "A calm alto."})
        system, payload = requests.calls[0]
        self.assertEqual(system, REVISE)
        self.assertEqual(payload["instructions"], "Remove accent wording; the cue adds it")
        self.assertEqual(payload["voices"][0], ["v1", "Ava", "A calm alto with a soft Irish accent.",
                                                "Yorkshire accent"])

    def test_a_reply_returning_the_same_words_is_not_a_change(self):
        requests = FakeRequests(lambda payload: {"d": [["v2", "A  dry tenor."]]})
        self.assertEqual(revise(requests, VOICES, "anything"), {})

    def test_markup_unknown_ids_and_empty_instructions_are_refused(self):
        with self.assertRaisesRegex(ValueError, "brackets or markup"):
            revise(FakeRequests(lambda payload: {"d": [["v1", "[calm] An alto."]]}), VOICES, "x")
        with self.assertRaisesRegex(ValueError, "id from"):
            revise(FakeRequests(lambda payload: {"d": [["v9", "An alto."]]}), VOICES, "x")
        with self.assertRaisesRegex(ValueError, "Type what should change"):
            revise(FakeRequests(without_accent), VOICES, "  ")

    def test_a_revised_description_that_names_an_accent_is_refused(self):
        # The application adds the accent the accent tool chose; a description never names one.
        with self.assertRaisesRegex(ValueError, "accent or dialect"):
            revise(FakeRequests(lambda payload: {"d": [["v2", "A dry tenor with a Welsh accent."]]}), VOICES, "x")

    def test_the_rest_of_the_cast_goes_along_for_reference(self):
        cast = [*VOICES, {"voice_id": "v-cy", "name": "Cy", "description": "A  bright soprano.", "accent": "Welsh accent"},
                {"voice_id": "v-quiet", "name": "Quiet", "description": "", "accent": ""}]
        requests = FakeRequests(lambda payload: {"d": [["v1", "A dry baritone, lower than the bright soprano."]]})
        result = revise(requests, [VOICES[1]], "Make Ben deeper than Cy", cast=cast)
        self.assertEqual(result, {"v-ben": "A dry baritone, lower than the bright soprano."})
        system, payload = requests.calls[0]
        self.assertEqual(system, REVISE + CAST)
        self.assertEqual([row[0] for row in payload["voices"]], ["v1"])
        self.assertEqual(payload["cast"], [["Ava", "A calm alto with a soft Irish accent.", "Yorkshire accent"],
                                           ["Cy", "A bright soprano.", "Welsh accent"]],
                         "every other voice with a description, never the one being revised")

    def test_each_batch_sees_the_voices_of_the_other_batches(self):
        voices = [{"voice_id": f"v-{n}", "name": f"N{n}", "description": f"Voice {n}.", "accent": ""}
                  for n in range(BATCH + 1)]
        requests = FakeRequests(lambda payload: {"d": []})
        revise(requests, voices, "Anything")
        self.assertEqual([len(payload["cast"]) for _, payload in requests.calls], [1, BATCH])
        self.assertEqual(requests.calls[1][1]["cast"][0][0], "N0")

    def test_a_large_cast_is_sent_in_batches(self):
        voices = [{"voice_id": f"v-{n}", "name": f"N{n}", "description": f"Voice {n} with a Welsh lilt.",
                   "accent": ""} for n in range(BATCH + 3)]
        requests = FakeRequests(without_accent)
        result = revise(requests, voices, "No accents")
        self.assertEqual(len(requests.calls), 2)
        self.assertEqual(len(result), BATCH + 3)


class CloneRevisionTests(unittest.TestCase):
    def test_a_clones_change_is_revised_as_a_change_beside_its_base_in_one_request(self):
        voices = [*VOICES, {"voice_id": "v-ava-old", "name": "Ava (older)", "description": "older, slower",
                            "accent": "Yorkshire accent", "clone_of": "Ava"}]
        requests = FakeRequests(lambda payload: {"d": [["v3", "much older and frailer, slower"]]})
        result = revise(requests, voices, "make the older Ava clearly older")
        self.assertEqual(result, {"v-ava-old": "much older and frailer, slower"})
        [(system, payload)] = requests.calls
        self.assertEqual(system, REVISE + CLONES)
        self.assertEqual(payload["clones"], {"v3": "Ava"})
        self.assertEqual([row[1] for row in payload["voices"]], ["Ava", "Ben", "Ava (older)"], "considered together")
        with self.assertRaisesRegex(ValueError, "at most 240"):
            revise(FakeRequests(lambda payload: {"d": [["v3", "older " * 50]]}), voices, "older")
        # Requests without a clone keep their identity.
        plain = FakeRequests(without_accent)
        revise(plain, VOICES, "Remove accent wording; the cue adds it")
        self.assertNotIn("clones", plain.calls[0][1])


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.controller = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()
        self.requests = FakeRequests(lambda payload: {"d": [[row[0], row[2].replace("calm", "low")]
                                                            for row in payload["voices"]]})
        self.controller.requests_factory = lambda: self.requests

    def test_revising_proposes_without_saving_and_saving_writes_drafts(self):
        got = []
        rows = [self.controller.row("v-ava"), self.controller.row("v-ava-old"), self.controller.row("v-fay")]
        self.controller.revise_descriptions(rows, "Lower voices", got.append)
        self.assertTrue(self.controller.jobs.wait_idle(5))
        [payload] = [call[1] for call in self.requests.calls]
        self.assertEqual([row[1] for row in payload["voices"]], ["Ava", "Ava (older)"],
                         "Ava and her clone go together; Fay, who uses Ava's recording, is revised through Ava")
        self.assertEqual(payload["clones"], {"v2": "Ava"})
        self.assertEqual(set(got[0]), {"v-ava", "v-ava-old"})
        self.assertEqual(got[0]["v-ava"], ("A calm voice for Ava.", "A low voice for Ava."))
        self.assertEqual([row[0] for row in payload["cast"]], ["Ben", "Cole", "Dee", "Eli"],
                         "the rest of the designed cast goes along")
        self.assertEqual(self.session.calls, [])  # nothing saved yet
        self.controller.save_descriptions({"v-ava": "A low voice for Ava."})
        self.assertTrue(self.controller.jobs.wait_idle(5))
        self.assertEqual(self.session.calls, [("update_prompt", ("v-ava",), {"prompt": "A low voice for Ava."})])

    def test_asking_the_model_does_not_wait_for_a_generation(self):
        gate = threading.Event()
        self.session.regenerate = lambda voice_id, voice_designer=None: gate.wait(5)
        self.controller.regenerate(self.controller.row("v-ben"), "local")
        ready = threading.Event()
        self.controller.revise_descriptions([self.controller.row("v-ava")], "Lower", lambda changes: ready.set())
        self.assertTrue(ready.wait(2))
        gate.set()
        self.assertTrue(self.controller.jobs.wait_idle(5))


class ScreenTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = FakeSession()
        self.controller = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.requests_factory = lambda: FakeRequests(
            lambda payload: {"d": [[row[0], row[2].replace("calm", "low")] for row in payload["voices"]]})

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10

    async def test_instructions_lead_to_a_reviewed_save_of_the_marked_voices(self):
        from textual.widgets import SelectionList, TextArea
        from epub_tts_narrator.renderer.cast_tui import CastApp, RevisionScreen
        app = CastApp(self.controller, title="Fixture Book", startup=False)
        async with app.run_test(size=(160, 45)) as pilot:
            await pilot.pause()
            await pilot.press("i")
            await pilot.pause()
            await pilot.press("down", "down", "enter")  # every voice without an accepted take
            await pilot.pause()
            app.screen.query_one("#editor", TextArea).text = "Make them lower"
            await pilot.press("ctrl+s")
            for _ in range(100):
                if isinstance(app.screen, RevisionScreen):
                    break
                await pilot.pause(0.05)
            self.assertIsInstance(app.screen, RevisionScreen)
            proposed = list(app.screen.changes)
            self.assertGreaterEqual(len(proposed), 2)
            self.assertIn("low", str(app.screen.query_one("#revision-detail").render()))
            await pilot.press("space")  # unmark the first voice
            await pilot.press("enter")
            await pilot.pause()
            self.controller.jobs.wait_idle(5)
        saved = [call[1][0] for call in self.session.calls if call[0] == "update_prompt"]
        self.assertEqual(saved, proposed[1:])

    async def test_chosen_voices_are_marked_and_revised_together(self):
        from textual.widgets import TextArea
        from epub_tts_narrator.renderer.cast_tui import CastApp, RevisionScreen
        from epub_tts_narrator.tui_widgets import MultiChoiceScreen
        requests = FakeRequests(lambda payload: {"d": [[row[0], row[2].replace("calm", "low")]
                                                       for row in payload["voices"]]})
        self.controller.requests_factory = lambda: requests
        app = CastApp(self.controller, title="Fixture Book", startup=False)
        async with app.run_test(size=(160, 45)) as pilot:
            await pilot.pause()
            await pilot.press("i", "down", "enter")  # voices I choose
            await pilot.pause()
            self.assertIsInstance(app.screen, MultiChoiceScreen)
            offered = [value for value, _ in app.screen.options]
            self.assertIn("v-ava-old", offered, "a clone's change can be revised")
            self.assertNotIn("v-fay", offered, "a shared voice is revised through the voice it uses")
            app.screen.dismiss(["v-ava", "v-ava-old"])
            await pilot.pause()
            self.assertIn("2 voice(s)", str(app.screen.title_text if hasattr(app.screen, "title_text") else ""))
            app.screen.query_one("#editor", TextArea).text = "Make the older Ava clearly older"
            await pilot.press("ctrl+s")
            for _ in range(100):
                if isinstance(app.screen, RevisionScreen):
                    break
                await pilot.pause(0.05)
            self.assertIsInstance(app.screen, RevisionScreen)
        [(system, payload)] = requests.calls
        self.assertEqual([row[1] for row in payload["voices"]], ["Ava", "Ava (older)"])
        self.assertIn(CLONES, system)


if __name__ == "__main__":
    unittest.main()
