"""The accent plan beside the open cast on the web: one plan, its changes seen by both pages (offline)."""

import json
import threading
import unittest

from epub_tts_narrator.renderer.accent_review import AccentController
from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.ui_flows import act, name_actions
from epub_tts_narrator.web.cast_surface import CastSurface
from epub_tts_narrator.web.flows import Lanes
from epub_tts_narrator.web.worker import Worker
from cast_tui_fixtures import FakePlayer, FakeSession, take, voice_row
from test_renderer_accent_review import PlannerCase, split


class _Conn:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(message)
        return True


class AccentsBesideCastTests(PlannerCase):
    def setUp(self):
        super().setUp()
        for screen in ("accents", "cast"):
            self.addCleanup(name_actions, {}, screen)
        planner = self.planner(split(("the harbor", "Scottish"), ("inland", "Welsh")))
        planner.propose()
        planner.save()
        self.first, *self.others = planner.accents()
        labels = {voice_id: planner.label(voice_id).split(" (")[0] for voice_id in planner.accents()}
        made = take("c1", selected=True)
        session = FakeSession([voice_row(voice_id, name, candidates=[made] if voice_id == self.first else (),
                                         selected=made if voice_id == self.first else None)
                               for voice_id, name in labels.items()], config=self.config)
        session.bundle = self.bundle
        self.ctl = CastController(session, FakePlayer(), config_path=None, describe_error=str)
        self.addCleanup(self.ctl.close)
        self.ctl.accent_factory = self.saved_plan
        self.ctl.refresh()
        self.plans = []
        self.worker = Worker(_Conn(), {"job_id": "job1", "config": None})
        self.cast = CastSurface("cast-1", "job-job1", self.ctl, title="The Book", audio_ref=lambda path: f"audio:{path}")
        self.cast.files = self.cast._files()
        self.cast.lanes = Lanes()
        self.addCleanup(self.cast.lanes.shutdown)
        self.worker.screens.append(self.cast)
        self.sessions = self.worker._sessions()
        self.addCleanup(self.worker._drop_accents, self.cast)

    def saved_plan(self):
        planner = self.planner()
        self.assertTrue(planner.load_saved())
        self.plans.append(AccentController(planner, describe_error=str))
        return self.plans[-1]

    def open(self):
        return self.worker.surfaces[self.worker.accents_beside("cast-1")["surface_id"]]

    def run_flow(self, surface, flow, answer=None, **target):
        response = self.sessions.start(surface, flow, target or None, surface.version())
        while answer is not None and response.get("ask"):
            response = self.sessions.answer(response["flow_id"], response["ask"]["ask_id"], answer)
        return response

    def edit(self, surface):
        """Move the first voice to the other group: an unsaved change."""
        with surface.lock:
            surface.controller.planner.move(self.first, 1)
        surface.redraw()

    def test_going_between_the_pages_keeps_one_plan(self):
        surface = self.open()
        self.edit(surface)
        self.assertIs(self.open(), surface)
        self.assertTrue(surface.snapshot()["dirty"])
        self.assertEqual(len(self.plans), 1)
        with self.assertRaises(LookupError):
            self.worker.accents_beside("another-cast")

    def test_each_character_leads_to_its_voice_and_its_group(self):
        surface = self.open()
        snapshot = surface.snapshot()
        slug = self.cast.slugs()[self.first]
        self.assertEqual(snapshot["beside"], "cast-1")
        group = surface.group(snapshot["places"][slug])
        self.assertEqual(group["lines"][0][0]["text"], "Scottish")
        member = next(item for item in group["members"] if item["voice_id"] == self.first)
        self.assertEqual((member["voice"]["slug"], member["voice"]["status"]), (slug, "accepted"))
        self.assertTrue(member["voice"]["audio"][0].startswith("audio:"))

    def test_a_groups_own_actions_are_offered_with_it(self):
        surface = self.open()
        offered = {flow["id"] for flow in surface.group("0")["flows"] if flow["available"]}
        self.assertLessEqual({"accent", "origin", "why", "move"}, offered)

    def test_the_cast_knows_of_unsaved_accents_and_keeps_the_book_as_it_is_meanwhile(self):
        surface = self.open()
        self.assertFalse(self.cast.snapshot()["accents_unsaved"])
        drawn = self.cast.snapshot()["drawn"]
        self.edit(surface)
        self.assertTrue(self.cast.snapshot()["accents_unsaved"])
        self.assertGreater(self.cast.snapshot()["drawn"], drawn, "the cast page is told")
        for action in ("merge", "rename", "ensemble", "take-in"):
            self.assertIn("accent plan has changes that are not saved", self.ctl.blocked(action), action)
        self.assertEqual(self.worker.close_screen(self.cast.surface_id)["unsaved"], ["the accent plan's changes"])
        self.assertFalse(self.cast.closed.is_set())
        self.assertFalse(self.worker.close_idle()["closed"])

    def test_discarding_reads_the_saved_plan_again(self):
        surface = self.open()
        self.assertFalse(next(flow for flow in surface.snapshot()["flows"] if flow["id"] == "discard")["available"])
        self.edit(surface)
        self.run_flow(surface, "discard", True)
        self.assertFalse(surface.snapshot()["dirty"])
        self.assertEqual(surface.controller.planner.accents()[self.first], "Scottish accent")
        self.assertFalse(self.cast.snapshot()["accents_unsaved"])
        self.assertIsNone(self.ctl.blocked("rename"))
        self.assertTrue(self.worker.close_idle()["closed"])

    def test_saving_reaches_the_cast_and_is_no_news_to_the_plan(self):
        surface = self.open()
        self.edit(surface)
        self.run_flow(surface, "save", True)
        self.assertFalse(surface.snapshot()["dirty"])
        self.assertIn("Saved the accent plan", json.dumps(self.cast.snapshot()["log"]))
        self.assertFalse(self.cast.outside())
        self.worker._accents_stale()
        self.assertEqual(len(self.plans), 1)

    def test_an_accent_changed_elsewhere_is_read_again_unless_the_plan_is_being_edited(self):
        from epub_tts_narrator.renderer.speech_traits import save_accent
        surface = self.open()
        self.edit(surface)
        save_accent(self.bundle, self.config, self.others[0], "Irish accent")
        self.assertTrue(self.cast.outside(), "the cast is drawn again")
        self.assertFalse(self.cast.outside(), "once")
        self.worker._accents_stale()
        self.assertTrue(surface.snapshot()["dirty"], "a person's unsaved changes stay")
        self.run_flow(surface, "discard", True)
        read = len(self.plans)
        save_accent(self.bundle, self.config, self.others[0], "Welsh accent")
        self.assertTrue(self.cast.outside())
        self.worker._accents_stale()
        self.assertEqual(len(self.plans), read + 1)

    def test_sentences_name_the_pages_buttons_not_keys(self):
        self.assertEqual(act("n", "accents"), "n")
        surface = self.open()
        self.assertEqual(act("n", "accents"), "“Ask for a new plan”")
        shown = json.dumps(surface.group("0"), ensure_ascii=False)
        self.assertNotIn("(a)", shown)
        self.assertNotIn("Why (w)", shown)

    def test_the_plan_closes_with_its_cast(self):
        surface = self.open()
        self.worker._drop_accents(self.cast)
        self.assertNotIn(surface.surface_id, self.worker.surfaces)
        self.assertIsNone(self.worker.accents)
        self.assertIsNot(self.open(), surface)

    def test_two_visitors_at_once_get_the_same_plan(self):
        found = []
        threads = [threading.Thread(target=lambda: found.append(self.open())) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual((len(found), len({id(item) for item in found})), (4, 1))


if __name__ == "__main__":
    unittest.main()
