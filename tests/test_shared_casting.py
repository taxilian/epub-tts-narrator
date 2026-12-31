"""The cast opened on the shared voices (``renderer/shared_casting``), with a throwaway library and no models."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from epub_tts_narrator import ui_flows
from epub_tts_narrator.renderer import cast_flows, shared_cast_flows, stored_audio
from epub_tts_narrator.renderer.common import read_json, write_json
from epub_tts_narrator.renderer.reference_parts import clips, recording_sha256, scripts
from epub_tts_narrator.renderer.shared_casting import (IN_USE, SharedCastController, SharedCastingSession, Workspace,
                                                       cast_id, names_library, shared_id)
from epub_tts_narrator.renderer.shared_voices import RECORD
from epub_tts_narrator.renderer.cast_tui_model import EffectsDraft, candidate_rows
from cast_tui_fixtures import FakePlayer
from test_shared_voices import SCRIPTS, SharedVoiceFixture


class SharedCastFixture(SharedVoiceFixture):
    """The two books and library of ``SharedVoiceFixture``, with its one shared voice opened in cast."""

    def setUp(self):
        super().setUp()
        self.published = self.publish_mara()
        self.notices, self.cloned = [], []

        def synthesize(text, voice, path, *, seed, direction=None, **_):
            self.cloned.append({"from": voice["voice_id"], "direction": direction})
            self.engine.write_audio(text, path, seed)
            return {}
        self.engine.synthesize = synthesize

    @contextlib.contextmanager
    def cast(self, *, models=True, reconcile=True):
        def forbidden(*args, **kwargs):
            raise AssertionError("No model is loaded for this")
        workspace = Workspace(self.config)
        with workspace.opened():
            session = SharedCastingSession(
                workspace, self.config, engine_factory=(lambda _: self.engine) if models else forbidden,
                verifier_factory=(lambda *args, **kwargs: self.verifier) if models else forbidden,
                designer_factory=forbidden, notify=self.notices.append)
            with contextlib.closing(session):
                if reconcile:
                    session.reconcile(check_audio=True)
                yield session

    @staticmethod
    def make(session, voice_id):
        """Make a take and put it in use, as a person does in two steps."""
        take = session.regenerate(voice_id, voice_designer="local")
        return session.accept(voice_id, take["candidate_id"])

    def shared_voice(self, name):
        return next(voice for voice in self.library.voices() if voice["name"] == name)


class SharedCastSessionTests(SharedCastFixture):
    def test_opening_lists_the_shared_voices_and_changes_none(self):
        before = self.snapshot(self.shared / self.published["id"])
        with self.cast(models=False) as session:
            row, = session.rows()
            self.assertEqual(session.reconcile(), [])
        self.assertEqual(self.snapshot(self.shared / self.published["id"]), before)
        self.assertEqual((row["characters"], row["description"], row["prompt"], row["accent"], row["speech_traits"]),
                         (["Dry contralto"], self.published["description"], self.published["description"],
                          self.published["accent"], self.published["speech_traits"]))
        self.assertEqual(scripts(row["selected"]), SCRIPTS)
        self.assertEqual(recording_sha256(row["selected"]), recording_sha256(self.published))
        for clip in clips(row["selected"]):
            self.assertEqual(stored_audio.locate(clip["reference_audio"]).suffix, ".flac")
        self.assertEqual(self.notices, [])

    def test_levelling_a_shared_voice_updates_it_in_place_without_a_model(self):
        from epub_tts_narrator.renderer.reference_levels import clip_loudness
        voice_id = cast_id(self.published["id"])
        with mock.patch("epub_tts_narrator.renderer.reference_levels.TARGET_LUFS", -30.0):
            with self.cast(models=False) as session:
                self.assertEqual([item["voice_id"] for item in session.uneven_samples()[0]], [voice_id])
                self.assertEqual(session.level_samples([voice_id]), [voice_id])
                self.assertEqual(session.reconcile(), ["Dry contralto"])
                self.assertEqual(session.reconcile(), [])
        now = self.library.load(self.published["id"])
        for clip in clips(now):
            self.assertAlmostEqual(clip_loudness(clip["reference_audio"])["lufs"], -30, delta=0.6)
        self.assertEqual((scripts(now), now["description"], now["accent"]),
                         (SCRIPTS, self.published["description"], self.published["accent"]))

    def test_a_new_take_updates_the_shared_voice_in_place_and_books_keep_theirs(self):
        voice_id = cast_id(self.published["id"])
        with contextlib.closing(self.session(self.second)) as book:
            book.import_shared_voice(self.other, self.published["id"], expected=self.published["sha256"])
        second = self.snapshot(Path(self.second["directory"]))
        with self.cast() as session:
            session.update_prompt(voice_id, prompt="A bright, quick tenor.", accent="Texan accent")
            self.assertEqual(session.reconcile(), ["Dry contralto"], "an accent is of the voice as it is")
            self.assertEqual(self.shared_voice("Dry contralto")["accent"], "Texan accent")
            self.assertEqual(self.shared_voice("Dry contralto")["description"], self.published["description"],
                             "the next take's description is not the accepted one's")
            self.make(session, voice_id)
            self.assertEqual(session.reconcile(), ["Dry contralto"])
            selected = session.store.load(voice_id)
        now = self.library.load(self.published["id"])
        self.assertEqual(recording_sha256(now), recording_sha256(selected))
        self.assertEqual((now["name"], now["description"], now["source"]),
                         ("Dry contralto", "A bright, quick tenor.", self.published["source"]))
        kept = [path for path in (self.shared / now["id"]).iterdir() if path.suffix == ".flac"]
        self.assertEqual(len(kept), len(clips(now)), "the old clips are gone, the new ones are one file each")
        self.assertEqual(self.snapshot(Path(self.second["directory"])), second, "no book changes")
        # An earlier take accepted again brings its description back with it.
        with self.cast() as session:
            first = next(take for take in session.rows()[0]["candidates"]
                         if recording_sha256(take) == recording_sha256(self.published))
            session.accept(voice_id, first["candidate_id"])
            session.reconcile()
        self.assertEqual(self.library.load(self.published["id"])["description"], self.published["description"])

    def test_a_voice_made_from_a_description_is_shared_once_it_has_a_take(self):
        with self.cast() as session:
            voice_id = session.add_voice(name="Old innkeeper", description="An old man, warm and slow.",
                                         accent="Welsh accent", speech_traits="Long pauses.", scripts=SCRIPTS)
            self.assertEqual(session.reconcile(), [])
            self.assertEqual([voice["name"] for voice in self.library.voices()], ["Dry contralto"])
            row = next(row for row in session.rows() if row["voice_id"] == voice_id)
            self.assertEqual((row["published"], row["reference_text"]), (False, SCRIPTS[0]))
            self.assertEqual([clip["text"] for clip in session.next_scripts(voice_id)["clips"]], SCRIPTS)
            self.make(session, voice_id)
            self.assertEqual(session.reconcile(), ["Old innkeeper"])
        made = self.shared_voice("Old innkeeper")
        self.assertEqual((made["id"], made["description"], made["accent"], made["speech_traits"], made["source"]),
                         (shared_id(voice_id), "An old man, warm and slow.", "Welsh accent", "Long pauses.",
                          {"kind": "made"}))
        with contextlib.closing(self.session(self.second)) as book:
            book.import_shared_voice(self.other, made["id"], expected=made["sha256"])

    def test_a_voice_made_from_another_and_one_made_from_that(self):
        base = self.snapshot(self.shared / self.published["id"])
        with self.cast() as session:
            first = session.add_changed(cast_id(self.published["id"]), name="Dry Scot", description="The same, Scottish.",
                                        direction="speaking naturally", accent="Scottish accent")
            self.make(session, first)
            second = session.add_changed(first, name="Old Dry Scot", description="The same, older.",
                                         direction="older, rougher", accent="Scottish accent")
            session.update_prompt(second, pitch=-2)
            self.make(session, second)
            self.assertEqual(sorted(session.reconcile()), ["Dry Scot", "Old Dry Scot"])
            self.assertEqual(session.made_from(first), ["Old Dry Scot"])
        self.assertIn("Scottish accent", self.cloned[0]["direction"])
        self.assertIn("Older, rougher", self.cloned[1]["direction"])
        self.assertEqual(self.snapshot(self.shared / self.published["id"]), base, "the original is not changed")
        made = self.shared_voice("Old Dry Scot")
        self.assertEqual((made["accent"], made["description"], made["source"]),
                         ("Scottish accent", "The same, older.", {"kind": "changed", "voice": "Dry Scot"}))
        with self.cast() as session:
            session.remove_voice(first)
            self.assertEqual(session.reconcile(), [])
            row = next(row for row in session.rows() if row["voice_id"] == second)
            self.assertIsNone(row["derived_from"], "it is a voice of its own now")
            self.assertEqual(recording_sha256(row["selected"]), recording_sha256(made))
            self.assertEqual(row["prompt"], "The same, older.")
        self.assertEqual({voice["name"] for voice in self.library.voices()}, {"Dry contralto", "Old Dry Scot"})
        self.assertEqual(self.shared_voice("Old Dry Scot")["sha256"], made["sha256"])

    def test_changes_made_elsewhere_are_taken_over(self):
        voice_id = cast_id(self.published["id"])
        with self.cast(models=False) as session:
            self.library.edit(self.published["id"], name="Harsh contralto", description="Harsher.")
            self.publish_mara(name="Another")
            session.reconcile()
            self.assertEqual({row["characters"][0]: row["description"] for row in session.rows()},
                             {"Harsh contralto": "Harsher.", "Another": "Low, dry and a little harsh."})
            self.library.remove(self.published["id"])
            session.reconcile()
            self.assertEqual([row["characters"] for row in session.rows()], [["Another"]])
            self.assertFalse(session.store.folder(voice_id).exists(), "its takes go with it")
            self.assertIn("“Harsh contralto” was removed", self.notices[-1])
            session.describe_voice(session.rows()[0]["voice_id"], name="Renamed", description="Said anew.")
        self.assertEqual([(voice["name"], voice["description"]) for voice in self.library.voices()],
                         [("Renamed", "Said anew.")])

    def test_a_damaged_voice_is_left_out_and_left_alone(self):
        record = self.shared / self.published["id"] / RECORD
        write_json(record, {**read_json(record), "name": "Changed by hand"})
        before = self.snapshot(self.shared / self.published["id"])
        with self.cast(models=False) as session:
            self.assertEqual(session.rows(), [])
            session.reconcile()
        self.assertEqual(self.snapshot(self.shared / self.published["id"]), before)
        self.assertEqual(len(self.notices), 1)
        self.assertIn("cannot be used and is left out", self.notices[0])

    def test_names_are_unique_and_a_base_needs_a_recording(self):
        with self.cast(models=False) as session:
            with self.assertRaisesRegex(ValueError, "already a shared voice named “Dry contralto”"):
                session.add_voice(name="dry  contralto", description="x")
            voice_id = session.add_voice(name="New", description="Quiet.")
            with self.assertRaisesRegex(ValueError, "no accepted take to start from"):
                session.add_changed(voice_id, name="Newer", description="x", direction="older")
            session.remove_voice(voice_id)
            self.assertEqual(len(session.rows()), 1)

    def test_one_program_at_a_time_opens_them(self):
        with self.cast(models=False):
            self.assertEqual(Workspace(self.config).in_use(), IN_USE)
            with self.assertRaisesRegex(ValueError, "open in cast in another window"), Workspace(self.config).opened():
                pass
        self.assertIsNone(Workspace(self.config).in_use())

    def test_it_uses_the_speech_server_exactly_when_a_books_cast_does(self):
        from epub_tts_narrator.renderer.served_designers import uses_speech_server
        from epub_tts_narrator.renderer.shared_casting import workspace_config
        config = {**self.config, "_config_path": str(self.root / "studio.toml"), "engine": {"type": "drama3_mlx"}}
        for auto_start in (True, False):
            config["server"] = {"auto_start": auto_start}
            self.assertEqual([uses_speech_server(config), uses_speech_server(workspace_config(config))],
                             [auto_start, auto_start])

    def test_the_folder_is_named_like_a_book(self):
        self.assertTrue(names_library(self.shared, self.config))
        self.assertTrue(names_library("shared-voices", self.config))
        self.assertFalse(names_library(self.first["directory"], self.config))


class SharedCastFlowTests(SharedCastFixture):
    """The shared flows over the controller: what a person is asked, and what is then made."""

    @contextlib.contextmanager
    def controller(self, **options):
        with self.cast(reconcile=False) as session:
            controller = SharedCastController(session, FakePlayer(), describe_error=str, **options)
            controller.startup(playback_copies=False)
            self.assertTrue(controller.jobs.wait_idle(20))
            try:
                yield controller
            finally:
                controller.close()

    def answer(self, controller, flow_id, answers, voice_id=None, take=None, flows=None):
        """Run a flow with ``answers`` (a value, or a function of the question), then wait for its jobs."""
        asked = []
        flow, item = ui_flows.begin((flows or controller.flows)[flow_id].flow, controller,
                                    {"voice_id": voice_id, "take": take, "job": None})
        for answer in answers:
            self.assertIsInstance(item, ui_flows.Ask, getattr(item, "reason", item))
            asked.append(item)
            item = flow.answer(answer(item) if callable(answer) else answer)
        if isinstance(item, ui_flows.Run):
            item.work()
            self.assertTrue(controller.jobs.wait_idle(30))
            self.assertEqual([job.error for job in controller.jobs.failures()], [])
            controller.refresh()
        return asked, item

    @staticmethod
    def row(controller, name):
        return next(row for row in controller.rows if row["characters"] == [name])

    def use_newest(self, controller, name, *answers):
        row = self.row(controller, name)
        return self.answer(controller, "accept", answers or [True], row["voice_id"], row["candidates"][-1]["candidate_id"])

    def test_tries_are_compared_one_is_kept_and_the_rest_discarded(self):
        base = cast_id(self.published["id"])
        with self.controller() as controller:
            self.answer(controller, "new_voice", ["voice", base, "Deep one", "Texan accent", "Deeper.", "drama3",
                                                  "slower", "-2"])
            voice_id = self.row(controller, "Deep one")["voice_id"]
            self.answer(controller, "generate", ["drama3", "older, rougher", "-4"], voice_id)
            row = self.row(controller, "Deep one")
            first, second = [take["candidate_id"] for take in row["candidates"]]
            self.assertIsNone(row["selected"], "a try is not used until a person says so")
            self.assertEqual([voice["name"] for voice in self.library.voices()], ["Dry contralto"])
            self.assertEqual(controller.status(row)[0], "pending")
            self.assertIn("2 takes, none kept yet", controller.status(row)[1])
            self.assertEqual([take["designer"] for take in candidate_rows(row)],
                             ["Drama 3: slower, 2 semitones lower", "Drama 3: older, rougher, 4 semitones lower"])
            # A third starts from the first one's settings, and still from the original recording.
            asked, _ = self.answer(controller, "again", ["drama3", lambda ask: ask.initial, "-3"], voice_id, first)
            self.assertEqual((asked[1].initial, asked[2].initial), ("slower", "-2"))
            row = self.row(controller, "Deep one")
            made = [take["creation"]["derived_from"] for take in row["candidates"]]
            self.assertEqual([(item["instruction"], item["pitch"]) for item in made],
                             [("slower", -2), ("older, rougher", -4), ("slower", -3)])
            self.assertEqual({item["reference_sha256"] for item in made},
                             {recording_sha256(controller.row(base)["selected"])})
            asked, _ = self.answer(controller, "original", [None], voice_id)
            self.assertEqual(asked[0].audio, controller.sample(controller.row(base)))
            # One bad try goes at once, with the folder it was made in.
            third = row["candidates"][-1]["candidate_id"]
            work = Path(controller.session.config["render"]["work_dir"]) / "casting-candidates"
            before = {path.name for path in work.iterdir()}
            asked, _ = self.answer(controller, "discard", [True], voice_id, third)
            self.assertTrue(asked[0].danger)
            self.assertEqual(before - {path.name for path in work.iterdir()},
                             {row["candidates"][-1]["creation"]["request_hash"]})
            # The first is used, and the next try starts from it; the other goes with it.
            asked, _ = self.answer(controller, "accept", ["discard"], voice_id, first)
            row = self.row(controller, "Deep one")
            self.assertEqual([take["candidate_id"] for take in row["candidates"]], [first])
            self.assertEqual((row["prompt"], row["pitch"]), ("slower", -2))
            self.assertNotIn(second, str(asked[0].choices))
            shared = self.shared_voice("Deep one")
            self.assertEqual(recording_sha256(shared), recording_sha256(row["selected"]))
            # Trying on leaves the shared voice alone, and what is in use cannot be discarded.
            self.answer(controller, "generate", ["drama3", "gruff", "0"], voice_id)
            self.assertEqual(self.shared_voice("Deep one"), shared)
            self.assertIn("1 other take to compare or discard", controller.status(self.row(controller, "Deep one"))[1])
            _, ending = self.answer(controller, "discard", [], voice_id, first)
            self.assertIn("voice in use", ending.reason)
            with self.assertRaisesRegex(ValueError, "in use"):
                controller.session.discard_takes(voice_id, [first])
            self.answer(controller, "discard_others", [True], voice_id)
            self.assertEqual(len(self.row(controller, "Deep one")["candidates"]), 1)
            self.assertEqual(self.shared_voice("Deep one"), shared)

    def test_any_take_can_be_modified_into_another_and_that_one_again(self):
        voice_id = cast_id(self.published["id"])
        with self.controller() as controller:
            before, first = self.shared_voice("Dry contralto"), controller.row(voice_id)["selected"]
            asked, _ = self.answer(controller, "modify", ["drama3", "gruff", "-3"], voice_id, first["candidate_id"])
            self.assertIn("from this take with", asked[0].title)
            self.assertIn("one clip, where this take has 3", next(o.detail for o in asked[0].choices if o.value == "drama3"))
            self.assertIn("this recording only", asked[1].help)
            self.assertEqual((asked[1].initial, asked[2].initial), ("speaking naturally", "0"))
            row = controller.row(voice_id)
            second = row["candidates"][-1]
            self.assertEqual(row["selected"]["candidate_id"], first["candidate_id"], "it is only another take")
            self.assertEqual(self.shared_voice("Dry contralto"), before)
            made = second["creation"]
            self.assertEqual((made["modified_from"]["candidate_id"], made["modified_from"]["reference_sha256"],
                              made["modified_from"]["instruction"], made["modified_from"]["pitch"]),
                             (first["candidate_id"], recording_sha256(first), "gruff", -3))
            self.assertNotIn("derived_from", made, "it is still a voice of its own")
            self.assertEqual(scripts(second), SCRIPTS[:1], "the words of the take it is from")
            self.assertEqual((row["prompt"], row["pitch"], row["derived_from"]), (self.published["description"], None, None))
            shown = candidate_rows(row)
            self.assertEqual(shown[-1]["designer"], f"from the take of {shown[0]['created']}, Drama 3: gruff, "
                                                    "3 semitones lower")
            # A modified take can be modified again, and its settings tried again from the take it is from.
            self.answer(controller, "modify", ["drama3", "slower", "0"], voice_id, second["candidate_id"])
            asked, _ = self.answer(controller, "again", ["drama3", "very gruff", lambda ask: ask.initial], voice_id,
                                   second["candidate_id"])
            self.assertEqual((asked[1].initial, asked[2].initial), ("gruff", "-3"))
            third, fourth = [take["creation"]["modified_from"] for take in controller.row(voice_id)["candidates"][-2:]]
            self.assertEqual((third["candidate_id"], fourth["candidate_id"]),
                             (second["candidate_id"], first["candidate_id"]))
            # Used, it is the shared voice; the one it came from may go, and it says so.
            self.answer(controller, "accept", ["discard"], voice_id, second["candidate_id"])
            row = controller.row(voice_id)
            self.assertEqual([take["candidate_id"] for take in row["candidates"]], [second["candidate_id"]])
            self.assertIn("from a take since discarded, Drama 3: gruff", candidate_rows(row)[0]["designer"])
            now = self.shared_voice("Dry contralto")
            self.assertEqual(recording_sha256(now), recording_sha256(second))
            self.assertEqual(now["description"], before["description"])
            _, ending = self.answer(controller, "again", [], voice_id, second["candidate_id"])
            self.assertIn("is gone", ending.reason)

    def test_a_changed_voices_modified_take_still_belongs_to_its_original(self):
        base = cast_id(self.published["id"])
        with self.controller() as controller:
            self.answer(controller, "new_voice", ["voice", base, "Deep one", "Texan accent", "Deeper.", "drama3",
                                                  "older, rougher", "-2"])
            voice_id = self.row(controller, "Deep one")["voice_id"]
            first, = self.row(controller, "Deep one")["candidates"]
            self.answer(controller, "modify", ["drama3", "slower", "0"], voice_id, first["candidate_id"])
            second = self.row(controller, "Deep one")["candidates"][-1]
            self.assertEqual(second["creation"]["derived_from"], first["creation"]["derived_from"])
            self.assertEqual(second["creation"]["modified_from"]["reference_sha256"], recording_sha256(first))
            self.use_newest(controller, "Deep one", "keep")
            row = self.row(controller, "Deep one")
            self.assertEqual((row["selected"]["candidate_id"], row["clone_stale"], row["prompt"], row["pitch"]),
                             (second["candidate_id"], False, "older, rougher", -2),
                             "g still starts from the original, with the settings that made it")
            # Its pitch is moved in the modified recording; cloning the original again would lose the change.
            self.assertFalse(EffectsDraft(row).recloned)
            with mock.patch("epub_tts_narrator.renderer.pitch_shift.shifted_reference", side_effect=RuntimeError("shifting")) \
                    as shift, self.assertRaisesRegex(RuntimeError, "shifting"):
                controller.session.shift_pitch(voice_id, -2)
            self.assertEqual(recording_sha256(shift.call_args.args[0]), recording_sha256(second))

    def test_a_shifted_recording_keeps_the_take_it_was_shifted_from(self):
        voice_id = cast_id(self.published["id"])
        with self.controller() as controller:
            source, = controller.row(voice_id)["candidates"]
            shifted = controller.session.shift_pitch(voice_id, -2)["candidate_id"]
            controller.refresh()
            self.assertEqual(controller.other_takes(controller.row(voice_id)), [])
            with self.assertRaisesRegex(ValueError, "pitch shifted"):
                controller.session.discard_takes(voice_id, [source["candidate_id"]])
            self.assertEqual(controller.row(voice_id)["selected"]["candidate_id"], shifted)

    def test_a_new_voice_from_a_description(self):
        with self.controller() as controller:
            asked, ending = self.answer(controller, "new_voice", [
                "description", "Old innkeeper", "An old man, warm and slow, with a Welsh accent.",
                lambda ask: ask.initial, "Long pauses.", "own", *SCRIPTS, "local"])
            self.assertIsInstance(ending, ui_flows.Run)
            self.assertIn("Welsh accent", asked[3].initial, "the accent the description names is offered")
            self.assertEqual([option.value for option in asked[-1].choices if option.detail], ["local", "later"])
            self.assertFalse(self.row(controller, "Old innkeeper")["published"])
            self.use_newest(controller, "Old innkeeper")
            self.assertTrue(self.row(controller, "Old innkeeper")["published"])
            self.assertIn("“Old innkeeper” is a shared voice now: any book can import it",
                          [text for _, _, text in controller.messages])
        self.assertEqual(self.shared_voice("Old innkeeper")["speech_traits"], "Long pauses.")

    def test_a_new_voice_waits_until_it_is_generated(self):
        with self.controller() as controller:
            self.answer(controller, "new_voice", ["description", "Quiet one", "Soft.", "", "", "own", SCRIPTS[0], "", "later"])
            row = next(row for row in controller.rows if row["characters"] == ["Quiet one"])
            self.assertFalse(row["published"])
            self.assertIn(("Shared", "Not yet: it becomes a shared voice once you use one of its takes", ""),
                          controller.details(row))
            self.assertEqual(row["reference_clips"]["count"], 1)
            with self.assertRaisesRegex(ValueError, "already a shared voice"):
                flow, _ = ui_flows.begin(shared_cast_flows.new_voice, controller, None)
                flow.answer("description")
                flow.answer("QUIET ONE")

    def test_a_new_voice_from_another_with_another_accent(self):
        with self.controller() as controller:
            base = cast_id(self.published["id"])
            asked, ending = self.answer(controller, "new_voice", [
                "voice", base, "Dry Texan", "Texan accent", lambda ask: ask.initial, "drama3",
                lambda ask: ask.initial, "2"], voice_id=base)
            self.assertIsInstance(ending, ui_flows.Run)
            self.assertEqual((asked[3].initial, asked[4].initial),
                             (self.published["accent"], self.published["description"]))
            self.assertNotIn("in the book", asked[6].help)
            row = next(row for row in controller.rows if row["characters"] == ["Dry Texan"])
            self.assertEqual((row["pitch"], row["accent"], row["speech_traits"]),
                             (2, "Texan accent", self.published["speech_traits"]))
            details = {title: text for title, text, _ in controller.details(row)}
            self.assertEqual(details["Derived from"], "Dry contralto")
            self.assertFalse({"Characters", "Your notes", "Voice ID", "Sharing"} & set(details))
            self.use_newest(controller, "Dry Texan")
        self.assertEqual(self.shared_voice("Dry Texan")["source"], {"kind": "changed", "voice": "Dry contralto"})

    def test_the_zonos3_ways_are_offered_with_the_new_accent_in_the_instruction(self):
        from epub_tts_narrator.renderer.zonos_voice import SMALL
        with self.controller() as controller, mock.patch.object(
                cast_flows, "not_installed", return_value=None):
            made = []
            controller.session.regenerate = lambda voice_id, **_: made.append(controller.session._draft(
                voice_id, None)["tuning"])
            asked, _ = self.answer(controller, "new_voice", [
                "voice", cast_id(self.published["id"]), "Dry Texan", "Texan accent", "Texan.", SMALL,
                lambda ask: ask.initial, lambda ask: ask.choices[0].value])
            self.assertEqual(len(asked[5].choices), 3)
            self.assertFalse(any(option.disabled for option in asked[5].choices))
            self.assertEqual(asked[6].initial, "The same person, speaking with a Texan accent.")
            self.assertEqual((made[0]["engine"], made[0]["values"]["instruction"]), (SMALL, asked[6].initial))

    def test_a_model_that_is_not_installed_is_explained_without_losing_what_was_typed(self):
        from epub_tts_narrator.renderer.zonos_voice import MINI
        base = cast_id(self.published["id"])
        begun = {"moss": ("description", "Old innkeeper", "Slow.", "", "", "own", *SCRIPTS),
                 MINI: ("voice", base, "Dry Texan", "Texan accent", "Texan.")}
        with self.controller() as controller, mock.patch.object(
                cast_flows, "not_installed", return_value="It is missing:\nhf download it"):
            for chosen, answers in begun.items():
                with self.subTest(chosen=chosen):
                    flow, item = ui_flows.begin(shared_cast_flows.new_voice, controller, None)
                    for answer in answers:
                        item = flow.answer(answer)
                    self.assertIn("(not installed)", next(o.label for o in item.choices if o.value == chosen))
                    title, item = item.title, flow.answer(chosen)
                    self.assertEqual(item.title, title, "asked again")
                    self.assertIn("is not installed on this Mac", item.help)
                    self.assertIn("hf download it", [text for _, _, text in controller.messages])
            self.assertEqual(len(controller.rows), 1, "nothing was added")

    def test_only_drama_3_is_said_to_record_one_clip(self):
        from epub_tts_narrator.renderer.local_designers import SPECS
        from epub_tts_narrator.renderer.reference_clips import keeps_one_voice
        self.assertTrue(all(keeps_one_voice({"engine": spec.engine}) for spec in SPECS.values()))

    def test_a_voice_whose_making_failed_stays_to_be_tried_again(self):
        self.engine.error = RuntimeError("the designer is away")
        with self.controller() as controller:
            flow, item = ui_flows.begin(shared_cast_flows.new_voice, controller, None)
            for answer in ("description", "Unlucky", "Soft.", "", "", "own", SCRIPTS[0], "", "local"):
                item = flow.answer(answer)
            item.work()
            self.assertTrue(controller.jobs.wait_idle(30))
            controller.refresh()
            row = next(row for row in controller.rows if row["characters"] == ["Unlucky"])
            self.assertEqual(controller.status(row)[0], "failed")
            self.engine.error = None
            controller.retry(controller.failures()[-1].job_id)
            self.assertTrue(controller.jobs.wait_idle(30))
            controller.refresh()
            self.use_newest(controller, "Unlucky")
        self.assertTrue(self.shared_voice("Unlucky"))

    def test_names_descriptions_and_removal(self):
        voice_id = cast_id(self.published["id"])
        with self.controller() as controller:
            self.answer(controller, "rename_voice", ["Harsh contralto"], voice_id)
            self.answer(controller, "describe", ["Harsh, for villains."], voice_id)
            voice, = self.library.voices()
            self.assertEqual((voice["name"], voice["description"]), ("Harsh contralto", "Harsh, for villains."))
            asked, _ = self.answer(controller, "remove_voice", [True], voice_id)
            self.assertTrue(asked[0].danger)
            self.assertEqual((self.library.voices(), controller.rows), ([], []))
            self.assertIn("There are no shared voices yet", controller.empty_words())
            self.assertNotIn("to_book", controller.flows, "opened on their own, there is no book to go back to")

    def test_the_actions_that_need_a_book_are_left_out(self):
        self.assertEqual(set(cast_flows.FLOWS) - set(shared_cast_flows.FLOWS),
                         {"remove_unused", "try", "try_take", "notes", "follow_notes", "accents", "share", "stop_sharing", "from_book", "publish",
                          "import_voice", "shared_library", "clone", "merge", "rename", "lines", "ensemble", "pronounce"})
        keys = [key for spec in shared_cast_flows.FLOWS.values() for key in spec.keys.split(",") if key]
        self.assertEqual(len(keys), len(set(keys)), "one action for each key")

    def test_a_book_uses_a_new_take_at_once_and_can_discard_the_others(self):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        with contextlib.closing(self.session(self.first)) as session:
            controller = CastController(session, FakePlayer(), describe_error=str)
            controller.startup(playback_copies=False)
            self.assertTrue(controller.jobs.wait_idle(20))
            row = next(row for row in controller.rows if row["selected"] is not None and not row["derived_from"])
            voice_id, first = row["voice_id"], row["selected"]["candidate_id"]
            session.regenerate(voice_id, voice_designer="local")
            controller.refresh()
            row = controller.row(voice_id)
            newest = row["selected"]["candidate_id"]
            self.assertNotEqual(newest, first)
            self.assertNotIn("to compare", controller.status(row)[1])
            asked, _ = self.answer(controller, "discard_others", [True], voice_id, flows=cast_flows.FLOWS)
            self.assertIn("1 other take", asked[0].message)
            self.assertEqual([take["candidate_id"] for take in controller.row(voice_id)["candidates"]], [newest])
            # Modifying one is a try in a book too, and changes no line's direction.
            from epub_tts_narrator.renderer.workflow import line_cues
            cues = line_cues(session.bundle, session.config, store=session.store)
            self.answer(controller, "modify", ["drama3", "gruff", "0"], voice_id, newest, flows=cast_flows.FLOWS)
            row = controller.row(voice_id)
            self.assertEqual((len(row["candidates"]), row["selected"]["candidate_id"]), (2, newest))
            self.assertIn("not in use yet", controller.messages[-1][2] + controller.messages[-2][2])
            session.accept(voice_id, row["candidates"][-1]["candidate_id"])
            self.assertEqual(line_cues(session.bundle, session.config, store=session.store), cues)
            controller.refresh()
            row = controller.row(voice_id)
            self.assertIn("uses another voice's", controller.modify_refused({**row, "canonical_voice_id": "other"}))
            controller.close()

    def test_a_failed_take_is_discarded_with_its_audio(self):
        voice_id = cast_id(self.published["id"])
        with self.controller() as controller:
            heard = self.verifier.transcribe
            self.verifier.transcribe = lambda path: {**heard(path), "text": "Invented unrelated words.", "segments": []}
            with self.assertRaises(Exception):
                controller.session.regenerate(voice_id, voice_designer="local")
            self.verifier.transcribe = heard
            controller.refresh()
            failed = controller.row(voice_id)["rejected"]
            self.assertTrue(failed)
            _, ending = self.answer(controller, "modify", [], voice_id, failed[0]["take_id"])
            self.assertIn("failed verification", ending.reason)
            folder = Path(failed[0]["attempt_file"]).parent
            self.answer(controller, "discard_others", [True], voice_id)
            self.assertEqual(controller.row(voice_id)["rejected"], [])
            self.assertFalse(folder.exists())
            self.assertEqual(len(controller.row(voice_id)["candidates"]), 1)

    def test_a_books_cast_opens_them_and_comes_back(self):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        with contextlib.closing(self.session(self.first)) as session:
            controller = CastController(session, FakePlayer(), describe_error=str)
            flow, item = ui_flows.begin(cast_flows.shared_library, controller, None)
            item = flow.answer(item.compute())
            self.assertEqual(item.choices[0].value, "")
            self.assertEqual(flow.answer("").value, {"cast": "shared"})
            with self.cast(models=False):
                with self.assertRaisesRegex(ValueError, "open in cast in another window"):
                    controller.open_cast("shared")
                self.assertFalse(controller.reopen)
            controller.open_cast("shared")
            self.assertTrue(controller.ready_to_reopen())
            controller.close()
        with self.controller(book="Journey 1") as shared:
            _, ending = self.answer(shared, "to_book", [])
            self.assertEqual(ending.value, {"cast": "book"})


class SharedCastScreenTests(SharedCastFixture, unittest.IsolatedAsyncioTestCase):
    async def until(self, pilot, ready):
        for _ in range(600):
            await pilot.pause(0.02)
            if ready():
                return
        self.fail("the screen did not get there")

    async def test_the_terminal_screen(self):
        from epub_tts_narrator.renderer.cast_tui import SharedCastApp
        from epub_tts_narrator.tui_widgets import ChoiceScreen, KeysScreen, TextEditScreen
        with self.cast(reconcile=False) as session:
            controller = SharedCastController(session, FakePlayer(), describe_error=str, book="Journey 1")
            app = SharedCastApp(controller, title="Shared voices")
            async with app.run_test(size=(160, 45)) as pilot:
                await self.until(pilot, lambda: controller.rows and not controller.busy())
                for key in ("F", "S", "I", "J", "K", "L", "C", "w", "H", "v"):
                    await pilot.press(key)
                    await pilot.pause()
                self.assertEqual(len(app.screen_stack), 1, "no action of a book")
                await pilot.press("question_mark")
                await self.until(pilot, lambda: isinstance(app.screen, KeysScreen))
                keys = dict(app.screen.rows)
                self.assertTrue(keys["n"].startswith("New voice"))
                self.assertTrue(keys["d"].startswith("Remove"))
                self.assertTrue({"Y", "u", "z", "Z", "O"} <= set(keys))
                self.assertFalse({"J", "K", "H", "w"} & set(keys))
                await pilot.press("escape")
                await pilot.press("n")
                await self.until(pilot, lambda: isinstance(app.screen, ChoiceScreen))
                await pilot.press("escape")
                await self.until(pilot, lambda: len(app.screen_stack) == 1)
                await pilot.press("N")
                await self.until(pilot, lambda: isinstance(app.screen, TextEditScreen))
                await pilot.press("escape")
                await self.until(pilot, lambda: len(app.screen_stack) == 1)
                await pilot.press("E")
                await self.until(pilot, lambda: len(app.screen_stack) == 2)
                self.assertEqual(app.screen.draft.FIELDS, ("pitch",))
                await pilot.press("escape")
                await self.until(pilot, lambda: len(app.screen_stack) == 1)
                await pilot.press("V")
                await self.until(pilot, lambda: not app.is_running)
            self.assertEqual(controller.open_next, "book")
            controller.close()


class SharedCastCommandTests(SharedCastFixture):
    """``cast shared-voices`` and ``V`` through the command, with a front end that answers at once."""

    def run_cast(self, path, screens, *options):
        """Run ``cast PATH``; ``screens``: what the front end does with each controller, in the order they open."""
        from epub_tts_narrator.renderer import cli
        from epub_tts_narrator.tui_support import surface_host
        opened, remaining = [], list(screens)

        def host(kind, controller, *, title="", **_):
            opened.append(title)
            controller.startup(playback_copies=False)
            self.assertTrue(controller.jobs.wait_idle(20))
            remaining.pop(0)(controller)
            self.assertTrue(controller.jobs.wait_idle(20))
        config = {**self.config, "_config_path": None}
        with mock.patch.object(cli, "load_config", return_value=config), surface_host(host):
            code = cli.main(["cast", str(path), *options], in_shell=True)
        self.assertEqual(remaining, [])
        return code, opened

    def test_opened_directly_and_from_a_book_and_back(self):
        self.assertEqual(self.run_cast(self.shared, [lambda controller: None]), (0, ["Shared voices"]))
        prepare = [lambda controller: controller.open_cast("shared"), lambda controller: controller.open_cast("book"),
                   lambda controller: None]
        self.assertEqual(self.run_cast(self.first["directory"], prepare),
                         (0, ["Journey 1", "Shared voices", "Journey 1"]))
        self.assertIsNone(Workspace(self.config).in_use())

    def test_the_first_voice_can_be_made_here(self):
        self.library.remove(self.published["id"])
        self.config["voices"]["shared_directory"] = str(self.root / "new-shared-voices")
        seen = []
        self.assertEqual(self.run_cast(self.root / "new-shared-voices",
                                       [lambda controller: seen.append(controller.empty_words())])[0], 0)
        self.assertIn("There are no shared voices yet", seen[0])

    def test_listing_and_what_it_refuses(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(self.run_cast(self.shared, [], "--action", "list")[0], 0)
        self.assertEqual([row["label"] for row in json.loads(output.getvalue())], ["Dry contralto"])
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(self.run_cast(self.shared, [], "--action", "generate-missing")[0], 2)
        self.assertIn("works on a book", errors.getvalue())


class SharedCastWebTests(SharedCastFixture):
    """The shared voices on the web page: the cast's own page, on its own address."""

    def surface(self, controller):
        from epub_tts_narrator.web.cast_surface import CastSurface
        from epub_tts_narrator.web.flows import FlowSessions, Lanes
        from tests.test_web_cast import _Audio, _Hub, _Surfaces
        surface = CastSurface("cast-1", "job-1", controller, title="Shared voices", audio_ref=str)
        surface.lanes = Lanes()
        self.addCleanup(surface.lanes.shutdown)
        return surface, FlowSessions(_Hub(), _Audio(), _Surfaces())

    def test_the_page_lists_them_with_their_own_actions_and_follows_other_programs(self):
        with self.cast(reconcile=False) as session:
            controller = SharedCastController(session, FakePlayer(), describe_error=str)
            surface, sessions = self.surface(controller)
            surface.opening()
            self.assertTrue(controller.jobs.wait_idle(20))
            snapshot = surface.snapshot()
            self.assertEqual(([row["label"] for row in snapshot["rows"]], snapshot["in_book"], snapshot["undecided"]),
                             (["Dry contralto"], False, []))
            offered = {row["id"] for row in snapshot["flows"]}
            self.assertLessEqual({"new_voice", "describe", "remove_voice", "generate"}, offered)
            self.assertFalse({"share", "merge", "publish", "import_voice"} & offered)
            voice = surface.voice(snapshot["rows"][0]["voice_id"])
            self.assertEqual(len(voice["takes"][0]["audio"]), 3)
            labels = {row["id"]: row["label"] for row in voice["flows"] if row["available"]}
            self.assertEqual((labels["generate"], labels["remove_voice"], labels["discard"]),
                             ("Make another take", "Remove this voice", "Discard"))
            self.assertFalse({"original", "again", "discard_others"} & set(labels), "made from no other voice, one take")
            self.assertIn("modify", voice["takes"][0]["actions"])
            self.assertNotIn("again", voice["takes"][0]["actions"])
            made = session.add_changed(voice["voice_id"], name="Deep one", description="Deeper.", direction="slower",
                                       accent="Texan accent")
            session.regenerate(made)
            controller.refresh()
            labels = {row["id"]: row["label"] for row in surface.voice(made)["flows"] if row["available"]}
            self.assertEqual((labels["generate"], labels["again"], labels["original"], labels["accept"]),
                             ("Try again from Dry contralto", "Change and try again", "▶ The original", "Use this one"))
            self.assertNotIn("discard_others", labels, "none is in use yet")
            controller.session.remove_voice(made)
            controller.refresh()
            surface.refreshed()
            self.assertFalse(surface.outside(), "nothing changed elsewhere")
            self.library.edit(self.published["id"], name="Harsh contralto")
            self.assertTrue(surface.outside())
            surface.refreshed()
            self.assertEqual([row["label"] for row in surface.snapshot()["rows"]], ["Harsh contralto"])
            self.assertFalse(surface.outside())
            target = {"voice_id": None, "take": None, "job": None}
            asked = sessions.start(surface, "new_voice", target, surface.version())
            self.assertEqual(asked["ask"]["kind"], "choice")
            controller.close()

    def test_a_books_cast_leads_there_and_stays_open(self):
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        with contextlib.closing(self.session(self.first)) as session:
            controller = CastController(session, FakePlayer(), describe_error=str)
            surface, _ = self.surface(controller)
            result = surface.result("shared_library", ui_flows.Done(value={"cast": "shared"}), None)
            self.assertEqual((result["page"], result["value"], result["kind"]), ("shared-voices", None, "done"))
            self.assertFalse(surface.closed.is_set())
            controller.close()

    def test_its_address_opens_one_cast_in_its_own_process(self):
        from epub_tts_narrator.web import catalog
        from epub_tts_narrator.web.audio import AudioTokens
        from epub_tts_narrator.web.jobs import Jobs
        from tests.test_web import settings_for
        from tests.test_web_cast import _Hub
        from tests.test_web_jobs import wait_for
        (self.root / "runs").mkdir()
        config = self.root / "epub-tts-narrator.toml"
        config.write_text(f'''[web]
library = ["runs"]
[voices]
shared_directory = "shared-voices"
[verification]
model = "{self.root / 'no-verifier'}"
[engine]
checkpoint = "{self.root / 'no-engine'}"
''', encoding="utf-8")
        settings = settings_for(self.root, shared_voices=self.shared)
        jobs = Jobs(hub=_Hub(), settings=settings, audio=AudioTokens())
        self.addCleanup(jobs.shutdown)
        before = self.snapshot(self.shared / self.published["id"])
        opened = jobs.open_view("cast", "shared-voices")
        self.assertEqual((opened["view_kind"], opened["books"]), ("cast", ["shared-voices"]))
        job = jobs.get(opened["job_id"])
        self.assertTrue(wait_for(lambda: job.surfaces or not job.running, 60))
        self.assertTrue(job.surfaces, job.snapshot(0))
        self.assertEqual(jobs.open_view("cast", "shared-voices")["job_id"], opened["job_id"])
        answer = jobs.call(job, {"operation": "standing"})["result"]
        self.assertTrue(answer["open"])
        self.assertEqual(self.snapshot(self.shared / self.published["id"]), before)
        for refused in (lambda: jobs.open_view("notes", "shared-voices"),
                        lambda: jobs.start("renderer:render", {"bundle": ["shared-voices"]})):
            with self.assertRaises(catalog.FormError):
                refused()

    def test_a_book_never_takes_its_address(self):
        from epub_tts_narrator.web.library import add_slugs
        books = [{"name": "shared-voices", "book_id": "0:shared-voices", "root": "runs"}]
        add_slugs(books)
        self.assertEqual(books[0]["slug"], "runs-shared-voices")


if __name__ == "__main__":
    unittest.main()
