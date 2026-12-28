"""Casting screen logic: statuses, filters, details, and job-backed actions, without a terminal."""

import unittest

from epub_tts_narrator.renderer.cast_tui_model import (
    STATUS_FILTERS, CastController, candidate_rows, next_status_filter, voice_status,
)
from epub_tts_narrator.tui_jobs import FAILED, QUEUED, RUNNING
from cast_tui_fixtures import FakePlayer, FakeSession, cast_rows, take, voice_row


class StatusTests(unittest.TestCase):
    def test_every_casting_state_has_a_distinct_status(self):
        statuses = {row["voice_id"]: voice_status(row)[0] for row in cast_rows()}
        self.assertEqual(statuses, {
            "v-ava": "accepted", "v-ben": "missing", "v-cole": "pending", "v-dee": "inherited",
            "v-eli": "failed", "v-fay": "shared", "v-ava-old": "derived",
        })

    def test_an_inherited_voice_says_which_book_it_comes_from(self):
        dee = next(row for row in cast_rows() if row["voice_id"] == "v-dee")
        self.assertEqual(voice_status(dee), ("inherited", "from an earlier book"))
        self.assertEqual(voice_status({**dee, "accent_book": "Seventh Tower 1 - Fall"}),
                         ("inherited", "from Seventh Tower 1 - Fall"))
        from epub_tts_narrator.renderer.cast_tui_model import detail_sections
        sections = detail_sections({**dee, "accent_book": "Seventh Tower 1 - Fall"}, cast_rows(), "inherited", "")
        self.assertIn(("Recording from", "Seventh Tower 1 - Fall", ""), sections)

    def test_failed_status_carries_the_saved_error_and_jobs_override_saved_state(self):
        eli = next(row for row in cast_rows() if row["voice_id"] == "v-eli")
        self.assertEqual(voice_status(eli), ("failed", "verification failed"))
        self.assertEqual(voice_status(eli, {"v-eli": RUNNING})[0], "generating")
        self.assertEqual(voice_status(eli, {"v-eli": QUEUED})[0], "queued")

    def test_a_shared_voice_shows_as_busy_while_its_canonical_voice_generates(self):
        fay = next(row for row in cast_rows() if row["voice_id"] == "v-fay")
        self.assertEqual(voice_status(fay, {"v-ava": RUNNING})[0], "generating")

    def test_status_filters_cycle_through_every_choice_and_back(self):
        seen, current = [], None
        for _ in STATUS_FILTERS:
            current = next_status_filter(current)
            seen.append(current)
        self.assertEqual(seen[-1], None)
        self.assertEqual(set(seen), set(STATUS_FILTERS))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.player = FakePlayer()
        self.controller = CastController(self.session, self.player, config_path="config.toml",
                                         describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()

    def row(self, voice_id):
        return self.controller.row(voice_id)

    def settle(self):
        self.assertTrue(self.controller.jobs.wait_idle(5))

    def visible_ids(self):
        return [row["voice_id"] for row, _, _ in self.controller.visible()]

    def test_text_and_status_filters_combine_and_sorting_puts_attention_first(self):
        self.controller.filter.text = "ava"
        self.assertEqual(self.visible_ids(), ["v-ava", "v-fay", "v-ava-old"], "Fay uses Ava's voice")
        self.controller.filter.text = ""
        self.controller.filter.status = "missing"
        self.assertEqual(self.visible_ids(), ["v-ben"])
        self.controller.filter.status = None
        self.controller.filter.by_status = True
        self.assertEqual(self.visible_ids()[:3], ["v-eli", "v-ben", "v-cole"])

    def test_the_list_puts_the_voices_with_the_most_passages_first(self):
        counts = {"v-ava": 2, "v-ben": 40, "v-cole": 7, "v-dee": 7, "v-eli": 0, "v-fay": 5, "v-ava-old": 9}
        for row in self.session._rows:
            row["passages"] = counts[row["voice_id"]]
        self.controller.refresh()
        self.assertEqual(self.visible_ids(), ["v-ben", "v-ava-old", "v-cole", "v-dee", "v-fay", "v-ava", "v-eli"],
                         "ties keep the cast's own order")
        sections = {title: value for title, value, _ in self.controller.details(self.row("v-ben"))}
        self.assertTrue(sections["Passages"].startswith("40 "), sections["Passages"])
        self.controller.filter.by_status = True
        self.assertEqual(self.visible_ids()[0], "v-eli", "sorting by status still puts attention first")

    def test_details_name_every_editable_field_and_its_key(self):
        sections = {title: (value, key) for title, value, key in self.controller.details(self.row("v-ava"))}
        self.assertEqual(sections["Voice description"], ("A calm voice for Ava.", "e"))
        self.assertEqual(sections["Audition script"][1], "s")
        self.assertEqual(sections["Speech traits"], ("(none)", "t"))
        self.assertEqual(sections["Shared"], ("Also the voice of Fay: a new accepted take changes theirs too", "d"))
        # The accepted take's clip files, then what the next generation records.
        self.assertEqual(sections["Reference clips"], ("accepted take: 1 clip file; next generation: 3 (default)", "c"))
        derived = {title: value for title, value, _ in self.controller.details(self.row("v-ava-old"))}
        self.assertIn("Clone direction", derived)
        self.assertEqual(derived["Derived from"], "Ava (v-ava)")
        shared = {title: value for title, value, _ in self.controller.details(self.row("v-fay"))}
        self.assertTrue(shared["Shared"].startswith("Uses the voice of Ava"))

    def test_a_shared_voice_is_named_in_the_list_on_both_sides_and_found_by_the_other_name(self):
        notes = {row["voice_id"]: note for row, _, note in self.controller.visible()}
        self.assertEqual(notes["v-fay"], "uses Ava's voice")
        self.assertIn("also voices Fay", notes["v-ava"])
        self.assertTrue(self.controller.details(self.row("v-ava"))[1][1].startswith("Also the voice of Fay"),
                        "the owner's details say so right under its status")
        self.controller.filter.text = "ava"
        self.assertIn("v-fay", self.visible_ids(), "the filter finds Fay by the voice she uses")

    def test_the_text_filter_finds_a_voice_by_the_accent_its_details_show(self):
        rows = [voice_row("v-ava", "Ava") | {"accent": "Soft Scottish accent", "accent_source": "assigned"},
                voice_row("v-ben", "Ben") | {"accent": "Texan drawl", "accent_source": "chosen"},
                voice_row("v-cole", "Cole")]
        controller = CastController(FakeSession(rows), FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        shown = {title: value for title, value, _ in controller.details(controller.row("v-ava"))}
        self.assertTrue(shown["Accent cue (said before every line)"].startswith("Soft Scottish accent"))
        controller.filter.text = "scottish"
        self.assertEqual([row["voice_id"] for row, _, _ in controller.visible()], ["v-ava"])
        controller.filter.text = "TEXAN"
        self.assertEqual([row["voice_id"] for row, _, _ in controller.visible()], ["v-ben"])
        controller.filter.text = "cole"
        self.assertEqual([row["voice_id"] for row, _, _ in controller.visible()], ["v-cole"],
                         "a voice with no accent is still found by name")

    def test_a_shared_voice_with_no_take_yet_still_says_whose_it_is(self):
        session = FakeSession([voice_row("v-ava", "Ava"), voice_row("v-fay", "Fay", canonical="v-ava")])
        controller = CastController(session, FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        notes = {row["voice_id"]: (status, note) for row, status, note in controller.visible()}
        self.assertEqual(notes["v-fay"][0], "missing")
        self.assertTrue(notes["v-fay"][1].startswith("uses Ava's voice"))

    def test_a_voice_using_one_the_list_does_not_show_names_it_never_by_its_id(self):
        # Isaac Stewart's narration shares the voice of his own dialogue, which has no lines so is not
        # listed; a clone is made from a voice only an earlier book has.
        session = FakeSession([
            voice_row("v-narration", "Isaac Stewart (narration)", canonical="series_voice_1fabd4")
            | {"canonical_label": "Isaac Stewart"},
            voice_row("v-older", "Wit (older)", selected=take("c-old", selected=True),
                      derived={"voice_id": "series_voice_9e0c", "kind": "aging", "instruction": "older"})
            | {"derived_label": "Wit (from Oathbringer)"},
        ])
        controller = CastController(session, FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        notes = {row["voice_id"]: note for row, _, note in controller.visible()}
        self.assertTrue(notes["v-narration"].startswith("uses Isaac Stewart's voice"), notes["v-narration"])
        self.assertIn("cloned from Wit (from Oathbringer)", notes["v-older"])
        self.assertNotIn("series_voice", notes["v-narration"] + notes["v-older"])
        shared = {title: value for title, value, _ in controller.details(controller.row("v-narration"))}
        self.assertTrue(shared["Shared"].startswith("Uses the voice of Isaac Stewart:"), shared["Shared"])
        derived = {title: value for title, value, _ in controller.details(controller.row("v-older"))}
        self.assertEqual(derived["Derived from"], "Wit (from Oathbringer) (series_voice_9e0c)")

    def test_unsharing_says_what_tied_the_voice_and_what_follows(self):
        session = FakeSession([
            voice_row("v-isaac", "Isaac Stewart"),
            voice_row("v-narration", "Isaac Stewart (narration)", canonical="v-isaac") | {"cast_link": True},
            voice_row("v-fay", "Fay", canonical="v-isaac") | {"own_link": True},
            voice_row("v-own", "Wit (narration)") | {"own_choice": True},
        ])
        controller = CastController(session, FakePlayer(), config_path="config.toml", describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        question = controller.unshare_question(controller.row("v-narration"))
        self.assertIn("uses Isaac Stewart's voice. The book ties it to that voice", question)
        self.assertIn("needs a voice of its own (g)", question)
        self.assertIn("You chose this link", controller.unshare_question(controller.row("v-fay")))
        with self.assertRaisesRegex(ValueError, "already has its own recording"):
            controller.unshare_question(controller.row("v-isaac"))
        shown = {title: value for title, value, _ in controller.details(controller.row("v-own"))}
        self.assertTrue(shown["Shared"].startswith("Its own recording: your choice"))

    def test_takes_list_marks_the_accepted_one_and_counts_clip_files(self):
        takes = candidate_rows(self.row("v-ava"))
        # c-ava-2 was made from 3 clips joined into one file: one file is one clip.
        self.assertEqual([(item["candidate_id"], item["accepted"], item["clips"]) for item in takes],
                         [("c-ava-1", False, 1), ("c-ava-2", True, 1)])
        apart = dict(self.row("v-ava"), candidates=[dict(self.row("v-ava")["candidates"][0], clips=[
            {"reference_audio": f"/voices/c-ava-clip-{number}.wav", "reference_text": "Words."}
            for number in (1, 2, 3)])])
        self.assertEqual([(item["clips"], item["audio"]) for item in candidate_rows(apart)][:1],
                         [(3, [f"/voices/c-ava-clip-{number}.wav" for number in (1, 2, 3)])])
        self.assertEqual(takes[0]["designer"], "gemini")
        inherited = candidate_rows(self.row("v-dee"))
        self.assertEqual((inherited[0]["designer"], inherited[0]["accepted"]), ("inherited", True))

    def test_warming_playback_copies_never_holds_up_other_work_or_quitting(self):
        import threading
        from epub_tts_narrator.renderer.cast_tui_model import PLAYBACK_LANE
        release, warming = threading.Event(), threading.Event()

        def slow_prepare(path):
            warming.set()
            release.wait(5)
            return path
        self.player.prepare = slow_prepare
        job = self.controller.prepare_playback()
        self.assertTrue(warming.wait(5))
        self.assertEqual(job.lane, PLAYBACK_LANE)
        # A save queued meanwhile runs at once, and a merge is not refused for it.
        accepted = self.controller.accept(self.row("v-ava"), "c-ava-1")
        self.assertTrue(self._wait_for(accepted), "the accept did not wait for the warming")
        self.assertTrue(job.active, "still warming")
        self.assertIsNone(self.controller.blocked("rename"))
        # Closing stops it between copies.
        self.controller.close()
        release.set()

    def _wait_for(self, job):
        import time
        deadline = time.monotonic() + 5
        while job.active and time.monotonic() < deadline:
            time.sleep(0.01)
        return not job.active

    def test_play_uses_the_accepted_take_or_the_chosen_one(self):
        # What plays (the screen's tui_widgets.Playback plays it on a worker).
        self.assertEqual([self.controller.sample(self.row("v-ava")), self.controller.sample(self.row("v-ava"), "c-ava-1")],
                         ["/voices/c-ava-2.wav", "/voices/c-ava-1.wav"])
        with self.assertRaisesRegex(ValueError, "has no voice yet: press g"):
            self.controller.sample(self.row("v-ben"))

    def test_comparison_alternates_between_the_marked_take_and_another(self):
        ava = self.row("v-ava")
        self.assertIsNone(self.controller.compare_partner(ava, "c-ava-2"))
        self.controller.mark_compare(ava, "c-ava-1")
        self.assertEqual(self.controller.compare_partner(ava, "c-ava-2"), "c-ava-1")
        self.assertIsNone(self.controller.compare_partner(ava, "c-ava-1"))
        self.assertIsNone(self.controller.compare_partner(self.row("v-cole"), "c-cole-1"))

    def test_a_group_heard_only_as_its_characters_is_never_generated(self):
        group = dict(self.row("v-ava"), ensemble={"members": ["v-ben", "v-cole"], "mode": "unison",
                                                  "basis": "user", "lead": False}, selected=None)
        self.controller.session._rows = [group if row["voice_id"] == "v-ava" else row
                                         for row in self.controller.session._rows]
        self.assertIn("heard only as its characters", self.controller.generation_refused(group))
        self.assertEqual(voice_status(group)[0], "group")
        with self.assertRaisesRegex(ValueError, "heard only as its characters"):
            self.controller.regenerate(group, "gemini")
        self.assertIsNone(self.controller.generation_refused(self.row("v-ben")))

    def test_actions_run_the_matching_session_call_in_the_background(self):
        ava = self.row("v-ava")
        self.controller.regenerate(ava, "gemini")
        self.controller.accept(ava, "c-ava-1")
        self.controller.save_field(ava, "speech_traits", "")
        self.controller.share(self.row("v-ben"), ava)
        self.controller.stop_sharing(self.row("v-fay"))
        self.controller.set_clips(ava, 2)
        self.controller.set_clips(ava, None)
        self.controller.refresh_prompt(ava)
        self.settle()
        # Only one voice's own work keeps an order; what other voices' saves do runs beside it.
        self.assertEqual(sorted(self.session.calls, key=repr), sorted([
            ("regenerate", ("v-ava",), {"voice_designer": "gemini"}),
            ("accept", ("v-ava", "c-ava-1"), {}),
            ("share_voice", ("v-ben", "v-ava"), {}),
            ("stop_sharing", ("v-fay",), {}),
            ("refresh_prompts", (), {"voice_ids": ["v-ava"], "config_path": "config.toml"}),
            ("update_prompt", ("v-ava",), {"speech_traits": ""}),
            ("set_reference_clips", ("v-ava", 2), {}),
            ("set_reference_clips", ("v-ava", None), {}),
        ], key=repr))
        names = [call[0] for call in self.session.calls]
        self.assertLess(names.index("regenerate"), names.index("accept"))
        self.assertLess(names.index("accept"), names.index("refresh_prompts"))
        self.assertTrue(any(text.startswith("Done: Generate Ava with Gemini")
                            for _, _, text in self.controller.messages))

    def generating(self, voice_id="v-dee"):
        """Hold ``voice_id``'s generation open; returns the event that lets it finish."""
        import threading
        started, gate = threading.Event(), threading.Event()
        regenerate = self.session.regenerate

        def held(voice, **options):
            if voice == voice_id and not started.is_set():
                started.set()
                gate.wait(10)
            return regenerate(voice, **options)
        self.session.regenerate = held
        self.addCleanup(gate.set)
        self.controller.regenerate(self.row(voice_id), "local")
        self.assertTrue(started.wait(5))
        return gate

    def finished(self, *jobs):
        import time
        deadline = time.monotonic() + 5
        while any(job.active for job in jobs) and time.monotonic() < deadline:
            time.sleep(0.005)
        return [job.state for job in jobs]

    def test_other_voices_saves_do_not_wait_for_generations(self):
        self.generating("v-dee")
        self.controller.regenerate(self.row("v-eli"), "local")   # and more of them queued
        ava, cole, fay, old = (self.row(voice) for voice in ("v-ava", "v-cole", "v-fay", "v-ava-old"))
        shared = {"id": "s1", "name": "Shared", "sha256": "x"}
        self.session.import_refused = lambda voice_id: None
        self.session.import_shared_voice = lambda *args, **options: self.session._call("import_shared_voice", *args)
        jobs = [self.controller.accept(ava, "c-ava-1"), self.controller.save_field(ava, "prompt", "Warmer."),
                self.controller.save_notes(ava, "gender: female"), self.controller.set_clips(ava, 2),
                self.controller.import_shared(cole, shared), self.controller.stop_sharing(fay),
                self.controller.share(self.row("v-ben"), ava), self.controller.refresh_prompt(ava),
                self.controller.save_field(old, "pitch", "-2")]
        self.assertEqual(self.finished(*jobs), ["done"] * len(jobs))
        self.assertEqual([job.state for job in self.controller.jobs.jobs()][:2], [RUNNING, QUEUED])

    def test_a_voices_settings_are_saved_while_it_is_queued_or_being_made(self):
        self.generating("v-dee")
        self.controller.regenerate(self.row("v-eli"), "local")
        jobs = [self.controller.save_field(self.row("v-eli"), "prompt", "Warmer."),
                self.controller.save_field(self.row("v-dee"), "prompt", "Colder.")]
        self.assertEqual(self.finished(*jobs), ["done", "done"])
        said = " ".join(text for _, _, text in self.controller.messages)
        self.assertIn("Dee is being made now with the settings it had", said)
        self.assertNotIn("Eli is being made now", said)

    def test_a_choice_of_recording_waits_only_for_its_own_voice_and_says_so(self):
        gate = self.generating("v-dee")
        self.controller.regenerate(self.row("v-ava"), "local")
        choice = self.controller.accept(self.row("v-ava"), "c-ava-1")
        self.assertEqual(choice.state, QUEUED)
        self.assertTrue(any("once this voice's own work is done (Generate Ava" in text
                            for _, _, text in self.controller.messages))
        gate.set()
        self.settle()
        names = [call[:2] for call in self.session.calls]
        self.assertGreater(names.index(("accept", ("v-ava", "c-ava-1"))), names.index(("regenerate", ("v-ava",))))

    def test_settings_saved_by_a_generation_itself_are_not_put_over_a_later_change(self):
        gate = self.generating("v-dee")
        self.controller.regenerate(self.row("v-ava-old"), "local", pitch="-3")
        later = self.controller.save_field(self.row("v-ava-old"), "pitch", "-1")
        self.assertEqual(later.state, QUEUED)
        gate.set()
        self.settle()
        self.assertEqual([call[2]["pitch"] for call in self.session.calls if call[0] == "update_prompt"], [-3, -1])

    def test_a_take_can_be_used_while_its_voice_only_waits_to_be_prepared(self):
        gate = self.generating("v-dee")
        self.controller.bulk_generate("untaken")
        choice = self.controller.accept(self.row("v-cole"), "c-cole-1")
        self.assertEqual(self.finished(choice), ["done"])
        gate.set()
        self.settle()

    def test_a_queued_job_can_be_cancelled_by_job_or_by_voice_but_a_running_one_finishes(self):
        import threading
        gate = threading.Event()
        self.session.regenerate = lambda voice_id, voice_designer=None: gate.wait(5)
        running = self.controller.regenerate(self.row("v-ben"), "local")
        queued = self.controller.regenerate(self.row("v-cole"), "local")
        other = self.controller.regenerate(self.row("v-eli"), "local")
        for _ in range(100):
            if running.state == RUNNING:
                break
            threading.Event().wait(0.02)
        self.assertEqual(self.controller.cancel(job_id=queued.job_id), [queued])
        self.assertEqual(self.controller.cancel(row=self.row("v-eli")), [other])
        with self.assertRaisesRegex(ValueError, "already running"):
            self.controller.cancel(job_id=running.job_id)
        with self.assertRaisesRegex(ValueError, "running job"):
            self.controller.cancel(row=self.row("v-ben"))
        gate.set()
        self.settle()
        self.assertEqual((queued.state, other.state, running.state), ("cancelled", "cancelled", "done"))
        with self.assertRaisesRegex(ValueError, "no queued job"):
            self.controller.cancel(row=self.row("v-cole"))

    def test_the_accent_cue_is_shown_offered_from_the_description_and_saved(self):
        ava = self.row("v-ava")
        ava["accent_suggestion"] = "light Irish accent"
        sections = {title: (value, key) for title, value, key in self.controller.details(ava)}
        self.assertEqual(sections["Accent cue (said before every line)"],
                         ("(none); suggested: light Irish accent", "A"))
        self.assertEqual(self.controller.field_value(ava, "accent"), "light Irish accent")
        self.controller.save_field(ava, "accent", "light Irish accent")
        with self.assertRaisesRegex(ValueError, "at most 80"):
            self.controller.save_field(ava, "accent", "x" * 81)
        self.settle()
        self.assertEqual(self.session.calls, [("update_prompt", ("v-ava",), {"accent": "light Irish accent"})])

    def test_an_earlier_books_voice_has_its_accent_changed_in_that_book(self):
        ava = self.row("v-ava")
        ava["accent_book"] = "The First Book"
        sections = {title: value for title, value, _ in self.controller.details(ava)}
        self.assertIn("this voice is from The First Book, so A changes it there",
                      sections["Accent cue (said before every line)"])
        self.controller.save_field(ava, "accent", "light Irish accent")
        self.settle()
        self.assertEqual(self.session.calls, [("update_prompt", ("v-ava",),
                                               {"accent": "light Irish accent", "accent_in_earlier_book": True})])

    def test_invalid_edits_fail_before_anything_is_queued(self):
        ava = self.row("v-ava")
        for field, value in (("prompt", ""), ("reference_text", "x" * 1001), ("speech_traits", "[shouting]"),
                             ("nickname", "x")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.controller.save_field(ava, field, value)
        self.assertEqual(self.controller.jobs.jobs(), [])
        with self.assertRaisesRegex(ValueError, "clone direction"):
            self.controller.refresh_prompt(self.row("v-ava-old"))
        with self.assertRaisesRegex(ValueError, "different voice"):
            self.controller.share(ava, ava)

    def test_a_failed_job_is_listed_and_retried_in_place(self):
        self.session.fail["regenerate"] = ValueError("Gemini quota exceeded")
        self.controller.regenerate(self.row("v-eli"), "gemini")
        self.controller.set_clips(self.row("v-ava"), 1)
        self.settle()
        [failure] = self.controller.failures()
        self.assertEqual((failure.state, failure.error), (FAILED, "Gemini quota exceeded"))
        self.assertTrue(any(severity == "error" and "quota" in text for _, severity, text in self.controller.messages))
        # Another voice's quick save runs on its own lane, in no fixed order with the failed generation.
        self.assertIn("set_reference_clips", [call[0] for call in self.session.calls])
        self.controller.retry(failure.job_id)
        self.settle()
        self.assertEqual(self.controller.failures(), [])
        self.assertEqual(self.session.calls[-1], ("regenerate", ("v-eli",), {"voice_designer": "gemini"}))

    def test_startup_generates_no_voice_and_says_how_to(self):
        self.controller.startup()
        self.settle()
        self.assertEqual([call[0] for call in self.session.calls], ["prepare_samples"])
        self.assertTrue(any("Nothing is generated until you ask" in text for _, _, text in self.controller.messages))

    def test_bulk_generation_covers_missing_untaken_or_chosen_voices(self):
        self.assertEqual([row["voice_id"] for row in self.controller.bulk_rows("missing")], ["v-ben"])
        self.assertEqual([row["voice_id"] for row in self.controller.bulk_rows("untaken")], ["v-ben", "v-cole"])
        self.controller.bulk_generate("untaken")
        self.settle()
        self.assertEqual(self.session.calls[-2:], [("ensure_ready", ("v-ben",), {}), ("ensure_ready", ("v-cole",), {})])
        self.controller.bulk_generate("chosen", ["v-cole", "v-ava"], "gemini")
        self.settle()
        regenerated = [call for call in self.session.calls if call[0] == "regenerate"]
        self.assertEqual(regenerated, [("regenerate", ("v-ava",), {"voice_designer": "gemini"}),
                                       ("regenerate", ("v-cole",), {"voice_designer": "gemini"})])
        with self.assertRaisesRegex(ValueError, "Choose at least one"):
            self.controller.bulk_generate("chosen", [])

    def test_bulk_generation_waits_for_accents(self):
        from unittest.mock import patch
        self.session.bundle = {"directory": "/book", "cast": {}, "source": {}}
        with patch("epub_tts_narrator.renderer.accent_readiness.undecided", return_value=["v-ben"]):
            with self.assertRaisesRegex(ValueError, "Decide accents first: Ben has no accent yet.*Press v"):
                self.controller.bulk_generate("missing", designer="local")
        self.assertFalse(any(call[0] == "regenerate" for call in self.session.calls))

    def test_a_names_pronunciation_is_shown_and_opens_pronounce_in_that_voice(self):
        import sys
        ava = dict(self.row("v-ava"), pronunciations={"Ava": "AA1 V AH0", "Quill": "engine default"})
        sections = {title: (value, key) for title, value, key in self.controller.details(ava)}
        self.assertEqual(sections["Pronunciations"], ("Ava: AA1 V AH0; Quill: engine default", "w"))
        self.session.bundle = {"directory": "/books/one"}
        self.controller.config_path = "/config/epub-tts-narrator.toml"
        self.assertEqual(self.controller.pronounce_command(ava, "Quill"),
                         [sys.executable, "-m", "epub_tts_narrator.renderer", "pronounce", "/books/one", "Quill",
                          "--voice-id", "v-ava", "--config", "/config/epub-tts-narrator.toml"])
        # A voice without a recording lets pronounce choose the voice that says the name most.
        self.assertNotIn("--voice-id", self.controller.pronounce_command(self.row("v-ben"), "Ben"))
        with self.assertRaises(ValueError):
            self.controller.pronounce_command(ava, "two words")

    def test_regeneration_warns_about_shared_inherited_and_accepted_voices(self):
        self.assertIn("Fay", self.controller.regenerate_warning(self.row("v-ava")))
        self.assertIn("inherited", self.controller.regenerate_warning(self.row("v-dee")))
        self.assertEqual(self.controller.regenerate_warning(self.row("v-ben")), "")

    def test_the_session_s_notices_reach_the_screen_log(self):
        self.session.notify("Selected Gemini voice ID: abc")
        self.assertEqual(self.controller.messages[-1][1:], ("info", "Selected Gemini voice ID: abc"))


if __name__ == "__main__":
    unittest.main()


class ParallelAndImmediateTests(unittest.TestCase):
    """Gemini voices generate up to three at once; saving never waits for another voice's generation."""

    def controller(self, session):
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        return controller

    def test_three_gemini_generations_run_at_once_through_one_pool(self):
        import threading
        from unittest.mock import patch
        gate, lock, running = threading.Event(), threading.Lock(), {"now": 0, "most": 0}
        opened = []

        class Pool:
            def __init__(self, session, limit, designer):
                opened.append((limit, designer))

            def open(self):
                pass

            def regenerate(self, voice_id):
                with lock:
                    running["now"] += 1
                    running["most"] = max(running["most"], running["now"])
                gate.wait(5)
                with lock:
                    running["now"] -= 1
                return voice_id

            def close(self):
                opened.append("closed")
        session = FakeSession(config={"casting": {"reference_clips": 3, "gemini_concurrency": 4},
                                      "voice_design": {"type": "gemini"}})
        controller = self.controller(session)
        with patch("epub_tts_narrator.renderer.casting_batch.GenerationPool", Pool):
            for voice_id in ("v-ava", "v-ben", "v-cole", "v-eli"):
                controller.regenerate(controller.row(voice_id), "gemini")
            controller.regenerate(controller.row("v-dee"), "local")  # local design stays in line, alone
            for _ in range(100):
                if running["now"] == 3:
                    break
                threading.Event().wait(0.02)
            self.assertEqual(running["now"], 3)
            gate.set()
            self.assertTrue(controller.jobs.wait_idle(5))
        self.assertEqual(running["most"], 3)
        self.assertEqual(opened, [(3, "gemini"), "closed"])  # one pool for the run of Gemini voices
        self.assertEqual([call[0] for call in session.calls], ["regenerate"])  # only the local one

    def test_a_local_designer_that_cannot_be_used_leaves_its_queued_voices_unstarted(self):
        import threading
        from epub_tts_narrator.renderer.workflow import DesignerUnavailable
        session = FakeSession(config={"casting": {"reference_clips": 3}, "voice_design": {"type": "engine"}})
        asked, queued = [], threading.Event()

        def regenerate(voice_id, *, voice_designer=None):
            asked.append((voice_id, voice_designer))
            if len(asked) == 1:
                queued.wait(5)
            if voice_designer == "zonos3":
                raise DesignerUnavailable("ZONOS3-Small was not started: the local Drama 3 server is running on port 8080")
        session.regenerate = regenerate
        controller = self.controller(session)
        jobs = [controller.regenerate(controller.row(voice_id), designer)
                for voice_id, designer in (("v-ben", "zonos3"), ("v-cole", "zonos3"), ("v-ava", "local"))]
        queued.set()
        self.assertTrue(controller.jobs.wait_idle(5))
        self.assertEqual([job.state for job in jobs], ["failed", "cancelled", "done"])
        self.assertEqual(asked, [("v-ben", "zonos3"), ("v-ava", "local")])
        stopped = [text for _, _, text in controller.messages if text.startswith("Stopped:")]
        self.assertEqual(len(stopped), 1)
        self.assertIn("1 queued voice(s) locally with ZONOS3-Small were not started, because it cannot be used now",
                      stopped[0])

    def test_a_refused_account_leaves_that_designers_queued_voices_unstarted_and_says_so_once(self):
        import threading
        from unittest.mock import patch
        from epub_tts_narrator.renderer.workflow import ProviderAccountRefused
        started, gate = [], threading.Event()

        class Pool:
            def __init__(self, session, limit, designer):
                self.designer = designer

            def open(self):
                pass

            def regenerate(self, voice_id):
                started.append(voice_id)
                gate.wait(5)
                if self.designer == "gemini":
                    raise ProviderAccountRefused("HTTP 402: no credit left")
                return voice_id

            def close(self):
                pass
        session = FakeSession(config={"casting": {"reference_clips": 3, "gemini_concurrency": 2,
                                                  "elevenlabs_concurrency": 2}, "voice_design": {"type": "gemini"}})
        controller = self.controller(session)
        with patch("epub_tts_narrator.renderer.casting_batch.GenerationPool", Pool):
            for voice_id in ("v-ben", "v-cole", "v-ava", "v-dee"):
                controller.regenerate(controller.row(voice_id), "gemini")
            controller.regenerate(controller.row("v-eli"), "elevenlabs")
            for _ in range(100):
                if len(started) == 3:  # both Gemini slots and the ElevenLabs voice
                    break
                threading.Event().wait(0.02)
            gate.set()
            self.assertTrue(controller.jobs.wait_idle(5))
        states = {job.scope["voice_id"]: job.state for job in controller.jobs.jobs()}
        self.assertEqual(states, {"v-ben": "failed", "v-cole": "failed", "v-ava": "cancelled",
                                  "v-dee": "cancelled", "v-eli": "done"})
        stopped = [text for _, severity, text in controller.messages if text.startswith("Stopped:")]
        self.assertEqual(len(stopped), 1)
        self.assertIn("2 queued voice(s) with Gemini were not started", stopped[0])
        self.assertIn("HTTP 402: no credit left", stopped[0])
        self.assertEqual(controller.status(controller.row("v-ben")), ("failed", "HTTP 402: no credit left"))
        status, note = controller.status(controller.row("v-cole"))
        self.assertEqual(status, "pending")
        self.assertIn("its last generation failed: HTTP 402: no credit left", note)
        # A later success clears it.
        controller.regenerate(controller.row("v-ben"), "local")
        self.assertTrue(controller.jobs.wait_idle(5))
        self.assertEqual(controller.status(controller.row("v-ben"))[0], "missing")  # the fake keeps no take

    def test_gemini_and_elevenlabs_generations_run_at_the_same_time_each_up_to_its_own_limit(self):
        import threading
        from unittest.mock import patch
        gate, lock = threading.Event(), threading.Lock()
        running = {"now": {"gemini": 0, "elevenlabs": 0}, "most": {"gemini": 0, "elevenlabs": 0}}
        opened = []

        class Pool:
            def __init__(self, session, limit, designer):
                self.designer = designer
                opened.append((designer, limit))

            def open(self):
                pass

            def regenerate(self, voice_id):
                with lock:
                    running["now"][self.designer] += 1
                    running["most"][self.designer] = max(running["most"][self.designer],
                                                         running["now"][self.designer])
                gate.wait(5)
                with lock:
                    running["now"][self.designer] -= 1
                return voice_id

            def close(self):
                opened.append((self.designer, "closed"))
        session = FakeSession(config={"casting": {"reference_clips": 3, "gemini_concurrency": 2,
                                                  "elevenlabs_concurrency": 8},
                                      "voice_design": {"type": "gemini"}})
        controller = self.controller(session)
        with patch("epub_tts_narrator.renderer.casting_batch.GenerationPool", Pool):
            # Gemini's third voice waits for a slot of Gemini's own; ElevenLabs' voices queued behind it do not.
            for voice_id in ("v-ava", "v-ben", "v-cole"):
                controller.regenerate(controller.row(voice_id), "gemini")
            for voice_id in ("v-dee", "v-eli", "v-fay"):
                controller.regenerate(controller.row(voice_id), "elevenlabs")
            for _ in range(100):
                if running["now"] == {"gemini": 2, "elevenlabs": 3}:
                    break
                threading.Event().wait(0.02)
            self.assertEqual(running["now"], {"gemini": 2, "elevenlabs": 3})
            gate.set()
            self.assertTrue(controller.jobs.wait_idle(5))
        self.assertEqual(running["most"], {"gemini": 2, "elevenlabs": 3})  # ElevenLabs capped at GENERATIONS
        self.assertEqual(opened[:2], [("gemini", 2), ("elevenlabs", 3)])  # one pool per designer
        self.assertEqual(sorted(opened[2:]), [("elevenlabs", "closed"), ("gemini", "closed")])
        self.assertEqual(session.calls, [])  # nothing went through the serial session path

    def test_a_save_runs_at_once_and_a_choice_of_recording_follows_its_own_voice(self):
        import threading
        gate = threading.Event()
        session = FakeSession()
        session.regenerate = lambda voice_id, voice_designer=None: gate.wait(5)
        controller = self.controller(session)
        controller.regenerate(controller.row("v-ava"), "local")
        other = controller.save_field(controller.row("v-ben"), "speech_traits", "")
        own = controller.save_field(controller.row("v-ava"), "speech_traits", "")
        choice = controller.accept(controller.row("v-ava"), "c-ava-1")
        for _ in range(100):
            if not (other.active or own.active):
                break
            threading.Event().wait(0.02)
        self.assertEqual((other.state, own.state), ("done", "done"))  # settings never wait for a generation
        self.assertEqual(choice.state, QUEUED)    # its new take would replace the choice
        gate.set()
        self.assertTrue(controller.jobs.wait_idle(5))
        self.assertEqual(choice.state, "done")


class EffectsTests(unittest.TestCase):
    """Cast E: a voice's pitch and sound edited as a draft, heard, then saved (the sound at once, pitch as a job)."""

    def setUp(self):
        self.session = FakeSession()
        self.controller = CastController(self.session, FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()

    def row(self, voice_id):
        return self.controller.row(voice_id)

    def calls(self, name):
        return [call for call in self.session.calls if call[0] == name]

    def test_a_draft_starts_from_the_saved_sound_and_strength_belongs_to_an_effect(self):
        self.session._rows[0]["sound"] = {"effect": "radio", "strength": "light", "space": "hall"}
        self.controller.refresh()
        draft = self.controller.effects_draft(self.row("v-ava"))
        self.assertEqual((draft.effect, draft.strength, draft.space), ("radio", "light", "hall"))
        self.assertFalse(draft.changed)
        draft.reset()
        self.assertEqual(draft.sound(), {})
        self.assertFalse(draft.editable("strength"), "no effect, no strength")
        self.assertFalse(draft.step("strength", 1))
        self.assertTrue(draft.step("effect", 1))
        self.assertEqual(draft.sound(), {"effect": "digital"}, "the default strength is not stored")
        self.assertTrue(draft.step("space", -1))
        self.assertEqual(draft.space, "vast", "the lists wrap around")
        self.assertIn("put together again from their takes", " ".join(draft.summary()))

    def test_pitch_is_refused_where_the_voice_has_no_recording_of_its_own(self):
        reasons = {voice_id: self.controller.effects_draft(self.row(voice_id)).pitch_reason
                   for voice_id in ("v-ava", "v-ben", "v-fay", "v-ava-old")}
        self.assertIsNone(reasons["v-ava"])
        self.assertIn("accept one first", reasons["v-ben"])
        self.assertIn("give it its own recording first", reasons["v-fay"])
        self.assertIsNone(reasons["v-ava-old"], "a changed voice is cloned again at its pitch")
        self.session._rows[3]["recording_pitch"] = -2
        self.controller.refresh()
        draft = self.controller.effects_draft(self.row("v-dee"))
        self.assertIn("change its pitch there", draft.pitch_reason)
        self.assertFalse(draft.step("pitch", 1))
        draft = self.controller.effects_draft(self.row("v-ava"))
        for _ in range(30):
            draft.step("pitch", -1)
        self.assertEqual(draft.pitch, -12, "pitch stops at an octave")

    def test_listening_plays_a_preview_of_the_draft_with_the_pitch_it_would_move(self):
        draft = self.controller.effects_draft(self.row("v-ava"))
        draft.step("effect", 1)
        draft.step("pitch", -1)
        path = self.controller.effect_preview(self.row("v-ava"), draft)
        self.assertTrue(path.endswith("voice-effect-preview-v-ava.flac"))
        self.assertEqual(self.calls("effect_preview"), [("effect_preview", ("v-ava", {"effect": "digital"}),
                                                         {"pitch": -1})])
        self.assertIn("shifted 1 semitone lower", self.controller.messages[-1][2])
        # Without the effects: the voice as it is recorded and cloned, with the pitch it would have.
        self.controller.effect_preview(self.row("v-ava"), draft, dry=True)
        self.assertEqual(self.calls("effect_preview")[-1], ("effect_preview", ("v-ava", None), {"pitch": -1}))
        self.assertIn("without its effects (as it is recorded and cloned)", self.controller.messages[-1][2])

    def test_saving_saves_the_sound_and_shifts_an_own_recording_or_clones_a_changed_voice(self):
        draft = self.controller.effects_draft(self.row("v-ava"))
        self.assertEqual(self.controller.save_effects(self.row("v-ava"), draft), [], "nothing changed")
        draft.step("space", 1)
        draft.step("pitch", 2)
        self.controller.save_effects(self.row("v-ava"), draft)
        self.assertTrue(self.controller.jobs.wait_idle(5))
        self.assertEqual(self.calls("set_voice_sound"), [("set_voice_sound", ("v-ava", {"space": "small_room"}), {})])
        self.assertEqual(self.calls("shift_pitch"), [("shift_pitch", ("v-ava", 2), {})])
        old = self.controller.effects_draft(self.row("v-ava-old"))
        old.step("pitch", -3)
        self.controller.save_effects(self.row("v-ava-old"), old)
        self.assertTrue(self.controller.jobs.wait_idle(5))
        self.assertIn(("update_prompt", ("v-ava-old",), {"pitch": -3}), self.session.calls)
        self.assertEqual(self.calls("regenerate")[-1][1], ("v-ava-old",))

    def test_an_earlier_books_voice_is_not_given_effects_here(self):
        with self.assertRaisesRegex(ValueError, "not in this book"):
            self.controller.effects_draft({**self.row("v-ava"), "earlier_book": "Book 1"})


class MurmurTests(unittest.TestCase):
    """A group's crowd murmur is made and looked into in cast: its details and menu say where it stands."""

    def bed(self, status, *, error=None, rounds=()):
        return {"passages": 2, "line": False, "voices": 3, "status": status, "error": error, "audio_file": None,
                "lines": [{"voice_id": "v", "text_sha256": "x", "rounds": list(rounds)}] if rounds else []}

    def test_a_murmur_not_made_is_offered_to_make_and_says_render_leaves_it_out(self):
        from epub_tts_narrator.renderer.cast_tui_model import murmur_choices, murmur_text
        murmurs = [self.bed("missing")]
        self.assertEqual([key for key, _ in murmur_choices(murmurs)], ["bed-make"])
        self.assertIn("render leaves it out", murmur_text(murmurs))

    def test_a_failed_murmur_shows_why_and_offers_its_takes_and_a_remake(self):
        from epub_tts_narrator.renderer.cast_tui_model import detail_sections, murmur_choices
        murmurs = [self.bed("failed", error="Its last take was heard saying different words (text_mismatch)",
                            rounds=["a", "b"])]
        self.assertEqual([key for key, _ in murmur_choices(murmurs)], ["bed-why", "bed-takes", "bed-remake"])
        row = {**voice_row("v-chorus", "Chorus"), "murmurs": murmurs}
        details = dict((title, text) for title, text, _ in detail_sections(row, [row], "accepted", ""))
        self.assertIn("could not be made", details["Crowd murmur"])
        self.assertIn("heard saying different words", details["Crowd murmur"])

    def test_a_made_murmur_can_be_heard_and_remade(self):
        from epub_tts_narrator.renderer.cast_tui_model import murmur_choices
        self.assertEqual([key for key, _ in murmur_choices([self.bed("ok", rounds=["a"])])],
                         ["bed-hear", "bed-takes", "bed-remake"])
        self.assertEqual(murmur_choices([]), [])
