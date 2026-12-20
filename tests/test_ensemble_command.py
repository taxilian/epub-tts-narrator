"""A person sets up, resizes or declines a group's ensemble; it is published like any analysis revision."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.analysis_directory import _completed_directory, fresh_registry, publish_directory
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.renderer.bundle import chunk_speakers, load_bundle, make_plan
from epub_tts_narrator.renderer.ensemble_command import apply, plan_decline, plan_ensemble, view
from epub_tts_narrator.series import link_analysis
from shared_fixtures import renderer_config
from test_character_merge import AUDITION, build

PARAGRAPHS = [
    [("Mara waved. ", None), ("“Hello,” ", "mara"), ("she said.", None)],
    [("“We are here,” ", "chorus"), ("they said in unison.", None)],
    [("“Me too,” ", "jon"), ("Jon said.", None)],
]


class EnsembleCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve() / "book"
        document = build("chorus-book", "The Chorus", [("mara", "Mara", ()), ("chorus", "the chorus", ()), ("jon", "Jon", ())],
                         PARAGRAPHS)
        chorus = next(item for item in document["cast"]["characters"] if item["id"] == "chorus")
        chorus["group"] = {"size": None, "scale": "several", "members": [], "proposed_voices": 4,
                           "proposed_mode": "unison", "basis": "analysis",
                           "evidence": [{"block_id": "b2", "quote": "they said in unison"}]}
        linked = link_analysis(document, fresh_registry(self.path))
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(self.path), self.path, export_bundle)
        names = {item["name"]: item for item in linked["cast"]["characters"]}
        self.chorus, self.mara = names["the chorus"]["voice_id"], names["Mara"]["voice_id"]
        self.jon = names["Jon"]["voice_id"]

    def saved(self):
        return _completed_directory(self.path)[0]

    def lead(self, document):
        return next(voice for voice in document["cast"]["voices"] if voice["id"] == self.chorus)

    def group_chunk(self):
        plan = make_plan(load_bundle(self.path), renderer_config())
        return next(chunk for chapter in plan["chapters"] for chunk in chapter["chunks"]
                    if chunk["segment"].get("voice_id") == self.chorus)

    def test_the_screen_starts_from_the_proposal_and_nothing_changes_until_saved(self):
        shown = view(load_bundle(self.path), self.chorus)
        self.assertEqual((shown["voices"], shown["mode"], shown["ensemble"]), (4, "unison", None))
        self.assertEqual(shown["evidence"], ["they said in unison"])
        plan_ensemble(load_bundle(self.path), self.chorus, voices=4, mode="unison")
        self.assertNotIn("ensemble", self.lead(self.saved()))

    def test_a_saved_ensemble_adds_separately_described_pool_voices_and_renders_them(self):
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=4, mode="unison"), progress=lambda _: None)
        document = self.saved()
        self.assertEqual(validate_document(document), [])
        members = self.lead(document)["ensemble"]["members"]
        self.assertEqual(len(members), 3)
        pool = [voice for voice in document["cast"]["voices"] if voice.get("member_of") == self.chorus]
        self.assertEqual([voice["id"] for voice in pool], members)
        self.assertEqual(len({voice["description"] for voice in pool}), 3, "each is designed on its own")
        self.assertEqual([speaker["voice_id"] for speaker in chunk_speakers(self.group_chunk())],
                         [self.chorus, *members])

    def test_resizing_keeps_existing_pool_voices_and_drops_only_the_extra_ones(self):
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=4, mode="unison"), progress=lambda _: None)
        first = self.lead(self.saved())["ensemble"]["members"]
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="staggered", mix="swell"),
              progress=lambda _: None)
        document = self.saved()
        self.assertEqual(self.lead(document)["ensemble"], {"members": first[:2], "mode": "staggered",
                                                           "mix": "swell", "basis": "user"})
        self.assertNotIn(first[2], {voice["id"] for voice in document["cast"]["voices"]})

    def test_a_plan_names_only_the_voices_it_adds(self):
        first = plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="pool")
        self.assertEqual(first.added, (f"{self.chorus}-pool-2", f"{self.chorus}-pool-3"))
        apply(first, progress=lambda _: None)
        self.assertEqual(plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="unison").added, ())
        self.assertEqual(plan_ensemble(load_bundle(self.path), self.chorus, voices=4, mode="pool").added,
                         (f"{self.chorus}-pool-4",))

    def test_a_named_character_can_be_one_of_the_voices(self):
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="alternate", named=[self.mara]),
              progress=lambda _: None)
        members = self.lead(self.saved())["ensemble"]["members"]
        self.assertEqual(members[0], self.mara)
        self.assertEqual(len(members), 2)

    def test_characters_filling_every_voice_are_the_whole_group_without_its_own_voice(self):
        plan = plan_ensemble(load_bundle(self.path), self.chorus, voices=2, mode="unison", named=[self.mara, self.jon])
        self.assertIn("its own voice is not heard", plan.summary)
        self.assertEqual(plan.added, ())
        apply(plan, progress=lambda _: None)
        document = self.saved()
        self.assertEqual(validate_document(document), [])
        self.assertEqual(self.lead(document)["ensemble"],
                         {"members": [self.mara, self.jon], "mode": "unison", "lead": False, "basis": "user"})
        self.assertEqual([speaker["voice_id"] for speaker in chunk_speakers(self.group_chunk())],
                         [self.mara, self.jon])
        shown = view(load_bundle(self.path), self.chorus)
        self.assertEqual((shown["voices"], shown["ensemble_voices"]), (2, 2))
        # The group stays in the cast list (its lines are its own), needing no recording of its own.
        from epub_tts_narrator.renderer.cast_tui_model import bulk_rows, voice_status
        from epub_tts_narrator.renderer.casting import speaking_voices
        self.assertIn(self.chorus, speaking_voices(load_bundle(self.path)))
        row = {"voice_id": self.chorus, "selected": None, "ensemble": self.lead(document)["ensemble"]}
        self.assertEqual(voice_status(row)[0], "group")
        self.assertEqual(bulk_rows([row], "missing"), [])
        # Asking for more voices than the named characters brings the group's own voice back.
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="unison", named=[self.mara, self.jon]),
              progress=lambda _: None)
        self.assertEqual([speaker["voice_id"] for speaker in chunk_speakers(self.group_chunk())],
                         [self.chorus, self.mara, self.jon])
        with self.assertRaisesRegex(ValueError, "3 characters were chosen for 2 voices"):
            plan_ensemble(load_bundle(self.path), self.chorus, voices=2, mode="unison",
                          named=[self.mara, self.jon, self.chorus])

    def test_declining_keeps_the_groups_own_voice_and_is_remembered(self):
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=4, mode="unison"), progress=lambda _: None)
        apply(plan_decline(load_bundle(self.path), self.chorus), progress=lambda _: None)
        document = self.saved()
        self.assertEqual(self.lead(document)["ensemble"], {"members": [], "mode": "single", "basis": "user"})
        self.assertFalse(any(voice.get("member_of") for voice in document["cast"]["voices"]))
        self.assertEqual([speaker["voice_id"] for speaker in chunk_speakers(self.group_chunk())], [self.chorus])
        plan = make_plan(load_bundle(self.path), renderer_config())
        self.assertEqual(plan["collective_voices"]["proposed"], [])

    def test_a_character_earlier_books_cast_in_one_voice_can_only_be_kept_as_one_voice(self):
        from unittest.mock import patch
        from epub_tts_narrator.renderer import ensemble_command
        with patch.object(ensemble_command, "from_earlier_book", return_value="Book One"):
            with self.assertRaisesRegex(ValueError, "one voice in Book One"):
                plan_ensemble(load_bundle(self.path), self.chorus, voices=4, mode="unison")
            self.assertEqual(ensemble_command.view(load_bundle(self.path), self.chorus)["earlier"], "Book One")
            apply(plan_decline(load_bundle(self.path), self.chorus), progress=lambda _: None)
        self.assertIsNone(ensemble_command.from_earlier_book(load_bundle(self.path), {"id": "nobody"}))

    def test_a_plan_is_refused_when_the_book_changed_after_it_was_made(self):
        plan = plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="unison")
        apply(plan_decline(load_bundle(self.path), self.chorus), progress=lambda _: None)
        with self.assertRaisesRegex(ValueError, "changed"):
            apply(plan, progress=lambda _: None)

    def test_only_a_characters_own_voice_and_never_the_narrator_leads(self):
        narrator = next(role["voice_id"] for role in self.saved()["cast"]["roles"] if role["kind"] == "narration")
        with self.assertRaises(ValueError):
            plan_ensemble(load_bundle(self.path), narrator, voices=3, mode="unison")
        with self.assertRaisesRegex(ValueError, "2 to 8"):
            plan_ensemble(load_bundle(self.path), self.chorus, voices=9, mode="unison")

    def test_pool_voices_with_audition_scripts_can_be_replaced_by_named_characters(self):
        import json
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="unison"), progress=lambda _: None)
        document = self.saved()
        pool = [voice["id"] for voice in document["cast"]["voices"] if voice.get("member_of")]
        sidecar = self.path / "audition-scripts.json"
        sidecar.write_text(json.dumps({
            "version": 1, "source_fingerprint": fingerprint(document["source"]),
            "cast_fingerprint": fingerprint(document["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in document["cast"]["voices"]},
            "samples": {pool[0]: {"note": "a sample"}}}), encoding="utf-8")
        apply(plan_ensemble(load_bundle(self.path), self.chorus, voices=2, mode="unison", named=[self.mara, self.jon]),
              progress=lambda _: None)
        document = self.saved()
        self.assertEqual(self.lead(document)["ensemble"]["members"], [self.mara, self.jon])
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(saved["cast_fingerprint"], fingerprint(document["cast"]))
        self.assertFalse(set(pool) & (set(saved["scripts"]) | set(saved["samples"])), "the pool voices' scripts left")
        self.assertIn(self.mara, saved["scripts"])

    def test_a_revision_that_changes_anything_else_is_refused(self):
        from epub_tts_narrator.analysis_revision import revise_directories
        plan = plan_ensemble(load_bundle(self.path), self.chorus, voices=3, mode="unison")
        plan.candidate["segments"][1]["delivery"]["direction"] = "loud"
        with self.assertRaisesRegex(ValueError, "preserve"):
            revise_directories({plan.path: plan.candidate}, scope="ensembles", progress=lambda _: None)



class EnsembleSeriesTests(unittest.TestCase):
    def test_a_later_book_keeps_an_earlier_books_ensemble_with_its_pool_voices(self):
        from epub_tts_narrator.analysis_directory import continuation_registry
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        first = root / "book-1"
        document = build("chorus-1", "The Chorus", [("mara", "Mara", ()), ("chorus", "the chorus", ()), ("jon", "Jon", ())], PARAGRAPHS)
        linked = link_analysis(document, fresh_registry(first))
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(first), first, export_bundle)
        chorus = next(item for item in linked["cast"]["characters"] if item["name"] == "the chorus")
        apply(plan_ensemble(load_bundle(first), chorus["voice_id"], voices=3, mode="unison"), progress=lambda _: None)
        pool = [voice["id"] for voice in _completed_directory(first)[0]["cast"]["voices"] if voice.get("member_of")]

        second = build("chorus-2", "The Chorus Returns", [("chorus", "the chorus", ())],
                       [[("“We return,” ", "chorus"), ("they said in unison.", None)]])
        registry = continuation_registry(first, second["source"])
        second["cast"]["characters"][0]["series_identity"] = {
            "character_id": chorus["id"], "basis": "context", "review_required": False,
            "reason": "The same chorus returns.",
            "evidence": [{"block_id": "b1", "quote": second["source"]["blocks"][0]["text"]}]}
        two = link_analysis(second, registry)
        self.assertEqual(validate_document(two), [])
        lead = next(voice for voice in two["cast"]["voices"] if voice["id"] == chorus["voice_id"])
        self.assertEqual(lead["ensemble"]["members"], pool)
        self.assertTrue(set(pool) <= {voice["id"] for voice in two["cast"]["voices"]})


class EarlierBooks:
    """Book 1 has Mara and Jon; book 2, continuing it, has only "the pair"."""

    def setUp(self):
        from epub_tts_narrator.analysis_directory import continuation_registry
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        first, self.second = root / "book-1", root / "book-2"
        document = build("crones-1", "The Crones", [("mara", "Mara", ()), ("jon", "Jon", ())],
                         [[("“Hello,” ", "mara"), ("Mara said.", None)], [("“Hi,” ", "jon"), ("Jon said.", None)]])
        one = link_analysis(document, fresh_registry(first))
        publish_directory(one, fresh_registry(first), first, export_bundle)
        self.earlier = {item["name"]: item for item in one["cast"]["characters"]}
        second = build("crones-2", "The Crones Return", [("pair", "the pair", ())],
                       [[("“We return,” ", "pair"), ("they said together.", None)]])
        two = link_analysis(second, continuation_registry(first, second["source"]))
        publish_directory(two, continuation_registry(first, second["source"]), self.second, export_bundle)
        self.pair = two["cast"]["characters"][0]["voice_id"]


class EarlierCharactersAmongAGroupsVoicesTests(EarlierBooks, unittest.TestCase):
    """A group may be heard as characters only earlier books have (book 4's crones, in book 5)."""

    def test_they_are_offered_and_choosing_them_takes_them_into_the_book(self):
        mara, jon = self.earlier["Mara"]["voice_id"], self.earlier["Jon"]["voice_id"]
        shown = view(load_bundle(self.second), self.pair)
        self.assertIn((mara, "Mara"), shown["choosable"])
        self.assertIn((jon, "Jon"), shown["choosable"])
        self.assertEqual(shown["notes"], {mara: "from The Crones", jon: "from The Crones"})
        apply(plan_ensemble(load_bundle(self.second), self.pair, voices=2, mode="unison", named=[mara, jon]),
              progress=lambda _: None)
        document = _completed_directory(self.second)[0]
        self.assertEqual(validate_document(document), [])
        self.assertEqual([item["name"] for item in document["cast"]["characters"]], ["the pair", "Mara", "Jon"])
        self.assertEqual([item["id"] for item in document["cast"]["characters"][1:]],
                         [self.earlier["Mara"]["id"], self.earlier["Jon"]["id"]])
        plan = make_plan(load_bundle(self.second), renderer_config())
        chunk = next(chunk for chapter in plan["chapters"] for chunk in chapter["chunks"]
                     if chunk["segment"].get("voice_id") == self.pair)
        self.assertEqual([speaker["voice_id"] for speaker in chunk_speakers(chunk)], [mara, jon])
        self.assertNotIn(mara, view(load_bundle(self.second), self.pair)["notes"])

    def test_a_revision_taking_in_altered_records_is_refused(self):
        from epub_tts_narrator.analysis_revision import revise_directories
        mara = self.earlier["Mara"]["voice_id"]
        plan = plan_ensemble(load_bundle(self.second), self.pair, voices=2, mode="unison", named=[mara])
        taken = next(item for item in plan.candidate["cast"]["characters"] if item["name"] == "Mara")
        taken["name"] = "Mara the Elder"
        with self.assertRaisesRegex(ValueError, "earlier book's records"):
            revise_directories({plan.path: plan.candidate}, scope="ensembles", progress=lambda _: None)


class EarlierGroupsTakenInTests(unittest.TestCase):
    """An earlier book's group comes into a later book with every voice it is heard as (book 3's Everyone in book 6)."""

    def setUp(self):
        from epub_tts_narrator.analysis_directory import continuation_registry
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.first, self.second = root / "book-1", root / "book-2"
        one = build("everyone-1", "The Gathering",
                    [("mara", "Mara", ()), ("jon", "Jon", ()), ("everyone", "Everyone", ()), ("crones", "All Crones", ())],
                    [[("“Hello,” ", "mara"), ("Mara said.", None)], [("“Hi,” ", "jon"), ("Jon said.", None)],
                     [("“Welcome!” ", "everyone"), ("everyone shouted.", None)],
                     [("“Again,” ", "crones"), ("they said as one.", None)]])
        one = link_analysis(one, fresh_registry(self.first))
        publish_directory(one, fresh_registry(self.first), self.first, export_bundle)
        names = {item["name"]: item for item in one["cast"]["characters"]}
        self.everyone, self.crones = names["Everyone"], names["All Crones"]
        self.mara, self.jon = names["Mara"], names["Jon"]
        apply(plan_ensemble(load_bundle(self.first), self.everyone["voice_id"], voices=3, mode="split"),
              progress=lambda _: None)
        apply(plan_ensemble(load_bundle(self.first), self.crones["voice_id"], voices=2, mode="unison",
                            named=[self.mara["voice_id"], self.jon["voice_id"]]), progress=lambda _: None)
        two = build("everyone-2", "The Return", [("everyone", "Everyone", ())],
                    [[("“Yes!” ", "everyone"), ("everyone cried.", None)]])
        registry = continuation_registry(self.first, two["source"])
        two = link_analysis(two, registry)
        publish_directory(two, registry, self.second, export_bundle, continue_from=self.first)
        self.new_everyone = two["cast"]["characters"][0]

    def test_merging_into_an_earlier_books_group_brings_its_own_voices(self):
        from epub_tts_narrator.renderer.character_merge_command import apply_merge, plan_merge
        from types import SimpleNamespace
        store = SimpleNamespace(canonical_id=lambda voice: voice, load=lambda voice: None)
        # Book 2's own entry was set up as several voices too; those go with it, the kept group's setup stands.
        apply(plan_ensemble(load_bundle(self.second), self.new_everyone["voice_id"], voices=3, mode="unison"),
              progress=lambda _: None)
        apply_merge(plan_merge(load_bundle(self.second), None, self.new_everyone["id"], self.everyone["id"],
                               store=store), progress=lambda _: None)
        document = _completed_directory(self.second)[0]
        self.assertEqual(validate_document(document), [])
        lead = next(voice for voice in document["cast"]["voices"] if voice["id"] == self.everyone["voice_id"])
        self.assertEqual(len(lead["ensemble"]["members"]), 2)
        self.assertEqual([voice["id"] for voice in document["cast"]["voices"] if voice.get("member_of")],
                         lead["ensemble"]["members"])
        self.assertEqual(lead["ensemble"]["mode"], "split")

    def test_taking_in_a_group_heard_as_characters_takes_them_in_too(self):
        from epub_tts_narrator.earlier_cast import by_voice, take_in, validate_taken_in
        document, registry, _ = _completed_directory(self.second)
        records = by_voice(document, registry)[self.crones["voice_id"]]
        candidate = take_in(document, [records])
        self.assertEqual(validate_document(candidate), [])
        self.assertEqual([row["name"] for row in candidate["cast"]["characters"]],
                         ["Everyone", "All Crones", "Mara", "Jon"])
        self.assertEqual(sorted(validate_taken_in(document, candidate, registry)[1]),
                         sorted([self.crones["voice_id"], self.mara["voice_id"], self.jon["voice_id"]]))
        # A group of its own voices brings them along.
        candidate = take_in(document, [by_voice(document, registry)[self.everyone["voice_id"]]])
        self.assertEqual(validate_document(candidate), [])
        self.assertEqual(len([voice for voice in candidate["cast"]["voices"]
                              if voice.get("member_of") == self.everyone["voice_id"]]), 2)
        trimmed, added = validate_taken_in(document, candidate, registry)
        self.assertEqual(trimmed["cast"], document["cast"])
        self.assertEqual(len(added), 3)


class EnsembleDetailsTests(unittest.TestCase):
    def test_the_details_say_what_a_person_chose_or_what_analysis_proposed(self):
        from epub_tts_narrator.renderer.cast_tui_model import ensemble_text
        rows = {"v-chorus": {"voice_id": "v-chorus", "label": "the chorus"},
                "v-pool": {"voice_id": "v-pool", "label": "the chorus, voice 2"}}
        proposal = {"proposed_voices": 4, "proposed_mode": "unison",
                    "evidence": [{"block_id": "b2", "quote": "they said in unison"}]}
        self.assertEqual(ensemble_text({"group": proposal}, rows),
                         "Proposed as a group of 4 voices (all together, the same words at once) from "
                         "“they said in unison”; speaks in one voice until you press C")
        chosen = {"members": ["v-pool"], "mode": "staggered", "mix": "swell", "basis": "user"}
        self.assertEqual(ensemble_text({"group": proposal, "ensemble": chosen}, rows),
                         "2 voices, the same words, voices entering one after another, mixed swell: "
                         "this voice, the chorus, voice 2")
        self.assertTrue(ensemble_text({"member_of": "v-chorus"}, rows).startswith("One of the voices of the chorus."))
        self.assertEqual(ensemble_text({"ensemble": {"members": [], "mode": "single", "basis": "user"}}, rows),
                         "Kept as one voice (you chose; C changes it)")
        self.assertEqual(ensemble_text({}, rows), "")


class NewVoiceDescriptionTests(unittest.TestCase):
    """Saving a group's new voices has the model describe them apart; without a model the simple ones stay."""

    def setUp(self):
        from types import SimpleNamespace
        from cast_tui_fixtures import FakePlayer, FakeSession
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        self.controller = CastController(FakeSession(), FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.refreshed, self.closed, self.fail = [], [], None
        test = self

        class Session:
            def refresh_prompts(self, *, voice_ids, config_path=None):
                if test.fail:
                    raise test.fail
                test.refreshed.append(voice_ids)

            def close(self):
                test.closed.append(True)
        self.controller.session_for = lambda directory: Session()
        self.plan = SimpleNamespace(name="the chorus", summary="the chorus: 3 voices", path="book", hashes={},
                                    candidate={}, added=("v-pool-2", "v-pool-3"))

    def save(self):
        from unittest.mock import patch
        with patch("epub_tts_narrator.renderer.ensemble_command.apply"):
            self.controller.save_ensemble(self.plan)
            self.controller.jobs.wait_idle(5)
        return " ".join(text for _, _, text in self.controller.messages)

    def test_new_voices_are_described_by_the_model_once_saved(self):
        log = self.save()
        self.assertEqual(self.refreshed, [["v-pool-2", "v-pool-3"]])
        self.assertEqual(self.closed, [True])
        self.assertIn("Described 2 new voice(s) for the chorus so they sound apart", log)
        self.assertTrue(self.controller.reopen)

    def test_without_a_model_the_group_is_still_saved_with_simple_descriptions(self):
        self.fail = ValueError("Voice prompt refresh needs the configured analysis model")
        log = self.save()
        self.assertIn("Kept simple descriptions for the chorus's new voices", log)
        self.assertTrue(self.controller.reopen)

    def test_a_change_that_adds_no_voices_asks_nothing(self):
        self.plan.added = ()
        self.save()
        self.assertEqual((self.refreshed, self.closed), ([], []))


class GroupListTests(unittest.TestCase):
    """The cast list shows a group's voices under it, and which groups are proposed."""

    def setUp(self):
        from cast_tui_fixtures import FakePlayer, FakeSession, voice_row
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        chorus = voice_row("v-chorus", "the chorus") | {
            "ensemble": {"members": ["v-pool-2", "v-pool-3"], "mode": "pool", "basis": "user"}}
        crowd = voice_row("v-crowd", "the crowd") | {"group": {"proposed_voices": 5, "proposed_mode": "unison"}}
        pool = [voice_row(voice, f"the chorus, voice {voice[-1]}") | {"member_of": "v-chorus", "characters": []}
                for voice in ("v-pool-2", "v-pool-3")]
        session = FakeSession(rows=[chorus, voice_row("v-mara", "Mara"), crowd, *pool])
        session.bundle = {"cast": {"characters": [{"id": "c-chorus", "name": "the chorus",
                                                   "voice_id": "v-chorus"}]}}
        self.controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(self.controller.close)
        self.controller.refresh()

    def listed(self):
        return [(row["voice_id"], note) for row, _, note in self.controller.visible()]

    def test_a_groups_voices_follow_it_and_each_says_whose_it_is(self):
        self.assertEqual(self.listed(), [
            ("v-chorus", "group of 3 voices, pool; no voice yet; g generates one"),
            ("v-pool-2", "one of the chorus's voices; no voice yet; g generates one"),
            ("v-pool-3", "one of the chorus's voices; no voice yet; g generates one"),
            ("v-mara", "no voice yet; g generates one"),
            ("v-crowd", "proposed group of 5: C sets up its voices; no voice yet; g generates one")])

    def test_a_groups_voices_stay_under_it_when_the_list_is_ordered_by_passages(self):
        counts = {"v-chorus": 3, "v-pool-2": 3, "v-pool-3": 9, "v-mara": 12, "v-crowd": 1}
        for row in self.controller.session._rows:
            row["passages"] = counts[row["voice_id"]]
        self.controller.refresh()
        self.assertEqual([voice for voice, _ in self.listed()],
                         ["v-mara", "v-chorus", "v-pool-3", "v-pool-2", "v-crowd"])

    def test_sorting_by_status_lists_every_voice_on_its_own(self):
        self.controller.filter.by_status = True
        self.assertEqual(len(self.listed()), 5)

    def test_merging_or_renaming_a_groups_voice_points_to_the_group(self):
        row = self.controller.row("v-pool-2")
        with self.assertRaisesRegex(ValueError, "is one of the chorus's voices, not a character: choose the group"):
            self.controller.character(row)


class EnsembleCastScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_shift_c_asks_how_many_voices_how_they_speak_and_saves_after_confirmation(self):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from cast_tui_fixtures import FakePlayer, FakeSession, voice_row
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen, MultiChoiceScreen
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        session = FakeSession(rows=[voice_row("v-chorus", "the chorus"), voice_row("v-mara", "Mara")])
        session.store = None
        session.bundle = {"cast": {"characters": []}}
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        asked = []
        controller.ensemble_view = lambda row: {
            "name": "the chorus", "group": {"proposed_voices": 4}, "ensemble": None, "voices": 4, "mode": "unison",
            "mix": None, "named_members": [], "choosable": [("v-mara", "Mara")],
            "evidence": ["they said in unison"]}

        def plan(row, **choice):
            asked.append(choice)
            return SimpleNamespace(name="the chorus", summary="the chorus: 4 voices", path=None, hashes={},
                                   candidate={}, added=())
        controller.ensemble_plan = plan
        app = CastApp(controller, title="Fixture Book", startup=False)
        with patch("epub_tts_narrator.renderer.ensemble_command.apply") as apply:
            async with app.run_test(size=(160, 45)) as pilot:
                app.query_one("#voices", DataTable).focus()
                await pilot.pause()
                await pilot.press("C")
                self.assertIsInstance(app.screen, ChoiceScreen)
                await pilot.press("down", "enter")              # choose how many and how they speak
                self.assertIsInstance(app.screen, ChoiceScreen)
                await pilot.press("down", "down", "enter")      # 4 voices (the proposal)
                await pilot.press("enter")                      # unison first: the proposed mode
                await pilot.press("down", "down", "down", "enter")  # crowd mix
                self.assertIsInstance(app.screen, ChoiceScreen)
                await pilot.press("down", "enter")              # some are characters in the cast
                self.assertIsInstance(app.screen, MultiChoiceScreen)
                await pilot.press("enter")                      # none of them after all
                self.assertIsInstance(app.screen, ConfirmScreen)
                self.assertFalse(apply.called, "nothing is saved before the person confirms")
                await pilot.press("y")
                controller.jobs.wait_idle(5)
                await pilot.pause(1)
        self.assertEqual(asked, [{"voices": 4, "mode": "unison", "mix": "crowd", "named": []}])
        self.assertTrue(apply.called)
        self.assertTrue(controller.reopen)


    async def test_shift_c_first_offers_the_group_its_own_proposed_voices_in_one_step(self):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from cast_tui_fixtures import FakePlayer, FakeSession, voice_row
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from epub_tts_narrator.tui_widgets import ChoiceScreen, ConfirmScreen
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        session = FakeSession(rows=[voice_row("v-jotun", "dead jotun"), voice_row("v-mara", "Mara")])
        session.store = None
        session.bundle = {"cast": {"characters": []}}
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        asked = []
        controller.ensemble_view = lambda row: {
            "name": "dead jotun", "group": {"proposed_voices": 4}, "ensemble": None, "voices": 4, "mode": "unison",
            "mix": None, "named_members": [], "choosable": [("v-mara", "Mara")],
            "evidence": ["several said in unison"]}

        def plan(row, **choice):
            asked.append(choice)
            return SimpleNamespace(name="dead jotun", summary="dead jotun: 4 voices", path=None, hashes={},
                                   candidate={}, added=())
        controller.ensemble_plan = plan
        app = CastApp(controller, title="Fixture Book", startup=False)
        with patch("epub_tts_narrator.renderer.ensemble_command.apply"):
            async with app.run_test(size=(160, 45)) as pilot:
                app.query_one("#voices", DataTable).focus()
                await pilot.pause()
                await pilot.press("C")
                self.assertIsInstance(app.screen, ChoiceScreen)
                self.assertIn("Give it its own 4 voices, unison (proposed from the book)",
                              str(app.screen.options[0][1]))
                await pilot.press("enter")
                self.assertIsInstance(app.screen, ConfirmScreen)
                await pilot.press("y")
                controller.jobs.wait_idle(5)
                await pilot.pause(1)
        self.assertEqual(asked, [{"voices": 4, "mode": "unison", "mix": None, "named": []}])

    async def test_shift_c_makes_a_groups_crowd_murmur_and_shows_why_one_failed(self):
        import asyncio
        from cast_tui_fixtures import FakePlayer, FakeSession, voice_row
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from epub_tts_narrator.tui_widgets import ChoiceScreen, DetailScreen
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        failed = {"passages": 1, "line": False, "voices": 3, "status": "failed", "audio_file": None,
                  "error": "Its last take was heard saying different words (text_mismatch)",
                  "lines": [{"voice_id": "v-chorus", "text_sha256": "x", "rounds": ["a", "b"]}]}
        missing = {**failed, "status": "missing", "error": None, "lines": []}
        session = FakeSession(rows=[{**voice_row("v-chorus", "the chorus"), "murmurs": [missing]},
                                    voice_row("v-mara", "Mara")])
        session.store = None
        session.bundle = {"cast": {"characters": []}}
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        controller.ensemble_view = lambda row: {
            "name": "the chorus", "group": None, "ensemble": {"members": ["v-1", "v-2"]}, "voices": 3,
            "mode": "unison", "mix": None, "named_members": [], "choosable": [], "evidence": [],
            "ensemble_voices": 3}
        made = []
        controller.make_murmur = lambda row, fresh=False: made.append((row["voice_id"], fresh))
        app = CastApp(controller, title="Fixture Book", startup=False)
        async with app.run_test(size=(160, 45)) as pilot:
            app.query_one("#voices", DataTable).focus()
            await pilot.pause()
            await pilot.press("C")
            self.assertIsInstance(app.screen, ChoiceScreen)
            keys = [key for key, _ in app.screen.options]
            self.assertIn("bed-make", keys)
            await pilot.press(*["down"] * keys.index("bed-make"), "enter")
            await pilot.pause()
            self.assertEqual(made, [("v-chorus", False)])
            controller._rows[0]["murmurs"] = [failed]
            await pilot.press("C")
            keys = [key for key, _ in app.screen.options]
            self.assertEqual([key for key in keys if key.startswith("bed-")], ["bed-why", "bed-takes", "bed-remake"])
            await pilot.press(*["down"] * keys.index("bed-why"), "enter")
            await pilot.pause()
            self.assertIsInstance(app.screen, DetailScreen)
            self.assertIn("heard saying different words", app.screen.text)

    async def test_a_groups_voices_are_listed_under_it_and_notes_go_to_the_group(self):
        import asyncio
        from cast_tui_fixtures import FakePlayer, FakeSession, voice_row
        from epub_tts_narrator.renderer.cast_tui import CastApp
        from epub_tts_narrator.renderer.cast_tui_model import CastController
        from textual.widgets import DataTable
        asyncio.get_running_loop().slow_callback_duration = 10
        chorus = voice_row("v-chorus", "the chorus") | {
            "ensemble": {"members": ["v-pool-2"], "mode": "pool", "basis": "user"}}
        pool = voice_row("v-pool-2", "the chorus, voice 2") | {"member_of": "v-chorus", "characters": []}
        controller = CastController(FakeSession(rows=[chorus, voice_row("v-mara", "Mara"), pool]), FakePlayer(),
                                    describe_error=str)
        self.addCleanup(controller.close)
        app = CastApp(controller, title="Fixture Book", startup=False)
        warnings = []
        notify = app.notify
        app.notify = lambda message, **options: (warnings.append(message), notify(message, **options))[1]
        async with app.run_test(size=(160, 45)) as pilot:
            table = app.query_one("#voices", DataTable)
            names = [str(table.get_row_at(index)[0]) for index in range(table.row_count)]
            self.assertEqual(names, ["the chorus", "  └ the chorus, voice 2", "Mara"])
            table.focus()
            table.move_cursor(row=1)
            await pilot.pause()
            await pilot.press("n")
            await pilot.pause()
            self.assertIs(app.screen, app.screen_stack[0], "no notes editor opens for a group's voice")
        self.assertTrue(any("add them to the chorus" in message for message in warnings))


if __name__ == "__main__":
    unittest.main()
