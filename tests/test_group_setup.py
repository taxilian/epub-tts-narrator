"""Analysis sets up the groups it proposes as several voices; the cast screen suggests the same count."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.analysis_directory import _completed_directory, fresh_registry, publish_directory
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.group_setup import describe, pool_speakers, set_up, set_up_groups, suggested_voices
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.renderer.bundle import chunk_speakers, load_bundle, make_plan
from epub_tts_narrator.renderer.ensemble_command import apply, plan_decline, plan_ensemble, view
from epub_tts_narrator.series import link_analysis
from shared_fixtures import renderer_config
from test_character_merge import AUDITION, build

# Three separate Dryads speak in one chapter: "one of", "another" and "another" open slots 1–3,
# and "the Dryad" right after the second keeps hers.
PARAGRAPHS = [
    [("Mara waved. ", None), ("“Hello,” ", "mara"), ("she said.", None)],
    [("“A boy!” ", "dryads"), ("one of the Dryads squealed.", None)],
    [("“Let me see,” ", "dryads"), ("another giggled.", None)],
    [("“Mine,” ", "dryads"), ("the Dryad insisted.", None)],
    [("“No, mine,” ", "dryads"), ("another one said.", None)],
]
SLOTS = {"b2:0": 1, "b3:0": 2, "b4:0": 2, "b5:0": 3}


def group(mode="pool", voices=None):
    return {"size": None, "scale": "several", "members": [], "proposed_voices": voices, "proposed_mode": mode,
            "basis": "analysis", "evidence": [{"block_id": "b2", "quote": "one of the Dryads squealed."}]}


def book(mode="pool", voices=None, slots=True):
    document = build("dryad-book", "The Dryads", [("mara", "Mara", ()), ("dryads", "Dryad girls", ())], PARAGRAPHS)
    dryads = next(item for item in document["cast"]["characters"] if item["id"] == "dryads")
    dryads["group"] = group(mode, voices)
    for row in document["segments"]:
        if slots and row["id"] in SLOTS:
            tag = document["source"]["blocks"][int(row["block_id"][1:]) - 1]["text"][len(row["text"]):]
            row["ensemble"] = {"slot": SLOTS[row["id"]], "basis": "explicit",
                               "evidence": [{"block_id": row["block_id"], "quote": tag}]}
    return document


class Requests:
    """Answers every voice description request; records what it was asked."""

    def __init__(self):
        self.asked = []

    def run(self, system, payload, validate, cancelled=None):
        self.asked.append(payload)
        number = payload["group_voice"]["voice"]
        return validate({"description": f"Female, young, voice {number} of the Dryads, airy and distinct.",
                         "reason": "Told apart from the others."})


class SettingUpTests(unittest.TestCase):
    def test_a_pool_is_given_one_voice_for_each_individual_a_chapter_names(self):
        document = book()
        dryads = document["cast"]["characters"][1]
        self.assertEqual(pool_speakers(document, dryads["voice_id"]), 3)
        self.assertEqual(suggested_voices(document, dryads), 3, "the slots, not the scale's four")
        candidate, done = set_up(document)
        self.assertEqual(validate_document(candidate), [])
        lead = next(voice for voice in candidate["cast"]["voices"] if voice["id"] == dryads["voice_id"])
        self.assertEqual(lead["ensemble"], {"members": ["v_dryads-pool-2", "v_dryads-pool-3"], "mode": "pool",
                                            "basis": "analysis"})
        pool = [voice for voice in candidate["cast"]["voices"] if voice.get("member_of") == dryads["voice_id"]]
        self.assertEqual(len({voice["description"] for voice in pool}), 2, "each pool voice is described apart")
        self.assertEqual(done, [("Dryad girls", 3, "pool", ("v_dryads-pool-2", "v_dryads-pool-3"), None)])
        # Each pool voice records where it came from: the words the group was proposed from.
        self.assertEqual([voice["origin"] for voice in pool],
                         [{"kind": "group_voice", "evidence": group()["evidence"],
                           "reason": "One of the voices Dryad girls is heard as."}] * 2)

    def test_slots_are_counted_per_chapter_since_a_voice_is_kept_only_within_one(self):
        document = book()
        for block in document["source"]["blocks"][3:]:
            block["chapter_id"] = "ch2"   # slots 2 and 3 in a later chapter, slot 1 alone in the first
        self.assertEqual(pool_speakers(document, "v_dryads"), 2)

    def test_without_slots_the_count_comes_from_the_tags_size_or_scale(self):
        document = book(slots=False)
        self.assertEqual(suggested_voices(document, document["cast"]["characters"][1]), 4, "the scale several")
        self.assertEqual(suggested_voices(document, {"voice_id": "v_dryads", "group": group("unison", 6)}), 6)
        self.assertEqual(suggested_voices(document, {"voice_id": "v_dryads", "group": group("unison", 12)}), 8)
        unsized = group("pool") | {"scale": None}
        self.assertEqual(suggested_voices(document, {"voice_id": "v_dryads", "group": unsized}), 3)

    def test_a_crowd_shouting_as_one_gets_the_crowd_mix(self):
        document = book(mode="unison", slots=False)
        dryads = next(item for item in document["cast"]["characters"] if item["id"] == "dryads")
        dryads["group"]["scale"] = "crowd"
        candidate, _ = set_up(document)
        lead = next(voice for voice in candidate["cast"]["voices"] if voice["id"] == dryads["voice_id"])
        self.assertEqual((lead["ensemble"]["mode"], lead["ensemble"]["mix"]), ("unison", "crowd"))
        self.assertEqual(validate_document(candidate), [])

    def test_a_persons_ensemble_or_decline_is_never_set_up_again_and_it_is_idempotent(self):
        once, _ = set_up(book())
        twice, done = set_up(once)
        self.assertEqual((twice, done), (once, []))
        declined = book()
        declined["cast"]["voices"][2]["ensemble"] = {"members": [], "mode": "single", "basis": "user"}
        self.assertEqual(set_up(declined)[1], [])

    def test_a_broken_analysis_setup_is_redone_keeping_the_pool_voices_it_still_needs(self):
        once, _ = set_up(book())
        lead = next(voice for voice in once["cast"]["voices"] if voice["id"] == "v_dryads")
        pool_2 = next(voice for voice in once["cast"]["voices"] if voice["id"] == "v_dryads-pool-2")
        pool_2["description"] = "Female, young, the second Dryad as cast."
        cases = {
            "count": ({"members": ["v_dryads-pool-2"], "mode": "pool"}, "2 voices instead of 3"),
            "mode": ({"members": ["v_dryads-pool-2", "v_dryads-pool-3"], "mode": "unison"}, "unison instead of pool"),
            "stranger": ({"members": ["v_dryads-pool-2", "v_mara"], "mode": "pool"}, "another character's voice among its pool voices"),
        }
        for name, (setup, why) in cases.items():
            with self.subTest(name):
                broken = deepcopy(once)
                voices = broken["cast"]["voices"]
                next(voice for voice in voices if voice["id"] == "v_dryads")["ensemble"] = dict(setup, basis="analysis")
                broken["cast"]["voices"] = [voice for voice in voices if voice["id"] in
                                            {"vn", "v_mara", "v_dryads", *setup["members"]}]
                self.assertEqual(validate_document(broken), [], "valid, only not what analysis sets up")
                fixed, done = set_up(broken)
                self.assertEqual(validate_document(fixed), [])
                self.assertEqual([(item[0], item[4]) for item in done], [("Dryad girls", why)])
                fixed_lead = next(voice for voice in fixed["cast"]["voices"] if voice["id"] == "v_dryads")
                self.assertEqual(fixed_lead["ensemble"], lead["ensemble"])
                kept = next(voice for voice in fixed["cast"]["voices"] if voice["id"] == "v_dryads-pool-2")
                self.assertEqual(kept["description"], "Female, young, the second Dryad as cast.")
                self.assertEqual(set_up(fixed)[1], [], "fixed once")

    def test_a_persons_setup_is_theirs_even_when_analysis_would_choose_another(self):
        once, _ = set_up(book())
        chosen = deepcopy(once)
        lead = next(voice for voice in chosen["cast"]["voices"] if voice["id"] == "v_dryads")
        lead["ensemble"] = {"members": ["v_dryads-pool-2", "v_dryads-pool-3"], "mode": "unison", "basis": "user"}
        self.assertEqual(set_up(chosen), (chosen, []))

    def test_only_a_person_keeps_a_group_as_one_voice(self):
        document = book()
        document["cast"]["voices"][2]["ensemble"] = {"members": [], "mode": "single", "basis": "analysis"}
        self.assertTrue(any("only a person keeps a group as one voice" in error
                            for error in validate_document(document)))

    def test_the_model_describes_the_new_voices_so_they_sound_apart(self):
        candidate, done = set_up(book())
        requests = Requests()
        described = describe(candidate, done[0][3], requests)
        self.assertEqual(sorted(payload["group_voice"]["voice"] for payload in requests.asked), [2, 3])
        pool = {voice["id"]: voice["description"] for voice in described["cast"]["voices"] if voice.get("member_of")}
        self.assertEqual(pool["v_dryads-pool-2"], "Female, young, voice 2 of the Dryads, airy and distinct.")
        self.assertEqual(validate_document(described), [])


class SavedBookTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve() / "book"
        linked = link_analysis(book(), fresh_registry(self.path))
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(self.path), self.path, export_bundle)
        self.dryads = next(item for item in linked["cast"]["characters"] if item["name"] == "Dryad girls")["voice_id"]
        self.config = {"provider": {"model": None}, "analysis": {}}

    def test_the_cast_screen_suggests_the_same_count_before_it_is_set_up(self):
        self.assertEqual(view(load_bundle(self.path), self.dryads)["voices"], 3)

    def test_rerunning_analyze_sets_the_group_up_and_each_individual_keeps_a_voice(self):
        said = []
        self.assertTrue(set_up_groups(self.path, self.config, lambda settings: None, said.append))
        self.assertFalse(set_up_groups(self.path, self.config, lambda settings: None, said.append))
        lead = next(voice for voice in _completed_directory(self.path)[0]["cast"]["voices"]
                    if voice["id"] == self.dryads)
        self.assertEqual((lead["ensemble"]["mode"], len(lead["ensemble"]["members"])), ("pool", 2))
        self.assertTrue(any("Set up Dryad girls as 3 voices (pool)" in line for line in said))
        plan = make_plan(load_bundle(self.path), renderer_config())
        heard = {chunk["segment"]["id"]: chunk["ensemble"]["performers"][0]["voice_id"]
                 for chapter in plan["chapters"] for chunk in chapter["chunks"] if chunk.get("ensemble")}
        self.assertEqual(len({heard["b2:0"], heard["b3:0"], heard["b5:0"]}), 3, "three individuals, three voices")
        self.assertEqual(heard["b3:0"], heard["b4:0"], "the Dryad who goes on speaking keeps her voice")

    def test_a_person_can_change_it_or_keep_the_group_as_one_voice(self):
        set_up_groups(self.path, self.config, lambda settings: None, lambda _: None)
        self.assertEqual(view(load_bundle(self.path), self.dryads)["voices"], 3)
        apply(plan_decline(load_bundle(self.path), self.dryads), progress=lambda _: None)
        document = _completed_directory(self.path)[0]
        self.assertFalse(any(voice.get("member_of") for voice in document["cast"]["voices"]))
        self.assertFalse(set_up_groups(self.path, self.config, lambda settings: None, lambda _: None))

    def test_rerunning_analyze_redoes_a_broken_setup_it_made(self):
        from epub_tts_narrator.analysis_revision import revise_directories
        set_up_groups(self.path, self.config, lambda settings: None, lambda _: None)
        broken = _completed_directory(self.path)[0]
        lead = next(voice for voice in broken["cast"]["voices"] if voice["id"] == self.dryads)
        lead["ensemble"]["members"] = lead["ensemble"]["members"][:1]
        broken["cast"]["voices"] = [voice for voice in broken["cast"]["voices"]
                                    if voice.get("member_of") != self.dryads or voice["id"] in lead["ensemble"]["members"]]
        revise_directories({self.path: broken}, scope="ensembles", progress=lambda _: None)
        said = []
        self.assertTrue(set_up_groups(self.path, self.config, lambda settings: None, said.append))
        self.assertTrue(any("Redid Dryad girls's setup (it had 2 voices instead of 3) as 3 voices" in line
                            for line in said), said)
        lead = next(voice for voice in _completed_directory(self.path)[0]["cast"]["voices"]
                    if voice["id"] == self.dryads)
        self.assertEqual(len(lead["ensemble"]["members"]), 2)

    def test_removing_pool_voices_takes_their_saved_scripts_with_them_and_the_book_still_casts(self):
        # cookbooks-and-demons: a later setup dropped two pool voices whose audition scripts the analysis had saved;
        # the cast screen then refused the book ("Invalid saved character audition script").
        from epub_tts_narrator.audition_scripts import _saved
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name).resolve() / "book"
        linked, _ = set_up(link_analysis(book(), fresh_registry(path)))
        pool = [voice["id"] for voice in linked["cast"]["voices"] if voice.get("member_of")]
        self.assertEqual(len(pool), 2)
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(path), path, export_bundle)
        dryads = next(item for item in linked["cast"]["characters"] if item["name"] == "Dryad girls")["voice_id"]
        apply(plan_decline(load_bundle(path), dryads), progress=lambda _: None)
        document = _completed_directory(path)[0]
        samples = document["provenance"]["voice_samples"]
        self.assertFalse(set(pool) & set(samples["scripts"]), "the removed pool voices' scripts leave with them")
        self.assertEqual(samples["cast_fingerprint"], fingerprint(document["cast"]))
        self.assertEqual(set(_saved(load_bundle(path))), {voice["id"] for voice in document["cast"]["voices"]})

    def test_a_book_saved_with_scripts_of_voices_no_longer_in_its_cast_still_opens_for_casting(self):
        from epub_tts_narrator.audition_scripts import _saved
        bundle = load_bundle(self.path)
        bundle["manifest"]["provenance"]["voice_samples"]["scripts"]["v_gone-pool-2"] = deepcopy(AUDITION)
        self.assertNotIn("v_gone-pool-2", _saved(bundle))


if __name__ == "__main__":
    unittest.main()


class EarlierBookSetupTests(unittest.TestCase):
    """A group a person set up in an earlier book is set up the same way in later ones (book 4's crones in book 5)."""

    def setUp(self):
        from epub_tts_narrator.analysis_directory import continuation_registry
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.first, self.second = root / "book-1", root / "book-2"
        crones = {"size": None, "scale": "several", "members": [], "proposed_voices": 3, "proposed_mode": "unison",
                  "basis": "analysis", "evidence": [{"block_id": "b3", "quote": "they said as one."}]}
        one = build("crones-1", "The Crones", [("mara", "Mara", ()), ("jon", "Jon", ()), ("crones", "All Crones", ())],
                    [[("“Hello,” ", "mara"), ("Mara said.", None)], [("“Hi,” ", "jon"), ("Jon said.", None)],
                     [("“Welcome,” ", "crones"), ("they said as one.", None)]])
        next(item for item in one["cast"]["characters"] if item["id"] == "crones")["group"] = deepcopy(crones)
        one = link_analysis(one, fresh_registry(self.first))
        publish_directory(one, fresh_registry(self.first), self.first, export_bundle)
        names = {item["name"]: item for item in one["cast"]["characters"]}
        self.mara, self.jon = names["Mara"]["voice_id"], names["Jon"]["voice_id"]
        self.crones = names["All Crones"]["voice_id"]
        two = build("crones-2", "The Crones Return", [("crones", "All Crones", ())],
                    [[("“Again,” ", "crones"), ("they said as one.", None)]])
        crones["evidence"] = [{"block_id": "b1", "quote": "they said as one."}]
        two["cast"]["characters"][0]["group"] = crones
        two["cast"]["characters"][0]["series_identity"] = {
            "character_id": names["All Crones"]["id"], "basis": "context", "review_required": False,
            "reason": "The crones return.", "evidence": [{"block_id": "b1", "quote": "they said as one."}]}
        registry = continuation_registry(self.first, two["source"])
        two = link_analysis(two, registry)
        self.assertEqual(two["cast"]["characters"][0]["voice_id"], names["All Crones"]["voice_id"])
        two["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(two["source"]), "cast_fingerprint": fingerprint(two["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in two["cast"]["voices"]}, "samples": {}}
        publish_directory(two, registry, self.second, export_bundle, continue_from=self.first)
        self.config = {"provider": {"model": None}, "analysis": {}}
        # Book 2 was set up by analysis (three voices of its own) before the person chose book 1's crones.
        self.assertTrue(set_up_groups(self.second, self.config, lambda settings: None, lambda _: None))
        apply(plan_ensemble(load_bundle(self.first), self.crones, voices=2, mode="unison", mix="tight",
                            named=[self.mara, self.jon]), progress=lambda _: None)

    def lead(self, path):
        return next(voice for voice in _completed_directory(path)[0]["cast"]["voices"] if voice["id"] == self.crones)

    def test_rerunning_analyze_sets_it_up_as_the_person_did_and_takes_its_voices_in(self):
        said = []
        self.assertTrue(set_up_groups(self.second, self.config, lambda settings: None, said.append))
        self.assertEqual(self.lead(self.second)["ensemble"], self.lead(self.first)["ensemble"])
        document = _completed_directory(self.second)[0]
        self.assertEqual(validate_document(document), [])
        self.assertEqual([item["name"] for item in document["cast"]["characters"]], ["All Crones", "Mara", "Jon"])
        self.assertFalse(any(voice.get("member_of") for voice in document["cast"]["voices"]), "its pool voices go")
        self.assertTrue(any("Set up All Crones as you did in The Crones as 2 voices (unison)" in line
                            for line in said), said)
        plan = make_plan(load_bundle(self.second), renderer_config())
        chunk = next(chunk for chapter in plan["chapters"] for chunk in chapter["chunks"]
                     if chunk["segment"].get("voice_id") == self.crones)
        self.assertEqual([speaker["voice_id"] for speaker in chunk_speakers(chunk)], [self.mara, self.jon])
        self.assertFalse(set_up_groups(self.second, self.config, lambda settings: None, lambda _: None))

    def test_this_books_own_person_choice_is_never_replaced(self):
        apply(plan_decline(load_bundle(self.second), self.crones), progress=lambda _: None)
        self.assertFalse(set_up_groups(self.second, self.config, lambda settings: None, lambda _: None))
        self.assertEqual(self.lead(self.second)["ensemble"]["mode"], "single")

    def test_the_cast_screen_offers_it_and_saving_it_sets_the_group_up_the_same(self):
        from epub_tts_narrator.renderer.ensemble_command import plan_earlier_setup
        shown = view(load_bundle(self.second), self.crones)
        self.assertEqual(shown["earlier_setup"], {"book": "The Crones", "text": "2 voices, unison, mixed tight: Mara, Jon"})
        plan = plan_earlier_setup(load_bundle(self.second), self.crones)
        self.assertEqual(plan.summary, "All Crones: as in The Crones, 2 voices, unison, mixed tight: Mara, Jon")
        apply(plan, progress=lambda _: None)
        self.assertEqual(self.lead(self.second)["ensemble"], self.lead(self.first)["ensemble"])
        self.assertEqual(validate_document(_completed_directory(self.second)[0]), [])
        self.assertIsNone(view(load_bundle(self.second), self.crones)["earlier_setup"])
