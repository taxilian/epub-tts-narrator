"""Analysis proposes groups and their line cues from speaker tags; names alone never decide."""

import unittest

from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.group_cues import group_warnings
from epub_tts_narrator.group_proposals import propose_groups
from test_character_merge import build


def proposed(characters, paragraphs):
    document = build("groups", "Groups", characters, paragraphs)
    candidate, changes = propose_groups(document)
    groups = {character["id"]: character["group"] for character in candidate["cast"]["characters"]
              if "group" in character}
    lines = {row["id"]: {key: value for key, value in row["ensemble"].items() if key != "evidence"}
             for row in candidate["segments"] if "ensemble" in row}
    return candidate, groups, lines, changes


class GroupProposalTests(unittest.TestCase):
    def test_a_group_whose_tags_say_several_people_speak_is_proposed_with_the_tag_as_evidence(self):
        candidate, groups, _, _ = proposed([("farmhands", "seven masked farmhands", ())], [
            [("“We are the Gods,” ", "farmhands"), ("they said in unison.", None)],
            [("“Bless this house,” ", "farmhands"), ("the seven responded.", None)]])
        self.assertEqual(validate_document(candidate), [])
        group = groups["farmhands"]
        self.assertEqual((group["size"], group["scale"], group["proposed_voices"], group["proposed_mode"]),
                         (7, "many", 7, "unison"))
        self.assertEqual(group["basis"], "analysis")
        self.assertEqual(group["evidence"][0]["quote"], "they said in unison.")

    def test_anonymous_members_get_pool_slots_and_the_same_individual_keeps_hers(self):
        _, groups, lines, _ = proposed([("dryads", "Dryad girls", ())], [
            [("“It looks healthy,” ", "dryads"), ("one of the others observed.", None)],
            [("“Let us keep it,” ", "dryads"), ("another one said.", None)],
            [("“Kisses,” ", "dryads"), ("the Dryad offered.", None)],
            [("“Eight,” ", "dryads"), ("someone countered.", None)]])
        self.assertEqual(groups["dryads"]["proposed_mode"], "pool")
        self.assertEqual([lines[key].get("slot") for key in ("b1:0", "b2:0", "b3:0", "b4:0")], [1, 2, 2, 3])

    def test_a_crowd_and_a_part_of_a_group_are_sized_from_the_tags(self):
        _, groups, lines, _ = proposed([("legion", "Tolnedran legionnaires", ())], [
            [("“From Cthol Murgos,” ", "legion"), ("several of them answered her.", None)],
            [("“Ce-Ne-dra!” ", "legion"), ("the legions chanted together.", None)]])
        # "the legions" make it a crowd; the line "several of them" answer takes three of its voices.
        self.assertEqual((groups["legion"]["scale"], groups["legion"]["proposed_voices"]), ("crowd", 8))
        self.assertEqual(lines["b1:0"]["lanes"], 3)

    def test_one_persons_lines_and_a_named_twin_are_never_proposed(self):
        _, groups, _, _ = proposed([("farmer", "stout farmer", ()), ("beltira", "Beltira", ()),
                                    ("rabbas", "Rabbas", ())], [
            [("Beltira and Belkira came in.", None)],  # a person's name is one the book writes
            [("“Good day,” ", "farmer"), ("the farmer said.", None)],
            [("“Come in,” ", "farmer"), ("the farmer said.", None)],
            [("“The Guide,” ", "beltira"), ("the twins said in unison.", None)],
            [("“The Bear,” ", "beltira"), ("they said together.", None)],
            [("“Never,” ", "rabbas"), ("Rabbas protested.", None)]])
        self.assertEqual(groups, {})

    def test_a_crowd_or_army_named_by_the_analysis_is_proposed_from_its_tags(self):
        # The quote markup names unnamed speakers itself ("Crowd", "Army"); the book writes "the army".
        _, groups, _, _ = proposed([("crowd", "Crowd", ()), ("army", "Army", ())], [
            [("The army waited.", None)],
            [("“Hail! Hail!” ", "crowd"), ("the masses repeated below me.", None)],
            [("“Hail! Hail!” ", "crowd"), ("came the chorus.", None)],
            [("“Ready!” ", "army"), ("a mass of voices answered me.", None)]])
        self.assertEqual((groups["crowd"]["scale"], groups["crowd"]["proposed_voices"]), ("crowd", 8))
        self.assertEqual((groups["army"]["scale"], groups["army"]["proposed_mode"]), ("crowd", "unison"))

    def test_a_capitalized_label_the_book_never_writes_is_no_personal_name(self):
        from epub_tts_narrator.group_proposals import _personal, _plural_name
        text = "Over a dozen people blinked. Silas waved. The army marched."
        self.assertFalse(_personal("Onlookers", text))
        self.assertTrue(_plural_name("Onlookers", text))
        self.assertFalse(_personal("Army", text), "the book writes it as a common word")
        self.assertTrue(_personal("Silas", text))
        self.assertFalse(_plural_name("Silas", text), "a name the book writes is not read as a plural")

    def test_a_person_called_by_a_name_whose_surname_looks_plural_is_no_group(self):
        # The book writes only "Weylin", so "Weylin Fellas" reads as a label with a plural head; his own
        # tags name him, a person, never one of a group's members.
        _, groups, _, _ = proposed([("weylin", "Weylin Fellas", ())], [
            [("“Songs,” ", "weylin"), ("Weylin added.", None)],
            [("“Even instruments,” ", "weylin"), ("Weylin said.", None)],
            [("“Not here,” ", "weylin"), ("said Weylin.", None)]])
        self.assertEqual(groups, {})

    def test_a_character_earlier_books_cast_in_one_voice_is_never_proposed(self):
        paragraphs = [[("“We are the Gods,” ", "farmhands"), ("they said in unison.", None)],
                      [("“Bless this house,” ", "farmhands"), ("the seven responded.", None)]]
        document = build("groups", "Groups", [("farmhands", "seven masked farmhands", ())], paragraphs)
        candidate, changes = propose_groups(document, solo={"farmhands"})
        self.assertEqual(changes, [])
        self.assertNotIn("group", candidate["cast"]["characters"][0])

    def test_earlier_books_one_voice_characters_are_those_never_several_there(self):
        from epub_tts_narrator.ensembles import solo_in_earlier_books
        def book(fingerprint, characters, voices):
            return {"source_fingerprint": fingerprint, "cast": {"characters": characters, "voices": voices}}
        books = [book("one", [{"id": "weylin", "voice_id": "v1"}, {"id": "horde", "voice_id": "v2"}],
                      [{"id": "v1"}, {"id": "v2", "ensemble": {"members": ["v2-pool-2"], "mode": "unison"}}]),
                 book("two", [{"id": "weylin", "voice_id": "v1"}, {"id": "mara", "voice_id": "v3"}],
                      [{"id": "v1"}, {"id": "v3"}])]
        self.assertEqual(solo_in_earlier_books(books), {"weylin", "mara"})
        self.assertEqual(solo_in_earlier_books(books, "two"), {"weylin"}, "the current book is left out")

    def test_a_muttering_crowd_is_split_among_its_voices_and_a_crowd_saying_words_back_says_them_together(self):
        _, groups, lines, _ = proposed([("crowd", "the crowd", ())], [
            [("“He cheated. Everyone saw it.” ", "crowd"), ("the crowd muttered.", None)],
            [("“Throw him out!” ", "crowd"), ("the villagers grumbled.", None)],
            [("“Hail!” ", "crowd"), ("the villagers shouted as one.", None)]])
        self.assertEqual(groups["crowd"]["proposed_mode"], "split")
        self.assertEqual(lines["b3:0"]["mode"], "unison", "a line its own tag says is said as one")
        _, groups, _, _ = proposed([("crowd", "Crowd", ())], [
            [("“Hail! Hail!” ", "crowd"), ("the masses repeated below me.", None)]])
        self.assertEqual(groups["crowd"]["proposed_mode"], "unison", "saying back what was said is no staggering")

    def test_members_speaking_alone_make_a_pool_and_the_line_said_as_one_keeps_its_unison(self):
        # "one of the other generals muttered" is one person, not a muttering crowd; with one line said in
        # unison the tie goes to individuals, and that line is still heard together.
        _, groups, lines, _ = proposed([("generals", "generals", ())], [
            [("“If he lives,” ", "generals"), ("one of the other generals muttered.", None)],
            [("“Yes, your Majesty,” ", "generals"), ("they all replied in unison.", None)]])
        self.assertEqual(groups["generals"]["proposed_mode"], "pool")
        self.assertEqual(lines["b1:0"]["slot"], 1)
        self.assertEqual(lines["b2:0"]["mode"], "unison")
        _, groups, _, _ = proposed([("ghosts", "dead jotun", ())], [
            [("“She lived,” ", "ghosts"), ("another voice rumbled.", None)],
            [("“Danger,” ", "ghosts"), ("a third said.", None)],
            [("“Protect,” ", "ghosts"), ("another deep voice said.", None)],
            [("“Protect!” ", "ghosts"), ("several said in unison.", None)]])
        self.assertEqual(groups["ghosts"]["proposed_mode"], "pool", "three members speaking alone outvote one chant")

    def test_plural_tags_that_never_say_how_have_the_members_take_turns(self):
        _, groups, lines, _ = proposed([("voices", "ancient voices", ())], [
            [("“Who comes?” ", "voices"), ("the voices said.", None)],
            [("“A child,” ", "voices"), ("the voices whispered.", None)]])
        self.assertEqual(groups["voices"]["proposed_mode"], "alternate")
        self.assertEqual(lines, {}, "lines saying nothing of how get no cue of their own")

    def test_a_line_whose_tag_says_how_keeps_it_when_it_is_the_groups_mode(self):
        # So a person changing the group's mode (cast C) does not change how that line is heard.
        _, groups, lines, _ = proposed([("farmhands", "seven masked farmhands", ())], [
            [("“We are the Gods,” ", "farmhands"), ("they said in unison.", None)],
            [("“Bless this house,” ", "farmhands"), ("the seven responded.", None)]])
        self.assertEqual(groups["farmhands"]["proposed_mode"], "unison")
        self.assertEqual(lines["b1:0"]["mode"], "unison")
        self.assertNotIn("b2:0", lines)

    def test_a_rerun_works_out_again_how_an_analysis_group_is_heard_and_never_a_persons(self):
        def unison_proposal(basis):
            document = build("groups", "Groups", [("voices", "ancient voices", ())], [
                [("“Who comes?” ", "voices"), ("the voices said.", None)],
                [("“A child,” ", "voices"), ("the voices said in unison.", None)],
                [("“Go,” ", "voices"), ("one of the voices said.", None)],
                [("“Stay,” ", "voices"), ("another said.", None)]])
            document["cast"]["characters"][0]["group"] = {
                "size": None, "scale": None, "members": [], "proposed_voices": None, "proposed_mode": "unison",
                "basis": basis, "evidence": [{"block_id": "b1", "quote": "the voices said."}]}
            return document
        candidate, changes = propose_groups(unison_proposal("analysis"))
        self.assertEqual(validate_document(candidate), [])
        self.assertEqual(candidate["cast"]["characters"][0]["group"]["proposed_mode"], "pool")
        self.assertEqual([(change["was"], change["group"]["proposed_mode"]) for change in changes if "was" in change],
                         [("unison", "pool")])
        cues = {row["id"]: row["ensemble"] for row in candidate["segments"] if "ensemble" in row}
        self.assertEqual(cues["b2:0"]["mode"], "unison")
        self.assertEqual((cues["b3:0"]["slot"], cues["b4:0"]["slot"]), (1, 2))
        again, more = propose_groups(candidate)
        self.assertEqual((again, more), (candidate, []), "idempotent")
        from epub_tts_narrator.ensembles import validate_group_proposal_revision
        validate_group_proposal_revision(unison_proposal("analysis"), candidate)
        staggered = unison_proposal("analysis")
        staggered["cast"]["characters"][0]["group"]["proposed_mode"] = "staggered"
        kept, _ = propose_groups(staggered)
        self.assertEqual(kept["cast"]["characters"][0]["group"]["proposed_mode"], "staggered",
                         "only a unison is worked out again")
        mine, _ = propose_groups(unison_proposal("user"))
        self.assertEqual(mine["cast"]["characters"][0]["group"]["proposed_mode"], "unison", "a person's group stays")

    def test_a_unison_no_tag_or_evidence_states_becomes_turns_on_a_rerun(self):
        document = build("groups", "Groups", [("office", "office voices", ())],
                         [[("“Congratulations!” ", "office"), ("The office erupted.", None)],
                          [("“Well done!”", "office")]])
        document["cast"]["characters"][0]["group"] = {
            "size": None, "scale": None, "members": [], "proposed_voices": None, "proposed_mode": "unison",
            "basis": "analysis", "evidence": [{"block_id": "b1", "quote": "The office erupted."}]}
        candidate, _ = propose_groups(document)
        self.assertEqual(candidate["cast"]["characters"][0]["group"]["proposed_mode"], "alternate")

    def test_a_one_person_name_needs_repeated_plural_tags(self):
        _, groups, _, _ = proposed([("nobles", "Arendish noble", ())], [
            [("“Who rules us?” ", "nobles"), ("the nobles asked.", None)]])
        self.assertEqual(groups, {}, "one plural tag on a one-person name stays a flag")
        _, groups, _, _ = proposed([("nobles", "Arendish noble", ())], [
            [("“Who rules us?” ", "nobles"), ("the nobles asked.", None)],
            [("“Korodullin,” ", "nobles"), ("they replied.", None)]])
        self.assertIn("nobles", groups)

    def test_unnamed_members_listed_under_one_role_name_are_a_pool_of_individuals(self):
        # The read listed every waiter as "Waiter"; the tags say several different ones speak, each alone.
        candidate, groups, lines, _ = proposed([("waiter", "Waiter", ()), ("helena", "Helena", ())], [
            [("“Are we still paid?” ", "waiter"), ("one of the waiters asked.", None)],
            [("“Of course,” ", "helena"), ("Helena said.", None)],
            [("“Nothing is cooked,” ", "waiter"), ("another added. ", None), ("“We have only wine.”", "waiter")],
            [("“Excuse me,” ", "waiter"), ("one of the wait staff said.", None)],
            [("“This way,” ", "waiter"), ("the waiter said.", None)]])
        self.assertEqual(validate_document(candidate), [])
        self.assertEqual(set(groups), {"waiter"})
        self.assertEqual((groups["waiter"]["proposed_mode"], groups["waiter"]["basis"]), ("pool", "analysis"))
        self.assertEqual(groups["waiter"]["evidence"][0]["quote"], "one of the waiters asked.")
        # The second waiter's two quotations under one tag are one individual: one slot, one voice.
        # "the waiter said" right after is that third waiter going on.
        self.assertEqual([lines[key]["slot"] for key in ("b1:0", "b3:0", "b3:2", "b4:0", "b5:0")], [1, 2, 2, 3, 3])

    def test_one_unnamed_member_under_a_role_name_stays_one_voice(self):
        # One occasion, even with two quotations under its tag, is one person.
        _, groups, _, _ = proposed([("waiter", "Waiter", ())], [
            [("“Nothing is cooked,” ", "waiter"), ("one of the waiters said. ", None),
             ("“We have only wine.”", "waiter")]])
        self.assertEqual(groups, {})
        # Tags naming one person outnumber the members' tags.
        _, groups, _, _ = proposed([("waiter", "Waiter", ())], [
            [("“Are we paid?” ", "waiter"), ("one of the waiters asked.", None)],
            [("“Soup?” ", "waiter"), ("the waiter said.", None)],
            [("“Bread?” ", "waiter"), ("the waiter said.", None)],
            [("“Wine?” ", "waiter"), ("another asked.", None)]])
        self.assertEqual(groups, {})

    def test_a_persons_name_is_never_a_pool_whatever_its_tags_say(self):
        _, groups, _, _ = proposed([("vex", "Vex", ())], [
            [("Vex came in.", None)],
            [("“Halt,” ", "vex"), ("one of the guards said.", None)],
            [("“Who goes?” ", "vex"), ("another asked.", None)]])
        self.assertEqual(groups, {}, "a person's name with these tags stays a flag for a person")

    def test_a_further_quotation_under_the_same_tag_keeps_its_individual(self):
        _, groups, lines, _ = proposed([("dryads", "Dryad girls", ())], [
            [("“It looks healthy,” ", "dryads"), ("one of the others observed. ", None),
             ("“Very healthy.”", "dryads")],
            [("“Let us keep it,” ", "dryads"), ("another one said.", None)]])
        self.assertEqual(groups["dryads"]["proposed_mode"], "pool")
        self.assertEqual([lines[key]["slot"] for key in ("b1:0", "b1:2", "b2:0")], [1, 1, 2])

    def test_a_band_named_after_its_leader_is_proposed_from_one_plural_tag(self):
        # "band", "troop", "retinue" name several people; "those behind Mara" is several of them speaking.
        _, groups, _, _ = proposed([("mara", "Mara", ()), ("band", "Mara's band", ())], [
            [("“The Hills!” ", "band"), ("those behind Mara exclaimed.", None)],
            [("“To war! To war!”", "band")],
            [("“Hail,” ", "mara"), ("Mara said.", None)]])
        self.assertEqual(set(groups), {"band"})
        self.assertEqual(groups["band"]["evidence"][0]["quote"], "those behind Mara exclaimed.")

    def test_a_person_or_an_earlier_proposal_is_never_overwritten_and_it_is_idempotent(self):
        document = build("groups", "Groups", [("chorus", "eunuch chorus", ())],
                         [[("“Welcome,” ", "chorus"), ("the chorus replied.", None)]])
        document["cast"]["characters"][0]["group"] = {"size": None, "scale": None, "members": [], "basis": "user"}
        candidate, changes = propose_groups(document)
        self.assertEqual((candidate, changes), (document, []))
        fresh = build("groups", "Groups", [("chorus", "eunuch chorus", ())],
                      [[("“Welcome,” ", "chorus"), ("the chorus replied.", None)]])
        once, _ = propose_groups(fresh)
        twice, changes = propose_groups(once)
        self.assertEqual((twice, changes), (once, []))

    def test_a_proposed_groups_plural_tags_are_no_longer_flags(self):
        candidate, _, _, _ = proposed([("chorus", "eunuch chorus", ())],
                                      [[("“Welcome,” ", "chorus"), ("the chorus replied.", None)]])
        self.assertEqual(group_warnings(candidate), [])


# Three companions talk; then "the companions said together". The read put that line on a new entry,
# "Companions", which names several people: the members are the scene's own cast characters.
COMPANIONS = [("garion", "Garion", ()), ("silk", "Silk", ()), ("barak", "Barak", ()),
              ("companions", "Companions", ())]
COMPANION_SCENE = [
    [("“We ride at dawn,” ", "garion"), ("Garion said.", None)],
    [("“Then we ride,” ", "silk"), ("Silk agreed.", None)],
    [("“Agreed,” ", "barak"), ("Barak said.", None)],
    [("“To the north!” ", "companions"), ("the companions said together.", None)]]


class KnownMembersTests(unittest.TestCase):
    """A chorus of the scene's own characters is theirs to say together, not a new group."""

    def test_a_chorus_of_the_scenes_cast_characters_is_not_proposed_as_a_group(self):
        candidate, groups, _, _ = proposed(COMPANIONS, COMPANION_SCENE)
        self.assertEqual(groups, {}, "the companions who spoke are the members; the joint-line check asks")
        self.assertEqual([flag["kind"] for flag in group_warnings(candidate)], ["plural_tag"],
                         "the line stays flagged for the joint-line check and a person")

    def test_once_the_scenes_speakers_are_ruled_out_the_group_is_proposed(self):
        # A crowd chanting while two named characters talk: the joint-line check answers "n" for its line.
        document = build("cult", "Cult", [("hero", "Garion", ()), ("leader", "Grolim", ()),
                                          ("cultists", "Cultists", ())], [
            [("“Stop this,” ", "hero"), ("Garion said.", None)],
            [("“Never,” ", "leader"), ("the Grolim said.", None)],
            [("“Torak!” ", "cultists"), ("the cultists intoned in unison.", None)]])
        candidate, changes = propose_groups(document)
        self.assertEqual(changes, [], "first the joint-line check asks whether the scene's speakers say it")
        candidate, changes = propose_groups(document, settled={"b3:0"})
        cultists = next(row for row in candidate["cast"]["characters"] if row["id"] == "cultists")
        self.assertEqual((cultists["group"]["basis"], cultists["group"]["proposed_mode"]), ("analysis", "unison"))

    def test_a_chorus_without_other_speakers_in_its_scene_is_still_proposed_at_once(self):
        _, groups, _, _ = proposed([("cultists", "Cultists", ())], [
            [("“Torak!” ", "cultists"), ("the cultists intoned in unison.", None)]])
        self.assertIn("cultists", groups)


class SavedBookProposalTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from copy import deepcopy
        from pathlib import Path
        from epub_tts_narrator.analysis_directory import fresh_registry, publish_directory
        from epub_tts_narrator.cli import export_bundle
        from epub_tts_narrator.pipeline import fingerprint
        from epub_tts_narrator.series import link_analysis
        from test_character_merge import AUDITION
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve() / "book"
        document = build("chorus-book", "The Chorus", [("mara", "Mara", ()), ("chorus", "eunuch chorus", ())], [
            [("Mara waved. ", None), ("“Hello,” ", "mara"), ("she said.", None)],
            [("“Welcome,” ", "chorus"), ("the chorus replied in unison.", None)]])
        linked = link_analysis(document, fresh_registry(self.path))
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(self.path), self.path, export_bundle)

    def test_rerunning_analyze_proposes_the_books_groups_once(self):
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.group_proposals import review_groups
        said = []
        self.assertTrue(review_groups(self.path, said.append))
        document = _completed_directory(self.path)[0]
        chorus = next(row for row in document["cast"]["characters"] if row["name"] == "eunuch chorus")
        self.assertEqual((chorus["group"]["basis"], chorus["group"]["proposed_mode"]), ("analysis", "unison"))
        self.assertTrue(any("cast screen (C)" in line for line in said))
        self.assertFalse(review_groups(self.path, said.append), "nothing more to propose")

    def test_a_rerun_withdraws_an_analysis_group_of_a_character_earlier_books_cast_in_one_voice(self):
        from unittest.mock import patch
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.group_proposals import review_groups
        from epub_tts_narrator.group_setup import set_up
        from epub_tts_narrator.analysis_revision import revise_directories
        review_groups(self.path, lambda _: None)
        document = _completed_directory(self.path)[0]
        candidate, done = set_up(document)
        revise_directories({self.path: candidate}, scope="ensembles", progress=lambda _: None)
        chorus = next(row for row in candidate["cast"]["characters"] if row["name"] == "eunuch chorus")
        self.assertTrue(any(voice.get("member_of") == chorus["voice_id"] for voice in candidate["cast"]["voices"]))
        said = []
        with patch("epub_tts_narrator.ensembles.solo_in_earlier_books", return_value={chorus["id"]}):
            self.assertTrue(review_groups(self.path, said.append))
        after = _completed_directory(self.path)[0]
        row = next(item for item in after["cast"]["characters"] if item["id"] == chorus["id"])
        voice = next(item for item in after["cast"]["voices"] if item["id"] == chorus["voice_id"])
        self.assertNotIn("group", row)
        self.assertNotIn("ensemble", voice)
        self.assertFalse(any(item.get("member_of") == chorus["voice_id"] for item in after["cast"]["voices"]))
        self.assertTrue(any("Back to one voice" in line for line in said))
        with patch("epub_tts_narrator.ensembles.solo_in_earlier_books", return_value={chorus["id"]}):
            self.assertFalse(review_groups(self.path, said.append), "not proposed again")

    def test_a_persons_decline_is_never_withdrawn(self):
        from unittest.mock import patch
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.group_proposals import withdrawable
        review_groups_path = self.path
        from epub_tts_narrator.group_proposals import review_groups
        review_groups(review_groups_path, lambda _: None)
        document = _completed_directory(self.path)[0]
        chorus = next(row for row in document["cast"]["characters"] if row["name"] == "eunuch chorus")
        next(voice for voice in document["cast"]["voices"] if voice["id"] == chorus["voice_id"])["ensemble"] = {
            "members": [], "mode": "single", "basis": "user"}
        self.assertEqual(withdrawable(document, {chorus["id"]}), [])

    def test_the_proposal_scope_accepts_nothing_but_proposals(self):
        from epub_tts_narrator.analysis_directory import _completed_directory
        from epub_tts_narrator.analysis_revision import revise_directories
        document = _completed_directory(self.path)[0]
        candidate, _ = propose_groups(document)
        candidate["cast"]["voices"][0]["description"] = "Changed."
        with self.assertRaisesRegex(ValueError, "preserve"):
            revise_directories({self.path: candidate}, scope="group-proposals", progress=lambda _: None)


if __name__ == "__main__":
    unittest.main()
