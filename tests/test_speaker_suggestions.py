"""Suggestions narrow human choices without making or changing assignments."""

from copy import deepcopy
import math
import unittest

from epub_tts_narrator.speaker_suggestion_prompts import SUGGEST
from epub_tts_narrator.speaker_suggestions import rank_speakers
from test_contracts import valid_document


def scene(texts, *, people=("Mara", "Lena", "Jasper", "Stranger"), candidates=(), assigned=None):
    document = valid_document()
    document["cast"]["characters"] = [
        {"id": name.lower(), "name": name, "aliases": [], "description": name + " in the story."}
        for name in people]
    document["cast"]["roles"] = [document["cast"]["roles"][0]] + [
        {"id": name.lower(), "character_id": name.lower(), "voice_id": name.lower() + "_voice",
         "kind": "dialogue", "description": name + " speaking."} for name in people]
    template = document["segments"][1]
    document["source"]["blocks"] = []
    document["segments"] = []
    for index, text in enumerate(texts):
        block_id = f"b{index}"
        document["source"]["blocks"].append({"id": block_id, "chapter_id": "ch1", "text": text})
        item = deepcopy(template)
        role_id = (assigned or {}).get(index)
        item.update(id=block_id + ":0:" + str(len(text)), block_id=block_id, start=0, end=len(text), text=text,
                    role_id=role_id, voice_id=role_id + "_voice" if role_id else None,
                    kind="narration" if role_id == "narrator" else "dialogue")
        item["attribution"].update(candidates=list(candidates) if index == 0 else [], basis="explicit" if role_id else "unresolved")
        document["segments"].append(item)
    return document, document["segments"][0]


def jury(document, target, choices):
    votes = []
    for index, choice in enumerate(choices):
        proposed = deepcopy(target)
        proposed.update(role_id=choice if isinstance(choice, str) else None)
        proposed["attribution"]["candidates"] = choice if isinstance(choice, list) else []
        votes.append({"reviewer_id": f"reviewer_{index}", "status": "valid", "proposed_segments": [proposed]})
    document["provenance"]["speaker_completion"] = {"cases": [
        {"block_id": target["block_id"], "rounds": [{"votes": votes}]}]}


def add_narrator(document, role_id, description):
    document["cast"]["roles"].append({"id": role_id, "kind": "narration", "character_id": None,
                                      "voice_id": role_id + "_voice", "description": description})


class Judge:
    """The analysis model, offline: ``scores`` order the candidates (higher first); ``together`` names
    characters read as saying the line together, with ``quote``."""

    def __init__(self, scores, *, together=(), quote=""):
        self.scores, self.together, self.quote, self.calls = scores, together, quote, []

    def complete(self, system, state):
        self.calls.append((system, state))
        names = [row["name"] for row in state["candidates"]]
        ranking = sorted(range(len(names)), key=lambda i: -self.scores.get(names[i].lower(), 0))
        return {"ranking": ranking, "together": [names.index(name) for name in self.together], "quote": self.quote}


class SpeakerSuggestionTests(unittest.TestCase):
    def test_original_candidates_and_source_tag_work_without_jury_or_service(self):
        document = valid_document()
        target = document["segments"][1]
        target.update(role_id=None, voice_id=None)
        before = deepcopy(document)
        result = rank_speakers(document, target)
        self.assertEqual([row["role_id"] for row in result], ["mara"])
        self.assertIn("speech tag", result[0]["reason"])
        self.assertEqual(document, before)

    def test_no_signals_produces_no_arbitrary_roles_or_narrator(self):
        document, target = scene(["“Hello.”"])
        self.assertEqual(rank_speakers(document, target), [])

    def test_disagreeing_reviewers_order_supported_alternatives(self):
        document, target = scene(["“Hello.”"])
        jury(document, target, ["lena", "mara", "lena"])
        result = rank_speakers(document, target)
        self.assertEqual([row["role_id"] for row in result], ["lena", "mara"])
        self.assertIn("2 reviewers", result[0]["reason"])
        self.assertGreater(result[0]["score"], result[1]["score"])

    def test_only_latest_round_and_matching_span_votes_are_used(self):
        document, target = scene(["“Hello.”", "“Later.”"])
        jury(document, target, ["lena"])
        case = document["provenance"]["speaker_completion"]["cases"][0]
        old = deepcopy(case["rounds"][0])
        old["votes"][0]["proposed_segments"][0]["role_id"] = "stranger"
        case["rounds"].insert(0, old)
        other = deepcopy(old["votes"][0])
        other["reviewer_id"] = "other"
        other["proposed_segments"][0].update(block_id="b1", role_id="stranger")
        case["rounds"][-1]["votes"].append(other)
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["lena"])

    def test_invalid_role_ids_and_invalid_votes_never_reach_menu(self):
        document, target = scene(["“Hello.”"], candidates=["missing", "mara", {}, None])
        jury(document, target, ["invented", "lena"])
        document["provenance"]["speaker_completion"]["cases"][0]["rounds"][0]["votes"][1]["status"] = "error"
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["mara"])

    def test_book4_calls_offer_nova_vessa_but_not_the_named_addressee(self):
        document, target = scene([
            "“Jasper.”", "“Jasper.”", "Two feminine voices called my name.",
            "“Jasper!” a young woman shouted.", "“He’ll be alright, Nova,” the other woman said sadly.",
            "Vessa leaned closer."], people=("Nova", "Vessa", "Jasper", "Stranger"),
            candidates=["nova", "vessa"], assigned={2: "narrator", 3: "nova", 4: "vessa", 5: "narrator"})
        jury(document, target, [["nova", "vessa"], ["vessa", "nova"], ["nova", "vessa"]])
        result = rank_speakers(document, target)
        self.assertEqual({row["role_id"] for row in result}, {"nova", "vessa"})
        self.assertEqual(len(result), 2)
        self.assertTrue(all(math.isfinite(row["score"]) for row in result))

    def test_nearby_dialogue_is_useful_but_another_chapter_is_excluded(self):
        document, target = scene(["“Who is there?”", "“Me.”", "“A different chapter.”"], assigned={1: "lena", 2: "stranger"})
        document["source"]["blocks"][2]["chapter_id"] = "ch2"
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["lena"])

    def test_narrative_target_can_offer_narrator_without_turning_all_dialogue_into_narration(self):
        document, target = scene(["I walked home."])
        target["kind"] = "narration"
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["narrator"])

    def test_author_section_introduces_author_even_when_target_guessed_dialogue(self):
        for title in ("From the Author", "Author's Afterword", "Afterword", "Acknowledgments"):
            with self.subTest(title=title):
                document, target = scene(["Thank you for reading my book."])
                document["source"]["chapters"][0]["title"] = title
                add_narrator(document, "author", "Author afterword and acknowledgments.")
                judge = Judge({"author": .95})
                result = rank_speakers(document, target, model_client=judge)
                self.assertEqual([row["role_id"] for row in result], ["author"])
                # A list of one narrator is the text's decision: the model is not asked.
                self.assertEqual(judge.calls, [])

    def test_single_generic_narrator_still_covers_afterword_without_dedicated_author_role(self):
        document, target = scene(["Thank you for reading."])
        target["kind"] = "narration"
        document["source"]["chapters"][0]["title"] = "Afterword"
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["narrator"])

    def test_story_narration_does_not_suggest_unrelated_author_voice(self):
        document, target = scene(["I crossed the dark street."])
        target["kind"] = "narration"
        add_narrator(document, "author", "Author afterword and acknowledgments.")
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["narrator"])

    def test_nearby_assigned_author_narration_can_rescue_wrong_target_kind(self):
        document, target = scene(["Thanks for reading.", "My next book will be available soon."], assigned={1: "author"})
        add_narrator(document, "author", "Author afterword and acknowledgments.")
        document["segments"][1]["kind"] = "narration"
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["author"])
        document["source"]["blocks"][1]["chapter_id"] = "ch2"
        self.assertEqual(rank_speakers(document, target), [])

    def test_story_quote_about_author_does_not_create_author_narration_candidate(self):
        document, target = scene(["I handed her the book.", "“Read the author's afterword,” Mara said."], assigned={1: "mara"})
        target["kind"] = "narration"
        add_narrator(document, "author", "Author afterword and acknowledgments.")
        self.assertNotIn("author", [row["role_id"] for row in rank_speakers(document, target)])

    def test_preceding_author_heading_works_but_future_heading_does_not(self):
        document, _ = scene(["From the Author", "Thank you for reading."])
        document["source"]["blocks"][0]["source"] = {"tag": "h1"}
        add_narrator(document, "author", "Author afterword and acknowledgments.")
        self.assertEqual([row["role_id"] for row in rank_speakers(document, document["segments"][1])], ["author"])
        document, target = scene(["The battle ended.", "From the Author"])
        document["source"]["blocks"][1]["source"] = {"tag": "h1"}
        add_narrator(document, "author", "Author afterword and acknowledgments.")
        self.assertEqual(rank_speakers(document, target), [])

    def test_multiple_pov_narrators_follow_nearby_assignments_not_every_role(self):
        document, target = scene(["I walked home.", "The streets were empty."], assigned={1: "second_pov"})
        target["kind"] = "narration"
        document["segments"][1]["kind"] = "narration"
        add_narrator(document, "second_pov", "An alternate narrative viewpoint.")
        add_narrator(document, "third_pov", "Another narrative viewpoint.")
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target)], ["second_pov"])
        document["segments"][1].update(role_id=None, voice_id=None)
        self.assertEqual(rank_speakers(document, target), [])

    def test_user_confirmed_neighbor_is_highlighted_for_joint_scene_reasoning(self):
        document, _ = scene(["“Jasper.”", "“Jasper.”", "Two feminine voices called my name."],
                            people=("Nova", "Vessa", "Jasper"), assigned={0: "nova", 2: "narrator"})
        target = document["segments"][1]
        target["attribution"]["candidates"] = ["nova", "vessa"]
        document["segments"][0]["attribution"]["basis"] = "user"
        judge = Judge({"nova": .2, "vessa": .9})
        result = rank_speakers(document, target, model_client=judge)
        # Nova has just spoken, so being near is no support; the text supports both equally and the model orders them.
        self.assertEqual([row["role_id"] for row in result], ["vessa", "nova"])
        self.assertTrue(all("ordered by the analysis model" in row["reason"] for row in result))
        system, state = judge.calls[0]
        self.assertEqual(state["mode"], "speaker_suggestion")
        confirmed = state["nearby_confirmed_choices"]
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0]["speakers"], ["Nova"])
        self.assertEqual(confirmed[0]["relative_block_position"], -1)
        self.assertTrue(confirmed[0]["same_words_as_target"])
        self.assertEqual(confirmed[0]["basis"], "user")
        self.assertIs(system, SUGGEST)
        self.assertIn("describes distinct voices", system)
        # The ranking follows the shared speaker rules: turns alternate unless the text shows the same person going on.
        self.assertIn("unless the text shows the same person going on", system)

    def test_confirmed_neighbor_does_not_force_alternation(self):
        document, _ = scene(["“One more thing.”", "“Follow me.”"], assigned={0: "mara"})
        document["segments"][0]["attribution"]["basis"] = "user"
        target = document["segments"][1]
        target["attribution"]["candidates"] = ["mara", "lena"]
        judge = Judge({"mara": .95, "lena": .1})
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target, model_client=judge)], ["mara", "lena"])

    def test_judge_can_rerank_plausible_choices_and_receives_source_not_only_words(self):
        document, target = scene(["“Come here.”", "Lena waved. Mara stayed near the door."], candidates=["mara", "lena"], assigned={1: "narrator"})
        judge = Judge({"mara": .35, "lena": .9})
        before = deepcopy(document)
        result = rank_speakers(document, target, model_client=judge)
        self.assertEqual([row["role_id"] for row in result], ["lena", "mara"])
        system, state = judge.calls[0]
        self.assertEqual(state["target"]["text"], "“Come here.”")
        self.assertIn("Lena waved", state["surrounding_source"][1]["text"])
        self.assertEqual(state["known_speakers"][0]["speakers"], ["Narrator"])
        self.assertIn("not itself the speaker", system)
        self.assertEqual(document, before)

    def test_the_judge_orders_but_never_removes_a_choice_the_text_gives(self):
        document, target = scene(["“Hello.”"], candidates=["mara", "lena"])
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target, model_client=Judge({"mara": .01, "lena": .9}))], ["lena", "mara"])
        document, target = scene(["“Hello.”"], candidates=["mara", "lena", "stranger"])
        result = rank_speakers(document, target, model_client=Judge({"mara": .41, "lena": .18, "stranger": .05}))
        self.assertEqual([row["role_id"] for row in result], ["mara", "lena", "stranger"])

    def test_the_judge_never_reorders_what_the_text_settles(self):
        # Mara is named in the line's speech tag; Lena is only the read's other guess.
        document, target = scene(["“Hello,” Mara said."], candidates=["lena"])
        target.update(end=len("“Hello,”"), text="“Hello,”", id=f"b0:0:{len('“Hello,”')}")
        judge = Judge({"mara": .01, "lena": .99})
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target, model_client=judge)], ["mara", "lena"])

    def test_untagged_lines_between_two_people_follow_the_turns(self):
        document, target = scene(["“Where were you?”", "“Out.”", "“Out where?”", "“Just out.”"],
                                 people=("Mara", "Lena"), assigned={0: "mara", 1: "lena", 2: "mara"})
        target = document["segments"][3]
        result = rank_speakers(document, target)
        self.assertEqual(result[0]["role_id"], "lena")
        self.assertIn("their turn in the exchange", result[0]["reason"])
        # With three people speaking in the exchange, the count decides nothing.
        document, _ = scene(["“Where were you?”", "“Out.”", "“Out where?”", "“Just out.”"],
                            people=("Mara", "Lena", "Jasper"), assigned={0: "jasper", 1: "lena", 2: "mara"})
        result = rank_speakers(document, document["segments"][3])
        self.assertFalse(any("their turn" in row["reason"] for row in result))

    def test_equal_text_support_is_visible_when_the_model_orders(self):
        document, target = scene(["“Hello.”"], candidates=["mara", "lena"])
        result = rank_speakers(document, target, model_client=Judge({"mara": .75, "lena": .73}))
        self.assertEqual(len(result), 2)
        self.assertTrue(all("Equal support in the text" in row["reason"] for row in result))

    def test_low_judge_scores_leave_the_texts_choices_for_the_person(self):
        document, target = scene(["“Hello.”"], candidates=["mara", "lena"])
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target, model_client=Judge({"mara": .02, "lena": .05}))],
                         ["lena", "mara"])

    def test_judge_error_falls_back_without_changing_assignments(self):
        document, target = scene(["“Hello.”"], candidates=["mara", "lena"])
        expected = rank_speakers(document, target)
        class Unavailable:
            def complete(self, *args):
                raise OSError("Unavailable")
        self.assertEqual(rank_speakers(document, target, model_client=Unavailable()), expected)

    def test_unusable_answers_fall_back(self):
        document, target = scene(["“Hello.”"], candidates=["mara", "lena"])
        expected = rank_speakers(document, target)
        for answer in ({"ranking": [0], "together": []}, {"ranking": [0, 0], "together": []},
                       {"ranking": [1, 0], "together": [7]}, {"ranking": [True, 0], "together": []},
                       {"ranking": ["0", "1"], "together": []}, {"ranking": [1, 0]}, [1, 0], None):
            class Answer:
                def complete(self, *args, answer=answer):
                    return answer
            with self.subTest(answer=answer):
                self.assertEqual(rank_speakers(document, target, model_client=Answer()), expected)

    def test_more_than_three_plausible_candidates_yields_top_three(self):
        document, target = scene(["“Hello.”"], candidates=["mara", "lena", "jasper", "stranger"])
        judge = Judge({"mara": .5, "lena": .6, "jasper": .7, "stranger": .8})
        # The text gives the three; the model only orders them.
        self.assertEqual([row["role_id"] for row in rank_speakers(document, target, model_client=judge)], ["jasper", "lena", "mara"])

    def test_remote_context_is_bounded_even_with_many_long_blocks(self):
        document, target = scene(["“Hello.”", *["Mara walked. " * 500 for _ in range(80)]], candidates=["mara", "lena"])
        judge = Judge({"mara": .9, "lena": .9})
        rank_speakers(document, target, model_client=judge)
        _, state = judge.calls[0]
        self.assertLessEqual(sum(len(row["text"]) for row in state["surrounding_source"]), 20000)
        self.assertLessEqual(len(state["surrounding_source"]), 25)
        self.assertLessEqual(len(state["candidates"]), 6)

    def test_existing_assignment_is_not_reconsidered_or_sent_to_service(self):
        document, target = scene(["“Hello.”"], candidates=["mara"], assigned={0: "lena"})
        judge = Judge({"mara": .99})
        before = deepcopy(document)
        self.assertEqual(rank_speakers(document, target, model_client=judge), [])
        self.assertEqual(judge.calls, [])
        self.assertEqual(document, before)

    def test_the_model_reads_several_saying_the_line_together_with_a_quote(self):
        document, target = scene(["“Welcome home!”", "Mara and Lena shouted it at once, grinning."],
                                 candidates=["mara", "lena"], assigned={1: "narrator"})
        result = rank_speakers(document, target, model_client=Judge({"mara": .9, "lena": .8}, together=("Mara", "Lena"),
                                                                    quote="shouted it at once"))
        self.assertEqual(result[0]["together"], ["mara", "lena"])
        self.assertEqual([row for row in result[1:] if "together" in row], [])

    def test_a_group_needs_the_texts_own_words_and_two_speakers(self):
        document, target = scene(["“Welcome home!”", "Mara and Lena shouted it at once, grinning."],
                                 candidates=["mara", "lena"], assigned={1: "narrator"})
        for together, quote in ((("Mara", "Lena"), "they said it in unison"), (("Mara", "Lena"), ""),
                                (("Mara",), "shouted it at once"), (("Mara", "Narrator"), "shouted it at once")):
            with self.subTest(together=together, quote=quote):
                result = rank_speakers(document, target, model_client=Judge({"mara": .9, "lena": .8}, together=together, quote=quote))
                self.assertFalse(any("together" in row for row in result))

    def test_the_model_is_asked_about_two_speakers_even_when_the_text_orders_them(self):
        # Mara is tagged and Lena is the read's other guess: the order stays the text's, but a joint line can be read.
        document, target = scene(["“Hello,” Mara and Lena said together."], candidates=["lena"])
        target.update(end=len("“Hello,”"), text="“Hello,”", id=f"b0:0:{len('“Hello,”')}")
        judge = Judge({"lena": .99, "mara": .01}, together=("Mara", "Lena"), quote="Mara and Lena said together")
        result = rank_speakers(document, target, model_client=judge)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(result[0]["together"], ["mara", "lena"])

    def test_no_candidates_does_not_call_optional_service(self):
        document, target = scene(["“Hello.”"])
        judge = Judge({})
        self.assertEqual(rank_speakers(document, target, model_client=judge), [])
        self.assertEqual(judge.calls, [])


if __name__ == "__main__":
    unittest.main()
