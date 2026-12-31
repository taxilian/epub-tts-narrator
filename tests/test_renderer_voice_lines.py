"""Cast L: a voice's lines, and how each of a group's lines is heard (no models, no files)."""

import unittest

from epub_tts_narrator.renderer.voice_lines import describe, voice_lines


def row(segment_id, block_id, text, voice_id, **extra):
    return {"id": segment_id, "block_id": block_id, "text": text, "kind": "dialogue", "voice_id": voice_id,
            "role_id": f"role-{voice_id}", **extra}


def bundle(mode="unison"):
    voices = [{"id": "v-guards", "ensemble": {"members": ["v-guards-pool-2", "v-guards-pool-3"], "mode": mode,
                                              "basis": "analysis"}},
              {"id": "v-guards-pool-2", "member_of": "v-guards"}, {"id": "v-guards-pool-3", "member_of": "v-guards"},
              {"id": "v-mara"}, {"id": "v-lena"}, {"id": "v-narrator"}]
    blocks = [{"id": "b1", "text": "“Halt!” the guards shouted in unison."},
              {"id": "b2", "text": "“Who goes there?” one of the guards asked."},
              {"id": "b3", "text": "“Friends,” Mara and Lena said together."},
              {"id": "b4", "text": "The gate opened."}]
    rows = [row("s1", "b1", "“Halt!”", "v-guards"),
            row("s2", "b2", "“Who goes there?”", "v-guards", ensemble={"mode": "pool", "slot": 1, "basis": "explicit"}),
            row("s3", "b3", "“Friends,”", "v-mara", simultaneous_speakers=[{"voice_id": "v-mara"}, {"voice_id": "v-lena"}]),
            {**row("s4", "b4", "The gate opened.", "v-narrator"), "kind": "narration"}]
    return {"cast": {"voices": voices,
                     "characters": [{"id": "guards", "name": "Guards", "voice_id": "v-guards",
                                     "group": {"proposed_mode": "unison", "basis": "analysis",
                                               "evidence": [{"block_id": "b1", "quote": "the guards shouted in unison"}]}}]},
            "source": {"blocks": blocks},
            "chapters": [{"entry": {"title": "The Gate"}, "rows": rows}]}


NAMES = {"v-guards": "Guards", "v-guards-pool-2": "Guards voice 2", "v-guards-pool-3": "Guards voice 3",
         "v-mara": "Mara", "v-lena": "Lena", "v-narrator": "Narrator"}


class VoiceLinesTests(unittest.TestCase):
    def test_a_groups_lines_say_how_each_is_heard_and_which_line_has_its_own_mode(self):
        found = voice_lines(bundle(), "v-guards", NAMES)
        self.assertEqual(found["count"], 2)
        self.assertEqual(found["modes"], {"unison": 1, "pool": 1})
        self.assertEqual(found["own_modes"], 1)
        halt, who = found["lines"]
        self.assertIn("3 voices, Guards, Guards voice 2, Guards voice 3", halt["how"])
        self.assertNotIn("own mode", halt["how"])
        self.assertIn("one of the group", who["how"])
        self.assertIn("this line's own mode", who["how"])
        self.assertEqual(who["paragraph"], "“Who goes there?” one of the guards asked.",
                         "the paragraph holds the tag saying who speaks")

    def test_the_text_names_the_groups_setup_and_the_tags_the_analysis_went_by(self):
        text = describe(bundle(), "v-guards", NAMES)
        self.assertIn("2 lines in 1 chapter", text)
        self.assertIn("Set up by the analysis as 3 voices, unison", text)
        self.assertIn("“the guards shouted in unison”", text)
        self.assertIn("Heard as: unison 1, pool 1 (1 with the line's own mode)", text)
        self.assertIn("— The Gate —", text)

    def test_a_paragraph_holding_several_of_the_lines_is_shown_once(self):
        book = bundle()
        book["source"]["blocks"][0]["text"] = "“Halt!” the guards shouted. “Who goes there?” one asked."
        book["chapters"][0]["rows"][1]["block_id"] = "b1"
        book["cast"]["characters"][0]["group"]["evidence"] *= 2
        text = describe(book, "v-guards", NAMES)
        self.assertEqual(text.count("the guards shouted. “Who goes there?” one asked."), 1)
        self.assertIn("    • “Halt!” — ", text)
        self.assertIn("    • “Who goes there?” — one of the group", text)
        self.assertEqual(text.count("“the guards shouted in unison”"), 1, "each tag the analysis went by once")

    def test_a_changed_group_mode_shows_at_once_on_its_lines(self):
        found = voice_lines(bundle("alternate"), "v-guards", NAMES)
        self.assertIn("taking turns: Guards this time", found["lines"][0]["how"])

    def test_a_voice_that_reads_only_headings_says_them(self):
        book = bundle()
        book["chapters"][0]["rows"][3]["kind"] = "heading"
        self.assertEqual(voice_lines(book, "v-narrator", NAMES)["count"], 1)
        self.assertIn("The gate opened.", describe(book, "v-narrator", NAMES))

    def test_a_pool_voice_lists_the_group_lines_it_is_heard_in(self):
        heard = [line for voice in ("v-guards-pool-2", "v-guards-pool-3")
                 for line in voice_lines(bundle(), voice, NAMES)["lines"]]
        self.assertTrue(heard)
        self.assertTrue(all(line["how"].startswith("as one of Guards's voices") for line in heard))
        self.assertEqual(sum(line["text"] == "“Halt!”" for line in heard), 2, "both are heard in the unison line")

    def test_a_line_said_together_names_the_others(self):
        found = voice_lines(bundle(), "v-lena", NAMES)
        self.assertEqual(found["lines"][0]["how"], "said together with Mara")

    def test_a_long_list_is_spread_across_the_book(self):
        many = bundle()
        many["chapters"][0]["rows"] = [{**row(f"n{i}", "b4", f"Line {i}.", "v-narrator"), "kind": "narration"}
                                       for i in range(50)]
        found = voice_lines(many, "v-narrator", NAMES, limit=5)
        self.assertEqual((found["count"], found["shown"]), (50, 5))
        self.assertEqual([line["text"] for line in found["lines"]][::4], ["Line 0.", "Line 49."])
        self.assertIn("5 shown, spread across the book", describe(many, "v-narrator", NAMES, limit=5))

    def test_a_voice_with_no_line(self):
        self.assertEqual(describe(bundle(), "v-unknown", NAMES), "This voice says no line of this book.")


if __name__ == "__main__":
    unittest.main()
