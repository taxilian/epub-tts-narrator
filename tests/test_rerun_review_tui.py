"""The questions ``analyze BOOK`` reruns ask in the run shell: what each screen says, and its keys and buttons."""

from types import SimpleNamespace
import unittest

from epub_tts_narrator.rerun_questions import (NO_SCREEN, ask_on_screen, merge_view, narrator_view,
    voice_move_lines)


def plan(*, moved=3, fixed="Queen of Sorcery", absorbed_voice="no accepted voice yet", later=()):
    """A ``character_merge_command.MergePlan`` stand-in: two entries both named Ce'Nedra."""
    kept = {"id": "series_char_kept", "name": "Ce'Nedra", "aliases": ["Imperial Princess"], "voice_id": "series_voice_k",
            "description": "Knows  Geran's fate;\nrides with wolf"}
    absorbed = {"id": "char_new", "name": "Ce'Nedra", "aliases": [], "voice_id": "voice_new",
                "description": "Character in the book."}
    books = [SimpleNamespace(title="Sorcerers of Darshiva", moved_lines=moved, joined_lines=0),
             *(SimpleNamespace(title=title, moved_lines=count, joined_lines=0) for title, count in later)]
    return SimpleNamespace(
        kept=kept, absorbed=absorbed, name="Ce'Nedra", names=["Ce'Nedra", "Imperial Princess"], books=books,
        reason=(f"it comes from an earlier book ({fixed}), so it must be kept" if fixed else "it has more lines"),
        fixed=fixed, kept_lines=171, absorbed_lines=moved, kept_voice="accepted voice (from an earlier book)",
        absorbed_voice=absorbed_voice, kept_first="“She didn't have Geran with her,”", absorbed_first="",
        origins={"series_char_kept": fixed} if fixed else {}, earlier=[], text="Keep: series_char_kept")


class MergeViewTests(unittest.TestCase):
    def test_two_entries_with_one_name_are_told_apart_by_side(self):
        view = merge_view(plan(), "the book's text shows they are one person")
        self.assertEqual(view["why"], "The book's text shows they are one person.")
        kept, absorbed = view["entries"]
        self.assertEqual((kept["heading"], kept["from"], kept["voice"], kept["description"]),
                         ("KEPT: its voice speaks all their lines", "From an earlier book: Queen of Sorcery", "Accepted voice (from an earlier book)",
                          "Knows Geran's fate; rides with wolf"))
        self.assertEqual((absorbed["heading"], absorbed["from"], absorbed["first_line"]),
                         ("MERGED INTO IT: its voice is no longer used", "New in Sorcerers of Darshiva", ""))
        self.assertEqual(view["summary"],
                         "Merging keeps Ce'Nedra on the left, because an entry from an earlier book always stays. "
                         "Ce'Nedra on the right's 3 lines move to Ce'Nedra on the left's voice and will be rendered "
                         "again.")
        self.assertEqual(view["afterwards"], "Afterwards: Ce'Nedra, also called Imperial Princess")
        self.assertEqual(view["details"], "Keep: series_char_kept")

    def test_what_else_changes_is_said_in_notes(self):
        view = merge_view(plan(moved=1, fixed="", absorbed_voice="accepted voice", later=[("Book 5", 4)]),
                          "your notes say so")
        self.assertIn("Merging keeps Ce'Nedra on the left, because it has more lines.", view["summary"])
        self.assertIn("1 line moves", view["summary"])
        self.assertEqual(view["notes"], ["The recording accepted for Ce'Nedra on the right will no longer be used.",
                                         "Later books follow: 4 more line(s) in Book 5."])

    def test_without_the_run_shell_the_question_stays_on_the_line(self):
        self.assertIs(ask_on_screen("MergeScreen", {}), NO_SCREEN)


MERGE = {"title": "Are these the same character?", "why": "The book's text shows they are one person.",
         "entries": [{"heading": "Stays", "name": "Mara", "aliases": [], "description": "A smith.", "first_line": "“Go.”",
                      "lines": 2, "voice": "Accepted voice", "from": "New in Book"},
                     {"heading": "Merged into it", "name": "Mara Vell", "aliases": [], "description": "", "first_line": "",
                      "lines": 0, "voice": "No accepted voice yet", "from": "New in Book"}],
         "summary": "Merging keeps Mara.", "afterwards": "Afterwards: Mara, also called Mara Vell", "notes": [],
         "details": "Keep: Mara (char_1, voice v1)"}
GENDER = {"title": "Is Mara's voice the right gender?", "name": "Mara", "aliases": [], "current": "Male",
          "wanted": "Female", "why": "The book says: “she”.", "description": "Male, low.", "fixed": "Female, low.",
          "voice": "A voice already exists."}
TOM = {"voice_id": "v_tom", "character": "char_tom", "name": "Tom", "description": "Male, deep and slow."}
MARA = {"voice_id": "v_mara", "character": "char_mara", "name": "Mara", "description": "Female, warm and quick."}
MARA_PARTS = {**MARA, "voice_id": "v_mara_parts"}


def stretch(label, *changes, quote=""):
    return {"label": label, "reader": "Mara", "pov": True, "quote": quote,
            "changed": sum(count for _, _, count, _ in changes),
            "changes": [{"old": old, "new": new, "count": count, "example": example}
                        for old, new, count, example in changes]}


NARRATION = [stretch("Opening, paragraph 1", (TOM, MARA, 2, "The forge was cold."), quote="I, Mara"),
             stretch("Chapter 2: Embers, paragraph 1"),
             stretch("Chapter 3: Ash, paragraph 4", (TOM, MARA, 1, "She left."), (MARA, MARA_PARTS, 5, "I ran."))]
NARRATOR = narrator_view(NARRATION, "Scenes change.", own_voices=False)


class NarratorViewTests(unittest.TestCase):
    def test_one_change_of_voice_is_shown_once_with_every_place_it_happens(self):
        change, same = NARRATOR["moves"]
        self.assertEqual((change["old"]["name"], change["new"]["name"], change["count"]), ("Tom", "Mara", 3))
        self.assertEqual(change["places"], [("Opening, paragraph 1", 2), ("Chapter 3: Ash, paragraph 4", 1)])
        self.assertTrue(same["same"], "another voice of the same character is no change of who is heard")
        self.assertEqual((NARRATOR["moved"], NARRATOR["kept"]), (3, 1))
        self.assertIn("3 passages of narration would change from an old voice to a new one.", NARRATOR["summary"])

    def test_the_log_names_the_old_and_the_new_voice_with_how_each_sounds(self):
        self.assertEqual(voice_move_lines(NARRATION, asked=True), [
            "  3 passages would change voice:",
            "    OLD voice: Tom: Male, deep and slow.",
            "    NEW voice: Mara: Female, warm and quick.",
            "  5 passages would stay with Mara, as narration of their own."])
        self.assertEqual(voice_move_lines(NARRATION, asked=False)[0], "  3 passages change voice:")

    def test_a_new_main_narrator_is_named_with_the_one_there_is_now(self):
        self.assertIn("The main narrator would become Mara (it is none of the characters now)",
                      narrator_view(NARRATION, "", own_voices=False, main=(None, "Mara"))["summary"])
        self.assertIn("Tom would no longer be the main narrator",
                      narrator_view(NARRATION, "", own_voices=False, main=("Tom", None))["summary"])


class QuestionScreenTests(unittest.IsolatedAsyncioTestCase):
    async def answer(self, name, view, *keys, click=None, check=None):
        from textual.app import App
        from epub_tts_narrator import rerun_review_tui
        answers = []

        class Host(App):
            def on_mount(self):
                self.push_screen(getattr(rerun_review_tui, name)(view), answers.append)

        app = Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for key in keys:
                await pilot.press(key)
                await pilot.pause()
            if check is not None:
                check(app.screen)
            if click is not None:
                await pilot.click(click)
                await pilot.pause()
        return answers

    async def test_merge_answers_with_its_letters_buttons_and_escape(self):
        self.assertEqual(await self.answer("MergeScreen", MERGE, "m"), ["m"])
        # k and l answer; they are not vim movement here.
        self.assertEqual(await self.answer("MergeScreen", MERGE, "k"), ["k"])
        self.assertEqual(await self.answer("MergeScreen", MERGE, "l"), ["l"])
        self.assertEqual(await self.answer("MergeScreen", MERGE, "escape"), ["l"])
        self.assertEqual(await self.answer("MergeScreen", MERGE, click="#choice-k"), ["k"])
        self.assertEqual(await self.answer("MergeScreen", MERGE, "enter"), ["m"])
        # A letter answers in either case, as the run shell's line questions do.
        self.assertEqual(await self.answer("MergeScreen", MERGE, "M"), ["m"])
        self.assertEqual(await self.answer("GenderScreen", GENDER, "F"), ["f"])

    async def test_merge_shows_both_entries_and_hides_the_ids_until_asked(self):
        from textual.widgets import Static

        def hidden(screen):
            self.assertEqual(len(screen.query(".question-card")), 2)
            self.assertIn("Mara Vell", str(screen.query(".question-card").last().render()))
            self.assertFalse(screen.query_one(".question-details", Static).display)

        def shown(screen):
            self.assertTrue(screen.query_one(".question-details", Static).display)

        self.assertEqual(await self.answer("MergeScreen", MERGE, check=hidden), [])
        self.assertEqual(await self.answer("MergeScreen", MERGE, "d", check=shown), [])

    async def test_gender_fixes_or_leaves(self):
        def cards(screen):
            old, new = [str(card.render()) for card in screen.query(".question-card")]
            self.assertTrue(old.startswith("OLD DESCRIPTION") and "Male, low." in old, old)
            self.assertTrue(new.startswith("NEW DESCRIPTION") and "Female, low." in new, new)

        self.assertEqual(await self.answer("GenderScreen", GENDER, check=cards), [])
        self.assertEqual(await self.answer("GenderScreen", GENDER, "f"), ["f"])
        self.assertEqual(await self.answer("GenderScreen", GENDER, "l"), ["l"])
        self.assertEqual(await self.answer("GenderScreen", GENDER, "escape"), ["l"])
        self.assertEqual(await self.answer("GenderScreen", GENDER, click="#choice-l"), ["l"])

    async def test_narrator_applies_or_leaves(self):
        def sections(screen):
            old, new = [str(card.render()) for card in screen.query(".question-card")]
            self.assertTrue(old.startswith("OLD VOICE\nreads these passages now\n"), old)
            self.assertIn("Tom\nMale, deep and slow.", old)
            self.assertTrue(new.startswith("NEW VOICE\nreads them if you say yes\n"), new)
            self.assertIn("Mara\nFemale, warm and quick.", new)
            text = "\n".join(str(item.render()) for item in screen.query("Static"))
            self.assertIn("3 passages: Tom → Mara", text)
            self.assertIn("5 passages: still Mara", text)
            self.assertIn("“The forge was cold.”", text)
            self.assertNotIn("Chapter 2: Embers", text, "a part that keeps its voice is only counted")
            self.assertIn("1 other part of the narration keeps its voice.", text)

        self.assertEqual(await self.answer("NarratorScreen", NARRATOR, check=sections), [])
        self.assertEqual(await self.answer("NarratorScreen", NARRATOR, "a"), ["a"])
        self.assertEqual(await self.answer("NarratorScreen", NARRATOR, "escape"), ["l"])
        self.assertEqual(await self.answer("NarratorScreen", NARRATOR, click="#choice-a"), ["a"])


if __name__ == "__main__":
    unittest.main()
