"""pronounce and the listening queue on the web (``web/pronounce_surface.py``), with the screens' shared words."""

import threading
import time
import unittest

from epub_tts_narrator.renderer import pronounce_words as words
from epub_tts_narrator.web.pronounce_surface import PronounceSurface

DEFINE = {"kind": "define", "name": "Zandramas", "uses": 3, "forms": {"name": 3}, "phonemes": "Z AE1 N D R AH0 M AH0 S",
          "say_as": "", "respelling": "zan-DRAH-mus", "applies": "proper noun",
          "possessive": ("Zandramas's", "Z AE1 N D R AH0 M AH0 S IH0 Z"), "plural": ("Zandramases", "…"),
          "sentence": "Zandramas fled.", "spans": [(0, 9, "name")], "parts": ["proper_noun"]}


def wait_for(condition, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


class WordsTests(unittest.TestCase):
    def test_actions_build_the_commands_the_tool_reads(self):
        self.assertEqual(words.command(DEFINE, "a"), "a")
        self.assertEqual(words.command(DEFINE, "e", "Z AE1 N"), "e Z AE1 N")
        self.assertIsNone(words.command(DEFINE, "e", ""))
        self.assertIsInstance(words.needs(DEFINE, "e"), words.Typed)
        self.assertIsInstance(words.needs(DEFINE, "s"), words.Parts)
        self.assertIsNone(words.needs(DEFINE, "p"))
        options, _ = words.part_options()
        self.assertTrue(words.command(DEFINE, "s", [options[0][0]]).startswith("s "))
        with self.assertRaises(ValueError):
            words.parts_words([])
        tag = {"kind": "tag"}
        self.assertEqual(words.command(tag, "y"), "y")
        self.assertIsNone(words.command(tag, "a"))
        self.assertEqual(words.actions(tag), words.TAG_ACTIONS)

    def test_a_saved_word_left_as_it_is_has_nothing_to_accept_or_lose(self):
        saved = dict(DEFINE, saved=True)
        labels = dict(words.actions(saved))
        self.assertEqual(list(labels), [key for key, _ in words.DEFINE_ACTIONS])
        self.assertIn("nothing changes", labels["q"])
        surface = PronounceSurface("p-1", "job-1", None)
        surface._observe(saved)
        self.assertFalse(surface.has_unsaved())
        surface._observe(DEFINE)
        self.assertTrue(surface.has_unsaved())
        # A word with no reading yet offers every way to give it one, and nothing to accept.
        surface._observe(dict(DEFINE, phonemes=None, say_as=None, respelling=None, possessive=None, plural=None))
        self.assertFalse(surface.has_unsaved())
        snapshot = surface.snapshot()
        self.assertEqual(snapshot["define"]["reading"], words.NO_READING)
        self.assertEqual(snapshot["define"]["forms"], [])
        self.assertEqual({action["key"] for action in snapshot["actions"]}, {"n", "i", "r", "e", "b", "s", "q"})

    def test_the_queue_names_its_entry_by_number(self):
        row = {"number": 7, "word": "Mira", "description": "", "status": "", "queued": True, "proposal": False,
               "error": "", "conflict": False}
        self.assertEqual(words.queue_command("play", row), "7")
        self.assertEqual(words.queue_command("c", row), "c 7")
        self.assertEqual(words.queue_command("e", row, "meer-uh"), "e 7 meer-uh")
        self.assertEqual(words.queue_command("o all", None), "o all")
        self.assertIsNone(words.queue_command("c", None))
        self.assertEqual(words.queue_detail(row)[-1], ("Awaits listening", "warn"))


class SurfaceTests(unittest.TestCase):
    def start(self, command, **options):
        surface = PronounceSurface("p-1", "job-1", command, title="pronounce", audio_ref=lambda path: f"audio-file:{path}",
                                   **options)
        thread = threading.Thread(target=surface.run, daemon=True)
        thread.start()
        self.addCleanup(surface.end_input)
        return surface, thread

    def test_the_page_answers_the_tools_questions_and_plays_its_words(self):
        heard = []

        def tool(input_fn, output, play, observe):
            observe(DEFINE)
            heard.append(play(None, "/books/x/name-zandramas-test.flac"))
            output("Played the test sentence.")
            heard.append(input_fn("> "))
            return 0

        surface, thread = self.start(tool)
        self.assertTrue(wait_for(lambda: surface.snapshot()["playing"] is not None))
        playing = surface.snapshot()["playing"]
        self.assertEqual(playing["audio"], "audio-file:/books/x/name-zandramas-test.flac")
        surface.played(playing["id"], "finished")
        self.assertTrue(wait_for(lambda: surface.snapshot()["waiting"]))
        snapshot = surface.snapshot()
        self.assertEqual(snapshot["heading"], words.define_heading("pronounce", DEFINE))
        self.assertEqual([piece["marked"] for piece in snapshot["define"]["sentence"]], [True, False])
        self.assertEqual([action["key"] for action in snapshot["actions"]], [key for key, _ in words.DEFINE_ACTIONS])
        self.assertEqual(surface.needs("e")["kind"], "typed")
        with self.assertRaises(ValueError):
            surface.act("e", "not phonemes at all ###")
        self.assertEqual(surface.act("e", "Z AE1 N"), {"sent": True})
        thread.join(5)
        self.assertEqual(heard, [True, "e Z AE1 N"])
        self.assertTrue(surface.snapshot()["ended"])

    def test_stopping_a_word_or_closing_the_page_never_accepts_it(self):
        heard = []

        def tool(input_fn, output, play, observe):
            observe(DEFINE)
            heard.append(play(None, "/books/x/a.flac"))
            try:
                input_fn("> ")
            except EOFError:
                heard.append("quit")
            return 0

        surface, thread = self.start(tool)
        self.assertTrue(wait_for(lambda: surface.snapshot()["playing"] is not None))
        surface.interrupt()
        self.assertTrue(wait_for(lambda: surface.snapshot()["waiting"]))
        surface.request_close(now=True)
        thread.join(5)
        self.assertEqual(heard, [False, "quit"])

    def test_quitting_while_a_step_runs_waits_for_its_question(self):
        release = threading.Event()
        answers = []

        def tool(input_fn, output, play, observe):
            observe(DEFINE)
            release.wait(5)
            answers.append(input_fn("> "))
            return 0

        surface, thread = self.start(tool)
        self.assertTrue(wait_for(lambda: surface.snapshot()["define"] is not None))
        self.assertTrue(surface.close())          # a step runs: closing says so
        self.assertEqual(surface.act("q"), {"sent": False, "after": True})
        with self.assertRaises(ValueError):
            surface.act("a")
        release.set()
        thread.join(5)
        self.assertEqual(answers, ["q"])

    def test_the_queue_walk_is_interrupted_by_a_key_on_the_page(self):
        rows = [{"number": 1, "word": "Mira", "description": "said as meer-uh", "status": "confirmed", "queued": True,
                 "proposal": False, "error": "", "conflict": False}]
        gaps = []

        def tool(input_fn, output, play, observe, wait, redraw):
            observe({"rows": rows, "queued": 1, "resume": "Mira"})
            redraw("Listening from 1\x1b[K")
            gaps.append(wait(5))
            gaps.append(input_fn("> "))
            return 0

        surface, thread = self.start(tool, queue_mode=True)
        self.assertTrue(wait_for(lambda: surface.snapshot()["status"] == "Listening from 1"))
        surface.interrupt()
        self.assertTrue(wait_for(lambda: surface.snapshot()["waiting"]))
        snapshot = surface.snapshot()
        self.assertEqual(snapshot["kind"], "queue")
        self.assertEqual(snapshot["highlighted"], 1)
        self.assertEqual(surface.detail(1)["lines"][0]["text"], "1. Mira")
        surface.act("c", number=1)
        thread.join(5)
        self.assertEqual(gaps, ["key", "c 1"])


if __name__ == "__main__":
    unittest.main()
