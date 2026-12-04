"""Every voice of the series is offered wherever a person may choose any voice; an earlier book's character
chosen is taken into the book with that book's records first."""

from pathlib import Path
import unittest

from epub_tts_narrator.analysis_directory import _completed_directory
from epub_tts_narrator.analysis_revision import revise_directories
from epub_tts_narrator.contracts import validate_document
from epub_tts_narrator.earlier_cast import by_voice, earlier_choices, take_in
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.cast_tui_model import CastController
from cast_tui_fixtures import FakePlayer, voice_row
from test_ensemble_command import EarlierBooks


class Session:
    """The parts of a casting session the voice choosers read, on a saved book."""

    def __init__(self, directory, rows):
        self.bundle = load_bundle(directory)
        self._profiles = {voice["id"]: voice for voice in self.bundle["cast"]["voices"]}
        self._rows, self.calls, self.config, self.notify = rows, [], {}, print
        self.store = None

    def rows(self):
        return list(self._rows)

    def voice_label(self, voice_id):
        return next((item["name"] for item in self.bundle["cast"]["characters"] if item["voice_id"] == voice_id),
                    voice_id)

    def share_voice(self, voice_id, target):
        self.calls.append(("share_voice", voice_id, target))

    def close(self):
        pass


class EarlierCastTests(EarlierBooks, unittest.TestCase):
    def controller(self):
        session = Session(self.second, [voice_row(self.pair, "the pair")])
        controller = CastController(session, FakePlayer(), describe_error=str)
        self.addCleanup(controller.close)
        controller.refresh()
        opened = []

        def session_for(directory):
            opened.append(Session(directory, []))
            return opened[-1]
        controller.session_for = session_for
        return controller, opened

    def test_the_choices_list_this_books_voices_then_earlier_books_characters(self):
        controller, _ = self.controller()
        choices = controller.series_voices(controller.row(self.pair))
        labels = [(choice["label"], choice["earlier"]) for choice in choices]
        self.assertEqual(labels[-2:], [("Mara (from The Crones)", True), ("Jon (from The Crones)", True)])
        self.assertTrue(all(not earlier for _, earlier in labels[:-2]), "this book's voices come first")
        self.assertNotIn(self.pair, [choice["voice_id"] for choice in choices], "never the voice itself")

    def test_sharing_an_earlier_books_voice_takes_its_character_in_first(self):
        controller, opened = self.controller()
        mara = next(choice for choice in controller.series_voices(controller.row(self.pair))
                    if choice["label"].startswith("Mara"))
        controller.share(controller.row(self.pair), mara)
        controller.jobs.wait_idle(10)
        document = _completed_directory(self.second)[0]
        self.assertEqual(validate_document(document), [])
        self.assertIn("Mara", [item["name"] for item in document["cast"]["characters"]])
        self.assertEqual(opened[0].calls, [("share_voice", self.pair, mara["voice_id"])])
        self.assertTrue(controller.reopen)
        self.assertNotIn(mara["voice_id"], by_voice(document, _completed_directory(self.second)[1]))

    def test_the_take_in_scope_refuses_anything_else(self):
        document, registry, _ = _completed_directory(self.second)
        candidate = take_in(document, earlier_choices(document, registry)[:1])
        candidate["cast"]["characters"][0]["name"] = "the twosome"
        with self.assertRaisesRegex(ValueError, "nothing else"):
            revise_directories({self.second: candidate}, scope="earlier-characters", progress=lambda _: None)


if __name__ == "__main__":
    unittest.main()
