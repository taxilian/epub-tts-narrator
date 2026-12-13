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
        self.assertEqual(labels[-2:], [("Mara", True), ("Jon", True)], "the book is never part of the name")
        self.assertEqual([choice["note"] for choice in choices[-2:]], ["from The Crones"] * 2)
        self.assertTrue(choices[-1]["text"].endswith("from The Crones"))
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


class ReviewSpeakersTests(EarlierBooks, unittest.TestCase):
    """review-ui offers earlier books' characters as speakers; saving takes the chosen one in."""

    def test_a_line_given_to_an_earlier_books_character_takes_it_in_on_save(self):
        from epub_tts_narrator.analysis_revision import related_directories
        from epub_tts_narrator.review_tui import ReviewApp
        document = _completed_directory(self.second)[0]
        app = ReviewApp(self.second, document, revise_directories=revise_directories,
                        related_directories=related_directories, player=object())
        line = next(segment for segment in document["segments"] if segment.get("voice_id") == self.pair)
        app.focus(segment_id=line["id"])
        options, _ = app.speaker_choices()
        labels = {label: role_id for role_id, label, _ in options}
        self.assertEqual(next(reason for _, label, reason in options if label == "Mara"), "from The Crones")
        self.assertTrue(app.set_speakers([labels["Mara"]]))
        self.assertIn("Joins this book's cast when you save", app.notice)
        self.assertEqual(app.speaker_label(labels["Mara"]), "Mara")
        self.assertTrue(app.save(), app.notice)
        saved = _completed_directory(self.second)[0]
        self.assertEqual(validate_document(saved), [])
        self.assertIn("Mara", [item["name"] for item in saved["cast"]["characters"]])
        self.assertNotIn("Jon", [item["name"] for item in saved["cast"]["characters"]], "only the one used")
        spoken = next(segment for segment in saved["segments"] if segment["id"] == line["id"])
        self.assertEqual(spoken["voice_id"], self.earlier["Mara"]["voice_id"])
        options, _ = app.speaker_choices()
        self.assertEqual([(label, reason) for _, label, reason in options if label in {"Mara", "Jon"}],
                         [("Mara", ""), ("Jon", "from The Crones")])

    def test_an_earlier_character_is_refused_at_once_while_this_book_renders(self):
        # Asked when the speaker is chosen, so a render never fails the person's whole pending save later.
        from unittest.mock import patch
        from epub_tts_narrator.analysis_revision import related_directories
        from epub_tts_narrator.review_tui import ReviewApp
        document = _completed_directory(self.second)[0]
        app = ReviewApp(self.second, document, revise_directories=revise_directories,
                        related_directories=related_directories, player=object())
        line = next(segment for segment in document["segments"] if segment.get("voice_id") == self.pair)
        app.focus(segment_id=line["id"])
        labels = {label: role_id for role_id, label, _ in app.speaker_choices()[0]}
        with patch("epub_tts_narrator.analysis_revision._render_active", return_value=True):
            self.assertFalse(app.set_speakers([labels["Mara"]]))
        self.assertIn("taking in a character from an earlier book", app.notice)
        self.assertEqual(app.unsaved_count(), 0)
        self.assertEqual(app.taken, {})

    def test_the_shared_speaker_screen_offers_earlier_characters_with_their_book(self):
        from epub_tts_narrator.analysis_revision import related_directories
        from epub_tts_narrator.review_tui import ReviewApp
        document = _completed_directory(self.second)[0]
        app = ReviewApp(self.second, document, revise_directories=revise_directories,
                        related_directories=related_directories, player=object())
        line = next(segment for segment in document["segments"] if segment.get("voice_id") == self.pair)
        app.focus(segment_id=line["id"])
        view = app.speaker_view()
        labels = {role["label"]: role["role_id"] for role in view["roles"]}
        self.assertIn("Mara (from The Crones)", labels)
        self.assertEqual(view["names"][labels["Mara (from The Crones)"]], "Mara")
        self.assertTrue(app.choose_speaker({"action": "assign", "roles": [labels["Mara (from The Crones)"]]}))
        self.assertTrue(app.save(), app.notice)
        self.assertIn("Mara", [item["name"] for item in _completed_directory(self.second)[0]["cast"]["characters"]])

    def test_a_new_character_is_added_through_speaker_decisions_on_save(self):
        from epub_tts_narrator.analysis_revision import related_directories
        from epub_tts_narrator.review_tui import ReviewApp
        document = _completed_directory(self.second)[0]
        app = ReviewApp(self.second, document, revise_directories=revise_directories,
                        related_directories=related_directories, player=object())
        line = next(segment for segment in document["segments"] if segment.get("voice_id") == self.pair)
        app.focus(segment_id=line["id"])
        self.assertFalse(app.choose_speaker({"action": "new", "name": "Mara", "description": "A voice"}))
        self.assertIn("earlier book", app.notice)  # an earlier book's character is chosen, not made again
        self.assertTrue(app.choose_speaker({"action": "new", "name": "Oren", "description": "A gruff older man"}),
                        app.notice)
        self.assertTrue(app.save(), app.notice)
        saved = _completed_directory(self.second)[0]
        self.assertEqual(validate_document(saved), [])
        oren = next(item for item in saved["cast"]["characters"] if item["name"] == "Oren")
        spoken = next(segment for segment in saved["segments"] if segment["id"] == line["id"])
        role = next(role for role in saved["cast"]["roles"] if role["id"] == spoken["role_id"])
        self.assertEqual(role["character_id"], oren["id"])
        self.assertEqual(spoken["attribution"]["basis"], "user")
        self.assertEqual(app.new_characters, {})
        self.assertIn("Oren joined the cast", app.notice)

    def test_a_choice_changed_back_before_saving_takes_nobody_in(self):
        from epub_tts_narrator.analysis_revision import related_directories
        from epub_tts_narrator.review_tui import ReviewApp
        document = _completed_directory(self.second)[0]
        app = ReviewApp(self.second, document, revise_directories=revise_directories,
                        related_directories=related_directories, player=object())
        line = next(segment for segment in document["segments"] if segment.get("voice_id") == self.pair)
        app.focus(segment_id=line["id"])
        options, _ = app.speaker_choices()
        labels = {label: role_id for role_id, label, _ in options}
        app.set_speakers([labels["Jon"]])
        app.set_speakers([line["role_id"]])
        app.save()
        self.assertEqual([item["name"] for item in _completed_directory(self.second)[0]["cast"]["characters"]],
                         ["the pair"])
