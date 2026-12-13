"""Why a chapter needs new audio, and how much of it changed, in words for the log and the run shell."""

import unittest

from epub_tts_narrator.renderer.chapter_changes import describe_changes, passage_changes, why_rendered
from epub_tts_narrator.renderer.progress import BusBoard
from epub_tts_narrator.renderer.workflow import _chapter_audio_differences
from epub_tts_narrator.run_events import EventBus
from epub_tts_narrator.run_shell_model import RunModel
from test_run_shell import Clock

ENGINE = {"engine": "fixture", "model": "fixture"}


def context(**changes):
    base = {"version": 1, "bundle_hash": "b", "continuity": "c", "source_fingerprint": "s", "chapter_hash": "h",
            "total_chapters": 3, "plan_audio_hash": "p", "voice_assets": {"v1": "a1", "v2": "a2"},
            "engine": ENGINE, "verifier": {}, "engine_config_hash": "e", "verification_config_hash": "v",
            "quality": {}, "quality_version": 1, "base_seed": 1, "settings": {"pause": 1}}
    return {**base, **changes}


class WhyRenderedTests(unittest.TestCase):
    def why(self, saved, current):
        return why_rendered(saved, current, _chapter_audio_differences(saved, current),
                            owner=lambda voice_id: f"Mara ({voice_id})")

    def test_an_unchanged_chapter_has_no_reason(self):
        # Verification and bookkeeping elsewhere in the book never call for new audio.
        self.assertEqual(_chapter_audio_differences(context(), context(bundle_hash="other", verifier={"x": 1})), [])

    def test_a_new_recording_names_its_voice(self):
        saved, current = context(), context(voice_assets={"v1": "a1", "v2": "new"})
        self.assertEqual(self.why(saved, current), "new recording for Mara (v2)")

    def test_changed_passages_and_voices_are_both_said(self):
        saved = context()
        current = context(plan_audio_hash="q", voice_assets={"v1": "a1", "v3": "a3"})
        self.assertEqual(self.why(saved, current), "its passages changed (words, speakers, directions or "
                                                    "pronunciations); the voices speaking in it changed")

    def test_assembly_settings_and_the_engine_are_named(self):
        self.assertEqual(self.why(context(), context(settings={"pause": 2})),
                         "how chapters are put together changed (pauses, loudness or format)")
        self.assertEqual(self.why(context(), context(engine={"engine": "other", "model": "other"})),
                         "the speech model changed")


class PassageChangesTests(unittest.TestCase):
    def test_passages_count_as_changed_when_their_audio_or_mix_differs_or_they_are_new(self):
        saved = [{"chunk_id": "a", "audio_sha256": "1"}, {"chunk_id": "b", "audio_sha256": "2"},
                 {"chunk_id": "c", "audio_sha256": "3", "mix": {"audio_sha256": "m"}}]
        now = [{"chunk_id": "a", "audio_sha256": "1"}, {"chunk_id": "b", "audio_sha256": "9"},
               {"chunk_id": "c", "audio_sha256": "3", "mix": {"audio_sha256": "n"}},
               {"chunk_id": "d", "audio_sha256": "4"}]
        self.assertEqual(passage_changes(saved, now), (3, 4))
        self.assertEqual(passage_changes(None, now), (4, 4))

    def test_the_words(self):
        self.assertEqual(describe_changes(0, 5, saved=True),
                         "none of its 5 passages sound different; it is only put together again")
        self.assertEqual(describe_changes(2, 5, saved=True),
                         "2 of 5 passages sound different from the saved chapter; 3 kept as they were")
        self.assertEqual(describe_changes(5, 5, saved=False), "5 passage(s) rendered; it had no saved version")


class RunShellChapterChangesTests(unittest.TestCase):
    def test_the_chapters_view_keeps_why_and_how_much_changed(self):
        from epub_tts_narrator.run_shell import _state_label
        bus, model = EventBus(clock=Clock()), RunModel("render", clock=Clock())
        bus.subscribe(model.on_event)
        board = BusBoard(bus)
        board.book_state("/q/alpha", "rendering")
        board.chapter_plan("/q/alpha", [{"number": n, "title": f"C{n}", "blocks": 2, "saved": True} for n in (1, 2)])
        board.chapter_state("/q/alpha", 1, "rendering", why="new recording for Mara (v2)")
        board.chapter_state("/q/alpha", 1, "assembling", why="new recording for Mara (v2)", changed=2, passages=9)
        board.chapter_state("/q/alpha", 1, "done")
        board.chapter_state("/q/alpha", 2, "done", reused=True)
        chapters = {chapter["chapter"]: chapter for chapter in (item for _, item in model._chapters())}
        self.assertEqual(chapters[1]["why"], "new recording for Mara (v2)")
        self.assertEqual(_state_label(chapters[1]), "done (2 of 9 passages sound different)")
        self.assertEqual(_state_label(chapters[1], short=True), "done · 2 changed")
        self.assertEqual(_state_label(chapters[2], short=True), "done · earlier run")


if __name__ == "__main__":
    unittest.main()
