from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event
from time import monotonic, sleep
import tempfile
import unittest

from audition_fixtures import prepare_bundle
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.common import read_json, file_hash
from epub_tts_narrator.renderer.engines import Drama3MLXEngine
from epub_tts_narrator.renderer.pool import RenderPool
from epub_tts_narrator.renderer.workflow import assemble, make_render_plan, _render_chapter_chunks
from shared_fixtures import render_after_casting as render
from shared_fixtures import renderer_config, route_mlx_takes_to_fake_generate
import test_renderer_continuity as fixtures
from test_renderer_workflow import EXAMPLE, FFMPEG, FFPROBE, FixtureEngine, FixtureVerifier, write_tone
from test_renderer_paragraphs import passages


class LocalAdapter(Drama3MLXEngine):
    pass


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg required")
class ContinuityWorkflowTests(unittest.TestCase):
    def setUp(self):
        import soundfile
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = renderer_config(self.root, series_id="continuity-workflow")
        self.local = LocalAdapter(self.root)
        self.local._identity = {"engine": "drama3_mlx", "model": "fishaudio/drama-3", "fixture": True}
        self.model = self.local._model = fixtures.Model()
        route_mlx_takes_to_fake_generate(self)
        self.local._soundfile = soundfile
        self.verifier = fixtures.Verifier(self.model)

    def test_normal_render_checkpoint_resume_and_assemble_keep_references(self):
        export_bundle(read_json(EXAMPLE / "reviewed.json"), self.root / "bundle")
        bundle = prepare_bundle(load_bundle(self.root / "bundle"))
        creator = FixtureEngine({})
        # The creator casts voices for the same model; its own chapter takes
        # come from a different runtime, so the local adapter renders afresh.
        creator.identity = {**deepcopy(self.local.identity), "fixture": "voice-creator"}
        render(bundle, self.config, creator, FixtureVerifier(creator.fixture_transcripts),
               chapters_only=True, notify=lambda message: None)
        reference_files = {path: file_hash(path) for path in Path(self.config["voices"]["directory"]).rglob("*.wav")}
        # Continuity is mandatory: the plan has no on/off switch to record.
        self.assertNotIn("continuity", make_render_plan(bundle, self.config))
        first = render(bundle, self.config, self.local, self.verifier, chapters_only=True, notify=lambda message: None)
        self.assertTrue(any(options["previous_takes"] for text, options in self.model.calls))
        generated = len(self.model.calls)
        second = render(bundle, self.config, self.local, self.verifier, chapters_only=True, notify=lambda message: None)
        self.assertEqual(first["chapters"], second["chapters"])
        self.assertEqual(len(self.model.calls), generated)
        result = assemble(bundle, self.config, chapters_only=True, notify=lambda message: None)
        self.assertEqual(result["status"], "chapters_complete")
        self.assertEqual(reference_files, {path: file_hash(path) for path in reference_files})

    def test_pool_chapters_overlap_without_running_successors_before_acceptance(self):
        self.config["render_pool"].update(workers=[{"name": "local", "type": "local", "concurrency": 1}],
            scheduler="pipeline", chapter_concurrency=2, max_inflight=8)
        pool = RenderPool(self.config)
        self.addCleanup(pool.close)
        self.local._identity.update(model_revision=pool.identity["model_revision"], **pool.identity["sampling"])
        pool._workers[0]._engine = self.local
        reference = self.root / "reference.wav"
        write_tone(reference)
        voices = {"v1": {"kind": "reference", "voice_id": "v1", "asset_hash": "a" * 64,
            "reference_audio": str(reference), "reference_sha256": file_hash(reference),
            "reference_text": "Fixed reference."}}
        first_started, second_started = Event(), Event()
        transcribe = self.verifier.transcribe
        def overlapping_asr(path):
            result = transcribe(path)
            if result["text"] == "First chapter.":
                first_started.set()
                if not second_started.wait(10):
                    raise AssertionError("Independent chapter did not overlap acceptance")
            elif result["text"] == "Other chapter.":
                second_started.set()
            return result
        self.verifier.transcribe = overlapping_asr
        chapters = [passages(["First chapter.", "First successor."], block="a"),
                    passages(["Other chapter.", "Other successor."], block="b")]
        for chapter in chapters:
            for chunk in chapter:
                chunk["segment"]["delivery"]["direction"] = ""
        def run(index):
            return _render_chapter_chunks({"number": index + 1, "chunks": chapters[index]}, voices,
                pool, pool.identity, self.verifier, self.config, self.root / "work", notify=lambda message: None,
                scheduler_owner=("run", index))
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(run, 0)
            self.assertTrue(first_started.wait(10))
            second = workers.submit(run, 1)
            first.result(timeout=20)
            second.result(timeout=20)
        histories = {text: [old for old, codes in options["previous_takes"]]
                     for text, options in self.model.calls}
        tagged = fixtures.tagged
        # Each successor ran only after its own predecessor was accepted and
        # carries only its own chapter's history, never the other chapter's.
        self.assertEqual(histories[tagged("First successor.")], [tagged("First chapter.")])
        self.assertEqual(histories[tagged("Other successor.")], [tagged("Other chapter.")])
        self.assertEqual(histories[tagged("Other chapter.")], [])
        self.assertEqual(histories[tagged("First chapter.")], [])
        self.assertEqual(len(self.model.calls), 4)

    def test_a_chapters_voices_render_concurrently_with_source_order_history(self):
        self.config["render_pool"].update(workers=[{"name": "local", "type": "local", "concurrency": 1}],
            scheduler="pipeline", chapter_concurrency=1, max_inflight=8)
        pool = RenderPool(self.config)
        self.addCleanup(pool.close)
        self.local._identity.update(model_revision=pool.identity["model_revision"], **pool.identity["sampling"])
        pool._workers[0]._engine = self.local
        reference = self.root / "reference.wav"
        write_tone(reference)
        voices = {voice: {"kind": "reference", "voice_id": voice, "asset_hash": letter * 64,
                          "reference_audio": str(reference), "reference_sha256": file_hash(reference),
                          "reference_text": "Fixed reference."} for voice, letter in (("n", "a"), ("c", "b"))}
        tagged = fixtures.tagged
        quote_generated = Event()
        transcribe = self.verifier.transcribe
        calls = self.model.calls

        def gated_asr(path):
            result = transcribe(path)
            if result["text"] == "Narration one.":
                # The narrator's first take stays unaccepted until the
                # character's independent first line has been generated.
                deadline = monotonic() + 10
                while not any(text == tagged("Quote one.") for text, _ in calls):
                    if monotonic() > deadline:
                        raise AssertionError("The other voice's line waited for the narrator")
                    sleep(0.01)
                quote_generated.set()
            return result

        self.verifier.transcribe = gated_asr
        chunks = passages(["Narration one.", "Quote one.", "Narration two.", "Quote two."],
                          block="x", voices=["n", "c", "n", "c"])
        for chunk in chunks:
            chunk["segment"]["delivery"]["direction"] = ""
        _render_chapter_chunks({"number": 1, "chunks": chunks}, voices, pool, pool.identity, self.verifier,
                               self.config, self.root / "work", notify=lambda message: None,
                               scheduler_owner=("run", 1))
        self.assertTrue(quote_generated.is_set())
        histories = {text: [old for old, codes in options["previous_takes"]] for text, options in calls}
        # Exactly what a source-order render gives: each voice hears only its own earlier lines.
        self.assertEqual(histories, {
            tagged("Narration one."): [], tagged("Quote one."): [],
            tagged("Narration two."): [tagged("Narration one.")],
            tagged("Quote two."): [tagged("Quote one.")]})

    def test_retired_continuity_setting_cannot_switch_history_off(self):
        from contextlib import redirect_stderr, redirect_stdout
        import io
        from epub_tts_narrator.renderer.config import load_config
        path = self.root / "config.toml"
        path.write_text('[engine]\ncheckpoint="./model"\n[verification]\nmodel="./asr"\n'
                        '[render]\ncontinuity="off"\n')
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            config = load_config(path)
        self.assertNotIn("continuity", config["render"])
