"""Whatever a killed program left behind is finished or undone by the next command, and never stops it.

Every kill here is a real one: a child process ends at the chosen step without running any cleanup.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import warnings

import test_analysis_revision as revisions
import test_book_update as updates
from epub_tts_narrator import analysis_directory, analysis_revision, book_update, interrupted_saves
from epub_tts_narrator.analysis_directory import (
    _completed_directory, continuation_directories, fresh_registry, publish_directory, settle_publication)
from epub_tts_narrator.analysis_progress import PENDING_DIRNAME, PUBLISH_DIRNAME, create_pending
from epub_tts_narrator.analysis_revision import read_for_revision, revise_directories
from epub_tts_narrator.cli import export_bundle, main
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.run_locks import acquire_directory_lock
from epub_tts_narrator.series import link_analysis
from test_analysis_progress import run_identity
from test_series import fixture

KILLED = 77


def in_a_child(work):
    """Run ``work`` in a child process and return its exit status."""
    with warnings.catch_warnings():  # the child only runs this one thread's work
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if not child:
        try:
            quiet = os.open(os.devnull, os.O_WRONLY)
            os.dup2(quiet, 1)
            os.dup2(quiet, 2)
            work()
        except BaseException:
            os._exit(1)
        os._exit(0)
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])


def killed_at(target, name, number, *, before=True):
    """A patch that ends the process at the ``number``th call of ``target.name``."""
    real, calls = getattr(target, name), []

    def ends(*args, **kwargs):
        calls.append(None)
        if before and len(calls) == number:
            os._exit(KILLED)
        result = real(*args, **kwargs)
        if not before and len(calls) == number:
            os._exit(KILLED)
        return result
    return patch.object(target, name, ends)


class InterruptedRevisionTests(unittest.TestCase):
    setUp = revisions.AnalysisRevisionTests.setUp
    revision = revisions.AnalysisRevisionTests.revision
    managed = revisions.AnalysisRevisionTests.managed

    def kill(self, number):
        def save():
            with killed_at(analysis_revision, "_install", number):
                revise_directories({self.paths[0]: self.revision()}, progress=lambda _: None)
        self.assertEqual(in_a_child(save), KILLED)

    def record(self, paths=None):
        return next(((paths or self.paths)[0] / ".analysis-revisions").glob("*/revision.json"))

    def status(self):
        return json.loads(self.record().read_text())["status"]

    def installs(self):
        """How many files the save replaces, counted on a copy of the series."""
        copy = self.root / "count" / "series"
        shutil.copytree(self.root, copy, ignore=shutil.ignore_patterns("count"))
        calls, real = [], analysis_revision._install
        with patch.object(analysis_revision, "_install", lambda *args: (calls.append(None), real(*args))):
            revise_directories({copy / "book-1": self.revision()}, progress=lambda _: None)
        shutil.rmtree(self.root / "count")
        return len(calls)

    def assert_saved(self, paths=None):
        for index, path in enumerate(paths or self.paths):
            self.assertTrue(_completed_directory(path)[1]["books"][0]["issues"][0]["resolved"])
            self.assertEqual(continuation_directories(path), list(reversed((paths or self.paths)[:index])))
            self.assertFalse(list(path.rglob(".analysis-replace-*")))

    def test_a_save_killed_at_any_file_of_any_book_is_finished_by_the_next_read(self):
        total = self.installs()
        self.assertGreater(total, 9)
        kept = self.root.parent / f"{self.root.name}-kept"
        shutil.copytree(self.root, kept)
        self.addCleanup(shutil.rmtree, kept)
        for number in range(1, total + 1):
            for reader in (load_bundle, read_for_revision, continuation_directories):
                for path in self.paths:
                    shutil.rmtree(path)
                shutil.copytree(kept, self.root, dirs_exist_ok=True)
                with self.subTest(number=number, reader=reader.__name__):
                    self.kill(number)
                    with patch.object(interrupted_saves, "_say"):
                        for path in reversed(self.paths):
                            reader(path)
                    if number > 1:
                        self.assert_saved()
                        self.assertEqual(self.status(), "complete")
                    else:  # Nothing was replaced yet: the books are whole, as they were.
                        for path in self.paths:
                            _completed_directory(path)
                    # And the next save of the book simply works.
                    current, _, receipt = read_for_revision(self.paths[0])
                    revise_directories({self.paths[0]: deepcopy(current)}, expected_manifest_hashes=receipt,
                                       progress=lambda _: None)

    def test_a_save_whose_prepared_files_are_damaged_is_undone(self):
        before = self.managed()
        self.kill(4)
        damaged = self.record().parent / "book-0003" / "after" / "manifest.json"
        damaged.write_bytes(damaged.read_bytes() + b" ")
        said = []
        with patch.object(interrupted_saves, "_say", said.append):
            interrupted_saves.settle(self.paths[2], said.append)
        self.assertEqual(self.managed(), before)
        self.assertEqual(self.status(), "rolled_back")
        self.assertRegex(said[0], "^Undid a save of book-1, book-2, book-3")
        for path in self.paths:
            load_bundle(path)

    def test_a_series_moved_since_the_kill_is_settled_where_it_is_now(self):
        self.kill(6)
        moved = self.root.parent / f"{self.root.name}-moved"
        self.root.rename(moved)
        self.addCleanup(shutil.rmtree, moved)
        self.root.mkdir()
        paths = [moved / path.name for path in self.paths]
        with patch.object(interrupted_saves, "_say"):
            load_bundle(paths[2])
        self.assert_saved(paths)

    def test_a_save_another_program_is_still_making_is_left_alone(self):
        self.kill(4)
        state = self.managed()
        held = acquire_directory_lock(self.paths[1] / ".analysis-update.lock")
        with patch.object(interrupted_saves, "LOCK_WAITS", (0, 0.05)):
            self.assertFalse(interrupted_saves.settle(self.paths[0]))
        self.assertEqual((self.managed(), self.status()), (state, "applying"))
        held.rmdir()
        self.assertTrue(interrupted_saves.settle(self.paths[0], lambda _: None))
        self.assert_saved()

    def test_an_old_record_of_a_book_saved_since_changes_nothing(self):
        self.kill(4)
        with patch.object(interrupted_saves, "_say"):
            document, _, receipt = read_for_revision(self.paths[0])
        old = self.record()
        old_id = old.parent.name
        later = deepcopy(document)
        later["segments"][0]["attribution"]["reason"] = "Decided later"
        revise_directories({self.paths[0]: later}, expected_manifest_hashes=receipt, progress=lambda _: None)
        saved = self.managed()
        path = self.paths[0] / ".analysis-revisions" / old_id / "revision.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), status="applying")))
        interrupted_saves.settle(self.paths[0], self.fail)
        self.assertEqual(self.managed(), saved)
        self.assertEqual(json.loads(path.read_text())["status"], "superseded")


class InterruptedFirstSaveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def pending(self, name):
        output = self.root / name
        registry = fresh_registry(output)
        create_pending(output, run_identity()).close()
        return output, registry, link_analysis(fixture(), registry)

    def test_a_first_save_killed_at_any_step_is_finished_or_made_again(self):
        # The bundle's own files are linked into the staging folder first; then each into the book.
        finished = set()
        for number in range(1, 40):
            output, registry, document = self.pending(f"book-{number}")

            def save():
                with killed_at(analysis_directory.os, "link", number):
                    publish_directory(document, registry, output, export_bundle)
            status = in_a_child(save)
            if status == 0:
                break
            self.assertEqual(status, KILLED)
            with self.subTest(number=number):
                complete = settle_publication(output)
                finished.add(complete)
                if not complete:
                    self.assertEqual({path.name for path in output.iterdir()}, {PENDING_DIRNAME})
                    publish_directory(document, registry, output, export_bundle)
                self.assertEqual(_completed_directory(output)[0], document)
                self.assertFalse((output / PENDING_DIRNAME).exists())
                self.assertFalse((output / PUBLISH_DIRNAME).exists())
        else:
            self.fail("the save never finished")
        self.assertEqual(finished, {True, False})

    def test_a_first_save_killed_after_its_manifest_only_loses_the_staging_folder(self):
        output, registry, document = self.pending("book")

        def save():
            link = os.link

            def last(source, destination):
                link(source, destination)
                if Path(destination) == output / "manifest.json":
                    os._exit(KILLED)
            with patch.object(analysis_directory.os, "link", last):
                publish_directory(document, registry, output, export_bundle)
        self.assertEqual(in_a_child(save), KILLED)
        self.assertEqual(_completed_directory(output)[0], document)
        self.assertTrue(settle_publication(output))
        self.assertFalse((output / PUBLISH_DIRNAME).exists())


class LeftoverUpdateTests(unittest.TestCase):
    """The chapters-added update of a serial, whatever an earlier one left in ``.analysis-update``."""

    setUp = updates.BookUpdateTests.setUp
    client = updates.BookUpdateTests.client
    run_cli = updates.BookUpdateTests.run_cli
    epub = updates.BookUpdateTests.epub
    analyze = updates.BookUpdateTests.analyze
    seed = updates.BookUpdateTests.seed

    def grown(self):
        return self.epub("serial-v2", [updates.CHAPTER_ONE, updates.CHAPTER_TWO, updates.CHAPTER_THREE], "download-2")

    def assert_updated(self):
        document = json.loads((self.book / "analysis.json").read_text())
        self.assertEqual(len(document["source"]["chapters"]), 3)
        _completed_directory(self.book)
        self.assertFalse((self.book / ".analysis-update").exists())

    def test_whatever_is_in_the_update_folders_place_the_update_runs(self):
        def empty(path):  # the reported error: "Output directory already exists"
            path.mkdir()

        def half_made(path):
            (path / PENDING_DIRNAME).mkdir(parents=True)

        def finder(path):
            path.mkdir()
            (path / ".DS_Store").write_bytes(b"x")

        def damaged(path):
            create_pending(path, run_identity()).close()
            (path / PENDING_DIRNAME / "state.json").write_text("{")

        def another_updates(path):
            create_pending(path, run_identity()).close()

        def a_file(path):
            path.write_text("something")

        def something_else(path):
            path.mkdir()
            (path / "notes.txt").write_text("something")
        self.seed()
        shutil.copytree(self.book, self.root / "kept")
        for leave in (empty, half_made, finder, damaged, another_updates, a_file, something_else):
            with self.subTest(leave=leave.__name__):
                shutil.rmtree(self.book)
                shutil.copytree(self.root / "kept", self.book)
                leave(self.book / ".analysis-update")
                (self.book / ".analysis-update.lock").mkdir()  # and a lock its program never removed
                status, stdout, stderr = self.analyze(self.grown())
                self.assertEqual(status, 0, stderr + stdout)
                self.assert_updated()
                aside = list(self.book.glob(".analysis-update.set-aside-*"))
                self.assertEqual(len(aside), leave in (a_file, something_else))

    def test_an_update_killed_while_saving_is_finished_by_running_it_again(self):
        self.seed()
        self.grown()
        for number in (1, 3):
            with self.subTest(number=number):
                shutil.copytree(self.book, self.root / f"kept-{number}")

                def save():
                    with killed_at(book_update, "_install", number):
                        self.analyze(self.root / "serial-v2.epub")
                self.assertEqual(in_a_child(save), KILLED)
                status, stdout, stderr = self.analyze(self.root / "serial-v2.epub")
                self.assertEqual(status, 0, stderr + stdout)
                self.assert_updated()
                shutil.rmtree(self.book)
                (self.root / f"kept-{number}").rename(self.book)


if __name__ == "__main__":
    unittest.main()
