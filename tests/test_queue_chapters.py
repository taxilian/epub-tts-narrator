"""Queue-wide chapter capacity and book priority, using real coordinators."""

import threading
import unittest

from epub_tts_narrator.renderer.queue_chapters import QueueChapterCoordinators
from epub_tts_narrator.renderer.render_chapter_flow import ChapterRunAdmission, run_units


class QueueChapterTests(unittest.TestCase):
    def test_earlier_books_refill_the_global_limit_before_later_books_start(self):
        pool = QueueChapterCoordinators(2)
        self.addCleanup(pool.close)
        entered = [threading.Event() for _ in range(4)]
        release = [threading.Event() for _ in range(4)]
        later_submitted = threading.Event()
        later_started = threading.Event()
        lock = threading.Lock()
        active = 0
        peak = 0
        results = []

        def early(index):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            entered[index].set()
            if not release[index].wait(5):
                raise RuntimeError("test failed to release an earlier chapter")
            with lock:
                active -= 1
            return index

        def later(index):
            later_started.set()
            return index

        def book(priority, units, on_submitted=None):
            results.append(run_units(units, 2, ChapterRunAdmission(), coordinator_pool=pool,
                                     priority=priority, on_submitted=on_submitted))

        first = threading.Thread(target=book, args=(0, [early] * 4))
        second = threading.Thread(target=book, args=(1, [later], later_submitted.set))
        first.start()
        try:
            self.assertTrue(entered[0].wait(5))
            self.assertTrue(entered[1].wait(5))
            second.start()
            self.assertTrue(later_submitted.wait(5))
            self.assertFalse(later_started.is_set())
            release[0].set()
            self.assertTrue(entered[2].wait(5))
            self.assertFalse(later_started.is_set(), "earlier pending chapters must refill first")
            release[1].set()
            self.assertTrue(entered[3].wait(5))
            self.assertFalse(later_started.is_set())
            release[2].set()
            self.assertTrue(later_started.wait(5), "later book must fill the freed tail slot")
        finally:
            for event in release:
                event.set()
            first.join(5)
            if second.ident is not None:
                second.join(5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(peak, 2)
        self.assertIn([0, 1, 2, 3], results)
        self.assertIn([0], results)

    def test_failed_book_does_not_close_another_books_chapter_admission(self):
        pool = QueueChapterCoordinators(1)
        self.addCleanup(pool.close)

        def fail(index):
            raise ValueError("chapter failure")

        with self.assertRaisesRegex(ValueError, "chapter failure"):
            run_units([fail, fail], 1, ChapterRunAdmission(), coordinator_pool=pool, priority=0)
        result = run_units([lambda index: "completed"], 1, ChapterRunAdmission(),
                           coordinator_pool=pool, priority=1)
        self.assertEqual(result, ["completed"])


class BookScopedStopTests(unittest.TestCase):
    """A stop scoped to one book (a person cancelling it in a render queue) reaches only that book's chapters."""

    def run_two_books(self, pool, limit):
        from epub_tts_narrator.renderer.interrupts import scoped_stop_condition, stop_if_requested

        class Cancelled(KeyboardInterrupt):
            pass

        cancelled = threading.Event()
        cancelled.set()
        outcomes = {}

        def chapter(index):
            stop_if_requested()  # every chapter starts at a safe boundary
            return index

        def book(name, stop):
            try:
                with scoped_stop_condition(stop.is_set, Cancelled):
                    outcomes[name] = run_units([chapter, chapter], limit, ChapterRunAdmission(),
                                               coordinator_pool=pool)
            except Cancelled:
                outcomes[name] = "cancelled"

        threads = [threading.Thread(target=book, args=("cancelled", cancelled)),
                   threading.Thread(target=book, args=("other", threading.Event()))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        return outcomes

    def test_the_queue_coordinators_carry_each_book_s_own_stop(self):
        pool = QueueChapterCoordinators(2)
        self.addCleanup(pool.close)
        self.assertEqual(self.run_two_books(pool, 2), {"cancelled": "cancelled", "other": [0, 1]})

    def test_a_render_s_own_coordinators_carry_its_stop(self):
        self.assertEqual(self.run_two_books(None, 2), {"cancelled": "cancelled", "other": [0, 1]})
