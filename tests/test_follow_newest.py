"""The Log and Jobs panes of every full-screen screen follow their newest entry, unless a person just scrolled back."""

import asyncio
import unittest
from types import SimpleNamespace

from textual import events
from textual.app import App
from textual.widgets import Input

from epub_tts_narrator.tui_widgets import JobsTable, MessageLog, VimKeysMixin


def jobs(count):
    return [SimpleNamespace(job_id=number, state="done", label=f"Job {number}", error="", waiting="",
                            elapsed=lambda now: 1) for number in range(count)]


class Panes(VimKeysMixin, App):
    CSS = "MessageLog, JobsTable { height: 8; }"

    def compose(self):
        yield Input()
        yield MessageLog(id="log")
        yield JobsTable(id="jobs")


class FollowNewestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10
        self.app = Panes()

    async def add(self, pilot, count=5):
        """More entries in both panes."""
        self.count = getattr(self, "count", 0) + count
        for number in range(count):
            self.log.write_line(f"line {number}")
        self.table.show(jobs(self.count))
        await pilot.pause()
        await pilot.pause()

    async def start(self, pilot):
        self.log, self.table = self.app.query_one("#log"), self.app.query_one("#jobs")
        await self.add(pilot, 30)
        self.assert_at_end(self.log, self.table)

    def assert_at_end(self, *panes):
        for pane in panes:
            self.assertGreater(pane.max_scroll_y, 0)
            self.assertEqual(round(pane.scroll_y), pane.max_scroll_y, pane)

    async def wheel(self, pilot, pane, kind, times=3):
        for _ in range(times):
            region = pane.region
            pane.post_message(kind(pane, 1, 1, 0, 0, 0, False, False, False, region.x + 1, region.y + 1))
        await pilot.wait_for_animation()
        await pilot.pause()

    async def test_new_entries_are_scrolled_to(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            await self.start(pilot)
            await self.add(pilot)
            self.assert_at_end(self.log, self.table)
            self.assertEqual(self.table.cursor_row, self.count - 1)

    async def test_a_pane_scrolled_back_stays_until_the_person_returns_to_the_end(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            await self.start(pilot)
            for pane in (self.log, self.table):
                await self.wheel(pilot, pane, events.MouseScrollUp)
            kept = [round(pane.scroll_y) for pane in (self.log, self.table)]
            await self.add(pilot)
            self.assertEqual([round(pane.scroll_y) for pane in (self.log, self.table)], kept)
            self.assertLess(kept[0], self.log.max_scroll_y)
            for pane in (self.log, self.table):
                await self.wheel(pilot, pane, events.MouseScrollDown, times=30)
            await self.add(pilot)
            self.assert_at_end(self.log, self.table)

    async def test_a_pane_scrolled_back_long_ago_follows_again(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            await self.start(pilot)
            for pane in (self.log, self.table):
                await self.wheel(pilot, pane, events.MouseScrollUp)
                pane._moved_away -= pane.HOLD_SECONDS + 1
            await self.add(pilot)
            self.assert_at_end(self.log, self.table)

    async def test_keys_count_as_scrolling(self):
        for key in ("up", "k", "pageup"):
            with self.subTest(key=key):
                self.app, self.count = Panes(), 0
                async with self.app.run_test(size=(80, 30)) as pilot:
                    await self.start(pilot)
                    for pane in (self.log, self.table):
                        pane.focus()
                        await pilot.press(key)
                        await pilot.wait_for_animation()
                    kept, cursor = [round(pane.scroll_y) for pane in (self.log, self.table)], self.table.cursor_row
                    await self.add(pilot)
                    self.assertEqual([round(pane.scroll_y) for pane in (self.log, self.table)], kept)
                    self.assertEqual(self.table.cursor_row, cursor)

    async def test_the_job_a_person_is_on_stays_the_one_keys_act_on(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            await self.start(pilot)
            self.table.focus()
            await pilot.pause()
            before = self.table.cursor_row
            await self.add(pilot)
            self.assertEqual(self.table.cursor_row, before)
            self.assert_at_end(self.table)

    async def test_a_changed_job_state_moves_nothing(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            await self.start(pilot)
            await self.wheel(pilot, self.table, events.MouseScrollUp)
            self.table._moved_away -= self.table.HOLD_SECONDS + 1
            kept = round(self.table.scroll_y)
            changed = jobs(self.count)
            changed[-1].state = "running"
            self.table.show(changed)
            await pilot.pause()
            self.assertEqual(round(self.table.scroll_y), kept)

    async def test_a_smaller_or_hidden_pane_still_ends_at_its_newest(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            await self.start(pilot)
            for pane in (self.log, self.table):
                pane.styles.height = 5
            await pilot.pause()
            await pilot.pause()
            self.assert_at_end(self.log, self.table)
            for pane in (self.log, self.table):
                pane.display = False
            await pilot.pause()
            await self.add(pilot)
            for pane in (self.log, self.table):
                pane.display = True
            await pilot.pause()
            await pilot.pause()
            self.assert_at_end(self.log, self.table)


if __name__ == "__main__":
    unittest.main()
