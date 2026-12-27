"""``pronounce`` and the pronunciation listening queue on the web, hosted by their job's worker (stdlib).

The listening loop (``name_pronunciation_tool.NameTool``, ``pronunciation_review_queue``) runs on
this surface's thread exactly as under the terminal's ``pronounce_tui``: it reports its state, reads
complete line commands and plays words. The page offers the actions of
``renderer/pronounce_words``, asks what an action needs (a typed reading, parts of speech) and the
command is built there too, so both front ends send the tool the same words. A word plays in the
browser; the tool waits until the page says it ended or was stopped, and in the queue a key on the
page interrupts the walk, as any key does on the terminal. Silence never accepts a word: a page that
goes away ends input, which the tool treats as quitting.
"""

from __future__ import annotations

import queue
import threading
import time

from .surfaces import Surface

_EOF = object()
PLAY_SECONDS = 600                       # a word's audio longer than this is never waited for


class PronounceSurface(Surface):
    kind = "pronounce"

    def __init__(self, surface_id, epoch, command, *, title="pronounce", queue_mode=False, audio_ref=str):
        super().__init__(surface_id, epoch)
        self.command = command
        self.title = title
        self.queue_mode = queue_mode
        if queue_mode:
            self.kind = "queue"
        self.audio_ref = audio_ref
        self.answers = queue.Queue()
        self.state = None
        self.previous = None
        self.waiting = False
        self.status = "Starting…"
        self.lines = []
        self.line_seq = 0
        self.playing = None              # {"id", "audio", "title"} while the page plays a word
        self._played = {}                # play ID -> "finished" / "stopped" / "failed"
        self._play_done = threading.Condition()
        self._interrupted = threading.Event()
        self.quit_asked = False
        self.result = 0
        self.raised = None
        self.closed = threading.Event()  # the tool has ended (or the page closed it)
        self.selected = None             # the queue entry the page has highlighted (its number)

    # The tool's side ----------------------------------------------------------------------------

    def run(self):
        """Run the tool to its end on this thread; its exit code (or the error it raised, kept in ``raised``)."""
        try:
            if self.queue_mode:
                self.result = self.command(self._input, self._output, self._play, self._observe, self._wait,
                                           self._redraw)
            else:
                self.result = self.command(self._input, self._output, self._play, self._observe)
        except BaseException as error:  # noqa: BLE001 - raised again by the host once the page is told
            self.raised = error
        finally:
            self.closed.set()
            self.waiting = False
            self.changed()
        return self.result

    def _observe(self, state):
        with self.lock:
            self.previous, self.state = self.state, dict(state)
        self.changed()

    def _output(self, text):
        text = str(text)
        with self.lock:
            for line in text.splitlines() or [""]:
                self.line_seq += 1
                self.lines.append({"seq": self.line_seq, "text": line})
            del self.lines[:-300]
            if not self.waiting and text.strip():
                self.status = text if len(text) < 160 else text[:157] + "…"
        self.changed()

    def _redraw(self, text):
        with self.lock:
            self.status = text.strip("\r\n").replace("\x1b[K", "")
        self.changed()

    def _input(self, prompt=""):
        with self.lock:
            self.waiting = True
            self.status = ""
            asked_to_quit = self.quit_asked
        self.changed()
        try:
            answer = "q" if asked_to_quit else self.answers.get()
        finally:
            with self.lock:
                self.waiting = False
            self.changed()
        if answer is _EOF:
            raise EOFError
        return answer

    def _play(self, player, path):
        """Play ``path`` on the page until it ends or is stopped; True only when it played to the end."""
        from ..renderer import pronounce_words as words
        audio = self.audio_ref(path)
        play_id = f"p{time.monotonic_ns()}"
        self._interrupted.clear()
        with self.lock:
            self.playing = {"id": play_id, "audio": audio, "title": "the word"}
            self.status = words.QUEUE_PLAYING if self.queue_mode else words.PLAYING
        self.changed()
        try:
            with self._play_done:
                ended = self._play_done.wait_for(
                    lambda: play_id in self._played or self._interrupted.is_set() or self.closed.is_set(),
                    timeout=PLAY_SECONDS)
                how = self._played.pop(play_id, None)
            return bool(ended) and how == "finished"
        finally:
            with self.lock:
                self.playing = None
                self.status = ""
            self.changed()

    def _wait(self, seconds):
        """The pause after a play: a key on the page ends it early ("key"), else None."""
        if self._interrupted.wait(seconds):
            self._interrupted.clear()
            return "key"
        return None

    def has_unsaved(self):
        """A reading being listened to and not accepted yet: closing the tool would discard it. A saved word
        opened and left as it is, or one with no reading yet, has nothing to lose."""
        from ..renderer.pronounce_words import has_reading
        state = self.state or {}
        return (not self.queue_mode and not self.closed.is_set() and state.get("kind") == "define"
                and has_reading(state) and not state.get("saved"))

    # The page's side ----------------------------------------------------------------------------

    def snapshot(self):
        from ..renderer import playback_speed
        from ..renderer import pronounce_words as words
        with self.lock:
            state = self.state
            shown = {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(),
                     "title": self.title, "waiting": self.waiting, "status": self.status,
                     "lines": list(self.lines), "playing": dict(self.playing) if self.playing else None,
                     "ended": self.closed.is_set(), "speed_key": playback_speed.KEY,
                     "define": None, "tag": None, "rows": [], "highlighted": None}
            if self.queue_mode:
                rows = (state or {}).get("rows", [])
                current = next((index for index, row in enumerate(rows) if row["number"] == self.selected), None)
                index = queue_resume_index(state, self.previous, current) if state else None
                shown.update(heading=words.queue_heading(self.title, state) if state else self.title,
                             rows=[{"number": row["number"], "word": row["word"], "description": row["description"],
                                    "queued": bool(row["queued"]), "error": bool(row["error"]),
                                    "conflict": bool(row["conflict"])} for row in rows],
                             highlighted=rows[index]["number"] if index is not None else None,
                             actions=[{"key": key, "label": label} for key, label in words.QUEUE_ACTIONS],
                             help=words.QUEUE_HELP_KEYS)
            else:
                shown.update(self._define_view(state))
            return shown

    def _define_view(self, state):
        from ..renderer import pronounce_words as words
        if state is None:
            return {"heading": self.title, "define": None, "tag": None, "actions": [], "help": ""}
        view = {"actions": [{"key": key, "label": label} for key, label in words.actions(state)],
                "help": words.help_text(state), "define": None, "tag": None}
        if state["kind"] == "define":
            view["heading"] = words.define_heading(self.title, state)
            view["define"] = {"reading": state.get("phonemes") or words.NO_READING, "say_as": state.get("say_as") or "",
                              "respelling": state.get("respelling") or "", "applies": state["applies"],
                              "forms": [{"label": label, "word": form[0], "value": form[1]}
                                        for label, form in (("Possessive", state["possessive"]),
                                                            ("Plural", state["plural"])) if form],
                              "sentence": [{"text": text, "marked": marked}
                                           for text, marked in words.sentence_pieces(state["sentence"], state["spans"])]}
        else:
            view["heading"] = words.tag_heading(self.title, state)
            view["tag"] = {"question": words.tag_question(state), "label": state["label"],
                           "before": state["before"], "word": state["word"], "after": state["after"]}
        return view

    def detail(self, number):
        """One queue entry's detail lines (``pronounce_words.queue_detail``)."""
        from ..renderer import pronounce_words as words
        with self.lock:
            self.selected = number
            return {"lines": [{"text": text, "tone": tone} for text, tone in words.queue_detail(self._row(number))]}

    def _row(self, number):
        rows = (self.state or {}).get("rows", [])
        return next((row for row in rows if row["number"] == number), None)

    def needs(self, key, number=None):
        """What action ``key`` asks first: a typed reading or parts of speech (``kind``), or nothing."""
        from ..renderer import pronounce_words as words
        with self.lock:
            asked = (words.queue_needs(key, self._row(number)) if self.queue_mode
                     else words.needs(self.state, key))
        shape = {"kind": None, "title": "", "value": "", "help": "", "too_few": "", "options": [], "selected": []}
        if isinstance(asked, words.Typed):
            shape.update(kind="typed", title=asked.title, value=asked.value, help=asked.help)
        elif isinstance(asked, words.Parts):
            options, selected = words.part_options(asked.chosen)
            shape.update(kind="parts", title=words.PARTS_TITLE, too_few=words.PARTS_TOO_FEW, selected=selected,
                         options=[{"id": part, "label": label} for part, label in options])
        return shape

    def act(self, key, value=None, number=None):
        """Do action ``key`` (with what ``needs`` asked): the tool reads its command. A typed reading the tool
        would refuse is refused here with its reason, as the terminal's box keeps it open."""
        from ..renderer import pronounce_words as words
        with self.lock:
            if self.closed.is_set():
                raise LookupError("This has ended")
            if not self.waiting:
                if key == "q":
                    return self.quit()
                raise ValueError(words.STILL_WORKING)
            if self.queue_mode:
                row = self._row(number)
                asked = words.queue_needs(key, row)
                if asked is not None and asked.check and value:
                    asked.check(str(value))
                command = words.queue_command(key, row, value)
            else:
                asked = words.needs(self.state, key)
                if isinstance(asked, words.Typed) and asked.check and value:
                    asked.check(str(value))
                command = words.command(self.state, key, value)
            if command is None:
                return {"sent": False}
            self.answers.put(command)
            return {"sent": True}

    def played(self, play_id, how):
        """The page's player ended the word (``finished``), was stopped, or failed."""
        with self._play_done:
            self._played[str(play_id)] = how if how in {"finished", "stopped", "failed"} else "stopped"
            self._play_done.notify_all()

    def interrupt(self):
        """Space (pronounce) or any key (the queue): stop the word playing and end the pause after it."""
        self._interrupted.set()
        with self._play_done:
            self._play_done.notify_all()

    def quit(self):
        """Quit as ``q`` does; while a step runs, once it finishes (choices already made are saved)."""
        self.interrupt()
        with self.lock:
            if self.waiting:
                self.answers.put("q")
                return {"sent": True}
            self.quit_asked = True
        return {"sent": False, "after": True}

    def end_input(self):
        """The page or job went away: input ends, which the tool treats as quitting."""
        self.interrupt()
        self.answers.put(_EOF)

    def close(self):
        """What still runs: the step the tool is on when it is not waiting for an answer."""
        return [] if self.closed.is_set() or self.waiting else [self.status or "Working on the next step"]

    def request_close(self, *, now=False):
        """Close: quit as q does (now: end input at once; a reading not accepted is discarded)."""
        if now:
            self.end_input()
        else:
            self.quit()


def queue_resume_index(state, previous, current):
    from ..renderer.pronounce_words import queue_resume_index as index
    return index(state, previous, current)
