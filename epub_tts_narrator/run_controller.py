"""What a person's actions do to a running render, for every front end (stdlib; WEB_DESIGN.md §1).

``RunController`` holds the run shell's decisions: retrying a chapter or book, using a take and
rebuilding its chapter, the history repairs of a passage blocked on a name, a passage's direction,
adding, cancelling and refreshing books, finishing, pausing, speech nodes, stopping and resuming,
and what follows when the command ends. It changes ``RunModel`` and says what happened through
``say(text, severity)``; the run shell (``run_shell.RunApp``) shows those as notifications, the
web page as notices. The questions before each action are flows (``run_flows``).

``RunPolicy`` is what differs between front ends: whether chapters a person asked to retry while
no render could take them resume when the run ends (never for a ``--remote`` run on the web), and
how long a web render with nothing to do waits before it finishes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .run_shell_model import book_paths, plain_failure, repair_hint
from .run_views import format_seconds, members_text, state_label


@dataclass(frozen=True)
class RunPolicy:
    auto_resume: bool = True
    idle_finish_minutes: float | None = None


TERMINAL_POLICY = RunPolicy()


# The words of a failure's repairs named without a label of their own.
ACTIONS = {
    "retry": "Retry this chapter now, ahead of everything waiting (reuses every verified clip)",
    "retry_book": ("Resume this book now in its command-line place: it goes ahead of books listed after it as soon "
                   "as their current chapters are done (completed work is reused)"),
    "takes": "Listen to the takes and accept one that sounds right",
    "resume_book": "Resume this book (completed work is reused)",
    "resume": "Run it again (completed work is reused)",
    "chapters": "Show this book's chapters",
    "close": "Close",
}


def failure_text(item, hint, details=(), summary="", *, log_view="Log (4)"):
    """``(title, text)``: the plain-words summary first, then the whole error, the details, the hint and record."""
    scope = item["scope"]
    lines = [summary, ""] if summary else []
    if item.get("error"):
        lines.append(("Error: " if summary else "") + item["error"])
    else:
        lines.append(f"No error message was reported; the {log_view} has this run's messages.")
    if details:
        lines += ["", *details]
    lines += ["", "Suggestion: " + hint, ""]
    if item.get("state") and item["state"] != "failed":
        lines.append(f"State: {item['state']}")
    lines.append("Saved record:")
    lines.append(json.dumps(item["record"], indent=2, ensure_ascii=False, default=str))
    title = " ".join(part for part in (f"[{scope['book']}]" if scope.get("book") else "",
                                       f"Chapter {scope['chapter']}" if scope.get("chapter") else "",
                                       "failed" if item["kind"] == "chapter" else
                                       item["record"].get("error_type") or "failed" if item["kind"] == "command"
                                       else "book failed") if part)
    return title, "\n".join(lines)


def action_rows(actions):
    """A failure view's repairs as ``[{"id", "label"}]``."""
    return [{"id": action[0], "label": action[1]} if isinstance(action, tuple) else {"id": action, "label": ACTIONS[action]}
            for action in actions]


def passage_lines(item, *, attempts=True):
    """Where a chapter failure happened: its passage (block, speakers, text) and, optionally, every attempt."""
    record, scope = item["record"], item["scope"]
    number = record.get("number") or scope.get("chapter")
    if number is None:
        return []  # a failure outside any chapter (the command stopped): no passage to show
    where = [f"Chapter {number}"]
    if record.get("block"):
        where.append(f"block {record['block']}")
    if record.get("speakers"):
        where.append("spoken by " + ", ".join(record["speakers"]))
    review = item.get("repair")
    if not record.get("request_hash") and not item.get("passage"):
        return [", ".join(where) + " (the chapter stopped outside any one passage's takes)"]
    lines = ["Failed passage: " + ", ".join(where)]
    try:
        passage = review.passage() if callable(getattr(review, "passage", None)) else None
        rows = review.attempts() if callable(getattr(review, "attempts", None)) and attempts else []
    except (ValueError, OSError) as error:
        passage, rows = None, []
        lines.append(f"  Its saved takes could not be read: {error}")
    if not passage and item.get("passage"):
        passage = {"text": item["passage"], "directions": []}
    if passage:
        lines.append(f"  Text: {passage['text']}")
        directions = [text for text in passage["directions"] if text]
        if directions:
            lines.append("  Direction: " + " | ".join(directions))
    if not attempts:
        return lines
    if not rows:
        lines.append("  No attempt of this passage is saved.")
        return lines
    lines += ["", f"Attempts ({len(rows)}):"]
    for row in rows:
        if row["passed"]:
            outcome = "passed"
        elif row["pending"]:
            outcome = "no result (interrupted, or still being made)"
        else:
            outcome = ", ".join(row["reasons"]) or "rejected"
        line = f"  {row['attempt']}: {'audio' if row['audio'] else 'no audio'}, {outcome}"
        if row["echo"]:
            line += " (repeated an earlier line: history echo)"
        if row["error"]:
            line += f"\n     {row['error']}"
        lines.append(line)
    return lines


class RunController:
    """A render run's decisions over its ``RunModel`` (see the module docstring)."""

    def __init__(self, model, bus, *, say, resumable=True, policy=TERMINAL_POLICY, resume=None, stop=None):
        self.model, self.bus = model, bus
        self.say = say                    # say(text, severity="information", timeout=None)
        self._resumable = resumable       # a bool, or a callable read each time (the run shell's own setting)
        self.policy = policy
        self._resume = resume             # resume(books or None): run the command again
        self._stop = stop                 # stop(): one stop request (a second stops at once); None when not running
        self.keys = model.keys

    @property
    def resumable(self):
        return bool(self._resumable()) if callable(self._resumable) else bool(self._resumable)

    # Failures --------------------------------------------------------------------

    def hint(self, item):
        return repair_hint(item, self.keys)

    @staticmethod
    def history_review(review):
        """The history views of a failed passage (``renderer.history_review``), or None without its takes."""
        if review is None or not callable(getattr(review, "_records", None)) or getattr(review, "work", None) is None:
            return None
        from .renderer.history_review import HistoryReview
        return HistoryReview(review)

    def failure_view(self, item):
        """A chapter failure's full error, passage, attempts and the repairs that apply: never a dead end.

        ``{"actions": [id or (id, label)], "details", "summary", "hint", "history", "problem", "passage"}``.
        """
        review = item.get("repair")
        running, state = self.model.running, item.get("state", "failed")
        scope = item["scope"]
        actions, notes = [], []
        takes = []
        if review is not None:
            try:
                takes = review.takes()
            except (ValueError, OSError) as error:
                notes.append(f"Its takes could not be read ({error}).")
        if item.get("wanted"):
            notes.append("You asked to retry this chapter; it renders again as soon as its book's render can take it.")
        if state == "retrying":
            notes.append(f"This chapter is being rendered again now; its row in {self.keys['chapters_view']} shows "
                         "its progress.")
        elif state == "failed" and running and not item.get("wanted"):
            if (item.get("record") or {}).get("unexpected"):
                # New takes cannot help a fault in the renderer's own code; say so rather than promise them.
                actions.append(("retry", "Retry anyway: a fault in the renderer stops it the same way until the "
                                "renderer is fixed and the render started again"))
            else:
                actions.append(("retry", "Retry now, ahead of everything waiting: the failed passage gets new takes "
                                "(its used-up best-effort choice and repair are set aside, never deleted); every "
                                "verified take, and any take you chose, is kept"))
        if takes:
            actions.append("takes")
        history = self.history_review(review)
        problem = {}
        if history is not None:
            try:
                problem = history.problem_words()
            except (ValueError, OSError):
                problem = {}
            word = next(iter(problem.values()), None)
            actions.append(("heard", "Hear what this passage hears as history (its voice's first and latest lines, "
                            "a name example from another chapter or book), mark one bad, or keep this passage "
                            "from hearing it"))
            if word:
                actions.append(("word", f"Hear every take of this voice saying “{word}” (around the word) and mark "
                                        "the ones said wrong"))
            actions.append(("stream", "Hear this voice's stream in the chapter (each take heard by the next) and "
                            "render it again from a chosen take, or change only this passage's history"))
        if not takes and review is not None:
            notes.append("No attempt made audio (each one stopped with the error listed), so there is no take to "
                         "hear or use; retry for new takes.")
        passage = None
        if callable(getattr(review, "passage", None)):
            try:
                passage = review.passage()
            except (ValueError, OSError):
                passage = None
        if passage and getattr(review, "book", None) is not None and len(passage["segment_ids"]) == 1:
            actions.append(("edit_direction", "Change this passage's direction (how it is performed), saved to "
                            "the book; the book's next render makes new takes with it"))
        elif passage and len(passage["segment_ids"]) > 1:
            notes.append(f"This passage joins {len(passage['segment_ids'])} lines of one paragraph; change a line's "
                         "direction with review-ui for this book, then render it again.")
        if not running and self.resumable and scope.get("book") is not None:
            actions.append(("resume_book", "Render this book again now: failed passages get fresh takes "
                            "(completed work is reused)"))
        elif not running and self.resumable:
            actions.append("resume")
        actions.append(("log", "Show this chapter's messages in the Log" if item["scope"].get("chapter") is not None
                        else "Show the Log"))
        summary = ""
        if callable(getattr(review, "attempts", None)):
            try:
                summary = plain_failure(review.attempts())
            except (ValueError, OSError):
                summary = ""
        details = [*passage_lines(item), *([""] + notes if notes else [])]
        return {"actions": actions, "details": details, "summary": summary, "hint": self.hint(item),
                "history": history, "problem": problem, "passage": passage}

    def book_failure_view(self, book):
        """A failed book's error, its failed chapters and how to resume it; None for a book that has not failed."""
        failure, chapters = self.model.book_failure(book)
        state = self.model.book_states.get(book, {}).get("state")
        if failure is None and state != "failed":
            return None
        item = failure or {"kind": "book", "scope": {"book": book}, "error": "", "record": {}, "state": "failed"}
        actions = []
        if (failure is not None and failure.get("state", "failed") == "failed" and self.model.running
                and callable(failure.get("retry"))):
            actions.append("retry_book")
        elif failure is not None and failure.get("state") == "retrying":
            pass  # already back in the queue; its state says so
        elif self.resumable and not self.model.running:
            actions.append("resume_book" if book is not None else "resume")
        for entry in chapters:
            number = entry["scope"].get("chapter")
            actions.append((f"chapter:{number}", f"Open chapter {number}: what failed, every attempt, and its repairs"))
        actions.append("chapters")
        details = []
        for entry in chapters:
            details += [*passage_lines(entry, attempts=False),
                        f"  {entry['record'].get('error_type') or 'Error'}: {entry['error'] or 'no message'}", ""]
        if details:
            details = ["Failed chapters:", *details]
        if failure is None and not chapters:
            details.append(f"No error reached the screen for this book; the {self.keys['log_view']} has its messages.")
        return {"item": item, "failure": failure, "chapters": chapters, "actions": actions, "details": details,
                "hint": self.hint(item)}

    def chapter_detail(self, chapter):
        """``(title, lines)``: one chapter in full, or a completed summary's members."""
        if chapter.get("completed"):
            # A summary row is not one chapter: say what the group holds, never a member's failure.
            numbers = chapter["completed"]
            lines = [f"{len(numbers)} completed chapter{'s' if len(numbers) != 1 else ''} of "
                     f"{chapter['book']}: {members_text(chapter)}."]
            if chapter["completed_reused"]:
                lines.append(f"{chapter['completed_reused']} restored from an earlier run, not re-rendered.")
            return f"[{chapter['book']}] completed chapters", lines
        snapshot = chapter["snapshot"]
        lines = [f"State: {state_label(chapter)}"]
        if chapter["title"]:
            lines.insert(0, chapter["title"])
        if chapter.get("why") and not chapter["reused"]:
            lines.append(f"{'Needs' if chapter['state'] == 'changed' else 'Needed'} new audio: {chapter['why']}.")
        if snapshot:
            lines.append(f"{snapshot['done']} of {snapshot['blocks']} blocks accepted, "
                         f"{format_seconds(snapshot['elapsed'])} so far"
                         + (f", about {format_seconds(snapshot['remaining'])} left" if snapshot.get("remaining") else "")
                         + ".")
        elif chapter["blocks"] is not None:
            lines.append(f"{chapter['done']} of {chapter['blocks']} blocks accepted.")
        if chapter["rejected"]:
            lines.append(f"{chapter['rejected']} rejected take(s) this run ({self.keys['rejected_view']}).")
        if chapter["error"]:
            lines += ["", f"{chapter['error_type'] or 'Error'}: {chapter['error']}",
                      f"{self.keys['errors_view']} has its repairs: {self.keys['retry']} retries the chapter, "
                      f"{self.keys['takes']} listens to its takes."]
        lines.append("")
        for task in (snapshot or {}).get("active", []):
            lines.append(f"Block {task['block']}: {task['phase']} for {format_seconds(task.get('elapsed', 0))}"
                         + (f" on {task['worker']}" if task.get("worker") else "")
                         + (f" (voices: {', '.join(task['voices'])})" if task.get("voices") else ""))
        recent = [event.text for _, event in self.model.visible_logs()
                  if event.scope.get("chapter") == chapter["chapter"]
                  and event.scope.get("book") == chapter["book"]][-15:]
        if recent:
            lines += ["", "Recent messages:", *recent]
        title = (f"[{chapter['book']}] " if chapter["book"] else "") + f"Chapter {chapter['chapter'] or ''}".rstrip()
        return title, lines

    # Retrying ----------------------------------------------------------------------

    def retry(self, item, *, fresh=True):
        """Retry a failed chapter or book: now, in its queue place, or when its book's render can take it."""
        scope = item["scope"]
        name = self.model.chapter_name(scope.get("book"), scope.get("chapter"))
        if (fresh and callable(getattr(item.get("repair"), "reset_for_fresh_takes", None))
                and item.get("state", "failed") == "failed"):
            try:
                set_aside = item["repair"].reset_for_fresh_takes()
            except (ValueError, OSError) as error:
                self.say(f"Could not set aside the passage's saved recovery ({error}); retrying the chapter "
                         "as it is.", "warning", 10)
            else:
                if set_aside:
                    self.bus.log(f"Set aside the saved recovery of {name}'s failed passage "
                                 f"for fresh takes: {', '.join(set_aside)}", scope=dict(scope), severity="warning")
        route = self.model.retry(item)
        item = self.model.current_failure(item)
        if route == "book" or (route and item["kind"] == "book"):
            self.say(f"{scope.get('book')} is back in the queue in its command-line place: it goes ahead of "
                     "books listed after it as soon as their current chapters are done; finished chapters are "
                     "restored and failed ones render with fresh takes.")
        elif route == "chapter":
            self.say(f"Retrying {name} first: its failed passage gets new takes and verified takes are reused; "
                     "other chapters keep going.")
        elif route == "later":
            self.say(f"{name[0].upper()}{name[1:]} renders again as soon as its book's render can take it: "
                     "when that render ends (in a queue the book goes back in line), or, at the latest, when "
                     "this run ends.", "information", 12)
        elif item.get("state") == "retrying":
            self.say(f"{'This book' if item['kind'] == 'book' else name[0].upper() + name[1:]} "
                     "is already being rendered again.")
        elif not self.model.running and self.resumable:
            # The run has ended: resuming is how it renders again, so do that.
            self.say("The run had ended, so this renders the book again: failed passages get fresh takes and "
                     "completed work is reused.")
            self.resume(books=[scope["book"]] if scope.get("book") is not None else None)
        else:
            self.say("Running this command again would redo finished work, so it is not rerun here; run it "
                     "yourself if you mean to.", "warning", 10)

    # Takes ---------------------------------------------------------------------------

    def render_again(self, scope, attempt):
        """The used take was marked bad and retired: rebuild its chapter so the passage gets a new take."""
        chapter = scope.get("chapter")
        self.bus.log(f"Take {attempt} of a passage in chapter {chapter} was marked bad and is no longer used",
                     scope=dict(scope), severity="warning")
        when = self.model.request_rebuild(scope.get("book"), chapter)
        return {"now": f"Chapter {chapter} renders this passage again, first in line.",
                "after": f"Chapter {chapter} renders this passage again as soon as it finishes rendering."}.get(
            when, f"{self.keys['again']} (or the next render) renders this passage of chapter {chapter} again.")

    def use_take(self, scope, review, choice, failure=None):
        """On a worker thread: use the chosen take, then retry its failed chapter or rebuild its chapter."""
        chapter = scope.get("chapter")
        try:
            outcome = review.accept(choice["attempt"], learn=choice["learn"])
        except (ValueError, OSError) as error:
            self.say(f"Could not use take {choice['attempt']}: {error}", "error")
            self.bus.log(f"Could not use take {choice['attempt']} for chapter {chapter}: {error}",
                         scope=dict(scope), severity="error")
            return None
        learned = "; ".join(f"{expected} → {heard}" for expected, heard in outcome["learned"])
        self.bus.log(f"Using take {outcome['attempt']} for chapter {chapter} after listening "
                     f"({outcome['basis']})" + (f"; the recognizer learned: {learned}" if learned else ""),
                     scope=dict(scope), severity="warning")
        if failure is None:
            # A failed chapter whose passage this is retries with the take; any other chapter is rebuilt.
            failure = next((item for item in self.model.current_failures()
                            if item["record"].get("request_hash") == review.request_hash), None)
        if failure is not None and self.model.retry(failure):
            message = f"Take {outcome['attempt']} is used; chapter {chapter} renders again with it, first in line."
        else:
            when = self.model.request_rebuild(scope.get("book"), chapter)
            message = {"now": f"Take {outcome['attempt']} is used; chapter {chapter} is rebuilt with it, first in line.",
                       "after": f"Take {outcome['attempt']} is used; chapter {chapter} is rebuilt with it as soon as "
                                "it finishes rendering."}.get(
                when, f"Take {outcome['attempt']} is used; {self.keys['again']} (or the next render) rebuilds "
                      f"chapter {chapter} with it.")
        self.say(message)
        return outcome

    def rejection_refusal(self, item):
        if item.get("review") is None:
            return (f"This take was reported without its take folder, so it cannot be opened here; its "
                    f"passage's failure in {self.keys['errors_view']} lists every attempt.")
        return None

    # History repairs -------------------------------------------------------------------

    def history_retired(self, scope, history, row):
        """A take marked bad from the history views was in its book: its chapter renders again."""
        if row["work"] != history.work:
            return f"{row['book']} renders it again on its next render."
        chapter = row.get("chapter")
        self.bus.log(f"A take in {row['where']} was marked bad and is no longer used", scope=dict(scope),
                     severity="warning")
        when = self.model.request_rebuild(scope.get("book"), chapter)
        return {"now": f"Chapter {chapter} renders it again, first in line.",
                "after": f"Chapter {chapter} renders it again as soon as it finishes rendering."}.get(
            when, "The next render renders it again.")

    def avoid_history(self, item, history, rows):
        """On a worker thread: the failed passage stops hearing ``rows``; then it is retried with fresh takes."""
        scope = item["scope"]
        try:
            added = history.avoid(rows)
        except (ValueError, OSError) as error:
            self.say(f"Could not save the change to its history: {error}", "error")
            return False
        places = ", ".join(sorted({row["where"] for row in rows}))
        self.bus.log(f"The failed passage of chapter {scope.get('chapter')} no longer hears {added} take(s) "
                     f"({places}); nothing else changes", scope=dict(scope), severity="warning")
        return True

    @staticmethod
    def stream_question(start, rows):
        """The question before rendering a voice's stream again, or None when nothing of it is saved."""
        if not rows:
            return None
        return (f"Render this voice's stream again from {start['where']}, “{start['text'][:60]}”? "
                f"{len(rows)} take(s) of the voice in this chapter are set aside: never used or heard again "
                "(kept on disk, not counted as bad). The chapter then renders them again with fresh history; "
                "other voices' takes are reused.")

    def set_aside_stream(self, item, history, rows):
        scope = item["scope"]
        done = history.set_aside(rows)
        self.bus.log(f"Set aside {len(done)} take(s) of this voice in chapter {scope.get('chapter')} to render its "
                     "stream again", scope=dict(scope), severity="warning")
        if len(done) < len(rows):
            self.say(f"{len(rows) - len(done)} take(s) could not be set aside.", "warning")

    # A passage's direction ------------------------------------------------------------

    def save_direction(self, item, review, passage, text):
        """On a worker thread: save the failed passage's new direction to the book."""
        from .renderer.passage_edit import save_direction
        chapter = item["scope"].get("chapter")
        try:
            save_direction(review.book, passage["segment_ids"], text)
        except (ValueError, OSError) as error:
            message = f"The direction was not saved: {error}"
            self.bus.log(message, scope=dict(item["scope"]), severity="error")
            self.say(message, "error", 12)
            return False
        self.bus.log(f"Saved a new direction for the failed passage of chapter {chapter}: {text!r}",
                     scope=dict(item["scope"]), severity="warning")
        self.say(f"Saved to the book. This run renders from the script it loaded, so chapter {chapter} uses the "
                 "new direction when the book renders again: "
                 + (f"when this run ends ({self.keys['finish']} ends the wait for retries), {self.keys['again']} "
                    "renders it with fresh takes." if self.model.running
                    else f"{self.keys['again']} renders it now with fresh takes."), "information", 15)
        return True

    # Books -------------------------------------------------------------------------------

    def add_refusal(self):
        if not callable(self.model.add_book):
            return ("Books can be added while a render on this computer's worker pool runs"
                    + (f" ({self.keys['again']} runs this one again)" if not self.model.running and self.resumable
                       else ""))
        return None

    @staticmethod
    def check_book_paths(text):
        paths = book_paths(text)
        if not paths:
            raise ValueError("Type or drop the folder of an analyzed book")
        for path in paths:
            folder = Path(path).expanduser()
            if not (folder / "manifest.json").is_file():
                raise ValueError(f"{path} is not an analyzed book folder (it has no manifest.json)")
        return paths

    def add_books(self, paths):
        """On a worker thread: the queue reads each book's chapter list as it adds it."""
        for _, accepted, message in self.model.add_books(paths):
            self.say(message, "information" if accepted else "warning", 8)

    def book_refusal(self, book, state, action):
        """Why ``action`` (cancel, refresh) cannot apply to ``book`` now, or None."""
        if not self.model.changes_books:
            if action == "cancel":
                return ("Books can be cancelled while a render on this computer's worker pool runs"
                        if self.model.running else "This render has ended; nothing is rendering to cancel")
            return ("Books can be refreshed while a render on this computer's worker pool runs"
                    if self.model.running else f"This render has ended; {self.keys['again']} runs it again")
        if action == "cancel" and state in ("done", "cancelled", "stopped", "cancelling", "refreshing"):
            return {"done": f"{book} has already finished", "cancelled": f"{book} is already cancelled",
                    "stopped": f"{book} has already stopped"}.get(state, f"{book} is already stopping")
        if action == "refresh" and state in ("cancelling", "refreshing"):
            return f"{book} is already stopping"
        return None

    def book_question(self, book, state, action):
        """``(message, title, yes, no)`` before cancelling or refreshing ``book``, or None when no question is needed."""
        if action == "cancel":
            if state == "queued":
                message = (f"Take {book} out of this render? It has not started, so nothing is lost; "
                           f"{self.keys['add']} adds it back.")
            elif state == "failed":
                message = (f"Cancel {book}? It stays as it is (its accepted work is kept) and no longer counts as a "
                           "failure of this render.")
            else:
                message = (f"Cancel {book}? It stops at safe boundaries: its takes in progress finish and are saved, "
                           "and its accepted work is kept for a later render. The other books carry on.")
            return message, f"Cancel {book}?", "Cancel book", "Keep it"
        if state in ("preparing", "rendering", "assembling", None):
            return (f"Refresh {book}? It stops at safe boundaries (its takes in progress finish and are saved), then "
                    "reads its analysis, voices and notes again and starts over in its place; completed work is "
                    "reused. The other books carry on.", f"Refresh {book}?", "Refresh", "No")
        return None

    def change_book(self, book, action):
        """On a worker thread: cancel or refresh ``book`` in the queue."""
        accepted, message = self.model.change_book(book, action)
        self.say(message, "information" if accepted else "warning", 8)

    def dismiss_done(self):
        done = self.model.dismiss_done()
        if not done:
            self.say("No finished book to dismiss", "warning")
            return
        self.say(f"Dismissed {len(done)} finished book(s): " + ", ".join(map(str, done))
                 + ". Their audiobooks stay where they were written.", "information", 8)

    def finish_question(self):
        """``(refusal, message, title, yes, danger)`` before ending the wait for retries."""
        if not self.model.holds:
            return "Nothing is waiting for retries", None, None, None, False
        if self.model.idle():
            return (None, f"Every book has finished. End the render? The screen then closes; {self.keys['add']} "
                          "adds a book instead.", "End the render?", "End", False)
        return (None, "Stop waiting for retries? The run then reports the chapters that still failed (no audiobook "
                      f"is assembled for those books); {self.keys['again']} resumes them later.", "Finish the run?",
                "Finish", True)

    def finish(self):
        self.model.release_holds()

    # Speech nodes and pause ---------------------------------------------------------------

    @staticmethod
    def node_status():
        try:
            from .renderer.node_activity import ACTIVITY
            return ACTIVITY.snapshot(), ACTIVITY.chapter_capacity
        except Exception:
            return [], None

    def node_choices(self):
        nodes, _ = self.node_status()
        return self.model.node_switch_choices(nodes) if self.model.running else []

    def switch_node(self, name, on):
        """On a worker thread: the pool answers at once and finishes the change on its own thread."""
        from .renderer.node_activity import ACTIVITY

        def say(message):
            self.bus.log(message)
            self.say(message, "information", 8)
        try:
            say(ACTIVITY.switch(name, on, notify=say))
        except ValueError as error:
            say(str(error))

    def pause(self):
        """Pause or resume the render's speech and model requests (``renderer.render_pause``)."""
        from .renderer.render_pause import PAUSE
        paused = PAUSE.toggle()
        self.model.set_paused(paused)
        if paused:
            self.bus.log("Paused: no new speech or model request starts; requests already running finish, and "
                         f"one that loses its connection is sent again on resume. {self.keys['pause']} resumes.",
                         severity="warning")
            self.say(f"Paused — {self.keys['pause']} resumes", "warning")
        else:
            self.bus.log("Resumed.")
            self.say("Resumed")
        return paused

    # Feedback -----------------------------------------------------------------------------

    def export_feedback(self):
        works = {}
        for item in self.model.rejections:
            review = item.get("review")
            if review is not None:
                works.setdefault(str(review.work), review.work)
        for failure in self.model.failures:
            review = failure.get("repair")
            if review is not None:
                works.setdefault(str(review.work), review.work)
        if not works:
            self.say("No reviewed takes yet", "warning")
            return
        from .renderer.take_feedback import export
        for work in works.values():
            try:
                path, counts = export(work)
            except (ValueError, OSError) as error:
                self.say(f"Could not write the feedback review: {error}", "error")
                continue
            self.bus.log(f"Feedback review written: {path} ({counts['false_rejection']} wrongly rejected, "
                         f"{counts['false_acceptance']} wrongly passed)", severity="warning")
            self.say(f"Wrote {path}")

    # Stopping and resuming ----------------------------------------------------------------

    def stop(self):
        """Ask the running command to stop at safe boundaries (a second request stops at once)."""
        if self.model.holds:
            # Finishing a wait ends a run that only waits; a book waiting while others render needs the stop too.
            waiting = self.model.only_waiting()
            self.model.release_holds()
            if waiting:
                return
        request = self._stop() if callable(self._stop) else None
        if request is None:
            return
        self.model.stopping = True
        self.model.changed.set()
        request()

    def stop_question(self):
        """``(message, title, yes)`` before a stop: the first stops at safe boundaries, a second at once."""
        if self.model.stopping:
            return ("The run is already stopping at safe boundaries. Stop immediately instead? Takes in progress are "
                    "lost; everything verified and saved stays and is reused on resume.", "Stop immediately?",
                    "Stop now")
        return (f"Stop the run? Active takes finish verification and are saved first; {self.keys['again']} or "
                "rerunning the same command resumes from there.", "Stop the run?", "Stop")

    def resume_refusal(self):
        if self.model.running:
            return "Still running; resume is for a run that has ended"
        if not self.resumable:
            return "Running this command again would redo finished work; rerun it yourself if you mean to."
        return None

    def resume(self, books=None):
        refusal = self.resume_refusal()
        if refusal:
            self.say(refusal, "warning", 8)
            return False
        if callable(self._resume):
            self._resume(books)
        return True

    def command_done(self, result, raised):
        """What follows the command's end: ``{"resume": books or None or False, "hold", "tab", "notice"}``.

        ``resume`` is a list (or None for every book) when chapters a person asked to retry render
        again now; ``hold`` False closes the screen (the terminal) or ends the job (the web).
        """
        interrupted = isinstance(raised, KeyboardInterrupt) or result == 130
        error = None if raised is None or interrupted else f"{type(raised).__name__}: {raised}"
        if error:
            self.bus.log(error, severity="error")
        wanted = self.model.wanted_books()
        self.model.finish(130 if interrupted else (result if raised is None else 1), error, interrupted=interrupted)
        if wanted and not interrupted and self.resumable and self.policy.auto_resume:
            # Chapters a person asked to retry while no render could take them: render their books again now.
            return {"resume": [book for book in wanted if book is not None] or None, "hold": True, "tab": "summary",
                    "notice": ("Rendering again the chapters you asked to retry: " + ", ".join(map(str, wanted))
                               + " (completed work is reused).", "information", 10)}
        if not self.model.should_hold():
            return {"resume": False, "hold": False, "tab": None, "notice": None}
        if self.model.state == "finished":
            # It rendered, but rejected takes still wait for a person to judge them.
            return {"resume": False, "hold": True, "tab": "rejected",
                    "notice": (f"Finished. {len(self.model.unjudged())} rejected take(s) are not judged yet: "
                               + ("Enter opens one to listen and mark it good or bad; q quits."
                                  if self.keys["close"] == "q" else "open one to listen and mark it good or bad."),
                               "warning", 10)}
        if self.model.state == "interrupted":
            return {"resume": False, "hold": True, "tab": "errors" if self.model.current_failures() else "summary",
                    "notice": (f"Stopped. {self.keys['again']} resumes from where it stopped (completed work is "
                               "reused)" + ("; q quits." if self.keys["close"] == "q" else "."), "warning", 10)}
        return {"resume": False, "hold": True, "tab": "errors" if self.model.current_failures() else "log",
                "notice": (f"The run ended with problems. {self.keys['again']} resumes (completed work is reused)"
                           + ("; q quits." if self.keys["close"] == "q" else "."), "warning", 10)}
