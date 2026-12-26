"""A book's render as it stands while none runs, for a front end that shows it at any time (stdlib).

``SavedRunModel`` is the run shell's ``RunModel`` filled from ``renderer.saved_render`` instead of a
run's events, so its chapters, failures and takes read exactly as a live render's (``run_views``,
``run_controller``). Only what is true of a saved render and not of a running one is worded here: how
the book stands, the figures at a glance, and the question before rendering starts.
"""

from __future__ import annotations

from .run_shell_model import WEB_KEYS, RunModel, _duration
from .run_events import Event
from .ui_flows import Confirm, Refused, Run

SAVED_KEYS = {**WEB_KEYS, "again": "Render", "rejected_view": "Takes"}


def _count(number, noun):
    return f"{number} {noun}{'' if number == 1 else 's'}"


class SavedRunModel(RunModel):
    """``saved`` is ``saved_render``'s answer; ``elsewhere`` says another program renders the book now."""

    def __init__(self, title, saved, *, elsewhere=False, review=None):
        super().__init__(title, keys=SAVED_KEYS)
        self.state, self.saved, self.elsewhere = "saved", saved, elsewhere
        def event(kind, text="", chapter=None, data=None):
            scope = {"book": title} | ({} if chapter is None else {"chapter": chapter})
            self.on_event(Event(kind, self.started, text, "error" if kind == "failure" else "info", scope, data or {}))
        event("chapters", data={"chapters": saved["chapters"]})
        self.book_states[title]["state"] = "saved"
        current = {number for number, entry in self.chapter_plans[title].items() if entry["state"] == "saved"}
        for number in current:
            self.chapter_plans[title][number]["done"] = self.chapter_plans[title][number]["blocks"] or 0
        for failure in saved["failures"]:
            record = failure["record"]
            if record["number"] in current:
                continue  # rendered since
            event("failure", record.get("error") or "", record["number"],
                  {"record": record, "passage": failure["passage"], "retry": None,
                   "repair": review(record["request_hash"]) if review and record.get("request_hash") else None})
        if saved["error"]:
            self._book_failure(title, None, error=saved["error"]["error"])

    def tally(self):
        """``{state: chapters}``."""
        counts = {}
        for _, _, found, _ in self.chapter_breakdown():
            for state, number in found.items():
                counts[state] = counts.get(state, 0) + number
        return counts

    def to_render(self):
        """The chapters the next render has work for (a saved one is only checked)."""
        counts = self.tally()
        return sum(counts.values()) - counts.get("saved", 0)

    def health(self, now=None):
        counts, total = self.tally(), sum(self.tally().values())
        failed = counts.get("failed", 0) + counts.get("blocked", 0)
        audiobook = self.saved["audiobook"]
        if self.elsewhere:
            return "busy", "Another program is rendering this book now. What is saved so far is shown here."
        if failed:
            return "error", (f"{_count(failed, 'chapter')} failed in the last render. Open one to see what failed and "
                             "hear its takes, or render again.")
        if self.saved["error"]:
            return "error", "The last render stopped before it finished. Open the error to see why, or render again."
        if not total:
            return "warning", "This book has no chapter to render."
        if counts.get("not rendered", 0) == total:
            return "ok", "Not rendered yet."
        if counts.get("saved", 0) == total:
            if audiobook is None:
                return "ok", "Every chapter is rendered. Render once more to put the audiobook together."
            if audiobook["older"]:
                return "warning", "Every chapter is rendered. The audiobook was made before the newest of them."
            return "ok", "Every chapter is rendered and the audiobook is made."
        parts = [f"{_count(counts[state], 'chapter')} {words}" for state, words in
                 (("changed", "changed since rendered"), ("not rendered", "not rendered yet")) if counts.get(state)]
        return "warning", f"{counts.get('saved', 0)} of {_count(total, 'chapter')} rendered; {', '.join(parts)}."

    def glance(self, now=None):
        counts, total = self.tally(), sum(self.tally().values())
        failed = counts.get("failed", 0) + counts.get("blocked", 0)
        audiobook = self.saved["audiobook"]
        found = {"Rendered": (f"{counts.get('saved', 0)} of {total}", "chapters ready", "ok")}
        if counts.get("changed"):
            found["Changed"] = (str(counts["changed"]), "since they were rendered", "warning")
        if failed:
            found["Failed"] = (str(failed), "in the last render", "error")
        found["Audiobook"] = (("—", "not made yet", "ok") if audiobook is None else
                              (_duration(audiobook["seconds"]) if audiobook["seconds"] else "made",
                               "made before the newest chapters" if audiobook["older"] else "ready to play",
                               "warning" if audiobook["older"] else "ok"))
        return found

    def summary(self, now=None):
        return self.health()[1]

    def notes(self):
        """What must be done before a render can finish, each a sentence."""
        found = []
        if self.saved["unmade"]:
            names = self.saved["unmade"]
            shown = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
            found.append(f"{_count(len(names), 'voice')} {'has' if len(names) == 1 else 'have'} no recording yet: {shown}. "
                         "Make them in Cast first; a render makes no voices.")
        if self.saved["unlabelled"]:
            found.append(f"The uses of {', '.join(self.saved['unlabelled'])} are not labelled yet, so the next render "
                         "asks the model about them first (Pronunciations can do it now). Until then the chapters are "
                         "shown as they were last rendered, and some may have to be read again.")
        if self.saved["problem"]:
            found.append(f"The next render cannot be planned yet: {self.saved['problem']}")
        return found


def start_flow(ctl, target=None):
    """Render the book from here, after saying what that does."""
    model = ctl.model
    if model.elsewhere:
        return Refused("Another program is rendering this book now; wait until it finishes.")
    if model.saved["unmade"]:
        return Refused(model.notes()[0])
    counts = model.tally()
    waiting = model.to_render()
    if waiting:
        ready = counts.get("saved", 0)
        words = (f"This makes the audio of {_count(waiting, 'chapter')}"
                 + (f"; the {_count(ready, 'chapter')} already rendered {'is' if ready == 1 else 'are'} kept" if ready else "")
                 + ". It can take hours, and uses the speech models this studio is set up with. You can stop it at any "
                 "time and go on later: finished work is kept.")
    else:
        words = "Every chapter is rendered. This checks them and puts the audiobook together again."
    if model.saved["unlabelled"]:
        words += " " + model.notes()[-1]
    yield Confirm(words, title="Render this book?", yes="Render", no="Not now")
    return Run(lambda: ctl.resume(None), lane="now")
