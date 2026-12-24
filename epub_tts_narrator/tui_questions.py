"""The full-screen terminal's screen for each question kind (``question_channel``).

Imported only once a full-screen UI is open (Textual).
"""

from __future__ import annotations


def _speaker(question):
    from .speaker_tui import SpeakerScreen
    return SpeakerScreen(question.view)


def _rerun(name):
    def make(question):
        from . import rerun_review_tui
        return getattr(rerun_review_tui, name)(question.view)
    return make


def _findings(question):
    from .attribution_review_tui import FindingsScreen
    return FindingsScreen(question.live, book=question.view.get("book", ""))


def _choice(question):
    from .tui_widgets import ChoiceScreen
    view = question.view
    rows = view["options"]
    return ChoiceScreen(view["title"], [(index, row["label"] + (f"  ({row['detail']})" if row["disabled"] else ""))
                                        for index, row in enumerate(rows)],
                        help_text=view.get("help", "") + " · Enter chooses · Escape cancels",
                        filter_text=view.get("filter", ""),
                        disabled=[index for index, row in enumerate(rows) if row["disabled"]])


def _prompt(question):
    from .tui_widgets import PromptScreen
    return PromptScreen(question.view["context"], question.view["question"])


SCREENS = {"speaker": _speaker, "merge": _rerun("MergeScreen"), "gender": _rerun("GenderScreen"),
           "narrator": _rerun("NarratorScreen"), "joint": _rerun("JointLineScreen"),
           "split": _rerun("SplitScreen"), "findings": _findings, "choice": _choice, "prompt": _prompt}


def screen_for(question):
    """The screen that asks ``question`` (a ``question_channel.Question``)."""
    return SCREENS[question.kind](question)
