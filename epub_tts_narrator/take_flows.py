"""A passage's takes as every screen shows them, and what a person does with one (stdlib).

``take_view`` words one ``TakeReview.takes()`` row (the run shell's and review-ui's takes dialog,
and the web page's takes panel draw these words); ``mark`` and ``use`` are the flows
(``ui_flows``) behind a take's good/bad/truncated marks and "use this take".
"""

from __future__ import annotations

from .ui_flows import Choice, Done, Refused, Run

# A person's verdict on a take, in words (the terminal colours them: ``run_shell_screens.VERDICT_CELLS``).
VERDICT_WORDS = {"good": "good", "bad": "bad", "truncated": "truncated", "redo": "set aside"}

# The takes table's columns, as every takes screen heads them (the cells: ``take_view``).
COLUMNS = ("Take", "Used", "Verification", "Length", "Why it failed", "Your verdict", "Usable")

# What a person may do with a take: (flow, verdict, label, key), as the takes dialog binds them.
ACTIONS = (("use", None, "Use this take", "u"), ("mark", "good", "Good", "g"), ("mark", "bad", "Bad", "b"),
           ("mark", "truncated", "Truncated", "t"), ("mark", None, "Clear the mark", "c"))

MARK_HELP = ("g marks it good (wrongly rejected) · b marks it bad (a take in use renders again) · t marks it truncated "
             "(right but cut short: the rest is generated after it) · c clears the mark")


def seconds(value):
    return "" if value is None else f"{value:.1f}s"


def differences(row) -> list[str]:
    """Why a rejected take differs from its passage, one line each (empty for a passed take)."""
    from .renderer.take_review import word_differences
    lines = []
    if row.get("tone") and not row["passed"]:
        # Rejected before recognition: there is no transcript to compare.
        lines.append(f"Rejected for {row['tone']} over the voice.")
    if row.get("transcript") and not row["passed"]:
        if row.get("stopped") == "silence":
            lines.append("The take went silent and stopped before the end.")
        if row.get("misread"):
            lines.append(f"Differs: {row['misread']} (not the pronunciation you chose)")
        lines += ["Differs: " + line for line in word_differences(row["expected_text"], row["transcript"])]
    return lines


def take_view(row) -> dict:
    """One take as words: the takes table's cells, what was heard and how it differs."""
    return {
        "attempt": row["attempt"],
        "used": bool(row["accepted"]),
        "verification": ("passed" if row["passed"] else "rejected")
                        + (f" · finished take {row['finished_from']}" if row.get("finished_from") else ""),
        "length": seconds(row["duration_seconds"]),
        "why": ", ".join(row["reasons"]) or "—",
        "verdict": row.get("verdict"),
        "verdict_label": VERDICT_WORDS.get(row.get("verdict"), ""),
        "usable": "yes" if row["eligible"] else f"no: {row['ineligible_reason']}",
        "eligible": bool(row["eligible"]),
        "learnable": bool(row.get("learnable")),
        "heard": row.get("transcript") or "",
        "differs": differences(row),
    }


def takes_view(rows) -> dict:
    expected = next((row["expected_text"] for row in rows if row["expected_text"]), "")
    return {"expected": expected, "columns": list(COLUMNS), "rows": [take_view(row) for row in rows],
            "actions": [{"flow": flow, "verdict": verdict, "label": label, "key": key}
                        for flow, verdict, label, key in ACTIONS]}


def mark(review, row, verdict, *, name, retired=None):
    """Mark a take good, bad or truncated (or clear its mark); a good take may teach the recognizer.

    ``retired()`` is called (on the worker) when the mark retires the take in use, and its words follow.
    The work returns ``{"ok", "message", "outcome"}``.
    """
    learn = False
    if verdict == "good" and row.get("learnable"):
        choice = yield Choice(f"{name} sounds right. Teach the recognizer how it heard these words too?",
                              [("learn", "Mark it good and teach the recognizer"), ("good", "Only mark it good")],
                              filterable=False)
        learn = choice == "learn"

    def work():
        try:
            outcome = review.mark(row["attempt"], verdict, learn=learn)
        except (ValueError, OSError) as error:
            return {"ok": False, "message": f"Could not save the mark: {error}", "outcome": None}
        learned = "; ".join(f"{expected} → {heard}" for expected, heard in outcome.get("learned") or [])
        message = f"{name}: " + (f"marked {verdict}" if verdict else "mark cleared") + (
            f"; learned {learned}" if learned else "")
        if outcome.get("retired"):
            follow = retired() if callable(retired) else None
            message += "; it is no longer used. " + (follow or "The next render makes a new take of it.")
        return {"ok": True, "message": message, "outcome": outcome}
    return Run(work, lane="takes-mark")


def use(row):
    """Choose a take to use for its passage; ends with ``Done(value={"attempt", "learn"})``."""
    if not row["eligible"]:
        return Refused(f"Take {row['attempt']} cannot be used: {row['ineligible_reason']}")
    if row["accepted"]:
        return Refused(f"Take {row['attempt']} is already the one used.")
    choices = []
    if row["learnable"]:
        choices.append(("learn", "Use it, and teach the recognizer how it heard these words"))
    choices.append(("use", "Use it" + ("" if row["learnable"] or row["passed"] else
                                      " (its differences are not ones the recognizer can learn)")))
    value = yield Choice(f"Use take {row['attempt']} for this passage? Its chapter is rebuilt from its verified clips "
                         "with it.", choices, filterable=False)
    return Done(value={"attempt": row["attempt"], "learn": value == "learn"})
