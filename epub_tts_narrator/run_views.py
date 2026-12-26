"""A render run's tables as words, for every front end (stdlib; WEB_DESIGN.md §1).

The run shell (``run_shell.RunApp``) and the web page's render view draw the same rows. Each cell
is ``(text, tone)``: the words, and a tone the front end colours (the terminal through
``run_shell.TONE_STYLES``, the page through its CSS). ``""`` is no tone.
"""

from __future__ import annotations

from .run_shell_model import CHAPTER_STATES


def format_seconds(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


# A chapter's and a book's state, as tones.
CHAPTER_TONES = {"rendering": "running", "assembling": "busy", "retrying": "warn", "queued": "",
                 "not started": "dim", "not rendered": "dim", "saved": "ok", "changed": "caution",
                 "done": "ok", "failed": "bad", "blocked": "odd", "stopped": "caution"}
BOOK_TONES = {"rendering": "running", "assembling": "busy", "preparing": "busy", "queued": "dim", "done": "ok",
              "failed": "bad", "stopped": "caution", "cancelling": "caution", "refreshing": "caution",
              "cancelled": "dim-caution"}
VERDICT_TONES = {"good": ("good", "good"), "bad": ("bad", "error"), "truncated": ("truncated", "caution"),
                 "redo": ("redo", "redo"), "?": ("?", "")}

# What each pipeline stage is called in the Nodes view.
STAGE_NAMES = {"synthesis": "Generating speech", "synthesis_slot": "Waiting for a speech slot",
               "recognition": "Transcribing (verification)", "review": "Reviewing transcripts",
               "preparation": "Preparing audio", "admission": "Waiting to start",
               "review_coordination": "Review coordination", "model_thread": "Model thread"}

CHAPTER_COLUMNS = ("Book", "Chapter", "Title", "State", "Blocks", "Rejected takes", "Elapsed", "Left", "Now")
BOOK_COLUMNS = ("Done", "Book", "State", "Chapters", "Active", "Blocks", "Failures")
ERROR_COLUMNS = ("Run", "State", "Book", "Chapter", "Kind", "Rejected takes", "Error")
REJECTED_COLUMNS = ("When", "Book", "Chapter", "Block", "Take", "Your verdict", "Why")


def state_label(chapter, *, short=False):
    if chapter["state"] == "done" and chapter["reused"]:
        return "done · earlier run" if short else "done (restored from an earlier run, nothing in it changed)"
    if chapter["state"] == "done" and chapter.get("passages"):
        changed = chapter.get("changed") or 0
        if short:
            return f"done · {changed} changed" if changed else "done · reassembled"
        return (f"done ({changed} of {chapter['passages']} passages sound different)" if changed
                else "done (put together again; no passage sounds different)")
    if chapter["state"] == "saved":
        return "saved earlier" if short else "saved earlier (its checkpoint is checked when it is reached)"
    if chapter["state"] == "changed":
        return "changed since" if short else "changed since it was rendered"
    return chapter["state"]


def completed_members(chapter):
    if not isinstance(chapter, dict):
        return []
    members = chapter.get("completed")
    return members if isinstance(members, list) else []


def members_text(chapter, *, compact=False):
    """A completed summary's members: the spoken opening by its title (it has no place number), the rest by number."""
    numbered = chapter.get("completed_numbered", chapter["completed"])
    titled = chapter.get("completed_titled", [])
    parts = ([] if compact else titled) + ([number_span(numbered, compact=compact)] if numbered else [])
    return ", ".join(parts) or ", ".join(titled)


def number_span(numbers, *, compact=False):
    """A contiguous range or gapped member list, abbreviated in the table."""
    if numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"{numbers[0]}-{numbers[-1]}"
    if compact:
        return f"{numbers[0]}, …, {numbers[-1]}"
    return ", ".join(str(number) for number in numbers)


def active_text(snapshot):
    return "; ".join(
        f"#{task['block']} {(task.get('worker') + ' ') if task.get('worker') else ''}{task['phase']} "
        f"{format_seconds(task.get('elapsed', 0))}" for task in snapshot.get("active", [])) or "idle"


def _brief(words, limit=160):
    """``words`` for one table cell: whole sentences while they fit, never cut inside a path or a word."""
    if len(words) <= limit:
        return words
    end = words.rfind(". ", 0, limit)
    return words[:end + 1] if end > 0 else words[:limit].rsplit(" ", 1)[0] + "…"


def chapter_cells(chapter, *, expand_words="Enter expands"):
    """One Chapters row: book, chapter, title, state, blocks, rejected takes, timing and what it is doing."""
    numbers = chapter.get("completed")
    rejected = chapter["rejected"]
    rejected_cell = (str(rejected), "caution") if rejected else ("", "")
    if numbers is not None:
        return ((str(chapter["book"] or ""), ""), (members_text(chapter, compact=True), ""), ("", ""),
                (f"{len(numbers)} completed chapters", "ok"), ("", ""), rejected_cell, ("", ""), ("", ""),
                (expand_words, "dim"))
    snapshot, blocks, done = chapter["snapshot"], chapter["blocks"], chapter["done"]
    if blocks is not None:
        progress = f"{done}/{blocks}" + (f" ({round(100 * done / max(1, blocks))}%)" if blocks else "")
    else:
        progress = str(done) if done else ""
    if snapshot:
        now = (active_text(snapshot), "")
    elif chapter["error"]:
        now = (_brief(chapter["error"].splitlines()[0]), "error")
    elif chapter["state"] == "changed" and chapter.get("why"):
        now = (chapter["why"], "caution")
    else:
        now = (chapter["text"] or "", "")
    # The spoken opening leads its book without a number: its own (after the ending's) is no place in the book.
    shown = "" if chapter["chapter"] is None or chapter.get("first") else str(chapter["chapter"])
    return ((str(chapter["book"] or ""), ""), (shown, ""), (chapter["title"][:48], ""),
            (state_label(chapter, short=True), CHAPTER_TONES.get(chapter["state"], "")), (progress, ""),
            rejected_cell, (format_seconds(snapshot.get("elapsed", 0)) if snapshot else "", ""),
            (f"~{format_seconds(snapshot['remaining'])}" if snapshot and snapshot.get("remaining") else "", ""), now)


def book_cells(row):
    """One Summary books row (``RunModel.book_rows``)."""
    book, percent, state, ready, total, active, blocks, failed = row
    return (("" if percent is None else f"{percent:3d}%", "bold"), (str(book or "this run"), ""),
            (state, BOOK_TONES.get(state, "")), (f"{ready}/{total}" if total else (str(ready) if ready else ""), ""),
            (str(active) if active else "", ""), (blocks, ""), (str(failed) if failed else "", ""))


def verdict_cell(verdict):
    """A rejected take's verdict in the Rejected table."""
    return VERDICT_TONES.get(verdict, ("not judged", "warn"))


def failure_takes_cell(counts):
    """A failed passage's rejected takes and how many a person has judged, for the Errors table."""
    if counts is None:
        return ("", "")
    rejected, judged = counts
    if not rejected:
        return ("none", "")
    if judged >= rejected:
        return (f"{rejected}, all judged", "ok")
    return (f"{rejected}, {rejected - judged} to judge", "warn")


def error_cell(error, width=160, *, more="Enter: full error"):
    """The error's first line for the Errors table; a longer error says so."""
    if not error:
        return ""
    lines = error.splitlines()
    first = lines[0] if lines else ""
    if len(first) <= width and len(lines) == 1:
        return first
    return first[:width - 1].rstrip() + f"… ({more})"


def failure_cells(model, item, *, width=160, more="Enter: full error"):
    """One Errors row."""
    scope = item["scope"]
    state = item.get("state", "failed") + (f" after retry {item['after_retry']}" if item.get("after_retry") else "")
    return ((str(item["attempt"]), ""), (state, ""), (scope.get("book") or "", ""), (str(scope.get("chapter") or ""), ""),
            (item["record"].get("error_type") or item["kind"], ""), failure_takes_cell(model.failure_takes(item)),
            (error_cell(item["error"], width=width, more=more), ""))


def rejection_key(item):
    return f"{item['request_hash']}:{item['attempt']}"


def rejected_cells(model, item):
    """One Rejected row."""
    scope = item["scope"]
    return ((format_seconds(item["time"] - model.started), ""), (str(scope.get("book") or ""), ""),
            (str(scope.get("chapter") or ""), ""), (f"#{scope['block']}" if scope.get("block") else "", ""),
            (str(item["attempt"]), ""), verdict_cell(model.take_verdict(item)),
            ((", ".join(item["reasons"]) + (f" ({item['detail']})" if item["detail"] else ""))[:160], ""))


def rejected_title(model):
    rejected = len(model.rejections)
    waiting = sum(1 for item in list(model.rejections) if model.take_verdict(item) is None)
    if not rejected:
        return "Rejected"
    return f"Rejected ({rejected}, {waiting} to judge)" if waiting else f"Rejected ({rejected})"


def breakdown_lines(tally, shown, flt, collapsed=0, *, expand_key="E", clear_key="x"):
    """How many chapters are in each state, per book (and for all books when several are shown).

    A list of lines, each a list of ``(text, tone)`` pieces.
    """
    def line(name, total, counts, reused):
        pieces = [(f"{name}: ", "bold"), (f"{total} chapter{'s' if total != 1 else ''}", "")]
        for state in CHAPTER_STATES:
            if counts.get(state):
                pieces.append((" · ", ""))
                label = {"saved": "saved earlier", "changed": "changed since they were rendered"}.get(state, state)
                pieces.append((f"{counts[state]} {label}", CHAPTER_TONES.get(state, "")))
                if state == "done" and reused:
                    pieces.append((f" ({reused} from an earlier run)", "dim"))
        return pieces
    if not tally:
        return [[("No chapters planned yet.", "dim")]]
    lines = []
    if len(tally) > 1:
        counts = {}
        for _, _, book_counts, _ in tally:
            for state, count in book_counts.items():
                counts[state] = counts.get(state, 0) + count
        lines.append(line("All books", sum(item[1] for item in tally), counts, sum(item[3] for item in tally)))
    for book, total, counts, reused in tally:
        lines.append(line(str(book or "this run"), total, counts, reused))
    total = sum(item[1] for item in tally)
    if collapsed:
        lines.append([(f"{collapsed} completed chapter{'s are' if collapsed != 1 else ' is'} collapsed "
                       f"({expand_key} expands)", "dim")])
    if shown != total:
        lines.append([(f"Showing {shown} of {total} ({flt.describe()}; {clear_key} clears)", "dim")])
    return lines


def chapters_title(tally):
    total = sum(item[1] for item in tally)
    done = sum(item[2].get("done", 0) for item in tally)
    saved = sum(item[2].get("saved", 0) for item in tally)
    if saved + sum(item[2].get(state, 0) for item in tally for state in ("changed", "not rendered")) and not done:
        return f"Chapters ({saved}/{total} rendered)"  # no render runs (``run_saved``)
    return f"Chapters ({done}/{total} done)" if total else "Chapters"


def node_views(model, nodes, capacity):
    """The Nodes view: chapter workers, each node's own report and this render's slots, as words."""
    def number(value):
        return "—" if value is None else str(value)

    def speed(value):
        # Audio frames a second (Drama 3 makes ~21.5 per second of audio) and how much faster than real time.
        return "—" if not value else f"{value['fps']:.0f} fps · {value['realtime']:.2f}× real time"
    model.set_nodes(nodes)
    states = model.node_states(nodes)
    live = [(key, scope, snapshot) for key, scope, snapshot, _ in model.visible_rows() if snapshot]
    coordinators = [(str(key), ((f"#{index}", ""), (scope.get("book") or "", ""),
                                (f"{snapshot['chapter']}/{snapshot['total_chapters']}", ""),
                                (f"{snapshot['done']}/{snapshot['blocks']}", ""), (active_text(snapshot), "")))
                    for index, (key, scope, snapshot) in enumerate(live, 1)]
    coordinators += [(f"idle-{index}", ((f"#{index}", ""), ("", ""), ("", ""), ("", ""), ("idle", "dim")))
                     for index in range(len(live) + 1, (capacity or 0) + 1)]
    work = [(name, ((f"{name} ({states[name]})", "caution") if name in states else (name, ""), (number(rows), ""),
                    (number(decoding), ""), (number(prefilling), ""), (number(waiting), ""), (number(requests), ""),
                    (str(sent), ""), (speed(made), "")))
            for name, rows, decoding, prefilling, waiting, requests, sent, made in model.node_work_rows(nodes)]
    if len(work) > 1:
        work.append(("all-nodes", (("all nodes", "bold"), ("", ""), ("", ""), ("", ""), ("", ""), ("", ""), ("", ""),
                                   (speed(model.overall_speed(nodes)), "bold"))))
    slots = []
    for name, role, slot, job in model.node_rows(nodes):
        label = "speech" if role == "speech" else "verify"
        if job is None:
            cells = ((name, ""), (label, ""), (str(slot), ""), ("idle", "dim"), ("", ""), ("", ""), ("", ""))
        else:
            cells = ((name, ""), (label, ""), (str(slot), ""), (str(job.get("book") or ""), ""),
                     (str(job.get("chapter") or ""), ""), (f"#{job['block']}" if job.get("block") else "", ""),
                     (format_seconds(job.get("elapsed", 0)), ""))
        slots.append((f"{name}:{role}:{slot}", cells))
    summary = []
    for name, roles in model.node_summary(nodes).items():
        summary.append((f"{name}: ", "bold"))
        summary.append((" · ".join(f"{'speech' if role == 'speech' else 'verify'} {busy}/{slots_}"
                                   for role, (busy, slots_) in sorted(roles.items(), key=lambda item: item[0] != "speech")),
                        ""))
        if name in states:
            summary.append((f" ({states[name]})", "caution"))
        summary.append(("    ", ""))
    title = (f"Chapter workers: {len(live)} of {capacity} busy" if capacity else f"Chapter workers: {len(live)} busy")
    return {"coordinators_title": title + " — each runs one chapter, sending its blocks to any free node",
            "coordinators": coordinators, "work": work, "slots": slots, "summary": summary,
            "slots_title": ("This render's requests on each node: speech (TTS) and verify (transcription) slots and "
                            "the block each is working on, timed from when it was sent (so it includes waiting on "
                            "the node)" if slots else "Render nodes: none reported (no worker pool; speech and "
                            "verification run in this process)")}


def stage_rows(sched):
    stages = (sched or {}).get("stages") or {}
    return [(name, ((STAGE_NAMES.get(name, name), ""), (str(gauges.get("active_now", 0)), ""),
                    (str(gauges.get("queued_now", 0)), "")))
            for name, gauges in sorted(stages.items()) if name in STAGE_NAMES]
