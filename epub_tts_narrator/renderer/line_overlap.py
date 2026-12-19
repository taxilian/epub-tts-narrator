"""Lines said over the line before them, mixed while a chapter is put together.

A chapter plan's ``line_overlaps`` (segment id -> ``together`` or
``interrupt``, from the analysis's ``segments[].overlap``; ``bundle.make_plan``)
marks the clip that starts such a line, and the clip before it, as one run
(``overlap_join``: ``run``, ``index``, ``count``, ``overlap``, optional
``max_frames``), which ``assembly.compose_chapter`` mixes the way it mixes a
crowd's split pieces: the later line starts before the earlier one ends, with
no pause between them, and both are summed.

* ``together``: the later line starts with the earlier one (its last take).
* ``interrupt``: it starts half a second at most before the earlier one ends,
  and never more than half of it, so the earlier line's last words are heard
  under the cut-in.

Only the takes are mixed; nothing is synthesized again, and the marks are part
of the chapter's identity only where a line overlaps, so other chapters keep
theirs. A line that cannot overlap here (the clip before it is not another
spoken line, or either is a crowd's piece) is joined as usual, and the
chapter's log says so.
"""

from __future__ import annotations

from copy import deepcopy

MODES = ("together", "interrupt")
INTERRUPT_SECONDS = 0.5
INTERRUPT_FRACTION = 0.5


def validate(value):
    """A chapter's ``line_overlaps`` as the composer receives it (also from a remote client)."""
    if value is None:
        return {}
    if (not isinstance(value, dict) or any(not isinstance(key, str) or not key for key in value)
            or any(mode not in MODES for mode in value.values())):
        raise ValueError("Invalid chapter line overlaps")
    return value


def _first_turn(clip):
    turns = clip.get("paragraph_turns")
    return turns[0] if isinstance(turns, list) and turns else clip


def _last_turn(clip):
    turns = clip.get("paragraph_turns")
    return turns[-1] if isinstance(turns, list) and turns else clip


def joins(clips, overlaps, sample_rate):
    """``(clips, problems)``: ``clips`` with ``overlap_join`` on each run of lines said over each other.

    ``problems`` counts, by reason, the overlaps that could not be applied.
    """
    if not overlaps:
        return list(clips), {}
    marked, problems, runs = [deepcopy(clip) for clip in clips], {}, []
    for index, clip in enumerate(marked):
        first = _first_turn(clip)
        segment = first.get("segment") or {}
        mode = overlaps.get(segment.get("id"))
        if mode is None or first.get("spoken_start") != 0:
            continue
        previous = marked[index - 1] if index else None
        last = _last_turn(previous) if previous is not None else {}
        problem = None
        if previous is None or previous.get("wav_path") is None or clip.get("wav_path") is None:
            problem = "nothing is heard just before the line"
        elif (last.get("segment") or {}).get("kind") != "dialogue" or (last.get("segment") or {}).get("id") == segment.get("id"):
            problem = "the passage just before it is not another spoken line"
        elif clip.get("ensemble") or previous.get("ensemble"):
            problem = "a crowd's line is already heard in pieces"
        elif mode == "together" and len(previous.get("paragraph_turns") or ()) > 1:
            problem = "the line before it is read in one take with other lines"
        if problem is not None:
            problems[problem] = problems.get(problem, 0) + 1
            continue
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index - 1, index])
        marked[index]["_overlap_mode"] = mode
    for run in runs:
        name = f"overlap-{run[0]}"
        for position, index in enumerate(run):
            clip = marked[index]
            mode = clip.pop("_overlap_mode", None)
            join = {"run": name, "index": position, "count": len(run),
                    "overlap": 0.0 if position == 0 else 1.0 if mode == "together" else INTERRUPT_FRACTION}
            if mode == "interrupt":
                join["max_frames"] = round(INTERRUPT_SECONDS * sample_rate)
            clip["overlap_join"] = join
    for clip in marked:
        clip.pop("_overlap_mode", None)
    return marked, problems
