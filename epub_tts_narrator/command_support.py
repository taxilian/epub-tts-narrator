"""What the commands that read a saved book with a model and may change it share (``verify-attribution``,
``refresh-directions``): their option checks, chapter selection, whether they may save, their run caches and
their line prompts. Saving itself goes through ``analysis_revision.publish``.
"""

from __future__ import annotations

import re
import sys
import uuid

RUN_ID = re.compile(r"[0-9a-f]{32}")


def is_run_id(value):
    """True for a run ID these commands print (32 lowercase hex digits), so it is safe as a folder name."""
    return isinstance(value, str) and RUN_ID.fullmatch(value) is not None


def model_options(args, config):
    """Check the model, ``--workers`` and ``--instructions``; the instructions given (``""`` for none)."""
    if not config["provider"]["model"]:
        raise ValueError("Set provider.model in epub-tts-narrator.toml, or select a TOML file with --config")
    if type(args.workers) is not int or not 1 <= args.workers <= 5:
        raise ValueError("workers must be an integer from 1 to 5")
    instructions = args.instructions or ""
    if args.instructions is not None and not 1 <= len(instructions) <= 2000:
        raise ValueError("--instructions must contain from 1 to 2000 characters")
    return instructions


def chapter_ids(args, document):
    """The source chapter IDs ``--chapter``/``--chapters`` (1-based numbers) select, or None for the whole book."""
    if getattr(args, "chapter", None) is None and getattr(args, "chapters", None) is None:
        return None
    try:
        numbers = ([args.chapter] if args.chapter is not None else
                   [int(part.strip()) for part in args.chapters.split(",")])
    except ValueError:
        raise ValueError("--chapters must be a comma-separated list of positive chapter numbers") from None
    if not numbers or any(type(number) is not int or number < 1 for number in numbers):
        raise ValueError("--chapter/--chapters must contain positive chapter numbers")
    chapters = document["source"]["chapters"]
    unknown = [number for number in numbers if number > len(chapters)]
    if unknown:
        raise ValueError("Unknown chapter number(s): " + ", ".join(str(number) for number in unknown))
    return [chapters[number - 1]["id"] for number in dict.fromkeys(numbers)]


def write_mode(args):
    """Whether this run may save: ``--apply``/``--interactive``, or a terminal to ask (``busy_retry.interactive``)."""
    from .busy_retry import interactive
    return bool(getattr(args, "interactive", False) or getattr(args, "apply", False) or interactive())


_current_run = [None]   # (kind, run ID) of this command's run, for its closing resume hint


def forget_run():
    """A new command starts: no run of its own yet."""
    _current_run[0] = None


def resume_hint():
    """How to finish this command's run when it stopped, or None when it has no run ID of its own.

    A plain rerun starts a fresh run with a fresh cache, so a stopped run is
    finished only with its ``--resume RUN_ID``.
    """
    if _current_run[0] is None:
        return None
    kind, run_id = _current_run[0]
    return (f"Completed, validated responses of {kind} run {run_id} remain cached. To continue it, rerun this "
            f"command with --resume {run_id} (without --resume a fresh run starts and asks everything again).")


def run_cache(root, resume, kind):
    """``(run_id, cache)``: a fresh run's own request cache under ``root``, or with ``resume`` an earlier run's.

    Every run asks afresh; a run keeps its responses only so an interrupted run can be finished with an
    explicit ``--resume RUN_ID``. ``kind`` names the run in messages ("verification").
    """
    if resume is None:
        run_id = uuid.uuid4().hex
        cache = root / run_id
        cache.mkdir(parents=True, exist_ok=False)
        print(f"Fresh {kind} run: {run_id}", file=sys.stderr)
        print(f"To finish this run after an interruption, use --resume {run_id}.", file=sys.stderr)
        _current_run[0] = (kind, run_id)
        return run_id, cache
    if not is_run_id(resume):
        raise ValueError(f"--resume must be a {kind} run ID printed by an earlier invocation")
    cache = root / resume
    if not cache.is_dir():
        raise ValueError(f"Unknown {kind} run ID for this book: {resume}")
    print(f"Resuming {kind} run: {resume}", file=sys.stderr)
    _current_run[0] = (kind, resume)
    return resume, cache


def ask(prompt, answers, *, ended, ended_message):
    """The value ``answers`` (``{typed: value}``) gives what a person types at ``prompt``, asked again until one fits.

    End of input gives ``ended``, after ``ended_message``."""
    choices = list(dict.fromkeys(key.upper() for key in answers if len(key) == 1 and key != "q"))
    while True:
        print(prompt, end="", flush=True)
        try:
            answer = sys.stdin.readline()
        except (EOFError, KeyboardInterrupt, OSError):
            answer = ""
        if answer == "":
            print(f"\n{ended_message}")
            return ended
        answer = answer.strip().casefold()
        if answer in answers:
            return answers[answer]
        print("Please enter " + (", ".join(choices[:-1]) + ", or " + choices[-1] if len(choices) > 2
                                 else " or ".join(choices)) + ".")
