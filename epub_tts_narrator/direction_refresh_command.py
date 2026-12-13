"""`refresh-directions`: re-direct a published book's lines, keeping its speakers."""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
from pathlib import Path
import sys

from .analysis_progress import analysis_cache_directory
from .analysis_revision import publish, read_for_revision, related_directories, reserve_revision_scope
from .attribution_verification import chapter_block_ids
from .command_support import ask, chapter_ids as selected_chapters, model_options, run_cache, write_mode
from .contracts import SPOKEN_KINDS
from .direction_refresh import refresh_directions
from .pipeline import CachedRequests


EXAMPLES = 8


def _ask_apply():
    return ask("[A] apply the new directions / [L] leave the book unchanged: ", {"a": True, "l": False, "q": False},
               ended=False, ended_message="Input ended; leaving the book unchanged.")


def run_direction_refresh(args, config, client_factory, progress):
    """Refresh directions; parsed CLI input, configuration and I/O factories stay at the boundary."""
    settings = config["analysis"]
    instructions = model_options(args, config)
    directory = args.directory.resolve()
    # The parts of the instructions a person keeps become series notes; the delivery notes in effect reach
    # the director with the rest.
    from .notes_from_instructions import settle
    from .series_notes import step_notes
    run_notes = settle(directory, instructions, config, client_factory, progress,
                       save=getattr(args, "save_notes", None))
    instructions = step_notes(directory, "refresh-directions", run=run_notes)
    document, _, receipt = read_for_revision(directory)
    chapter_ids = selected_chapters(args, document)
    block_ids = (None if chapter_ids is None else
                 [block_id for ids in chapter_block_ids(document, chapter_ids).values() for block_id in ids])
    chapters = len(chapter_ids) if chapter_ids is not None else len(document["source"]["chapters"])
    print(f"Direction refresh: strategy={document['provenance'].get('strategy', 'consensus')}; {chapters} "
          f"chapter(s); notes={'yes' if instructions else 'no'}. Speakers, cast and voices stay as they are.")
    write_capable = write_mode(args)
    with ExitStack() as stack:
        if write_capable:
            reserved = stack.enter_context(reserve_revision_scope([directory]))
            print(f"Publication ownership reserved before the refresh: {len(reserved)} book(s) in the update chain "
                  f"are locked against concurrent analysis revisions.", file=sys.stderr)
        else:
            reserved = {}
            print("Report-only invocation: no publication ownership is taken and the book is not changed.",
                  file=sys.stderr)
        # Every run asks afresh: directions are a performance choice worth
        # retrying. A run keeps its own responses only so an interrupted run
        # can be finished with an explicit --resume RUN_ID.
        cache_root = analysis_cache_directory(directory, settings["cache_dir"]) / "direction-refresh"
        run_id, cache = run_cache(cache_root, args.resume, "direction")
        client = client_factory(config["provider"])
        print(f"Directing lines with {client.model} at {client.base_url}; selected book passages will be sent to "
              f"this endpoint.", file=sys.stderr)
        requests = CachedRequests(client, cache, repair_attempts=settings["repair_attempts"],
                                  max_request_chars=settings["max_request_chars"], progress=progress)
        revised, report = refresh_directions(document, requests, block_ids=block_ids, notes=instructions,
                                             workers=args.workers, progress=progress)
        print(f"{report['directed']}/{report['lines']} spoken line(s) directed; {report['changes']} mid-line "
              f"change(s); {report['narration_reads']} narration direction(s); {report['italic_emphasis']} "
              f"italic emphasis; {report['notes_attached']} other in-line note(s) proposed, "
              f"{report['review'].get('kept', 0)} kept by review.")
        if report["kept_pronunciation_rows"]:
            print(f"{report['kept_pronunciation_rows']} line(s) with pronunciation controls kept them and took "
                  f"no new in-line notes.")
        old = {segment["id"]: segment["delivery"]["direction"] for segment in document["segments"]}
        shown = 0
        for segment in revised["segments"]:
            if shown >= EXAMPLES or segment["kind"] not in SPOKEN_KINDS:
                continue
            if old.get(segment["id"]) != segment["delivery"]["direction"]:
                print(f"  {segment['id']}: {old.get(segment['id']) or '(none)'} -> "
                      f"{segment['delivery']['direction'] or '(none)'}")
                shown += 1
        print(f"{report['changed_segments']} segment(s) would change.")
        if not report["changed_segments"]:
            print("No changes applied.")
            return 0
        if not args.apply:
            if not write_capable:
                print("Report only: no changes applied. Run it in a terminal to be asked, or pass --apply.")
                return 0
            if not _ask_apply():
                print("No changes applied.")
                return 0
        _publish(directory, revised, report, client, chapter_ids, receipt, reserved,
                 f"rerunning with --resume {run_id}", busy_resume=True)
        return 0


def _publish(directory, revised, report, client, chapter_ids, receipt, reserved, retry, *, busy_resume=False):
    """Save the new directions; a book in use stays ``BookBusy`` (``analyze`` offers to wait, retry or skip)."""
    revised["provenance"].setdefault("direction_refreshes", []).append(
        {**report, "provider": client.identity, "chapters": chapter_ids})
    publish({directory: revised}, "attribution", receipt, progress=print, label="direction publication",
            resume=f"This run's responses remain; publish them without new requests by {retry}.",
            busy_resume=busy_resume, directories=related_directories([directory]),
            reserved_update_locks=reserved or None)
    print(f"Applied: {report['changed_segments']} segment(s) changed. Their audio renders again on the next "
          f"render of this book.")


def refresh_outdated_directions(directory, config, client_factory, progress, *, notes=None):
    """``analyze BOOK``: refresh the whole book's directions when an older version of the rules made them.

    Returns True when it published new directions. Directions a person typed
    are kept. The run ID comes from the saved book and the direction rules,
    so rerunning ``analyze`` after an interruption replays this run's
    responses instead of asking again; it is also accepted by
    ``refresh-directions --resume``.
    """
    from .direction_policy import VERSION, consensus_only, outdated
    directory = Path(directory).resolve()
    document, _, receipt = read_for_revision(directory)
    original_manifest_hash = receipt[str(directory)]
    if not outdated(document):
        if consensus_only(document):
            print("Line directions come from the consensus analysis; run refresh-directions on this book to "
                  "direct its lines with the narrator's rules (reading the narration's cues for each line).")
        return False
    settings = config["analysis"]
    if not config["provider"]["model"]:
        raise ValueError("This book's line directions were made with older rules and are refreshed by analyze; "
                         "set provider.model in epub-tts-narrator.toml, or select a TOML file with --config")
    print("This book's line directions were made with older direction rules; directing every line again "
          "(speakers, cast and voices stay as they are; directions a person typed are kept).")
    with ExitStack() as stack:
        reserved = stack.enter_context(reserve_revision_scope([directory]))
        run_id = hashlib.sha256(f"analyze-directions:{VERSION}:{original_manifest_hash}".encode()).hexdigest()[:32]
        cache = analysis_cache_directory(directory, settings["cache_dir"]) / "direction-refresh" / run_id
        cache.mkdir(parents=True, exist_ok=True)
        print(f"Direction run: {run_id}", file=sys.stderr)
        client = client_factory(config["provider"])
        print(f"Directing lines with {client.model} at {client.base_url}; book passages will be sent to "
              f"this endpoint.", file=sys.stderr)
        requests = CachedRequests(client, cache, repair_attempts=settings["repair_attempts"],
                                  max_request_chars=settings["max_request_chars"], progress=progress)
        revised, report = refresh_directions(document, requests, workers=min(5, settings["attribution_workers"]),
                                             notes=notes or "", progress=progress)
        print(f"{report['directed']}/{report['lines']} spoken line(s) directed; {report['changes']} mid-line "
              f"change(s); {report['narration_reads']} narration direction(s); {report['kept_typed_directions']} "
              f"typed direction(s) kept.")
        # Even with nothing changed, the record says these directions now follow the current rules.
        _publish(directory, revised, report, client, None, receipt, reserved, "rerunning analyze")
    return True
