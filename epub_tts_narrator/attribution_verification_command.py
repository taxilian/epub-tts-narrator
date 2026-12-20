"""Fresh, explicitly resumable attribution audits with post-audit decisions."""

from __future__ import annotations

from contextlib import ExitStack
import sys
from typing import Literal, TypeAlias, assert_never

from .analysis_directory import _completed_directory
from .analysis_progress import analysis_cache_directory
from .analysis_revision import publish as publish_revision, read_for_revision, related_directories, reserve_revision_scope
from .command_support import ask as ask_choice, chapter_ids as selected_chapters, model_options, run_cache, write_mode
from .attribution_manual_review import edit_findings, print_finding
from .attribution_review import audit_attribution
from .attribution_verification import chapter_block_ids, findings, risk_blocks, sample_blocks
from .pipeline import CachedRequests


VerificationAction: TypeAlias = Literal["apply", "edit", "leave"]


def check_splits(directory, config, client_factory, progress, *, chapter_ids=None, fix, ask):
    """Find paragraphs whose saved split contradicts their quotation marks; read them again when ``fix``.

    Runs before the speaker audit, so the audit sees the corrected split. A
    terminal asks first unless ``ask`` is false (``--apply``/``--interactive``);
    a report-only run lists them and changes nothing.
    """
    from .book_update import misread_splits, reread_misread_splits
    document, misread = misread_splits(directory, chapter_ids=chapter_ids)
    if not misread:
        print("Speech splits: every paragraph's speech and narration match its quotation marks.")
        return 0
    numbers = {chapter["id"]: number for number, chapter in enumerate(document["source"]["chapters"], 1)}
    chapters = {block["id"]: block["chapter_id"] for block in document["source"]["blocks"]}
    print(f"Speech splits: {len(misread)} paragraph(s) are split differently from their quotation marks.")
    for block_id, reason in misread.items():
        print(f"  chapter {numbers[chapters[block_id]]}, {block_id}: {reason}")
    if not fix:
        print("Report only: these paragraphs are unchanged. Rerun with --apply, or run `analyze BOOK`, "
              "to read them again.")
        return 0
    if ask:
        again = ask_choice("[R] read them again now / [L] leave them unchanged: ", {"r": True, "l": False, "q": False},
                           ended=None, ended_message="Input ended; leaving their splits unchanged.")
        if again is None:
            return 0
        if not again:
            print("Leaving their splits unchanged.")
            return 0
    from .cli import _speaker_judge
    return reread_misread_splits(directory, config, client_factory=client_factory,
                                 speaker_judge=_speaker_judge(config, client_factory), progress=progress,
                                 document=document, misread=misread)


def run_attribution_verification(args, config, client_factory, progress):
    """Run one audit; parsed CLI input, configuration, and I/O factories stay at the boundary."""
    settings = config["analysis"]
    instructions = model_options(args, config)
    directory = args.directory.resolve()
    # The parts of the instructions a person keeps become series notes; the speaker notes in effect reach the
    # scanner and jurors with the rest.
    from .notes_from_instructions import settle
    from .series_notes import step_notes
    run_notes = settle(directory, instructions, config, client_factory, progress,
                       save=getattr(args, "save_notes", None))
    instructions = step_notes(directory, "verify-attribution", run=run_notes)
    write_capable = write_mode(args)
    chapter_ids = selected_chapters(args, _completed_directory(directory)[0])
    check_splits(directory, config, client_factory, progress, chapter_ids=chapter_ids,
                 fix=write_capable, ask=not (args.apply or args.interactive))
    # Read after the split check, which may have saved; every save of this run is bound to this receipt.
    document, _, receipt = read_for_revision(directory)
    risk = risk_blocks(document)
    if not risk:
        print("No context-basis or flagged dialogue lines to verify.")
        print("No changes applied.")
        return 0
    selected = risk
    if chapter_ids is not None:
        scoped = chapter_block_ids(document, chapter_ids)
        in_chapters = {block_id for block_ids in scoped.values() for block_id in block_ids}
        selected = [block_id for block_id in risk if block_id in in_chapters]
        print(f"Chapter selection: {sum(len(block_ids) for block_ids in scoped.values())} block(s); "
              f"{len(selected)} risk-set block(s).")
        if not selected:
            print("No risk-set lines in the selected chapter(s).")
            print("No changes applied.")
            return 0
    elif args.sample is not None:
        selected = sample_blocks(risk, args.sample)
    block_chapters = {block["id"]: block["chapter_id"] for block in document["source"]["blocks"]}
    covered = list(dict.fromkeys(block_chapters[block_id] for block_id in selected))
    strategy = document["provenance"].get("strategy", "consensus")
    print(f"Verification selection: strategy={strategy}; {len(selected)}/{len(document['source']['blocks'])} "
          f"blocks across {len(covered)} chapter(s); instructions={'yes' if instructions else 'no'}.")
    # A write-capable invocation secures the whole publication scope before any
    # model work: stale revision locks fail here, and later renders refuse
    # themselves through the .analysis-update.lock handshake, so Accept/Edit can
    # never hit a late lock. Live renderers are never a blocker for an
    # attribution save; the running render keeps its loaded snapshot.
    with ExitStack() as stack:
        # Its own stack: a save that adds characters releases it first, because a
        # speaker-decisions publication takes its own locks.
        reservation = ExitStack()
        stack.callback(reservation.close)
        if write_capable:
            reserved = reservation.enter_context(reserve_revision_scope([directory]))
            print(f"Publication ownership reserved before verification: {len(reserved)} book(s) in the "
                  f"update chain are locked against concurrent analysis revisions.", file=sys.stderr)
        else:
            reserved = {}
            print("Report-only invocation: no publication ownership is taken and no changes can be applied.",
                  file=sys.stderr)
        cache_root = analysis_cache_directory(directory, settings["cache_dir"]) / "attribution-verification"
        run_id, model_cache = run_cache(cache_root, args.resume, "verification")
        if args.resume is None:
            print("No earlier verification run is reused.", file=sys.stderr)
        else:
            print("Only compatible completed, validated responses from this explicitly selected run are reused.",
                  file=sys.stderr)
        print(f"Verification request cache: {model_cache}", file=sys.stderr)

        client = client_factory(config["provider"])
        print(f"Verifying attribution with {client.model} at {client.base_url}; selected book passages will be sent to this endpoint.",
              file=sys.stderr)
        requests = CachedRequests(client, model_cache, repair_attempts=settings["repair_attempts"],
                                  max_request_chars=settings["max_request_chars"], progress=progress)
        audited = audit_attribution(document, requests, workers=args.workers, review_notes=instructions,
                                    target_block_ids=selected, progress=print)
        found = findings(document, audited)

        def publish(candidate, speaker_input=None):
            directories = related_directories([directory])
            if speaker_input is not None:
                # New characters: an append-only cast revision checked against its decision receipt.
                reservation.close()
                options = {"scope": "speaker-decisions", "speaker_decision_inputs": {directory: speaker_input}}
            else:
                options = {"scope": "attribution", "reserved_update_locks": reserved or None}
            publish_revision({directory: candidate}, receipt=receipt, progress=print, directories=directories,
                             label="attribution publication", busy_resume=True,
                             resume=("The completed audit remains cached; republish the same findings without new "
                                     f"verification calls by rerunning this command with --resume {run_id}."),
                             **options)

        def outcome(mode, applied):
            left = len(found) - applied
            if applied:
                print(f"{mode}: {applied} applied / {left} left unchanged.")
            else:
                print(f"{mode}: No changes applied; {left} finding(s) left unchanged.")

        for index, finding in enumerate(found, 1):
            print_finding(finding, index)
        print(f"{len(found)} attribution finding(s).")
        if not found:
            print("No attribution corrections or new review flags. No changes applied.")
            return 0

        from .tui_support import active_screen_host
        show = active_screen_host() if not args.apply else None
        if show is not None:
            # On screen: decide every finding beside its story, then save once.
            from .attribution_manual_review import FindingReview
            from .analysis_revision import save_blocked
            review = FindingReview(document, audited, found, blocked=lambda: save_blocked(
                [directory], "speaker-decisions", action="adding a character"))

            def screen():
                from .attribution_review_tui import FindingsScreen
                return FindingsScreen(review, book=directory.name)
            if show(screen) != "save":
                outcome("Leave unchanged", 0)
                return 0
            candidate, speaker_input, proposals, manual = review.finish()
            if proposals + manual:
                publish(candidate, speaker_input)
            outcome("Review", proposals + manual)
            print(f"  {proposals} accepted proposal(s); {manual} manual edit(s)"
                  + (f", {len(review.new_names())} new character(s)." if speaker_input is not None else "."))
            return 0

        action: VerificationAction
        if args.interactive:
            action = "edit"
        elif args.apply:
            action = "apply"
        elif not (sys.stdin.isatty() and sys.stdout.isatty()):
            outcome("Report only", 0)
            return 0
        else:
            actions: dict[str, VerificationAction] = {"a": "apply", "e": "edit", "l": "leave", "q": "leave"}
            action = ask_choice("[A] accept all / [E] edit-review individual corrections / [L] leave unchanged (quit): ",
                         actions, ended="leave", ended_message="Input ended; leaving every finding unchanged.")

        match action:
            case "leave":
                outcome("Leave unchanged", 0)
                return 0
            case "apply":
                print(f"Applying all {len(found)} finding(s).")
                publish(audited)
                outcome("Accept all", len(found))
                return 0
            case "edit":
                pass
            case unreachable:
                assert_never(unreachable)

        revised, proposals, manual = edit_findings(document, audited, found)
        applied = proposals + manual
        if applied:
            publish(revised)
        outcome("Edit-review", applied)
        print(f"  {proposals} accepted proposal(s); {manual} manual edit(s).")
        return 0
