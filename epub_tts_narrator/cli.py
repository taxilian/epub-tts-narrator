"""Command-line boundary: extraction, analysis, corrections, and TTS handoff."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import threading

from . import __version__, chapter_range
from .chapter_partitions import script_partitions
from .config import load_config, resolve_config_path
from .contracts import manifest_provenance, readiness, review_items, validate_document
from .epub import extract_epub
from .source_epub import SOURCE_EPUB_HINT, copy_source_epub_hint, remember_source_epub
from .pipeline import (CachedRequests, analyze, apply_edits, check_cast, fingerprint,
                       seed_cast, write_json)
from .attribution_review import audit_attribution
from .speaker_decisions import prompt_speaker_decisions
from .provider import (OpenAICompatibleClient, ProviderError, UNATTENDED_CONNECTION_WAIT_SECONDS,
                       allow_connection_waits, set_default_stream_observer, stop_connection_waits)
from .stream_progress import StreamConsole
from .series import link_analysis, load_registry, save_registry
from .analysis_directory import (
    default_output, validate_output, continuation_registry, fresh_registry,
    publish_directory, continuation_directories,
)
from .analysis_progress import (
    STAGES, analysis_cache_directory, analysis_options_fingerprint, create_pending,
    equivalent_options_fingerprints,
    is_pending_directory, is_unfinished_directory, pending_identity, resume_document,
)


def read_json(path):
    def reject_constant(value):
        raise ValueError("Non-finite numbers are not valid JSON")
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_constant)


def _speaker_completion_status(document):
    """Advisory notes need no approval; missing performers need a real choice."""
    from .speaker_completion import unassigned_segments
    remaining = len(unassigned_segments(document))
    if remaining:
        print(f"Speaker selection incomplete: {remaining} spoken passage(s) still need a voice. "
              "The book and completed decisions are saved. Audio generation cannot use these "
              "passages until their speakers are selected. Exiting with status 2.", file=sys.stderr)
        return 2
    print("All spoken passages have assigned voices. No review step is required.")
    return 0


def _speaker_judge(config, client_factory=None):
    """The analysis model, which reads each unsettled passage's scene for the speaker screen's suggestions
    (``speaker_suggestions``); None without a configured ``[provider]``. ``client_factory`` makes the
    client from the provider settings (``main``'s ``provider_client``); constructing this sends nothing."""
    settings = config.get("provider") or {}
    if not settings.get("model"):
        return None
    return _LazyModel(settings, client_factory or (lambda options: OpenAICompatibleClient(**options)))


class _LazyModel:
    """The analysis client, made at its first request: a book with nothing to ask makes none."""

    def __init__(self, settings, factory):
        self._settings, self._factory, self._client = dict(settings), factory, None

    def complete(self, system, payload):
        if self._client is None:
            self._client = self._factory(self._settings)
        return self._client.complete(system, payload)


def _run_directory_command(args):
    """Dispatch completed-book commands that need no shared pipeline state."""
    if args.command == "review-ui":
        from .tui_support import wants_tui
        config = load_config(args.config)
        player_command = config.get("casting", {}).get("player", ["/usr/bin/afplay"])
        if wants_tui(args):
            from .review_tui_app import run_review_tui
            run_review_tui(args.directory.resolve(), player_command=player_command)
            return 0
        # --plain, or no Textual: the curses screen (which needs a terminal too).
        from .review_tui import run_review
        run_review(args.directory.resolve(), player_command=player_command)
        return 0
    from .voice_profile_refresh import refresh_book_voice_profiles
    refresh_book_voice_profiles(args.directory, args.config, workers=args.workers)
    return 0


def read_analysis(path):
    document = read_json(path)
    errors = validate_document(document)
    if errors:
        raise ValueError("Invalid analysis: " + "; ".join(errors[:12]))
    return document


def source_from(path, include_auxiliary=False):
    if Path(path).suffix.lower() == ".epub":
        source = extract_epub(path, include_auxiliary=include_auxiliary)
    else:
        wrapper = read_json(path)
        if not isinstance(wrapper, dict) or wrapper.get("format") != "epub-audiobook-source" or wrapper.get("version") != 1:
            raise ValueError("Input must be an EPUB or a source JSON file made by extract")
        if include_auxiliary:
            raise ValueError("extraction.include_auxiliary applies when extracting an EPUB, not to a saved source")
        source = wrapper.get("source")
    if not isinstance(source, dict):
        raise ValueError("Invalid extracted source")
    check_cast(source, seed_cast())
    return source


def export_bundle(document, output, *, allow_review=False, source_epub=None, source_epub_from=None):
    if source_epub is not None and source_epub_from is not None:
        raise ValueError("Specify an original EPUB or a source hint directory, not both")
    state = readiness(document)
    if state["errors"]:
        raise ValueError("Invalid analysis: " + "; ".join(state["errors"][:12]))
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir()
    staging = output / ".export-staging"
    staging.mkdir()
    published = []
    try:
        write_json(staging / "source.json", document["source"])
        write_json(staging / "cast.json", document["cast"])
        write_json(staging / "review.json", review_items(document))
        blocks = {b["id"]: b for b in document["source"]["blocks"]}
        (staging / "scripts").mkdir()
        scripts = []
        segments = document["segments"]
        sequence = 0
        for chapter_number, chapter in enumerate(script_partitions(document), start=1):
            # Filenames use only the trusted ordinal, never EPUB titles or IDs.
            name = f"scripts/chapter-{chapter_number:04d}.jsonl"
            start = sequence
            chapter_blocks = set(chapter["block_ids"])
            with (staging / name).open("x", encoding="utf-8") as stream:
                while sequence < len(segments):
                    item = segments[sequence]
                    block = blocks[item["block_id"]]
                    if block["id"] not in chapter_blocks:
                        break
                    rendered = dict(item, sequence=sequence, chapter_id=block["chapter_id"],
                                    break_after="paragraph" if item["end"] == len(block["text"]) else "none")
                    if item["start"] == 0 and block.get("break_before"):
                        rendered["break_before"] = block["break_before"]
                    stream.write(json.dumps(rendered, ensure_ascii=False, allow_nan=False) + "\n")
                    sequence += 1
            scripts.append({
                "chapter_id": chapter["chapter_id"], "title": chapter["title"],
                "heading_block_id": chapter["heading_block_id"], "path": name,
                "segment_count": sequence - start,
                "sequence_start": start, "sequence_end": sequence,
            })
        names = ("source.json", "cast.json", "review.json", *(item["path"] for item in scripts))
        manifest = {
            "format": "epub-audiobook-bundle", "version": 2,
            "book": document["source"]["book"], "chapters": document["source"]["chapters"],
            "source_fingerprint": fingerprint(document["source"]), "readiness": state,
            "offsets": "Zero-based Unicode code points within source block text; end exclusive.",
            "files": {"source": "source.json", "cast": "cast.json", "review": "review.json",
                      "scripts": scripts},
            "sha256": {name: hashlib.sha256((staging / name).read_bytes()).hexdigest() for name in names},
            "provenance": manifest_provenance(document["provenance"]),
        }
        write_json(staging / "manifest.json", manifest)
        if {path.name for path in output.iterdir()} - {staging.name}:
            raise FileExistsError(f"Output directory changed during export: {output}")
        hint_names = []
        if source_epub is not None:
            remember_source_epub(staging, source_epub, document["source"]["book"]["id"],
                                 saved_source=document["source"])
            hint_names.append(SOURCE_EPUB_HINT)
        elif source_epub_from is not None and copy_source_epub_hint(
                source_epub_from, staging, document["source"]["book"]["id"]):
            hint_names.append(SOURCE_EPUB_HINT)
        # Reserve the destination exclusively. POSIX rename() can replace a
        # concurrently created empty directory, so it is not a no-clobber commit.
        # Publish the manifest last: consumers must require it before reading.
        (output / "scripts").mkdir()
        for name in (*names, *hint_names, "manifest.json"):
            os.link(staging / name, output / name)
            published.append(output / name)
    except BaseException:
        for path in reversed(published):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        try:
            (output / "scripts").rmdir()
        except OSError:
            pass
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            output.rmdir()
        except OSError:
            pass
    return state


def parser():
    root = argparse.ArgumentParser(prog="epub-tts-narrator", description="Analyze an EPUB into a portable multi-voice audiobook script.")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)

    def input_command(name, help_text):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("input", type=Path)
        command.add_argument("--config", type=Path,
                             help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
        return command

    def output_options(command):
        command.add_argument("-o", "--output", type=Path, required=True)
        command.add_argument("--force", action="store_true", help="Replace an existing output file")

    extract = input_command("extract", "Extract and inspect source text without model calls")
    output_options(extract)
    plan = input_command("plan", "Show extraction counts and automatic analysis work estimates")
    plan.add_argument("-o", "--output", type=Path,
                      help="Proposed output directory; defaults to ./<input stem>.audiobook")
    run = input_command("analyze", "Analyze an EPUB, or resume unfinished speaker choices in an existing book directory")
    run.add_argument("-o", "--output", type=Path,
                     help="Output directory; defaults to ./<input stem>.audiobook. A .json path selects legacy file output.")
    run.add_argument("--force", action="store_true",
                     help="Replace legacy .json output only; completed directories are never overwritten")
    run.add_argument("--edits", type=Path, help="Reapply source-bound human corrections after analysis")
    run.add_argument("--strategy", choices=("consensus", "narrator"), default=None,
                     help="Analysis strategy: narrator (default for a new book) or consensus. "
                          "Narrator uses one sequential prep read, then terse chapter markup. "
                          "Updating a saved book from a new EPUB defaults to the strategy it was analyzed with")
    run.add_argument("--instructions",
                     help="Your notes about the book for the reviews a rerun makes (1-2000 characters): which cast "
                          "entries are one person or different people, or, only when you ask for it, that each "
                          "section's narration is read in the voice of the character whose point of view it "
                          "follows (those notes are saved with the book). On a terminal you are asked which parts "
                          "to keep as series notes for later checks and books (see epub-tts-narrator notes BOOK)")
    run.add_argument("--save-notes", choices=("series", "book"),
                     help="Keep --instructions as series notes without asking: for the series from this book on, or "
                          "for this book only (sorted into notes by the model); without a terminal and without this, "
                          "they are used for this run only")
    run.add_argument("--reconsider-choices", action="store_true",
                     help="Rerunning a book: show the reviews which speakers you chose yourself, and let them correct "
                          "one the text (or your --instructions) shows is wrong; without it your choices are never "
                          "changed")
    run.add_argument("--recheck", action="store_true",
                     help="Rerunning a book: check the whole book again with fresh answers (cast, genders, groups, "
                          "joint lines, every paragraph's speakers and every line's direction), not only what changed "
                          "since it was checked; a terminal asks instead. An interrupted recheck resumes on the next "
                          "rerun")
    passage_review = input_command("review-attribution", "Review an existing script with source evidence and three-way consensus")
    output_options(passage_review)
    verification = commands.add_parser(
        "verify-attribution", help="Freshly re-read risky speaker assignments, then accept, edit-review, or leave findings unchanged")
    verification.add_argument("directory", type=Path, help="Completed analysis directory to verify")
    verification.add_argument("--config", type=Path,
                              help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    selection = verification.add_mutually_exclusive_group()
    selection.add_argument("--chapters", help="Comma-separated source chapter numbers, such as 3,5")
    selection.add_argument("--chapter", type=int, help="One source chapter number")
    selection.add_argument("--sample", type=int, help="Deterministically sample N blocks from the risk set")
    verification.add_argument("--instructions", help="Review guidance passed to the attribution engine (1-2000 characters); "
                                                     "a terminal asks which parts to keep as series notes")
    verification.add_argument("--save-notes", choices=("series", "book"),
                              help="Keep --instructions as series notes without asking (series: from this book on; "
                                   "book: this book only)")
    verification.add_argument("--apply", action="store_true",
                              help="Apply all findings without a post-audit prompt; publication ownership over the "
                                   "book and its descendants is reserved before any model request")
    verification.add_argument("--interactive", action="store_true",
                              help="Accept, manually edit, or leave each finding; takes precedence over --apply and "
                                   "reserves publication ownership before any model request")
    verification.add_argument("--resume", metavar="RUN_ID",
                              help="Explicitly resume one printed verification run; ordinary invocations always start fresh")
    verification.add_argument("--workers", type=int, default=3, help="Concurrent model requests, 1-5 (default 3)")
    directions = commands.add_parser(
        "refresh-directions",
        help="Rewrite how each line is performed in a published book, keeping its speakers, cast and voices")
    directions.add_argument("directory", type=Path, help="Completed analysis directory to update in place; originals are backed up")
    directions.add_argument("--config", type=Path,
                            help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    direction_scope = directions.add_mutually_exclusive_group()
    direction_scope.add_argument("--chapters", help="Comma-separated source chapter numbers, such as 3,5")
    direction_scope.add_argument("--chapter", type=int, help="One source chapter number")
    directions.add_argument("--instructions", help="Performance guidance for the director (1-2000 characters); "
                                                   "a terminal asks which parts to keep as series notes")
    directions.add_argument("--save-notes", choices=("series", "book"),
                            help="Keep --instructions as series notes without asking (series: from this book on; "
                                 "book: this book only)")
    directions.add_argument("--apply", action="store_true",
                            help="Publish the new directions without asking (a terminal run otherwise asks); publication ownership over the book "
                                 "and its descendants is reserved before any model request")
    directions.add_argument("--resume", metavar="RUN_ID",
                            help="Finish one printed direction run after an interruption; ordinary runs always ask afresh")
    directions.add_argument("--workers", type=int, default=3, help="Concurrent model requests, 1-5 (default 3)")
    from .hambook import CLASSES as HAMBOOK_CLASSES
    hambook = commands.add_parser(
        "import-hambook", help="Make a book from a HamStudy HamBook prepared for audio by hambook-print, or update one "
                               "(no model calls; see HAMBOOKS.md)")
    hambook.add_argument("prepared", type=Path, help="The aud-BOOK folder made by hambook-print's npm run tts:prep:BOOK")
    hambook.add_argument("-o", "--output", type=Path,
                         help="Book directory; defaults to ./<folder name>.audiobook. An imported book there is updated: "
                              "unchanged passages keep their audio")
    hambook.add_argument("--reader", action="append", metavar="KIND=NAME",
                         help="Who reads one kind of passage, for example --reader table=Ben; repeatable and kept with "
                              f"the book. Kinds: {', '.join(HAMBOOK_CLASSES)}")
    hambook.add_argument("--direction", action="append", metavar="KIND=WORDS",
                         help="How one kind of passage is read, for example --direction \"answer=confident\"; repeatable, "
                              "kept with the book, and empty words clear it")
    hambook.add_argument("--parser", type=Path,
                         help="hambook-print's md-to-json parser; found by itself when the folder is inside hambook-print")
    hambook.add_argument("--config", type=Path, help="Global TOML file, for its [hambook] section")
    review_ui = commands.add_parser(
        "review-ui", help="Browse and edit passages in a published book with an interactive terminal UI")
    review_ui.add_argument("directory", type=Path, help="Completed analysis directory to review")
    review_ui.add_argument("--config", type=Path,
                           help="Global TOML file (accepted for command consistency; review-ui makes no model calls)")
    review_ui.add_argument("--plain", action="store_true",
                           help="Use the simpler curses screen instead of the full-screen interface")
    notes = commands.add_parser(
        "notes", help="List and change your series notes for a book: knowledge about the series, saved with the book "
                      "where you write it and used by later books (see SERIES_NOTES.md)")
    notes.add_argument("directory", type=Path, help="Saved book directory")
    notes.add_argument("--plain", action="store_true", help="Print the notes in effect instead of opening the screen")
    notes.add_argument("--config", type=Path,
                       help="Global TOML file, for the model that sorts notes saved before series notes (m)")
    speakers = commands.add_parser("resolve-speakers", help="Resolve unassigned passages by consensus and refresh existing book directories")
    speakers.add_argument("directories", nargs="+", type=Path, help="Analyzed book directories to repair in place; originals are backed up")
    speakers.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    refresh_profiles = commands.add_parser(
        "refresh-voice-profiles",
        help="Refresh existing voice-profile descriptions, traits, and speechTraits in a completed book directory")
    refresh_profiles.add_argument("directory", type=Path,
                                  help="Completed analysis directory to update in place; originals are backed up")
    refresh_profiles.add_argument("--config", type=Path,
                                  help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    refresh_profiles.add_argument("--workers", type=int, default=1,
                                  help="Concurrent model requests, 1-5 (default 1; capped by analysis.attribution_workers)")
    for command in (extract, plan, run):
        command.add_argument("--first-chapter", metavar="TITLE", nargs="?", const=chapter_range.ASK,
                             help="Make the book from this chapter of the EPUB on (its title; case and spacing ignored): "
                                  "chapters before it are left out. Without a title, or with one no chapter has, "
                                  "choose it from the EPUB's chapters. Saved with the book, so later updates from a "
                                  "longer EPUB read the same chapters; given again on an update, it replaces the saved one")
        command.add_argument("--last-chapter", metavar="TITLE", nargs="?", const=chapter_range.ASK,
                             help="Make the book up to and including this chapter of the EPUB: chapters after it are "
                                  "left out. Without a title, choose it from the list. Saved with the book like "
                                  "--first-chapter")
    for command in (plan, run):
        command.add_argument("--continue-from", type=Path, metavar="DIRECTORY",
                             help="Continue a series from a previous analysis output directory, without modifying it")
        command.add_argument("--series", type=Path,
                             help="Legacy JSON output: explicit series registry; use --continue-from for directory output")
    register = commands.add_parser("series-import", help="Register an existing analysis in a series without model calls")
    register.add_argument("input", type=Path)
    register.add_argument("--series", type=Path, required=True, help="Series registry JSON to create or update")
    register.add_argument("-o", "--output", type=Path, help="Optional analysis copy with stable series identities")
    register.add_argument("--force", action="store_true", help="Replace the optional output copy")

    validate = commands.add_parser("validate", help="Verify schema, source coverage, and cast references")
    validate.add_argument("input", type=Path)
    validate.add_argument("--ready", action="store_true", help="Also fail if spoken passages have no assigned voice")
    review = commands.add_parser("review", help="Print unresolved attribution and casting issues as JSON")
    review.add_argument("input", type=Path)
    apply = commands.add_parser("apply", help="Apply human corrections without changing source text")
    apply.add_argument("input", type=Path)
    apply.add_argument("--edits", type=Path, required=True)
    output_options(apply)
    export = commands.add_parser("export", help="Export a documented bundle for an audio-generation CLI")
    export.add_argument("input", type=Path)
    export.add_argument("-o", "--output", type=Path, required=True)
    export.add_argument("--allow-review", action="store_true", help="Compatibility option; analysis notes do not block export")
    from .tui_support import add_plain_option
    for name in SHELL_COMMANDS:
        add_plain_option(commands.choices[name])
    return root


# Long-running model commands that open the full-screen run shell on an
# interactive terminal (with Textual installed and without --plain).
SHELL_COMMANDS = ("analyze", "review-attribution", "verify-attribution", "refresh-directions",
                  "resolve-speakers", "refresh-voice-profiles")
# Commands whose ordinary rerun starts fresh; the shell resumes them with the
# run ID they printed (--resume RUN_ID).
_RUN_ID = {"verify-attribution": re.compile(r"(?:Fresh|Resuming) verification run: (\S+)"),
           "refresh-directions": re.compile(r"(?:Fresh|Resuming) direction run: (\S+)")}


def _main_again(argv, **kwargs):
    """``main``, looked up when a run shell resumes a command (not when its spec was made)."""
    return main(argv, **kwargs)


def shell_spec(args, argv=None):
    """How this parsed command runs under the run shell or a web job (``shell_spec.ShellSpec``).

    Every analyzer command asks its terminal questions as dialogs; a fresh-run
    command resumes with the run ID it printed (``--resume RUN_ID``);
    ``review-ui`` and ``notes`` lead to their pages. None loads a Drama 3 model.
    """
    from .shell_spec import ANALYZER_EXITS, Route, ShellSpec
    argv = list(sys.argv[1:] if argv is None else argv)
    books = [getattr(args, "input", None), getattr(args, "directory", None), *(getattr(args, "directories", None) or [])]
    if args.command == "analyze":
        # analyze EPUB -o BOOK writes BOOK; analyze BOOK writes the book it names.
        books = [getattr(args, "output", None) or args.input, getattr(args, "continue_from", None)]
    books = tuple(Path(book) for book in books if book)
    target = books[0] if books else Path("")
    resume = None
    if args.command in _RUN_ID and "--resume" not in argv and not any(token.startswith("--resume=") for token in argv):
        def resume(model, chosen=None):
            found = next((match.group(1) for _, event in reversed(model.logs)
                          if (match := _RUN_ID[args.command].search(event.text))), None)
            if not found:
                return None
            # Before any "--" (a web job's argv ends with its positionals after one), as one token.
            end = argv.index("--") if "--" in argv else len(argv)
            return [*argv[:end], f"--resume={found}", *argv[end:]]
    # review-ui is the Read page; notes BOOK shows its own screen in the front end (``notes_tui.run_notes``).
    route = Route("read") if args.command == "review-ui" else Route()
    layout = "surface" if args.command == "notes" and not getattr(args, "plain", False) else "task"
    return ShellSpec(title=f"{args.command} — {target.name}", interactive_input=True, resume_argv=resume, main=_main_again,
                     exit_meanings=dict(ANALYZER_EXITS), route=route, layout=layout, books=books)


def _shell(argv, args):
    """Run this same command inside the run shell; its questions become dialogs."""
    from .run_shell import run_in_shell
    return run_in_shell(lambda: main(argv, in_shell=True), **shell_spec(args, argv).shell_options())


def _stop_waits_on_interrupt():
    """Ctrl-C also ends every wait for a lost connection, so worker threads let the run stop at once.

    Returns the handler to put back, or None when nothing was installed (not
    the main thread, or a handler other than Python's own is in place).
    """
    if threading.current_thread() is not threading.main_thread():
        return None
    previous = signal.getsignal(signal.SIGINT)
    if previous is not signal.default_int_handler:
        return None

    def interrupted(signum, frame):
        stop_connection_waits()
        signal.default_int_handler(signum, frame)
    signal.signal(signal.SIGINT, interrupted)
    return previous


def main(argv=None, *, in_shell=False):
    args = parser().parse_args(argv)
    if not in_shell and args.command in SHELL_COMMANDS:
        from .tui_support import wants_tui
        if wants_tui(args):
            return _shell(argv, args)
    model_cache = None
    title_only_resume = False
    original_stderr = sys.stderr
    from .run_events import active_bus
    from .stream_progress import BusStreamConsole
    bus = active_bus()
    # Inside the full-screen run shell, the same live status goes to its screen.
    stream_console = BusStreamConsole(bus) if bus is not None else StreamConsole(original_stderr)
    previous_observer = set_default_stream_observer(stream_console.observe)
    from .stream_progress import activate
    previous_console = activate(stream_console)
    if stream_console.enabled and bus is None:
        # (The run shell already captures stderr, including speaker questions.)
        sys.stderr = stream_console

    def progress(message):
        stream_console.progress(message)

    def provider_client(settings=None, **kwargs):
        options = dict(settings or {})
        options.update(kwargs)
        # A lost connection is waited for: as long as it takes where a person can stop the run
        # (a terminal, the run shell), a bounded time in an unattended run.
        from .busy_retry import interactive
        options.setdefault("connection_wait", None if in_shell or interactive() else UNATTENDED_CONNECTION_WAIT_SECONDS)
        options.setdefault("connection_notice", progress)
        return OpenAICompatibleClient(**options, stream_observer=stream_console.observe)

    def announce_cache(path):
        resolved = Path(path).resolve()
        print(f"Request cache: {resolved}", file=sys.stderr)
        print("Completed, validated responses are reused automatically; cached stages are replayed and revalidated locally.",
              file=sys.stderr)
        return resolved

    def resume_guidance():
        from .command_support import resume_hint
        if resume_hint() is not None:
            # A run of its own (verify-attribution, refresh-directions) is finished only by its run ID.
            print(resume_hint(), file=sys.stderr)
        elif model_cache is not None:
            print(f"Resume cache: {model_cache}", file=sys.stderr)
            print("Completed, validated responses remain cached. After resolving the error or interruption, "
                  "rerun the same command with the same input, output, and configuration; "
                  "incomplete requests will be retried.", file=sys.stderr)

    def with_name_tags(directory, config, status):
        """Tag every untagged use of names whose pronunciation this book defines or inherits."""
        if title_only_resume:
            from .name_pronunciations import pending_tagging
            pending = pending_tagging(directory, read_json(directory / "source.json"))
            if pending:
                names = ", ".join(definition["name"] for definition, _ in pending)
                print(f"Chapter titles are current. Pronunciation uses still need decisions for {names}; "
                      f"run audiobook-render pronounce {directory} before rendering. Exiting with status 2.",
                      file=sys.stderr)
                return 2
            return status
        from .name_pronunciation_model import tag_defined_names
        unresolved = tag_defined_names(directory, config, client_factory=provider_client, progress=print)
        if unresolved:
            print(f"Pronunciation tagging incomplete for {', '.join(sorted(unresolved))}; rendering stays "
                  "blocked until a person decides those uses. Exiting with status 2.", file=sys.stderr)
            return 2
        return status

    def _when_free(step, label):
        """A book update, waited for or retried while a book it changes is in use; it resumes its saved progress."""
        from .busy_retry import SKIPPED, run_when_free
        result = run_when_free(step, label, output=progress)
        if result is SKIPPED:
            print("The update is saved as pending progress; rerun the same command to finish it.")
            return None
        return result

    def resume_book(directory, config, *, after_fresh=False):
        """Reuse the saved cast; check the book, repair narration boundaries and remaining speakers.

        ``after_fresh``: the book was analyzed and saved by this command a moment ago, so its checks
        run once without asking, as they would on the first rerun.
        """
        nonlocal model_cache, title_only_resume
        from .analysis_directory import _completed_directory
        from .analysis_revision import SaveFailed, manifest_hash, read_for_revision
        from .audition_scripts import audition_preparation_pending
        from .narration_boundaries import repair_narration_boundaries
        from .speaker_completion import unassigned_segments

        from . import interrupted_saves
        interrupted_saves.settle(directory)  # before the receipt below: finishing an interrupted save changes the manifest
        original_manifest_hash = manifest_hash(directory)
        unsaved = []    # checks whose changes could not be saved (the reason was reported)

        def reread():
            """After every check: the book as saved now, whenever the check (or anything else) saved it.

            Hashed before reading, so the receipt of the speaker save below never covers a later save."""
            nonlocal original, original_manifest_hash
            if manifest_hash(directory) != original_manifest_hash:
                original, _, receipt = read_for_revision(directory)
                original_manifest_hash = receipt[str(directory)]

        def status(document):
            return 1 if unsaved else _speaker_completion_status(document)
        if args.input.is_dir() or after_fresh:
            try:
                original = _completed_directory(directory)[0]
            except ValueError as error:
                raise ValueError(f"Cannot load the saved analysis in {directory}; supply the authoritative EPUB "
                                 f"so analyze can validate and recover it: {error}") from error
        else:
            source = source_from(args.input, config["extraction"]["include_auxiliary"]
                                 if args.input.suffix.lower() == ".epub" else False)
            from .chapter_range import for_book, saved_range_of
            # The chapters this book is made from: the range saved with it, or the options given now.
            source = for_book(source, saved_range_of(directory), getattr(args, "first_chapter", None),
                              getattr(args, "last_chapter", None))
            from .analysis_recovery import recover_analysis_directory
            recovery = recover_analysis_directory(directory, source)
            if recovery is not None:
                print(f"Recovered a verified analysis baseline for {directory}; preserved drifted files in "
                      f"{recovery.backup_directory}.")
                if recovery.source_matches_preserved_edit:
                    print("The supplied source contains the preserved source edit; the normal source update will reapply it.")
                else:
                    print("The supplied source does not contain every preserved source edit; those bytes remain in the "
                          "backup while the supplied source remains authoritative.")
            if manifest_hash(directory) != original_manifest_hash:
                raise ValueError(f"Analysis recovery changed the saved manifest: {directory}")
            original = _completed_directory(directory)[0]
        ancestors = continuation_directories(directory)
        if args.series is not None or config["analysis"]["series_registry"] is not None:
            raise ValueError("Existing book directories retain their saved series context; remove --series or analysis.series_registry")
        if args.continue_from is not None:
            if not ancestors or args.continue_from.resolve() != ancestors[0]:
                raise ValueError("--continue-from differs from this book's saved continuation parent; resume with the recorded parent or omit the option")
        if not args.input.is_dir() and not after_fresh:
            from .book_update import (accepted_epub_digests, clear_finished_workspace, epub_digest, latest_epub_sha256,
                                      merged_source, update_book)
            from .chapter_title_update import source_for_title_refresh
            title_source = source_for_title_refresh(
                original, source,
                epub_sha256=epub_digest(args.input) if args.input.suffix.lower() == ".epub" else None)
            updates = original["provenance"].get("book_updates") or []
            last_update = updates[-1] if updates else {}
            previous_title_repair = (last_update.get("retitled_chapters")
                                     and not last_update.get("added_chapters")
                                     and not last_update.get("edited_chapters")
                                     and last_update.get("delta_source_fingerprint") is None)
            if (title_source is not None and not args.edits
                    and (previous_title_repair
                         or fingerprint(title_source) != fingerprint(original["source"]))):
                title_only_resume = True
                if fingerprint(title_source) == fingerprint(original["source"]):
                    print("Saved analysis is complete; no source text or chapter-title changes. "
                          "The saved analysis is unchanged.")
                    return _speaker_completion_status(original)
                updated = _when_free(lambda: update_book(
                    directory, title_source, config=config, input_path=args.input, strategy=args.strategy,
                    client_factory=provider_client, announce_cache=announce_cache, progress=progress,
                    config_path=resolve_config_path(args.config)), "saving the new chapter titles")
                return _speaker_completion_status(updated if updated is not None else original)
            same_chapters = (fingerprint(source) == fingerprint(original["source"])
                             or fingerprint(merged_source(original["source"], source)) == fingerprint(original["source"]))
            if not same_chapters:
                # A serial's new download: add its new and edited chapters, or
                # explain exactly which saved chapter cannot be matched.
                if args.edits:
                    raise ValueError("--edits cannot be combined with updating the book from a new EPUB; "
                                     "update the book first")
                updated = _when_free(lambda: update_book(
                    directory, source, config=config, input_path=args.input, strategy=args.strategy,
                    client_factory=provider_client, speaker_judge=_speaker_judge(config, provider_client),
                    announce_cache=announce_cache, progress=progress, config_path=resolve_config_path(args.config)),
                    "updating the book with the new and edited chapters")
                return _speaker_completion_status(updated if updated is not None else original)
            clear_finished_workspace(directory)
            if args.input.suffix.lower() == ".epub":
                accepted = accepted_epub_digests(original)
                if epub_digest(args.input) in accepted:
                    remember_source_epub(directory, args.input, original["source"]["book"]["id"],
                                         epub_sha256=latest_epub_sha256(original))
                else:
                    # Identical chapters from a different download of the book.
                    print("No new or edited chapters: the EPUB's chapters match the saved book. The saved "
                          "analysis and its recorded EPUB location are unchanged.")

        if not args.edits:
            # Narration voices are repaired before any check reads the voices (narrator_review.repair_narration_voices).
            from .narrator_review import repair_narration_voices
            _when_free(lambda: repair_narration_voices(directory, progress), "the narration voices")
            reread()
            # Changed voices a person merged entries into are named from those merges (changed_voices).
            from .changed_voices import repair_changed_voice_names
            _when_free(lambda: repair_changed_voice_names(directory, progress), "the changed voices' names")
            reread()
            # Notes saved before series notes (accent guidance, narrator notes) are offered to move, once.
            if sys.stdin.isatty() and sys.stdout.isatty():
                from .old_notes import offer
                offer(directory, config, provider_client, progress, this_run=True)
            # Typed instructions: the parts a person keeps become series notes; the rest are for this run.
            from . import series_notes
            from .notes_from_instructions import settle
            run_notes = settle(directory, args.instructions, config, provider_client, progress,
                               save=args.save_notes, this_run=True)
            books = series_notes.series_books(directory)

            def notes(step):
                """The series notes in effect (and this run's instructions) that ``step`` concerns."""
                return series_notes.step_notes(directory, step, run=run_notes, books=books) or None
            # Each check is announced in the log and the status lines ("Check 3 of 10: ...").
            from .author_review import needs_author, review_author
            from .chapter_titles import review_chapter_titles, unhelpful
            from .voice_pitch import undecided as pitch_undecided
            planned = [*(["author"] if needs_author(original) else []),
                       *(["chapter-titles"] if unhelpful(original) else []), "splits", "cast", "names", *(["character-splits"] if notes("character-splits") else []), "genders",
                       "narrators",
                       "joint-lines", "groups", "attribution", "known-speakers",
                       *(["voice-changes"] if notes("voice-changes") else []),
                       *(["voice-pitch"] if notes("voice-changes") or pitch_undecided(original) else []), "directions"]
            from .recheck import CHECKS as labels   # the one list of the rerun's checks and their words

            def check(step):
                number = planned.index(step) + 1
                stream_console.set_check(number, len(planned), labels[step])
                progress(f"Check {number} of {len(planned)}: {labels[step]}")
            from .busy_retry import SKIPPED, run_when_free
            skipped = []

            not_done = set()

            def free(step, key, record=None):
                """Run one check; while a book it changes is in use, wait, retry or skip it (asked in a terminal).

                A check whose save fails is reported and left for the next rerun; the other checks still run.
                ``record``: the recheck step it stands for, when not ``key``."""
                try:
                    result = run_when_free(step, labels[key], output=progress)
                except SaveFailed as error:
                    progress(str(error))
                    unsaved.append(key)
                    not_done.add(record or key)
                    result = False
                finally:
                    reread()
                if result is SKIPPED:
                    skipped.append(key)
                    not_done.add(record or key)
                    return False
                return result
            if after_fresh:
                progress(f"The analysis is saved. Checking it now, the way rerunning analyze would: {len(planned)} "
                         "checks. A later rerun checks only what changes.")
            # An EPUB without an author: the book's own pages name it, or a terminal is asked.
            if "author" in planned:
                check("author")
                free(lambda: review_author(directory, config, provider_client, progress), "author")
            # Chapters named by the book's title or a file name are named by the heading they open with.
            if "chapter-titles" in planned:
                check("chapter-titles")
                free(lambda: review_chapter_titles(directory, config, provider_client, progress),
                     "chapter-titles")
            # A saved split made before quotation marks were read the current way
            # (mixed curly and straight marks, a paragraph opening inside speech)
            # is read again; the model-free tag repair goes first.
            check("splits")
            from .book_update import misread_splits, reread_misread_splits
            repaired, misread = misread_splits(directory)
            if misread:
                free(lambda: reread_misread_splits(
                    directory, config, client_factory=provider_client, speaker_judge=_speaker_judge(config, provider_client),
                    announce_cache=announce_cache, progress=progress, strategy=args.strategy, document=repaired,
                    misread=misread, config_path=resolve_config_path(args.config)), "splits")
            # A recheck asks every check again with fresh answers (--recheck, or yes when asked).
            from . import recheck as rechecks
            recheck = rechecks.pending(directory, config["analysis"])
            # Checks a person asked for again after notes changed join the recheck before they leave the record.
            due = series_notes.read_checks(books[-1])["due"]
            if due and recheck is not None:
                recheck.want(due)
            if recheck is not None:
                print(f"Resuming the recheck of the whole book started earlier (run {recheck.run_id}); finished: "
                      + (", ".join(recheck.done) or "nothing yet") + ".")
            elif due:
                recheck = rechecks.start(directory, config["analysis"], steps=due)
                print("Checking again under your series notes, as you asked: "
                      + ", ".join(series_notes.PARAGRAPH_STEPS[step] for step in due)
                      + f" (run {recheck.run_id}).")
            elif getattr(args, "recheck", False) or (not after_fresh and sys.stdin.isatty() and sys.stdout.isatty()
                                                      and rechecks.ask(original)):
                recheck = rechecks.start(directory, config["analysis"])
                print(f"Rechecking the whole book with fresh answers (run {recheck.run_id}).")
            elif not after_fresh and not rechecks.describe_due(original):
                print("Everything was already checked and has not changed; rerun with --recheck to check it all again.")
            if due:
                series_notes.take_due(directory)

            def fresh(step):
                return recheck.cache(step) if recheck is not None else None

            def done(step):
                if step in not_done:
                    return
                if step in series_notes.PARAGRAPH_STEPS and (after_fresh or (recheck is not None
                                                                             and recheck.wanted(step))):
                    # Every paragraph was checked under the notes now in effect.
                    series_notes.record_checked(directory, [step])
                if recheck is not None:
                    recheck.finished(step)
            # Cast entries that are one person are merged (asked first when a voice would change).
            check("cast")
            from .cast_review import review_cast
            free(lambda: review_cast(directory, config, args.config, provider_client, progress,
                                     instructions=notes("cast"), recheck_cache=fresh("cast")), "cast")
            done("cast")
            # An entry listed under a description is called by the personal name the book gives it.
            check("names")
            from .name_review import review_names
            free(lambda: review_names(directory, config, provider_client, progress,
                                      recheck_cache=fresh("names"), notes=notes("names")), "names")
            done("names")
            # An entry your instructions say holds two characters' lines is split (asked first).
            if "character-splits" in planned:
                check("character-splits")
            from .character_split import review_splits
            free(lambda: review_splits(directory, config, provider_client, progress,
                                       instructions=notes("character-splits"),
                                       reconsider_choices=args.reconsider_choices), "character-splits")
            # A voice description whose gender the book (or a person's notes) contradicts is fixed.
            check("genders")
            from .gender_review import review_genders
            free(lambda: review_genders(directory, config, args.config, provider_client, progress,
                                        recheck_cache=fresh("genders"), notes=notes("genders")), "genders")
            done("genders")
            # Narration is read by the character whose point of view it follows, when notes ask for it.
            if "narrators" in planned:
                check("narrators")
            from .narrator_review import review_narrators
            free(lambda: review_narrators(directory, config, provider_client, progress,
                                          instructions=notes("narrators")), "narrators")
            # A line several of the scene's characters say together ("the voices all shouted", "the companions
            # said together") is given to all of them, before any group is proposed: a chorus of the scene's own
            # characters is theirs, never a new group. Lines said by none of them are settled for the group checks.
            check("joint-lines")
            from .joint_lines import review_joint_lines
            settled = set()
            free(lambda: review_joint_lines(directory, config, provider_client, progress,
                                            reconsider_choices=args.reconsider_choices,
                                            recheck_cache=fresh("joint-lines"), notes=notes("joint-lines"),
                                            settled=settled),
                 "joint-lines")
            done("joint-lines")
            # Groups the tags show (a chorus, a crowd) are proposed, then set up below (cast C changes them).
            check("groups")
            from .group_proposals import review_groups
            free(lambda: review_groups(directory, progress, settled), "groups")
            # A character the tags leave unclear (one "they said") is asked about; "y" proposes it as a group.
            from .group_check import review_group_tags
            free(lambda: review_group_tags(directory, config, provider_client, progress,
                                           recheck_cache=fresh("group-tags"), notes=notes("group-tags"),
                                           settled=settled),
                 "groups", record="group-tags")
            done("group-tags")
            # Proposed groups are set up as several voices, like the rest of the casting (cast C changes them).
            from .group_setup import set_up_groups
            free(lambda: set_up_groups(directory, config, provider_client, progress), "groups")
            # Every paragraph's speakers and split are checked once, and again after it changes.
            check("attribution")
            from .attribution_recheck import recheck_attributions
            # This run's instructions check every paragraph once under them; kept notes reach paragraphs
            # not yet checked, and every paragraph only when a person asks (series_notes.ask_impact).
            free(lambda: recheck_attributions(directory, config, provider_client, progress,
                                              notes=notes("attribution"),
                                              new_notes_recheck=any(
                                                  topics is None or "speakers" in topics
                                                  for _, topics in run_notes),
                                              reconsider_choices=args.reconsider_choices,
                                              recheck_cache=fresh("attribution")), "attribution")
            done("attribution")
            # A line nobody speaks goes to a character this book's reading or an earlier book knows, named beside it.
            check("known-speakers")
            from .known_speakers import review_known_speakers
            free(lambda: review_known_speakers(directory, config, provider_client, progress,
                                               recheck_cache=fresh("known-speakers"),
                                               notes=notes("known-speakers")), "known-speakers")
            done("known-speakers")
            # A changed voice a person's notes ask for (a disguise) goes to the lines it fits.
            if "voice-changes" in planned:
                check("voice-changes")
                from .voice_changes import review_voice_changes
                free(lambda: review_voice_changes(directory, config, provider_client, progress,
                                                  notes=notes("voice-changes"),
                                                  recheck_cache=fresh("voice-changes")), "voice-changes")
                done("voice-changes")
            else:
                done("voice-changes")   # no notes ask for one: nothing to recheck
            # Drama 3 copies pitch from the recording, so a changed voice gets a pitch shift for its clone.
            if "voice-pitch" in planned:
                check("voice-pitch")
                from .voice_pitch import review_voice_pitch
                free(lambda: review_voice_pitch(directory, config, provider_client, progress), "voice-pitch")
            # Directions made with older rules are directed again; typed ones stay.
            check("directions")
            from .direction_refresh_command import refresh_outdated_directions
            free(lambda: refresh_outdated_directions(directory, config, provider_client, progress,
                                                     notes=notes("directions")), "directions")
            # Every line's direction is reviewed in its scene; only wrong ones are replaced.
            from .direction_review import review_book_directions
            free(lambda: review_book_directions(directory, config, provider_client, progress,
                                                recheck_cache=fresh("directions"),
                                                notes=notes("directions")), "directions")
            done("directions")
            # A line whose voice the text says rings in a place is heard in that space (line_spaces; no model).
            from .line_spaces import review_line_spaces
            _when_free(lambda: review_line_spaces(directory, progress), "the lines' spaces")
            reread()
            # Different words said at the same moment are heard over each other (line_overlaps; no model).
            from .line_overlaps import review_line_overlaps
            _when_free(lambda: review_line_overlaps(directory, progress), "the lines said over each other")
            reread()
            stream_console.end_checks()
            left = [f"{why}: {', '.join(labels[key] for key in dict.fromkeys(keys))}"
                    for why, keys in (("skipped while a book was in use", skipped), ("not saved", unsaved)) if keys]
            progress(f"Checks finished ({len(planned)} of {len(planned)})." if not left else
                     f"Checks finished; {'; '.join(left)}. Rerunning analyze on the book does them.")
            if after_fresh and not unassigned_segments(original):
                # This command completed the speakers and asked its questions a moment ago. A check
                # that left a line without a speaker (its speaker is not in the cast) is asked below.
                return status(original)
        revised = apply_edits(original, read_json(args.edits)) if args.edits else original
        if (revised["source"] != original["source"] or revised["cast"] != original["cast"]
                or revised["provenance"].get("series") != original["provenance"].get("series")):
            raise ValueError("Resuming an existing book accepts attribution edits only; cast or series changes require a separate output")
        revised = repair_narration_boundaries(revised, progress=print)
        remaining = unassigned_segments(revised)
        print(f"Resuming saved analysis in {directory}; {len(remaining)} unassigned spoken passage(s).")
        if not remaining and revised == original and not audition_preparation_pending(revised):
            if manifest_hash(directory) != original_manifest_hash:
                raise ValueError("Analysis changed while loading the saved book; rerun to use its latest assignments")
            print("Saved analysis is complete; no model calls or analysis changes are needed.")
            return status(original)
        finished = finish_speakers({directory: revised}, {directory: original},
                                   {str(directory): original_manifest_hash}, config)
        if finished[directory] != original:
            print(f"Updated saved analysis and chapter scripts in {directory}.")
        else:
            print("No analysis changes; saved files are unchanged.")
        return status(finished[directory])

    def finish_speakers(revised, saved, receipt, config):
        """Complete, ask and save the remaining speakers of each book; ``{directory: finished document}``.

        ``revised``: each book with any edits applied; ``saved``: each book as read under ``receipt``. The
        model completes what it can, a person is asked the rest (refused at once while a render of the
        book would refuse the save), and audition scripts are prepared again whenever a book keeps them or
        has some pending, so a voice made here gets its script and one an earlier run could not script is
        retried. Every changed book is saved in one speaker-decisions revision. Shared by ``analyze BOOK``
        and ``resolve-speakers``.
        """
        from .analysis_directory import _completed_directory
        from .analysis_revision import manifest_hash, publish, refuse_before_asking, related_directories
        from .audition_scripts import audition_preparation_pending, prepare_document_samples
        from .narration_boundaries import repair_narration_boundaries
        from .speaker_completion import automatic_completion_targets, complete_speakers, unassigned_segments
        settings = config["analysis"]
        directories = related_directories(list(revised))
        if any(manifest_hash(path) != receipt[str(path)] for path in revised):
            # Before any model work or question; the save checks the receipt again.
            raise ValueError("Analysis changed while loading the saved book; rerun to use its latest assignments")
        home = next(path for path in directories if path in revised)   # the earliest book: its cache
        cache = analysis_cache_directory(home, settings["cache_dir"])
        requests = None

        def model():
            nonlocal requests, model_cache
            if requests is None:
                if not config["provider"]["model"]:
                    raise ValueError("Set provider.model in epub-tts-narrator.toml, or select a TOML file with --config")
                model_cache = announce_cache(cache)
                client = provider_client(config["provider"])
                print(f"Resolving speakers with {client.model} at {client.base_url}; selected book passages will "
                      f"be sent to this endpoint.", file=sys.stderr)
                requests = CachedRequests(client, model_cache, repair_attempts=settings["repair_attempts"],
                                          max_request_chars=settings["max_request_chars"], progress=progress)
            return requests

        def samples_wanted(directory, document):
            return "voice_samples" in saved[directory]["provenance"] or audition_preparation_pending(document)
        result, speaker_inputs = {}, {}
        judge = _speaker_judge(config, provider_client)
        for directory in directories:
            if directory not in revised:
                continue
            document = repair_narration_boundaries(revised[directory], progress=print)
            targets = automatic_completion_targets(document, retry_exhausted=True)
            if targets:
                print(f"Checking remaining speakers in {len(targets)} source block(s): {directory}; "
                      "saved assignments will be retained.", file=sys.stderr, flush=True)
                document = complete_speakers(document, model(), workers=min(5, settings["attribution_workers"]),
                                             target_block_ids=targets, retry_unresolved=True, progress=progress)
                document = repair_narration_boundaries(document, progress=print)
            speaker_inputs[directory] = deepcopy(document)
            if unassigned_segments(document):
                refuse_before_asking([directory], "speaker-decisions", action="choosing speakers")
            document = prompt_speaker_decisions(document, book_path=directory, model_client=judge,
                                                decisions_cache=cache,
                                                registry=_completed_directory(directory)[1])
            if samples_wanted(directory, document):
                # Keep successful auditions and retry only missing ones. Optional
                # casting text must not prevent publishing finished book analysis.
                document = prepare_document_samples(document, model(),
                                                    workers=min(5, settings["attribution_workers"]),
                                                    allow_incomplete=True, progress=progress)
            result[directory] = document
        changed = {path: document for path, document in result.items() if document != saved[path]}
        if changed:
            publish(changed, "speaker-decisions", receipt, directories=directories,
                    speaker_decision_inputs={path: speaker_inputs[path] for path in changed})
        return result

    from .command_support import forget_run
    forget_run()
    allow_connection_waits()
    previous_interrupt = _stop_waits_on_interrupt()
    try:
        if args.command == "import-hambook":
            from . import hambook
            output = args.output or Path(f"{args.prepared.resolve().name}.audiobook")
            hambook.import_book(args.prepared, output, configured=load_config(args.config)["hambook"], parser=args.parser,
                                readers=hambook.pairs(args.reader, hambook.check_reader),
                                directions=hambook.pairs(args.direction, hambook.check_direction), progress=progress)
            print(f"Book: {output.resolve()}")
            return 0
        if args.command in {"analyze", "resolve-speakers", "verify-attribution", "refresh-directions",
                            "refresh-voice-profiles"}:
            from .hambook import refuse_analysis
            for path in (*(getattr(args, "directories", None) or []), getattr(args, "directory", None),
                         getattr(args, "input", None), getattr(args, "output", None)):
                if path is not None:
                    refuse_analysis(path, args.command)
        if args.command == "resolve-speakers":
            from .analysis_revision import read_for_revision
            from .speaker_completion import unassigned_segments
            config = load_config(args.config)
            selected = sorted({path.resolve() for path in args.directories})
            from .series_notes import announce
            for path in selected:
                announce(path)
            documents, receipt = {}, {}
            for path in selected:
                documents[path], _, own = read_for_revision(path)
                receipt.update(own)
            finished = finish_speakers(documents, documents, receipt, config)
            if all(finished[path] == documents[path] for path in selected):
                print("No speaker decisions changed; saved files are unchanged.")
            remaining = sum(len(unassigned_segments(document)) for document in finished.values())
            print(f"Speaker completion finished: {remaining} unassigned spoken passage(s) remain.")
            return 2 if remaining else 0
        if getattr(args, "save_notes", None) and args.instructions is None:
            raise ValueError("--save-notes keeps --instructions as notes; give --instructions too")
        if args.command in {"verify-attribution", "refresh-directions"}:
            from .series_notes import announce
            announce(args.directory.resolve())
        if args.command == "verify-attribution":
            from .attribution_verification_command import run_attribution_verification
            return run_attribution_verification(args, load_config(args.config), provider_client, progress)
        if args.command == "refresh-directions":
            from .direction_refresh_command import run_direction_refresh
            return run_direction_refresh(args, load_config(args.config), provider_client, progress)
        if args.command in {"refresh-voice-profiles", "review-ui"}:
            return _run_directory_command(args)
        if args.command == "notes":
            from .tui_support import wants_screen
            notes_config = load_config(args.config)
            if wants_screen(args):
                from .notes_tui import run_notes
                run_notes(args.directory.resolve(), config=notes_config, client_factory=provider_client)
            else:
                from .series_notes import print_notes
                print_notes(args.directory.resolve(), config=notes_config)
            return 0
        directory_mode = (args.command == "analyze" and
                          (args.input.is_dir() or args.output is None or args.output.suffix.lower() != ".json"))
        if args.command == "analyze" and args.instructions is not None:
            if not directory_mode:
                raise ValueError("--instructions needs a book directory, not legacy .json output")
            if args.edits:
                raise ValueError("--instructions cannot be combined with --edits; run them separately")
            if not 1 <= len(args.instructions.strip()) <= 2000:
                raise ValueError("--instructions must be 1-2000 characters")
        if args.command == "analyze" and directory_mode:
            if args.force:
                raise ValueError("--force applies only to legacy .json output; choose a new output directory")
            if args.input.is_dir():
                output = args.input.resolve()
                if args.output is not None and args.output.resolve() != output:
                    raise ValueError("When analyzing an existing book directory, omit --output or use that same directory")
            else:
                output = args.output or default_output(args.input)
            from .analysis_directory import settle_publication
            if output.is_dir() and (settle_publication(output) or not is_unfinished_directory(output)):
                args.output = output.resolve()
                config = load_config(args.config)
                from .series_notes import announce
                announce(args.output)
                return with_name_tags(args.output, config, resume_book(args.output, config))
            # What an unfinished run left resumes below, after source extraction and
            # identity computation prove it belongs to this command.
            args.output = validate_output(output, allow_pending=True)
        if (args.command in {"extract", "analyze", "review-attribution"}
                and args.output.resolve() == resolve_config_path(args.config).resolve()):
            raise ValueError("The output must use a separate path from configuration")
        if (args.command in {"extract", "analyze", "apply", "review-attribution"}
                and not directory_mode and args.output.exists() and not args.force):
            raise FileExistsError(f"Output already exists: {args.output}; choose another path or use --force")
        if args.command == "analyze" and args.strategy is None:
            # Completed books returned above with their saved strategy; only
            # new analyses receive the new-book default.
            args.strategy = "narrator"
        if args.command in {"extract", "plan", "analyze"}:
            config = load_config(args.config)
            include_auxiliary = config["extraction"]["include_auxiliary"] if args.input.suffix.lower() == ".epub" else False
            source = source_from(args.input, include_auxiliary)
            from .chapter_range import for_book, saved_range_of
            # A saved book's own range (plan of an update); a new book takes only the options.
            saved = saved_range_of(args.output or default_output(args.input)) if args.command == "plan" else None
            source = for_book(source, saved, args.first_chapter, args.last_chapter)
            if args.command == "analyze" and args.strategy == "narrator":
                from .front_matter import drop_front_matter
                source = drop_front_matter(source)
            for warning in source["warnings"]:
                print(f"Extraction: {warning}", file=sys.stderr)
            if args.command == "extract":
                write_json(args.output, {"format": "epub-audiobook-source", "version": 1, "source": source}, overwrite=args.force)
                print(f"Extracted {len(source['blocks'])} blocks to {args.output}")
                return 0
            series_path = args.series or config["analysis"]["series_registry"]
            registry = None
            if args.continue_from is not None and series_path is not None:
                raise ValueError("--continue-from cannot be combined with --series or analysis.series_registry")
            if args.command == "plan":
                # Keep explicit registry planning available for legacy JSON
                # workflows; otherwise plan the same directory run as analyze.
                directory_mode = series_path is None
                existing = args.output or default_output(args.input)
                if directory_mode and args.continue_from is None and (existing / "manifest.json").is_file():
                    # Estimate only the chapters a serial update would add.
                    from .book_update import plan_update
                    print(json.dumps(plan_update(existing, source, config), indent=2, ensure_ascii=False))
                    return 0
                if directory_mode:
                    args.output = validate_output(args.output or default_output(args.input), allow_pending=True)
                elif args.output is not None:
                    raise ValueError("For directory planning use --continue-from instead of --series or analysis.series_registry")
            if directory_mode:
                if series_path is not None:
                    raise ValueError("Directory output uses --continue-from for series context; remove --series or analysis.series_registry")
                cache = analysis_cache_directory(args.output, config["analysis"]["cache_dir"])
                output = args.output.resolve()
                if args.continue_from is not None:
                    previous = args.continue_from.resolve()
                    ancestors = [previous, *continuation_directories(previous)]
                    if any(output == ancestor or ancestor in output.parents
                           or cache == ancestor or ancestor in cache.parents
                           for ancestor in ancestors):
                        raise ValueError("Output and cache directories must be outside --continue-from and every ancestor book; "
                                         "prior analyses stay unchanged")
                    # Earlier books' narration voices and changed voices' names are repaired first (oldest first),
                    # so this book links to them and its read knows those voices by name.
                    from .narrator_review import repair_narration_voices
                    from .changed_voices import repair_changed_voice_names
                    for ancestor in reversed(ancestors):
                        _when_free(lambda: repair_narration_voices(ancestor, progress),
                                   f"the narration voices of {ancestor.name}")
                        _when_free(lambda: repair_changed_voice_names(ancestor, progress),
                                   f"the changed voices' names of {ancestor.name}")
                    registry = continuation_registry(args.continue_from, source)
                    if args.command == "analyze":
                        from .series_notes import announce_new_book
                        announce_new_book(previous)
                else:
                    # A pending directory's registry does not exist yet; load_registry
                    # derives the same stable identity it would get on a fresh run.
                    registry = (load_registry(args.output / "series-cast.json")
                                if is_pending_directory(args.output) else fresh_registry(args.output))
            elif args.continue_from is not None:
                raise ValueError("--continue-from requires directory output, not a legacy .json output file")
            elif series_path is not None:
                series_path = Path(series_path)
                protected = [args.input, resolve_config_path(args.config)]
                if args.command == "analyze":
                    protected.append(args.output)
                if any(series_path.resolve() == path.resolve() for path in protected):
                    raise ValueError("The series registry must use a separate path from input, output, and configuration")
                registry = load_registry(series_path)
            if args.command == "plan":
                from .analysis_plan import plan_analysis
                planned = plan_analysis(source, config["analysis"], config["performance_policy"], registry)
                if directory_mode:
                    planned["output_directory"] = str(args.output)
                    planned["continue_from"] = str(args.continue_from.resolve()) if args.continue_from else None
                print(json.dumps(planned, indent=2, ensure_ascii=False))
                return 0
            if not config["provider"]["model"]:
                raise ValueError("Set provider.model in epub-tts-narrator.toml, or select a TOML file with --config")
            client = provider_client(config["provider"])
            print(f"Analyzing with {client.model} at {client.base_url}; book text will be sent to this endpoint.", file=sys.stderr)
            settings = config["analysis"]
            cache = (analysis_cache_directory(args.output, settings["cache_dir"])
                     if directory_mode else Path(settings["cache_dir"] or args.output.parent / ".analysis-cache"))
            model_cache = announce_cache(cache)
            edits = read_json(args.edits) if args.edits else None
            pending = None
            document = None
            resume_index = 0
            if directory_mode:
                edits_fingerprint = fingerprint(edits) if edits is not None else None
                fingerprints = [analysis_options_fingerprint(settings, config["performance_policy"], edits_fingerprint),
                                *equivalent_options_fingerprints(settings, config["performance_policy"],
                                                                 edits_fingerprint)]
                if args.strategy not in (None, "consensus"):
                    # A different strategy must never resume another's checkpoints.
                    fingerprints = [fingerprint([value, args.strategy]) for value in fingerprints]
                options_fingerprint, equivalent = fingerprints[0], fingerprints[1:]
                identity = pending_identity(source, client.identity, options_fingerprint)
                resumed = resume_document(args.output, identity, equivalent,
                                          log=lambda message: print(message, file=sys.stderr))
                if resumed is not None:
                    document, next_stage = resumed
                    resume_index = len(STAGES) if next_stage is None else STAGES.index(next_stage)
                pending = create_pending(args.output, identity, equivalent)

            def begin(stage):
                if pending is not None:
                    pending.begin_stage(stage)

            def complete(stage):
                if pending is not None:
                    pending.complete_stage(stage, document)

            try:
                if resume_index <= 0:
                    begin("analyzed")
                    if args.strategy == "narrator":
                        from .narrator_read import narrated_analyze, settings_notes
                        from .series_notes import for_read as series_notes_for_read
                        from .cast_review import apart_names, kept_apart_records
                        known = {}
                        if args.continue_from is not None:
                            # A person's notes about the earlier books' characters go with them.
                            from .renderer.character_notes import series_character_notes
                            known = series_character_notes(args.continue_from.resolve(), resolve_config_path(args.config),
                                                           warn=lambda message: print(message, file=sys.stderr))
                        document = narrated_analyze(
                            source, client, model_cache, series_registry=registry,
                            policy=config["performance_policy"], workers=settings["attribution_workers"],
                            repair_attempts=settings["repair_attempts"],
                            max_request_chars=settings["max_request_chars"], progress=progress,
                            meter_callback=stream_console.set_progress, character_notes=known,
                            series_notes=(series_notes_for_read(args.continue_from.resolve(), new_book=True)
                                          if args.continue_from is not None else None),
                            kept_apart=(apart_names(kept_apart_records(args.continue_from.resolve()))
                                        if args.continue_from is not None else ()),
                            **settings_notes(settings))
                    else:
                        document = analyze(source, client, model_cache, chunk_chars=settings["chunk_chars"],
                            repair_attempts=settings["repair_attempts"], max_request_chars=settings["max_request_chars"],
                            whole_book_discovery=settings["whole_book_discovery"], attribution_workers=settings["attribution_workers"],
                            identity_consensus=settings["identity_consensus"],
                            attribution_review=settings["attribution_review"],
                            attribution_review_chunk_chars=settings["attribution_review_chunk_chars"],
                            attribution_review_notes=settings["attribution_review_notes"],
                            cast_review_notes=settings["cast_review_notes"],
                            cast_reconciliation_rounds=settings["cast_reconciliation_rounds"],
                            cast_reconciliation_notes=settings["cast_reconciliation_notes"],
                            series_registry=registry,
                            policy=config["performance_policy"], progress=progress,
                            meter=stream_console.set_progress)
                    if edits is not None:
                        document = apply_edits(document, edits)
                    complete("analyzed")
                from .audition_scripts import prepare_document_samples
                sample_requests = CachedRequests(client, model_cache, repair_attempts=settings["repair_attempts"],
                                                 max_request_chars=settings["max_request_chars"],
                                                 progress=progress)
                if resume_index <= 1:
                    # Keep persisted checkpoint names resumable; spelling cleanup is retired.
                    begin("speech-normalized-1")
                    complete("speech-normalized-1")
                if resume_index <= 2:
                    begin("samples-prepared-1")
                    document = prepare_document_samples(document, sample_requests,
                        workers=min(5, settings["attribution_workers"]), allow_incomplete=True,
                        progress=progress)
                    complete("samples-prepared-1")
                if resume_index <= 3:
                    begin("speakers-decided")
                    document = prompt_speaker_decisions(document, book_path=args.output, model_client=_speaker_judge(config, provider_client),
                                                        decisions_cache=model_cache, registry=registry)
                    complete("speakers-decided")
                if resume_index <= 4:
                    begin("speech-normalized-2")
                    complete("speech-normalized-2")
                if resume_index <= 5:
                    # Human choices may make additional real dialogue available. Keep
                    # optional missing auditions pending without another request pass.
                    begin("samples-prepared-2")
                    document = prepare_document_samples(document, None,
                        workers=min(5, settings["attribution_workers"]), allow_incomplete=True,
                        progress=progress)
                    complete("samples-prepared-2")
                if directory_mode:
                    state = publish_directory(document, registry, args.output, export_bundle,
                                              continue_from=args.continue_from,
                                              source_epub=args.input if args.input.suffix.lower() == ".epub" else None)
            except BaseException as error:
                if pending is not None:
                    pending.mark_failed(error, interrupted=isinstance(error, KeyboardInterrupt))
                    pending.close()
                raise
            if pending is not None:
                pending.close()
            if directory_mode:
                print(f"Wrote analysis, chapter scripts, cast, and series continuity to {args.output}")
                print(f"{len(document['segments'])} segments, {len(document['cast']['characters'])} characters; "
                      f"{state['review_count']} advisory notes. Bundle created.")
                if args.edits or not config["analysis"]["check_new_book"]:
                    # (Edits are applied already; the saved-book checks would apply them again.)
                    # An EPUB without an author is still given one from its own pages, or asked.
                    from .author_review import review_author
                    _when_free(lambda: review_author(args.output, config, provider_client, progress),
                               "who wrote the book")
                    from .chapter_titles import review_chapter_titles
                    _when_free(lambda: review_chapter_titles(args.output, config, provider_client, progress),
                               "the chapter titles")
                    # Its proposed groups are set up as several voices, as the checks would.
                    from .group_setup import set_up_groups
                    if _when_free(
                            lambda: set_up_groups(args.output, config, provider_client, progress), "the groups' voices"):
                        from .analysis_directory import _completed_directory
                        document = _completed_directory(args.output)[0]
                    # The narration's readers, as the read found them, are applied the same way.
                    from .narrator_review import review_narrators
                    if _when_free(
                            lambda: review_narrators(args.output, config, provider_client, progress), "the narrators"):
                        from .analysis_directory import _completed_directory
                        document = _completed_directory(args.output)[0]
                    return with_name_tags(args.output, config, _speaker_completion_status(document))
                # The checks a rerun makes run now, once, so one analyze is enough to trust.
                return with_name_tags(args.output, config, resume_book(args.output, config, after_fresh=True))
            write_json(args.output, document, overwrite=args.force)
            if registry is not None:
                save_registry(series_path, registry, document)
            state = readiness(document)
            print(f"Wrote {len(document['segments'])} segments, {len(document['cast']['characters'])} characters; {state['review_count']} advisory notes. {args.output}")
            return _speaker_completion_status(document)
        if args.command == "validate":
            state = readiness(read_json(args.input))
            print(json.dumps(state, indent=2))
            return 1 if state["errors"] else (2 if args.ready and not state["ready"] else 0)
        document = read_analysis(args.input)
        if args.command == "review-attribution":
            config = load_config(args.config)
            if not config["provider"]["model"]:
                raise ValueError("Set provider.model in epub-tts-narrator.toml, or select a TOML file with --config")
            settings = config["analysis"]
            protected = [resolve_config_path(args.config)]
            if settings["series_registry"] is not None:
                protected.append(Path(settings["series_registry"]))
            if any(args.output.resolve() == path.resolve() for path in protected):
                raise ValueError("The reviewed analysis must use a separate path from configuration and series registry")
            client = provider_client(config["provider"])
            print(f"Reviewing attribution with {client.model} at {client.base_url}; book text will be sent to this endpoint.", file=sys.stderr)
            model_cache = announce_cache(settings["cache_dir"] or args.output.parent / ".epub-audiobook-cache")
            requests = CachedRequests(client, model_cache,
                                      repair_attempts=settings["repair_attempts"],
                                      max_request_chars=settings["max_request_chars"],
                                      progress=progress)
            result = audit_attribution(document, requests, workers=min(5, settings["attribution_workers"]),
                                       review_chunk_chars=settings["attribution_review_chunk_chars"],
                                       review_notes=settings["attribution_review_notes"] or settings["cast_review_notes"],
                                       progress=progress)
            from .narration_boundaries import repair_narration_boundaries
            result = repair_narration_boundaries(result, progress=print)
            write_json(args.output, result, overwrite=args.force)
            print(f"Saved attribution review to {args.output}; {readiness(result)['review_count']} review items remain")
        elif args.command == "series-import":
            if args.series.resolve() == args.input.resolve():
                raise ValueError("The series registry must not replace the original analysis")
            if args.output:
                if args.output.resolve() in {args.series.resolve(), args.input.resolve()}:
                    raise ValueError("The linked analysis must use a separate output path")
                if args.output.exists() and not args.force:
                    raise FileExistsError("The linked analysis output already exists; choose another path or use --force")
            registry = load_registry(args.series)
            linked = link_analysis(document, registry)
            if args.output:
                write_json(args.output, linked, overwrite=args.force)
            save_registry(args.series, registry, linked)
            print(f"Registered {len(linked['cast']['characters'])} characters in series {registry['series_id']}; "
                  f"{readiness(linked)['review_count']} review items. Original analysis preserved.")
        elif args.command == "review":
            print(json.dumps({"source_fingerprint": fingerprint(document["source"]),
                              "cast_fingerprint": fingerprint(document["cast"]),
                              "items": review_items(document)}, indent=2, ensure_ascii=False))
        elif args.command == "apply":
            result = apply_edits(document, read_json(args.edits))
            write_json(args.output, result, overwrite=args.force)
            print(f"Saved corrections to {args.output}; {readiness(result)['review_count']} review items remain")
        elif args.command == "export":
            state = export_bundle(document, args.output, allow_review=args.allow_review,
                                  source_epub_from=args.input.parent if args.input.name == "analysis.json" else None)
            print(f"Exported bundle to {args.output}; {state['review_count']} advisory notes.")
            return _speaker_completion_status(document)
        return 0
    except (ValueError, OSError, ProviderError, KeyError, TypeError, IndexError, RecursionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        resume_guidance()
        return 1
    except KeyboardInterrupt:
        from .command_support import resume_hint
        if resume_hint() is not None:
            print("Interrupted. " + resume_hint(), file=sys.stderr)
        else:
            print("Interrupted. Completed model requests remain cached; checkpointed analysis progress "
                  "is kept in the output directory; rerun the same command to resume.", file=sys.stderr)
            resume_guidance()
        return 130
    finally:
        if previous_interrupt is not None:
            signal.signal(signal.SIGINT, previous_interrupt)
        if sys.stderr is stream_console:
            sys.stderr = original_stderr
        set_default_stream_observer(previous_observer)
        activate(previous_console)
        stream_console.close()
