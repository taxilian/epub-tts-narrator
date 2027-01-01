"""Verified audiobook rendering with local and remote speech workers."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import re
import shutil
import sys

from epub_tts_narrator.provider import ProviderError

from .bundle import load_bundle, make_plan
from .config import VOICE_DESIGNERS, load_config, select_voice_designer
from .book_context import earlier_stores, resolve_book_config, voice_store
from .diagnostics import configured_secrets, format_fatal
from .runpod_api import RunpodAmbiguousOutcome


# Long-running commands that open the full-screen run shell on an interactive
# terminal (with the optional tui extra and without --plain).
SHELL_COMMANDS = frozenset({"render", "assemble", "import-voices", "create-voices"})
# Bulk casting runs in the shell too; a rerun of regenerate-all would replace
# every voice again, so only the others offer R to resume.
CAST_SHELL_ACTIONS = {"generate-missing": True, "prepare-samples": True, "normalize-samples": True,
                      "regenerate-all": False}


# What each book command does, for --help and the web's command list.
COMMAND_HELP = {
    "plan": "Show the render plan: chapters, chunks and voices, without rendering",
    "cache-report": "Report which takes a render would reuse and which it would make",
    "render": "Render the audiobook: verified takes, chapters and the published M4B",
    "assemble": "Build the chapters and the M4B again from verified takes, without new speech",
    "refresh-metadata": "Write the published audiobook's title, authors, chapters and cover again",
    "cleanup": "Delete intermediate render files a resumable render no longer needs",
    "prune": "Delete superseded render audio (voices, chapters, takes) the next render does not reuse",
    "convert-flac": "Keep an older book's WAV audio as FLAC, byte for byte",
    "history-echoes": "Find takes that repeat a heard history turn instead of their own words",
    "voices": "List the book's voices and their recordings",
    "create-voices": "Make every voice the book still needs a recording for",
    "import-voice": "Use a recording you have as one voice's reference",
    "import-voices": "Reuse another book's voices for characters with the same names",
    "cast": "Cast the book's voices: listen, generate, edit and accept",
    "add-shared-voice": "Make a shared voice from recordings of a person, which any book can then use",
    "voice-aliases": "Let one voice read for another, or stop sharing a voice",
    "prepare-performance": "Plan expressive performance controls for chosen chapters",
    "compare-performance": "Render one chapter with and without the performance plan, side by side",
    "pronunciations": "Review, set or play pronunciation choices",
    "pronounce": "Choose how a name or invented word is said, by listening",
    "pronounce-name": "Choose how a name or invented word is said, by listening (same as pronounce)",
    "take-feedback": "Write the takes you judged differently from verification, for later study",
    "accents": "Choose each character's accent, grouped by where they come from",
    "doctor": "Check that rendering is set up: tools, models and packages",
}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("plan", "cache-report", "render", "assemble", "refresh-metadata", "cleanup", "prune", "convert-flac", "history-echoes", "voices", "create-voices", "import-voice", "import-voices", "cast", "voice-aliases", "prepare-performance", "compare-performance", "pronunciations", "pronounce", "pronounce-name", "take-feedback", "accents"):
        command = commands.add_parser(name, help=COMMAND_HELP[name])
        if name == "render":
            command.add_argument("bundle", type=Path, nargs="+",
                                 help="One book directory, or several books rendered in order through one queue")
        elif name == "prune":
            command.add_argument("bundle", type=Path, nargs="+", help="One or more book directories to clean up")
        elif name == "convert-flac":
            command.add_argument("bundle", type=Path, nargs="+", help="One or more book directories to convert")
        else:
            command.add_argument("bundle", type=Path)
        command.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
        if name in SHELL_COMMANDS:
            from epub_tts_narrator.tui_support import add_plain_option
            add_plain_option(command)
        if name in {"prepare-performance", "compare-performance"}:
            command.set_defaults(work_dir=None, output=None, epub=None)
            command.add_argument("--plan-file", type=Path, help="Performance-plan JSON (default: BOOK/performance-plan.json for preparation; COMPARISON/performance-plan.json for comparison)")
        else:
            command.add_argument("--work-dir", type=Path, help="Book-specific cache directory (default: BOOK/render-work)")
            command.add_argument("-o", "--output", type=Path, help="Book-specific audio output (default: BOOK/audiobook)")
            command.add_argument("--epub", type=Path, help="Original EPUB for cover and metadata (default: source saved by analyze)")
        if name == "prepare-performance":
            command.add_argument("--chapters", required=True, help="Manifest chapter numbers or ranges to plan, e.g. 1, start-3, or 39-end")
        if name == "compare-performance":
            command.add_argument("--chapter", type=int, required=True, help="One manifest chapter number to compare")
            command.add_argument("--directory", type=Path, required=True, help="Separate comparison directory, outside the original book and render caches")
            command.add_argument("--prepare-only", action="store_true", help="Freeze source/voices and prepare expressive controls without loading synthesis or ASR models")
            command.add_argument("--local", action="store_true", help="Use the configured local engine and ASR; ignore remote chapter and render-pool workers for this comparison")
        if name in {"plan", "cache-report", "render", "assemble"}:
            command.add_argument("--chapters", help="Manifest chapter numbers or ranges, e.g. start-3,5,39-end (start=first, end=last; default: all)")
            command.add_argument("--allow-review", action="store_true", default=None,
                                 help="Compatibility option; review notes are advisory and need no override")
        if name in {"plan", "render", "assemble"}:
            command.add_argument("--performance-plan", type=Path,
                                 help="Prepared scoped performance JSON; implies expressive mode")
            command.add_argument("--performance-mode", choices=("legacy", "expressive"),
                                 help="Performance conditioning (default: configured mode, normally legacy)")
        if name in {"render", "assemble"}:
            command.add_argument("--chapter-format", choices=("m4a", "mp3"),
                                 help="Individual chapter format (default: configured format, normally m4a)")
            command.add_argument("--censor", action=argparse.BooleanOptionalAction, default=None,
                                 help="Override optional audio censorship for this output; saved speech and voices stay unchanged")
            command.add_argument("--chapters-only", action="store_true",
                                 help="Save chapter audio without packaging the M4B")
        if name == "render":
            command.add_argument("--remote", action="store_true",
                                 help="Render through the managed Runpod chapter service: reuse the running "
                                      "service or bootstrap one; its idle monitor stops the compute later")
            command.add_argument("--no-local", action="store_true",
                                 help="Start with the local render-pool worker turned off, so speech is made on "
                                      "the remote workers ([render_pool].workers with type = \"fish_http\") and "
                                      "this Mac loads no TTS engine; o in the run shell turns it on later. "
                                      "Recognition and verification still run where configured")
        if name == "cache-report":
            command.add_argument("--max-examples", type=int, default=10,
                                 help="Maximum cache-miss examples in the read-only JSON report (default: 10)")
        if name == "cleanup":
            command.add_argument("--dry-run", action="store_true",
                                 help="List removable files and space savings without deleting anything")
            command.add_argument("--discard-render-cache", action="store_true",
                                 help="Also delete accepted speech and chapter caches; future rendering regenerates speech. Never deletes voice samples or finished audiobooks")
        if name == "prune":
            command.add_argument("--only", metavar="GROUPS",
                                 help="Comma-separated groups to clean: voices, chapters, clips (default: all three)")
            command.add_argument("--dry-run", action="store_true", help="Show what would be deleted; delete nothing")
            command.add_argument("--yes", action="store_true", help="Delete without asking for confirmation")
            command.add_argument("--json", action="store_true", help="Print the full report, every file listed, as JSON")
        if name == "convert-flac":
            command.add_argument("--only", metavar="GROUPS",
                                 help="Comma-separated groups to convert: clips, chapters, mixes, previews, casting, voices, other (default: all)")
            command.add_argument("--dry-run", action="store_true", help="Count the WAV files; convert nothing")
            command.add_argument("--yes", action="store_true", help="Convert without asking for confirmation")
            command.add_argument("--json", action="store_true", help="Print the full report as JSON")
        if name == "history-echoes":
            command.add_argument("--retire", action="store_true",
                                 help="Rename each published history-echo take's files out of the way (never deletes) "
                                      "so the next render regenerates those lines")
            command.add_argument("--json", action="store_true", help="Print the full report as JSON")
        if name == "voice-aliases":
            command.add_argument("--set", dest="alias_assignments", nargs=2, action="append", default=[],
                                 metavar=("SOURCE", "TARGET"), help="Share TARGET's voice for SOURCE in this book and descendants")
            command.add_argument("--remove", dest="alias_removals", action="append", default=[], metavar="SOURCE",
                                 help="Remove a local mapping, restoring any inherited or automatic mapping")
        if name == "pronunciations":
            command.add_argument("--action", default="review",
                                 choices=("review", "list", "set", "ignore", "reset", "play", "migrate"),
                                 help="Review pronunciation candidates, audition corrections, or save a book-local choice")
            command.add_argument("--word", help="Exact written word, including case (e.g. Qarm)")
            command.add_argument("--class", dest="pronunciation_class", choices=("name", "special"))
            command.add_argument("--name-id", help="Book-local N<number> from existing name-script annotations")
            correction = command.add_mutually_exclusive_group()
            correction.add_argument("--say-as", help="Literal readable respelling (e.g. Quarm); set saves it and play auditions it")
            correction.add_argument("--phonemes", help="Advanced: CMU Arpabet phonemes, with stress digits if needed")
        if name in {"pronounce", "pronounce-name", "pronunciations"}:
            from epub_tts_narrator.tui_support import add_plain_option
            add_plain_option(command)
        if name in {"pronounce", "pronounce-name"}:
            command.description = ("Choose how a name or invented word is pronounced by listening to test sentences "
                                   "(model guess, then accept, revise with instructions, or edit phonemes), and which "
                                   "parts of speech get that reading; then tag those uses in the book for rendering. "
                                   "Without WORD, tag every defined or inherited word still untagged in this book. "
                                   "pronounce-name is the same command.")
            command.add_argument("name", nargs="?", metavar="WORD", help="The word as written, e.g. Salvatore or Yarran")
            command.add_argument("sound", nargs="?", metavar="HOW_IT_SOUNDS",
                                 help="How the word should sound, in your own words; the model turns it into phonemes, "
                                      "e.g. 'sal-vuh-TORE, no ee at the end'")
            command.add_argument("--as", dest="parts_of_speech", metavar="PARTS",
                                 help="Parts of speech that get the reading: proper noun, common noun, adjective, verb, "
                                      "adverb, interjection, or all (comma-separated). Default: all for an invented "
                                      "spelling, proper noun for an ordinary English word")
            command.add_argument("--phonemes", help="Start from these CMU Arpabet phonemes, e.g. 'S AE2 L V AH0 T AO1 R'; "
                                                    "' | ' splits consecutive groups, e.g. 'M AY1 L | K IY1'")
            transfer = command.add_mutually_exclusive_group()
            transfer.add_argument("--export", type=Path, metavar="FILE",
                                  help="Write this book's confirmed pronunciations (including inherited ones) to a "
                                       "YAML file, then stop")
            transfer.add_argument("--import", dest="import_file", type=Path, metavar="FILE",
                                  help="Confirm the pronunciations in a YAML file (from --export) in this book, then "
                                       "tag their uses; a word this book already chose differently is kept unless "
                                       "--replace")
            command.add_argument("--replace", action="store_true",
                                 help="With --import: replace this book's own different choices")
            command.add_argument("--local-only", action="store_true",
                                 help="With --export: only this book's own choices, not inherited ones")
            command.add_argument("--say-as", dest="say_as", metavar="SPELLING",
                                 help="Say the word as this spelling instead of phonemes, e.g. mile-key")
            command.add_argument("--voice-id", help="Saved voice for the test sentence (default: the voice that says the name most)")
            command.add_argument("--tag-only", action="store_true", help="Skip listening; tag uses of an already confirmed name")
            command.add_argument("--review-tags", action="store_true", help="Also check each model tagging decision yourself")
            command.add_argument("--list", action="store_true", help="Show defined names and their tagging status")
            command.add_argument("--remove", action="store_true",
                                 help="Remove this book's own pronunciation (and draft) for NAME; books continued from it stop inheriting it")
        if name == "take-feedback":
            command.description = ("Write the takes a person judged differently from automatic verification "
                                   "(rejected but good, or passed but bad), with what was expected and heard, "
                                   "for work on detection.")
            command.add_argument("--file", type=Path, dest="feedback_file",
                                 help="Where to write the review (default: BOOK/render-work/take-feedback-review.json)")
            command.add_argument("--all", action="store_true", dest="feedback_all",
                                 help="Also include takes where the person agreed with verification")
        if name == "accents":
            command.description = ("Reassign every voice's accent for this book: the text model groups the cast by "
                                   "where they come from and gives each group a distinct real-world accent. Cues a "
                                   "person chose and accents inherited from earlier books are kept.")
            command.add_argument("--instructions", help="Guidance for the accents, e.g. \"the northern clans sound "
                                 "Scandinavian, the imperial court Italian\"; a terminal asks which parts to keep as "
                                 "series notes (books whose old accent guidance was not moved into notes save it there)")
            command.add_argument("--save-notes", choices=("series", "book"),
                                 help="Keep --instructions as series notes without asking (series: from this book on; "
                                      "book: this book only)")
            command.add_argument("--apply", action="store_true", help="Save without asking")
            command.add_argument("--resume", metavar="RUN_ID", help="Finish an interrupted run without new requests")
            from epub_tts_narrator.tui_support import add_plain_option
            add_plain_option(command)
            command.add_argument("--keep", action="store_true",
                                 help="Keep this book's current accents and only record each group's origin and "
                                      "reason (for books assigned before reasons were saved)")
        if name == "import-voices":
            command.description = ("Reuse another book's chosen voices for the same characters (matched by name, "
                                   "not voice ID), e.g. after re-analyzing a book from a cleaner EPUB. Voices this "
                                   "book already chose are kept; unmatched ones are listed for cast.")
            command.add_argument("--from", dest="source_book", type=Path, required=True, metavar="OTHER_BOOK",
                                 help="Analyzed book directory whose voices to reuse")
            command.add_argument("--dry-run", action="store_true",
                                 help="Show which voices would be imported, without loading models")
        if name == "import-voice":
            command.add_argument("--voice-id", required=True)
            command.add_argument("--audio", type=Path, required=True)
            command.add_argument("--transcript", type=Path, required=True,
                                 help="UTF-8 file containing the exact reference recording transcript")
        if name == "cast":
            from epub_tts_narrator.tui_support import add_plain_option
            add_plain_option(command)
            command.add_argument("--voice-designer", choices=VOICE_DESIGNERS,
                                 help="Override voice creation (default: Gemini when configured, otherwise local, "
                                      "which is Drama 3; qwen3, fireredtts3, moss and zonos3 also run on this Mac)")
            command.add_argument("--action", default="interactive",
                                 choices=("interactive", "list", "prepare-samples", "refresh-prompts", "normalize-samples", "generate", "generate-missing", "regenerate-all", "edit", "play", "accept", "recover", "prune"),
                                 help="Default: interactive voice casting; refresh-prompts rewrites draft descriptions and scripts using the analysis model")
            command.add_argument("--prune", dest="action", action="store_const", const="prune",
                                 help="Delete the voices that started in this book and have no line in it, without "
                                      "asking (same as --action prune). Voices from an earlier book, or that a later "
                                      "book uses, stay; the saved book is backed up")
            command.add_argument("--include-inherited", action="store_true",
                                 help="Also replace inherited voices with book-local overrides (--action regenerate-all)")
            command.add_argument("--voice-id")
            command.add_argument("--candidate-id")
            command.add_argument("--prompt-file", type=Path, help="UTF-8 voice description for the next generation")
            command.add_argument("--text-file", type=Path, help="UTF-8 spoken sample text for the next generation")
            command.add_argument("--speech-traits", help="Book-local accent/cadence traits for passages; empty text clears them (--action edit or generate)")
            command.add_argument("--accent", help="Short accent cue said before every line in this voice, e.g. \"heavy Brooklyn accent\"; empty text clears it (--action edit or generate)")
            command.add_argument("--pitch", type=int,
                                 help="A changed voice's pitch shift in semitones for its next clone, e.g. -3 (lower) or 2 (higher); 0 clones from the base recording unshifted (--action edit or generate)")
            command.add_argument("--attempt-file", type=Path,
                                 help="Saved attempt JSON to recheck without resynthesis (--action recover)")
            command.add_argument("--keep-unselected", action="store_true",
                                 help="Save a recovered take without changing the active voice (--action recover)")
    merge = commands.add_parser(
        "merge-characters", description=(
            "Say two cast entries are the same character: every line of the absorbed entry becomes the kept "
            "entry's line, its names become aliases, and it leaves the cast (also in later books of the series). "
            "Unlike sharing a voice (cast d, voice-aliases), this changes the book's identities. Shows the change "
            "and asks before saving."))
    merge.add_argument("bundle", type=Path)
    merge.add_argument("first", metavar="CHARACTER", help="A name, alias, character ID or voice ID")
    merge.add_argument("second", metavar="OTHER", help="The other character, named the same ways")
    merge.add_argument("--keep", metavar="CHARACTER",
                       help="Which of the two survives, with its voice, description and accent (default: the one "
                            "with an accepted voice, else the one with more lines)")
    merge.add_argument("--name", help="The merged character's name: one of the two entries' names or aliases "
                                      "(default: the kept entry's name)")
    merge.add_argument("--yes", action="store_true", help="Merge without asking")
    merge.add_argument("--dry-run", action="store_true", help="Show the change; save nothing")
    merge.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    merge.set_defaults(work_dir=None, output=None, epub=None)
    rename = commands.add_parser(
        "rename-character", description=(
            "Give a cast character a new name, for example to fix a misspelled name you typed. The old name stays "
            "as an alias when the book's text uses it. Later books of the series that still use the old name follow; "
            "the voice and every line stay, so nothing is rendered again. Shows the change and asks before saving. "
            "A character's changed voice (an inner dragon heard in its dragon-man voice) is named the same way, by "
            "its voice ID: a later book's read then gives lines by that name to the changed voice."))
    rename.add_argument("bundle", type=Path)
    rename.add_argument("character", metavar="CHARACTER",
                        help="A name, alias, character ID or voice ID, or a changed voice's voice ID or name")
    rename.add_argument("name", metavar="NEW_NAME", help="The character's new name")
    rename.add_argument("--yes", action="store_true", help="Rename without asking")
    rename.add_argument("--dry-run", action="store_true", help="Show the change; save nothing")
    rename.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    rename.set_defaults(work_dir=None, output=None, epub=None)
    doctor = commands.add_parser("doctor", help=COMMAND_HELP["doctor"])
    doctor.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    serve = commands.add_parser("serve", help="Serve local Drama 3 through a Fish-compatible /v1/tts endpoint")
    serve.add_argument("--config", type=Path, help="Global TOML settings; a missing server.api_key is generated and saved here")
    serve.add_argument("--host", help="Listen address (default: server.host, normally 0.0.0.0; use 127.0.0.1 for loopback only)")
    serve.add_argument("--port", type=int, help="Listen port (default: server.port, normally 8080)")
    serve.add_argument("--batch-rows", type=int, help="Concurrent decode rows for this server invocation")
    serve.add_argument("--idle-timeout", type=float, help="Idle seconds before this server invocation exits")
    recorded = commands.add_parser("add-shared-voice", help=COMMAND_HELP["add-shared-voice"], description=(
        "Make a shared voice from recordings of a person: up to three audio files, each with the words read in it. The "
        "recordings are the voice; no voice designer and no speech model is used. In the web page, the shared voices' "
        "cast can record them."))
    from .recorded_voices import add_arguments
    add_arguments(recorded)
    recorded.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    local_server = commands.add_parser(
        "local-server", help="Show, unload, stop or restart the local speech server that render, cast and pronounce share")
    local_server.add_argument("action", nargs="?", choices=("status", "unload", "stop", "restart"), default="status")
    local_server.add_argument("--force", action="store_true", help="Stop it even while it is working")
    local_server.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml; legacy fallback: ./epub-audiobook.toml)")
    chapters = commands.add_parser("serve-chapters", help="Serve resumable chapter jobs with compressed audio artifacts")
    chapters.add_argument("--config", type=Path, help="Global TOML file containing [chapter_server] and renderer settings")
    chapters.add_argument("--maintenance", action="store_true",
                          help="Serve health, voice, and status APIs without accepting or running chapter jobs")
    from .runpod import add_parser as add_runpod_parser
    add_runpod_parser(commands)
    from epub_tts_narrator.web.command import add_parser as add_web_parser
    add_web_parser(commands)
    return root


def chapter_numbers(value, maximum):
    """Expand bounded manifest ranges in source order, ignoring duplicate entries."""
    selected = set()
    aliases = {"start": 1, "end": maximum}
    for part in value.split(","):
        match = re.fullmatch(r"([0-9]+|start|end)(?:\s*-\s*([0-9]+|start|end))?", part.strip(), re.IGNORECASE)
        if match is None:
            raise ValueError("--chapters must contain chapter numbers, start/end, or ranges, such as start-3,5-end")
        first, last = match[1].lower(), (match[2] or match[1]).lower()
        start = aliases[first] if first in aliases else int(first)
        end = aliases[last] if last in aliases else int(last)
        if not 1 <= start <= end <= maximum:
            raise ValueError(f"--chapters entries must be ascending ranges within 1-{maximum}")
        selected.update(range(start, end + 1))
    return sorted(selected)


def doctor(config):
    from .drama3_models import DEFAULT_DRAMA3_MODEL, get_drama3_model, supports_mlx_audio_drama3

    if config.get("remote_chapters", {}).get("url"):
        checks = {key: shutil.which(config["render"][key]) for key in ("ffmpeg", "ffprobe")}
        return {"ready": all(checks.values()), "checks": checks, "packages": {},
                "note": "Remote chapter mode needs no local synthesis or ASR model. Service connectivity is checked when rendering."}
    workers = config.get("render_pool", {}).get("workers", [])
    remote_only = bool(workers) and all(worker["type"] != "local" for worker in workers)
    recognizer = config["verification"].get("type", "mlx_whisper")
    faster_whisper = recognizer == "faster_whisper"
    packages = ["drama3-mlx", "mlx", "mlx-audio", *(["mlx-whisper"] if recognizer == "mlx_whisper" else [])]
    if faster_whisper:
        packages = ["faster-whisper", "ctranslate2", "tokenizers", "av"]
        if not remote_only and config["engine"]["type"] == "drama3_mlx":
            selected = get_drama3_model(config["engine"].get("model", DEFAULT_DRAMA3_MODEL))
            packages += ["mlx", "mlx-audio" if selected.runtime == "mlx_audio" else "drama3-mlx"]
        if config.get("voice_design", {}).get("type") == "qwen3_mlx":
            packages += ["mlx", "mlx-audio"]
    dependencies = {}
    for name in dict.fromkeys(packages):
        try:
            dependencies[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = None
    checkpoint = Path(config["engine"]["checkpoint"]) if config["engine"]["checkpoint"] else None
    verifier = Path(config["verification"]["model"])
    checks = {
        "ffmpeg": shutil.which(config["render"]["ffmpeg"]),
        "ffprobe": shutil.which(config["render"]["ffprobe"]),
        "drama_config": checkpoint is not None and (checkpoint / "config.json").is_file(),
        "drama_codec": checkpoint is not None and (checkpoint / "codec.pth").is_file(),
        "drama_index": checkpoint is not None and (checkpoint / "model.safetensors.index.json").is_file(),
        "whisper_config": (verifier / "config.json").is_file(),
        "whisper_weights": bool(list(verifier.glob("*.safetensors"))) or (verifier / "weights.npz").is_file(),
    }
    if recognizer == "mlx_cohere":
        from .cohere_asr import FILES, weight_files
        checks = {name: value for name, value in checks.items() if not name.startswith("whisper_")}
        checks.update({"recognizer_files": all((verifier / name).is_file() for name in FILES),
                       "recognizer_weights": bool(weight_files(verifier))})
    if faster_whisper:
        from .model_setup import faster_whisper_model_files
        checks.update({"whisper_" + name: present
                       for name, present in faster_whisper_model_files(verifier).items()})
    reference_model = config["verification"].get("reference_model")
    reference_verification = {"configured": reference_model is not None,
                              "model": reference_model, "available": None}
    if reference_model is not None:
        reference = Path(reference_model)
        checks["reference_asr_config"] = (reference / "config.json").is_file()
        checks["reference_asr_weights"] = any(
            candidate.is_file() for candidate in reference.glob("*.safetensors"))
        reference_verification["available"] = (
            checks["reference_asr_config"] and checks["reference_asr_weights"])
        if faster_whisper:
            reference_files = faster_whisper_model_files(reference)
            checks.update({"reference_asr_" + name: present for name, present in reference_files.items()})
            reference_verification["available"] = all(reference_files.values())
    if config.get("voice_design", {}).get("type") == "qwen3_mlx":
        designer = Path(config["voice_design"]["checkpoint"])
        checks["voice_design_weights"] = bool(list(designer.glob("*.safetensors")))
        checks["voice_design_tokenizer"] = (
            (designer / "speech_tokenizer" / "config.json").is_file()
            and bool(list((designer / "speech_tokenizer").glob("*.safetensors")))
        )
        try:
            checks["voice_design_config"] = json.loads(
                (designer / "config.json").read_text()).get("tts_model_type") == "voice_design"
        except (OSError, ValueError):
            checks["voice_design_config"] = False
    if checks["drama_index"]:
        try:
            index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
            checks["drama_shards"] = all((checkpoint / name).is_file() for name in set(index["weight_map"].values()))
        except (ValueError, KeyError, TypeError):
            checks["drama_shards"] = False
    else:
        checks["drama_shards"] = False
    model_problem = None
    if remote_only:
        checks = {key: value for key, value in checks.items() if not key.startswith("drama_")}
        dependencies.pop("drama3-mlx", None)
    elif config["engine"]["type"] != "drama3_mlx":
        from .engines import engine_entry_points

        checks = {key: value for key, value in checks.items() if not key.startswith("drama_")}
        dependencies.pop("drama3-mlx", None)
        matches = engine_entry_points(config["engine"]["type"])
        checks["tts_plugin_installed"] = len(matches) == 1
    else:
        selected = get_drama3_model(config["engine"].get("model", DEFAULT_DRAMA3_MODEL))
        if selected.runtime == "mlx_audio":
            from .model_setup import ModelSetupError, engine_checkpoint_missing

            dependencies.pop("drama3-mlx", None)
            checks = {key: value for key, value in checks.items() if not key.startswith("drama_")}
            checks["mlx_audio_drama3_version"] = supports_mlx_audio_drama3(dependencies["mlx-audio"])
            try:
                missing = engine_checkpoint_missing(config["engine"])
                checks["drama_checkpoint"] = not missing
                if missing:
                    model_problem = "Missing: " + ", ".join(missing)
            except (ModelSetupError, ValueError) as exc:
                checks["drama_checkpoint"] = False
                model_problem = str(exc)
        else:
            from .engines import DRAMA3_RUNTIME_VERSION

            checks["drama_runtime_version"] = dependencies.get("drama3-mlx") == DRAMA3_RUNTIME_VERSION
    if any(worker["type"] == "fish_http" for worker in workers):
        try:
            dependencies["msgpack"] = metadata.version("msgpack")
        except metadata.PackageNotFoundError:
            dependencies["msgpack"] = None
    # Voice designers that run on this Mac are optional: each is ready, or says how to install it.
    from .local_designers import SPECS, not_installed
    designers = {name: not_installed(name, {**spec.settings, **config.get(name, {})}) or "installed"
                 for name, spec in SPECS.items()}
    chosen = config.get("voice_design", {}).get("type")
    if chosen in designers:
        checks["voice_designer"] = designers[chosen] == "installed"
    return {"ready": all(checks.values()) and all(dependencies.values()),
            "checks": checks, "packages": dependencies, "local_voice_designers": designers,
            "model_problem": model_problem,
            "reference_verification": reference_verification,
            "note": ("Checks installed files; a real generation test is still needed to exercise the configured inference backends."
                     if faster_whisper else "Checks installed files; a real generation test is still needed to exercise Metal.")}


def _resume_books(argv, books):
    """For the run shell's R after a render: render again only the books that did not finish.

    Books a person added in the shell are part of the run too: the shell's
    book list (``key``: the path each was queued with) decides, in its order.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    paths = {Path(book) for book in books}
    options = [token for token in argv[1:] if token.startswith("-") or Path(token) not in paths]

    def resume(model, chosen=None):
        # A finished book, or one a person cancelled, is not run again.
        names = set(chosen or [name for name, state in model.book_states.items()
                               if state["state"] not in ("done", "cancelled")])
        listed = [str(state.get("key") or name) for name, state in model.book_states.items() if name in names]
        selected = list(dict.fromkeys([*(str(book) for book in books if Path(book).name in names), *listed]))
        if not selected or [Path(book) for book in selected] == [Path(book) for book in books]:
            return None
        options_only = [token for token in options if token != "--"]
        return [argv[0], *options_only, "--", *selected]
    return resume


# Commands that may load a Drama 3 model of their own (not through the shared local server) unless remote.
_MODEL_COMMANDS = frozenset({"render", "assemble", "create-voices", "import-voice", "import-voices", "pronounce",
                             "pronounce-name", "prepare-performance", "compare-performance", "accents"})
_CAST_MODEL_ACTIONS = frozenset({"interactive", "generate", "generate-missing", "regenerate-all", "recover",
                                 "prepare-samples", "normalize-samples"})


def _main_again(argv, **kwargs):
    """``main``, looked up when a run shell resumes a command (not when its spec was made)."""
    return main(argv, **kwargs)


def shell_spec(args, argv=None):
    """How this parsed command runs under the run shell or a web job (``shell_spec.ShellSpec``).

    Every command is a job. The interactive ones show their own screen in
    the front end (layout ``surface``, ``tui_support.active_surface_host``):
    ``cast BOOK``, ``accents BOOK`` (without ``--apply``), ``pronounce`` (not
    its list/export/import/remove) and the pronunciation queue.
    """
    from epub_tts_narrator.shell_spec import RENDERER_EXITS, ShellSpec
    argv = list(sys.argv[1:] if argv is None else argv)
    bundles = getattr(args, "bundle", None)
    books = tuple(Path(book) for book in (bundles if isinstance(bundles, list) else [bundles]) if book)
    action = getattr(args, "action", None)
    cast_bulk = args.command == "cast" and action in CAST_SHELL_ACTIONS
    title = f"{args.command} — " + ", ".join(book.name for book in books)
    if cast_bulk:
        title = f"cast {action} — " + books[0].name
    remote = bool(getattr(args, "remote", False))
    loads_model = not remote and (args.command in _MODEL_COMMANDS or args.command == "cast" and action in _CAST_MODEL_ACTIONS)
    surface = (args.command == "cast" and action == "interactive"
               or args.command == "accents" and not getattr(args, "apply", False)
               or args.command in {"pronounce", "pronounce-name"} and not any(
                   getattr(args, name, None) for name in ("list", "export", "import_file", "remove"))
               or args.command == "pronunciations" and action == "review")
    surface = surface and not getattr(args, "plain", False)   # --plain keeps the line prompts (wants_screen)
    return ShellSpec(title=title, layout="render" if args.command == "render" else "surface" if surface else "task",
                     graceful_render_stop=args.command == "render",
                     resumable=CAST_SHELL_ACTIONS.get(action, True) if cast_bulk else True,
                     resume_argv=_resume_books(argv, list(books)) if args.command == "render" else None, main=_main_again,
                     exit_meanings=dict(RENDERER_EXITS), loads_model=loads_model, remote=remote, books=books,
                     config=getattr(args, "config", None))


_STACK_DUMPS = None


def _stack_dumps_on_signal():
    """``kill -USR1 PID`` appends every thread's name and stack to a temporary file.

    Only file names, line numbers, function names and thread names are
    written, never values. ``kill -USR2 PID`` uses ``faulthandler`` instead,
    for a hang where Python code cannot run (it shows at most 100 threads,
    without names).
    """
    import faulthandler
    import os
    import signal
    import sys
    import tempfile
    import threading
    import traceback
    global _STACK_DUMPS
    if not hasattr(signal, "SIGUSR1"):
        return None
    if _STACK_DUMPS is not None:  # once per process
        return _STACK_DUMPS
    path = Path(tempfile.gettempdir()) / f"audiobook-render-{os.getpid()}-thread-stacks.txt"

    def dump(_signal, _frame):
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        with open(path, "a", encoding="utf-8") as stream:
            frames = sys._current_frames()
            stream.write(f"--- {len(frames)} threads ---\n")
            for ident, frame in frames.items():
                stream.write(f"\nThread {names.get(ident, '?')} ({ident}):\n")
                for entry in traceback.extract_stack(frame):
                    stream.write(f'  File "{entry.filename}", line {entry.lineno} in {entry.name}\n')
    signal.signal(signal.SIGUSR1, dump)
    stream = open(path, "a", encoding="utf-8")  # kept open: faulthandler writes to its descriptor
    faulthandler.register(signal.SIGUSR2, file=stream, all_threads=True)

    def tidy():
        # No dump was asked for: leave no empty file behind.
        faulthandler.unregister(signal.SIGUSR2)
        stream.close()
        try:
            if path.stat().st_size == 0:
                path.unlink()
        except OSError:
            pass
    import atexit
    atexit.register(tidy)
    _STACK_DUMPS = path
    return path


def _render_components(config, command, *, ensured=False):
    """The TTS engine and verifier ``render`` uses (its worker pool, else the local engine)."""
    from .engines import create_engine
    from .pool import create_render_components
    from .verification import create_verifier
    from .config import starts_off
    workers = config.get("render_pool", {}).get("workers", []) if command in {"render", "assemble"} else []
    if not ensured:
        from .model_setup import ModelSetup
        setup = ModelSetup(config)
        if not workers or any(worker["type"] == "local" and not starts_off(config, worker) for worker in workers):
            setup.ensure("engine")
        setup.ensure("verification")
    if workers:
        print("Rendering with " + ", ".join(
            f"{worker['name']} ({worker['concurrency']} slot(s)"
            + (", off: o in the run shell turns it on)" if starts_off(config, worker) else ")")
            for worker in workers))
        return create_render_components(config, verifier_factory=create_verifier)
    return (create_engine(config["engine"]),
            create_verifier(config["verification"], config.get("jev"), config.get("provider")))


def main(argv=None, *, in_shell=False):
    """Run one renderer command.

    Process-wide settings a command's config makes (the optional phoneme
    name check, ``name_phonemes.configure``) end with it, so a command run
    inside another program (the run shell, a test) never leaves them to
    whatever runs next.
    """
    from . import name_phonemes
    previous = name_phonemes.MODEL_DIRECTORY
    try:
        return _main(argv, in_shell=in_shell)
    finally:
        name_phonemes.configure(previous)


def _main(argv=None, *, in_shell=False):
    args = parser().parse_args(argv)
    if args.command in {"render", "serve"} and not in_shell:
        _stack_dumps_on_signal()
    cast_bulk = args.command == "cast" and getattr(args, "action", None) in CAST_SHELL_ACTIONS
    if not in_shell and (args.command in SHELL_COMMANDS or cast_bulk):
        from epub_tts_narrator.tui_support import wants_tui
        if wants_tui(args):
            # The same command, inside the full-screen run shell; errors and
            # their locations read exactly as they do in the line interface.
            from epub_tts_narrator.run_shell import run_in_shell
            return run_in_shell(lambda: main(argv, in_shell=True), **shell_spec(args, argv).shell_options())
    engine = verifier = None
    config = None
    interrupts = None
    try:
        if args.command == "runpod":
            from .runpod import run_command
            return run_command(args)
        if args.command == "web":
            from epub_tts_narrator.web.command import run as run_web
            return run_web(args)
        config_path = args.config
        if args.command == "serve":
            from epub_tts_narrator.config import resolve_config_path
            config_path = resolve_config_path(config_path).resolve()
        if args.command in {"merge-characters", "rename-character", "add-shared-voice"}:
            config = load_config(config_path, require_verifier=False, require_engine=False)
        elif args.command in {"refresh-metadata", "prepare-performance", "assemble", "pronunciations", "pronounce", "pronounce-name",
                            "history-echoes", "take-feedback", "accents", "convert-flac"}:
            config = load_config(config_path, require_verifier=False, require_engine=False)
        elif args.command in {"serve", "cache-report", "prune", "local-server"}:
            config = load_config(config_path, require_verifier=False)
        else:
            config = load_config(config_path)
        from . import name_phonemes
        name_phonemes.configure((config.get("verification") or {}).get("name_phoneme_model"))
        if args.command in {"render", "compare-performance", "pronunciations", "pronounce", "pronounce-name",
                            "local-server", "cast"}:
            # auto_serve spawns `serve --config` from this file; the config
            # dict alone does not carry its own path.
            from epub_tts_narrator.config import resolve_config_path
            config["_config_path"] = str(resolve_config_path(config_path).resolve())
        if args.command == "render" and args.no_local:
            from .config import without_local_renderer
            without_local_renderer(config)
        if args.command == "compare-performance" and args.local:
            config["render_pool"]["workers"] = []
            config["remote_chapters"]["url"] = ""
        if args.command == "serve":
            from .config import validate_distributed_settings
            from .server_config import ensure_server_api_key
            for argument, key in (("host", "host"), ("port", "port"),
                                  ("batch_rows", "batch_rows"), ("idle_timeout", "idle_timeout_seconds")):
                value = getattr(args, argument)
                if value is not None:
                    config["server"][key] = value
            validate_distributed_settings(config)
            if config["engine"]["type"] == "fish_speech_cuda":
                # The Runpod inference service: private loopback, models already
                # prepared by the worker, no key shared with the chapter service.
                from .server import serve
                if config["server"]["host"] not in {"127.0.0.1", "::1", "localhost"}:
                    raise ValueError("serve with engine.type = fish_speech_cuda listens on loopback only")
                serve(config)
                return 0
            if config["engine"]["type"] != "drama3_mlx" or not config["engine"]["checkpoint"]:
                raise ValueError("serve requires engine.type = drama3_mlx and a local engine.checkpoint")
            config["server"]["api_key"], generated = ensure_server_api_key(config_path)
            if generated:
                print(f"Generated and saved server.api_key in {config_path}. "
                      "Copy that value to the client's render_pool worker api_key.")
            from .model_setup import ModelSetup
            from .server import serve
            ModelSetup(config).ensure("engine")
            serve(config)
            return 0
        if args.command == "serve-chapters":
            from .chapter_server import serve
            serve(config, maintenance=args.maintenance)
            return 0
        if args.command == "doctor":
            report = doctor(config)
            print(json.dumps(report, indent=2))
            return 0 if report["ready"] else 2
        if args.command == "add-shared-voice":
            from .recorded_voices import command as add_shared_voice
            return add_shared_voice(args, config)
        if args.command == "local-server":
            from .local_server_command import run
            return run(args, config)
        if args.command == "prune":
            from .prune import prune_command
            return prune_command(args, config)
        if args.command == "convert-flac":
            from .flac_migration import convert_command
            return convert_command(args, config)
        bundle_paths = args.bundle if args.command == "render" else [args.bundle]
        # Inside the run shell even one book renders through the queue, so a person can add more books.
        if args.command == "render" and (len(bundle_paths) > 1 or getattr(args, "remote", False) or in_shell):
            from .render_queue import render_queue_command
            return render_queue_command(args, config_path)
        if args.command == "cast":
            from .shared_casting import command as shared_casting_command, names_library
            if names_library(bundle_paths[0], config):
                return shared_casting_command(args, select_voice_designer(config, args.voice_designer))[0]
        bundle = load_bundle(bundle_paths[0])
        global_config = config
        config = resolve_book_config(bundle, config, output=args.output,
                                     work_dir=args.work_dir, epub=args.epub)
        if args.command in {"render", "cast", "accents"}:
            from epub_tts_narrator.series_notes import announce
            announce(bundle["directory"])
        if args.command == "take-feedback":
            from .take_feedback import export
            path, counts = export(config["render"]["work_dir"], args.feedback_file, include_agreements=args.feedback_all)
            print(f"Wrote {path}: {counts['false_rejection']} take(s) rejected but judged good, "
                  f"{counts['false_acceptance']} passed but judged bad"
                  + (f", {counts['agreed']} agreeing" if args.feedback_all else "")
                  + (f"; {counts['audio_changed']} take(s) changed since they were judged" if counts["audio_changed"] else "")
                  + ".")
            return 0
        if args.command == "rename-character":
            from .character_rename_command import run_rename_command
            return run_rename_command(bundle, args)
        if args.command == "merge-characters":
            from .character_merge_command import run_merge_command
            return run_merge_command(bundle, config, args)
        if args.command == "accents":
            from .accent_assignment import run_accents_command
            return run_accents_command(bundle, config, args, config_path)
        if args.command in {"pronounce", "pronounce-name"} and (args.replace or args.local_only) \
                and not (args.export or args.import_file):
            raise ValueError("--replace needs --import, and --local-only needs --export")
        if args.command in {"pronounce", "pronounce-name"} and (args.export or args.import_file):
            from .name_pronunciation_transfer import transfer_command
            outcome = transfer_command(bundle, args)
            if outcome is not None:
                return outcome
        if args.command in {"pronounce", "pronounce-name"}:
            from epub_tts_narrator.config import load_config as load_analysis_config
            from .name_pronunciation_tool import run_pronounce_name
            loaded = []
            def analysis_config():
                if not loaded:
                    loaded.append(load_analysis_config(config_path))
                return loaded[0]
            return run_pronounce_name(bundle, config, args, analysis_config=analysis_config)
        if args.command == "pronunciations":
            from .pronunciation_scope_cli import command_scope
            scope = command_scope(bundle, args)
            if scope is None and args.action == "list" and (Path(bundle["directory"]) / "name-script.json").exists():
                from .pronunciation_scope_cli import list_scopes
                return list_scopes(bundle, config, args.word)
            if args.action == "migrate":
                if scope is None:
                    raise ValueError("Migration requires --class name or special")
                return 0
            from .pronunciation_review import run_pronunciation_review
            return run_pronunciation_review(bundle, config, args, scope=scope)
        if args.command in {"prepare-performance", "compare-performance"}:
            from epub_tts_narrator.config import load_config as load_analysis_config
            from epub_tts_narrator.performance_planning import load_prepared_performance, prepare_performance
            if args.command == "prepare-performance":
                selected = chapter_numbers(args.chapters, len(bundle["chapters"]))
                destination = args.plan_file or Path(bundle["directory"]) / "performance-plan.json"
                prepare_performance(bundle, load_analysis_config(config_path), destination, chapters=selected)
                print(f"Prepared expressive performance plan: {destination}")
                return 0
            if config.get("remote_chapters", {}).get("url"):
                raise ValueError("compare-performance uses the configured local/render-pool engine; remote chapter services do not yet transport expressive plans")
            from .performance_comparison import compare_chapter, prepare_comparison
            prepared = prepare_comparison(bundle, config, args.chapter, args.directory)
            destination = prepared["directory"] / "performance-plan.json"
            if args.plan_file is not None:
                performance = load_prepared_performance(prepared["bundle"], args.plan_file, chapters=[args.chapter])
                # A user-supplied plan is a read-only input; the comparison owns
                # its own copy when rendering starts.
            else:
                from .common import read_json, regular_file
                saved_plan = (read_json(regular_file(destination))
                              if destination.exists() or destination.is_symlink() else None)
                if not isinstance(saved_plan, dict) or saved_plan.get("status") != "complete":
                    prepare_performance(prepared["bundle"], load_analysis_config(config_path), destination, chapters=[args.chapter])
                performance = load_prepared_performance(prepared["bundle"], destination, chapters=[args.chapter])
            if args.prepare_only:
                print(f"Comparison source and voices frozen: {prepared['directory']}")
                print(f"Expressive performance plan ready: {args.plan_file or destination}")
                return 0
            from .engines import create_engine
            from .model_setup import ModelSetup
            from .pool import create_render_components
            from .verification import create_verifier
            from .interrupts import RenderInterrupts, stop_if_requested
            setup = ModelSetup(config)
            workers = config.get("render_pool", {}).get("workers", [])
            if not workers or any(worker["type"] == "local" for worker in workers):
                setup.ensure("engine")
            setup.ensure("verification")
            if workers:
                engine, verifier = create_render_components(config, verifier_factory=create_verifier)
            else:
                engine = create_engine(config["engine"])
                verifier = create_verifier(config["verification"], config.get("jev"), config.get("provider"))
            interrupts = RenderInterrupts()
            interrupts.__enter__()
            result = compare_chapter(bundle, config, engine, verifier, chapter_number=args.chapter,
                                     directory=args.directory, performance_plan=performance)
            stop_if_requested()
            print(f"Open chapter comparison: {result['html']}")
            return 0
        if args.command == "refresh-metadata":
            from .refresh_metadata import refresh_metadata
            refresh_metadata(bundle, config)
            return 0
        if args.command == "cleanup":
            from .workflow import cleanup_render_work
            result = cleanup_render_work(bundle, config, dry_run=args.dry_run,
                                         discard_render_cache=args.discard_render_cache)
            if args.dry_run:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            action = "Would remove" if args.dry_run else "Removed"
            print(f"{action} {result['files_removed']} file(s), "
                  f"{result['bytes_removed'] / (1024 * 1024):.1f} MiB of file data.")
            estimate = "reclaimable" if args.dry_run else "freed"
            print(f"Estimated {estimate} disk space: {result['estimated_bytes_freed'] / (1024 * 1024):.1f} MiB.")
            print("Voice samples, casting candidates, and published audiobooks are preserved.")
            if args.discard_render_cache:
                print("Discarding the render cache removes speech resumability; future rendering will generate speech again.")
            else:
                print("Accepted speech and current chapter checkpoints are retained for resume.")
            return 0
        if args.command == "history-echoes":
            from .history_echo_report import history_echo_report
            report = history_echo_report(bundle, config, retire_choices=args.retire)
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 0
            echoes = report["echo_choices"]
            print(f"Best-effort choices checked: {report['best_effort_choices']}; "
                  f"history echoes: {len(echoes)}.")
            for item in echoes:
                print(f"- Chapter {item['chapter_number'] or '?'} ({', '.join(item['segment_ids'])}): "
                      f"{item['text'].strip()!r}")
                print(f"    heard as: {item['transcript']!r}")
                print(f"    repeats:  {item['echoed_line']!r}")
            if report["history_unavailable"]:
                print(f"{report['history_unavailable']} choice(s) could not be checked: their history codes are missing.")
            chapters = sorted({item["chapter_number"] for item in echoes if item["chapter_number"]})
            if echoes and report["retired"]:
                print("Retired these takes (files renamed with a history-echo suffix; nothing deleted).")
            if chapters:
                listed = ",".join(map(str, chapters))
                verb = "Re-render" if report["retired"] else "To fix, retire them with --retire, then re-render"
                print(f"{verb} chapters {listed}: audiobook-render render {args.bundle} --chapters {listed}")
            return 0
        if getattr(args, "chapters", None) is not None:
            config["render"]["chapter_numbers"] = chapter_numbers(args.chapters, len(bundle["chapters"]))
        if getattr(args, "allow_review", None) is not None:
            config["render"]["allow_review"] = args.allow_review
        if getattr(args, "chapter_format", None) is not None:
            config["render"]["chapter_format"] = args.chapter_format
        if getattr(args, "censor", None) is not None:
            config["censorship"]["enabled"] = args.censor
        if getattr(args, "performance_plan", None) is not None:
            config["render"].update(performance_plan=str(args.performance_plan.expanduser().resolve()),
                                   performance_mode="expressive")
        if getattr(args, "performance_mode", None) is not None:
            if args.performance_plan is not None and args.performance_mode == "legacy":
                raise ValueError("--performance-plan requires expressive mode; omit it to use legacy conditioning")
            config["render"]["performance_mode"] = args.performance_mode
        if args.command in {"render", "assemble"} and not getattr(args, "chapters_only", False):
            from .book_metadata import check_publication_source
            check_publication_source(bundle, config)
        if args.command == "voice-aliases":
            from .book_aliases import edit_book_aliases
            result = edit_book_aliases(bundle, config, assignments=args.alias_assignments,
                                       removals=args.alias_removals)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "cast":
            if args.action == "prune":
                if args.voice_id:
                    raise ValueError("--prune deletes every unused voice, so --voice-id is not used with it")
                from .voice_removal_command import prune_command
                return prune_command(bundle, config)
            from .audition import casting_command
            config = select_voice_designer(config, args.voice_designer)
            # Chosen voices' samples carry the words they read (never a transcript) and say no word with a
            # chosen reading (a voice saved joined is kept as its clip files first); then clips that differ in level are brought to one level, and a voice that may be noisy is warned about.
            from . import sample_scripts
            sample_scripts.review_book(bundle, config, notify=lambda message: print(message, file=sys.stderr))
            from .reference_levels import review_book
            review_book(bundle, config, notify=lambda message: print(message, file=sys.stderr))
            if args.action in {"generate", "generate-missing", "regenerate-all"}:
                # Voices are designed with their accent, so a person decides accents first
                # (the menu checks each voice when it is generated).
                from . import accent_readiness
                targets = None  # regenerate-all: every voice
                if args.action == "generate":
                    targets = [args.voice_id]
                elif args.action == "generate-missing":
                    from .book_context import voice_store as book_voice_store
                    saved = book_voice_store(bundle, config)
                    targets = [voice["id"] for voice in bundle["cast"]["voices"] if saved.load(voice["id"]) is None]
                accent_readiness.require(bundle, config, targets)
            return casting_command(args, bundle, config)
        if args.command == "cache-report":
            if not 1 <= args.max_examples <= 100:
                raise ValueError("--max-examples must be from 1 through 100")
            if config.get("remote_chapters", {}).get("url"):
                raise ValueError("Run cache-report on the chapter server's local book/cache directory")
            if config["engine"]["type"] != "drama3_mlx":
                raise ValueError("cache-report currently supports the built-in Drama/Fish engines")
            from .cache_report import cache_report
            from .pool import planned_capabilities, planned_identity
            # From the configuration alone: do not start the local server, set up/download models,
            # initialize inference, or create ASR.
            identity = planned_identity(config)
            print("Inspecting saved audio and model fingerprints; no audio will be generated.",
                  file=sys.stderr)
            report = cache_report(bundle, config, identity, capabilities=planned_capabilities(config),
                max_examples=args.max_examples)
            report["renderer_source"] = str(Path(__file__).resolve())
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        from ..chapter_ignores import freeze as freeze_chapter_ignores
        ignored = freeze_chapter_ignores(bundle, config)
        from ..line_ignores import freeze as freeze_line_ignores, included_bundle
        lines = freeze_line_ignores(bundle, config)
        if args.command == "render":
            from .name_pronunciation_tags import prepare_name_pronunciations
            prepare_name_pronunciations(bundle, config_path, ignored=ignored, lines=lines)
        if args.command == "render":
            from . import accent_readiness
            from .accent_assignment import prepare_accents
            included = included_bundle(bundle, ignored, lines)
            accent_readiness.require_before_render(included, config)
            prepare_accents(included, config, config_path)
            from . import sample_scripts
            sample_scripts.review_book(bundle, config, notify=lambda message: print(message, file=sys.stderr))
            from .reference_levels import review_book
            review_book(bundle, config, notify=lambda message: print(message, file=sys.stderr))
        plan = make_plan(bundle, config)
        collective = plan.get("collective_voices", {"cast": [], "proposed": [], "lane_takes": 0})
        if args.command == "plan":
            from .workflow import make_render_plan
            from .pool import planned_capabilities
            workers = config.get("render_pool", {}).get("workers", [])
            plan = make_render_plan(bundle, config, capabilities=planned_capabilities(config), read_only=True)
            # Chapters with no planned speech work render nothing and never join
            # the M4B, so the estimate lists only chapters that actually speak.
            spoken = [c for c in plan["chapters"] if c["chunks"]]
            print(json.dumps({
                "book": plan["book"]["title"], "chapters": len(spoken),
                "chunks": sum(len(c["chunks"]) for c in plan["chapters"]),
                "voices": len(plan["voice_ids"]), "partial_book": plan["partial_book"],
                "review_items": plan["review_items"], "errors": plan["errors"],
                "collective_voices": collective,
                "series_id": config["voices"]["series_id"],
                "voice_directory": config["voices"]["directory"],
                "voice_search_directories": [config["voices"]["directory"],
                                             *map(str, earlier_stores(config, "voices"))],
                "work_directory": config["render"]["work_dir"],
                "output_directory": config["render"]["output_dir"],
                "renderers": [{key: worker[key] for key in ("name", "type", "concurrency")}
                              for worker in workers],
                "chapter_titles": [{"number": c["number"], "title": c["title"]} for c in spoken],
            }, ensure_ascii=False, indent=2))
            return 2 if plan["errors"] else 0
        expected_series = bundle["manifest"].get("provenance", {}).get("series", {}).get("series_id")
        if expected_series and expected_series != config["voices"]["series_id"]:
            raise ValueError("Configured voices.series_id must match the analyzer's series ID")
        proposed = collective["proposed"]
        if args.command == "render" and proposed:
            names = ", ".join(item["name"] for item in proposed[:6]) + (" and more" if len(proposed) > 6 else "")
            print(f"Proposed as groups, not cast as several voices yet: {names}. They speak in their own voice; "
                  f"set them up in the cast screen to hear them as a chorus or crowd.")
        if args.command in {"render", "assemble"} and plan["errors"]:
            raise ValueError("\n".join(plan["errors"]))
        if args.command == "assemble":
            from .chapter_client import assemble_remote, has_remote_chapters
            if has_remote_chapters(config):
                if args.chapters_only:
                    raise ValueError("Remote chapters are already individually downloadable; use assemble without --chapters-only to package them")
                assemble_remote(bundle, config)
            else:
                from .workflow import assemble
                def alignment_verifier():
                    from .model_setup import ModelSetup
                    from .verification import create_verifier
                    ModelSetup(config).ensure("verification")
                    return create_verifier(config["verification"], config.get("jev"), config.get("provider"))
                def ending_components():
                    # Only a missing or reworded spoken ending loads a TTS engine here.
                    nonlocal engine, verifier
                    engine, verifier = _render_components(config, args.command)
                    return engine, verifier
                result = assemble(bundle, config, chapters_only=args.chapters_only,
                                  alignment_verifier_factory=alignment_verifier,
                                  ending_components=ending_components)
                if args.chapters_only:
                    for chapter in result["chapters"]:
                        if chapter.get("audio_file"):
                            print(f"Completed chapter {chapter['number']}: {chapter['audio_file']}")
            if not args.chapters_only:
                print(f"Completed audiobook: {config['render']['output_dir']}")
            return 0
        if args.command == "render" and config.get("remote_chapters", {}).get("url"):
            from .chapter_client import render_remote
            result = render_remote(bundle, config, chapters_only=args.chapters_only)
            if args.chapters_only:
                for chapter in result.get("chapters", []):
                    if chapter.get("audio_file"):
                        print(f"Completed chapter {chapter['number']}: {chapter['audio_file']}")
            else:
                print(f"Completed audiobook: {config['render']['output_dir']}")
            return 0
        store = voice_store(bundle, config)
        from .reference_parts import clips as voice_clips
        if args.command == "voices":
            output = []
            for voice in bundle["cast"]["voices"]:
                saved = store.load(voice["id"])
                output.append({"voice_id": voice["id"], "description": voice["description"],
                               "saved": saved is not None,
                               "inherited": saved.get("inherited", False) if saved else False,
                               "voice_directory": saved.get("voice_directory") if saved else None,
                               "reference_audio": ([clip["reference_audio"] for clip in voice_clips(saved)]
                                                   if saved and saved.get("clips") else
                                                   saved["reference_audio"] if saved else None),
                               "description_applied": saved.get("description_applied") if saved else None})
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0
        if args.command == "import-voices" and args.dry_run:
            from .voice_transfer import import_voices
            counts = import_voices(bundle, config, global_config, args.source_book, None, None, dry_run=True)
            print(f"Dry run: {counts['imported']} voice(s) would be imported; {counts['kept']} kept, "
                  f"{counts['missing']} missing in the other book, {counts['unmatched']} unmatched.")
            return 0
        from .workflow import create_voices, import_voice, missing_voices_message, render
        if args.command == "render":
            # Render makes no voice: cast makes them (and is where a failing one is looked into).
            unmade = [voice for voice in plan["voice_ids"] if store.load(store.canonical_id(voice)) is None]
            if unmade:
                print("Renderer stopped: " + missing_voices_message(bundle, unmade), file=sys.stderr)
                return 1
        from .model_setup import ModelSetup
        setup = ModelSetup(config)
        workers = config.get("render_pool", {}).get("workers", []) if args.command == "render" else []
        from .config import starts_off
        remote_only = bool(workers) and all(worker["type"] != "local" or starts_off(config, worker)
                                            for worker in workers)
        if not remote_only:
            setup.ensure("engine")
        setup.ensure("verification")
        if args.command == "create-voices":
            missing = [voice for voice in plan["voice_ids"] if store.load(voice) is None]
            if missing:
                # New voices are designed with their accent, so a person decides accents first.
                from . import accent_readiness
                accent_readiness.require(bundle, config, missing)
                if remote_only:
                    from .config import resolve_voice_design
                    if resolve_voice_design(config)["type"] == "engine":
                        raise ValueError("Missing voices need a voice designer: configure Gemini, ElevenLabs or one that runs "
                                         "on this Mac ([voice_design] type), "
                                         "add a local renderer, or prepare the voices with cast first")
                setup.ensure("voice_design")
                from epub_tts_narrator.audition_scripts import ensure_bundle_scripts
                from .voice_clip_counts import extra_clip_plan
                bundle = ensure_bundle_scripts(bundle, args.config, canonical_id=store.canonical_id, voice_ids=missing,
                                               extra_clips=extra_clip_plan(bundle, config, canonical_id=store.canonical_id))
        engine, verifier = _render_components(config, args.command, ensured=True)
        if args.command == "import-voices":
            from .voice_transfer import import_voices
            counts = import_voices(bundle, config, global_config, args.source_book, engine, verifier)
            print(f"Imported {counts['imported']} voice(s); {counts['kept']} kept, {counts['missing']} missing in "
                  f"the other book, {counts['unmatched']} unmatched (choose those with cast).")
            return 0 if not counts["unmatched"] and not counts["missing"] else 2
        if args.command == "import-voice":
            result = import_voice(bundle, args.voice_id, args.audio,
                                  args.transcript.read_text(encoding="utf-8"), config, engine, verifier)
            print(f"Saved immutable voice {result['voice_id']}: {result['reference_audio']}")
        elif args.command == "create-voices":
            create_voices(bundle, config, engine, verifier, store=store, voice_ids=plan["voice_ids"])
            print("Persistent voices are saved. Audition their reference WAVs with the voices command.")
        else:
            from .interrupts import RenderInterrupts, stop_if_requested
            interrupts = RenderInterrupts()
            interrupts.__enter__()
            result = render(bundle, config, engine, verifier, chapters_only=args.chapters_only)
            stop_if_requested()
            if args.chapters_only:
                print(f"Completed chapter audio: {Path(config['render']['work_dir']) / 'chapters'}")
                if isinstance(result, dict):
                    for chapter in result.get("chapters", []):
                        if chapter.get("audio_file"):
                            print(f"  Chapter {chapter['number']}: {chapter['audio_file']}")
            else:
                print(f"Completed audiobook: {config['render']['output_dir']}")
        return 0
    except ProviderError as exc:
        secrets = configured_secrets(config) if isinstance(config, dict) else ()
        print("Renderer stopped: " + format_fatal(exc, secrets), file=sys.stderr)
        print("Validated text-model responses remain cached. Rerun the same command to retry incomplete requests.",
              file=sys.stderr)
        return 2
    except RunpodAmbiguousOutcome as exc:
        # The saved state carries the recovery procedure; a frame dump only
        # makes a rerun-and-reconcile instruction look like a crash.
        print("Renderer stopped: " + str(exc), file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        secrets = configured_secrets(config) if isinstance(config, dict) else ()
        print("Renderer stopped: " + format_fatal(exc, secrets), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted; verified clips are retained for resume.", file=sys.stderr)
        return 130
    finally:
        try:
            for component in (verifier, engine):
                close = getattr(component, "close", None)
                if callable(close):
                    try:
                        close()
                    except (ValueError, RuntimeError, OSError) as exc:
                        print(f"Renderer cleanup warning: {exc}", file=sys.stderr)
        finally:
            if interrupts is not None:
                interrupts.__exit__(None, None, None)


if __name__ == "__main__":
    raise SystemExit(main())
