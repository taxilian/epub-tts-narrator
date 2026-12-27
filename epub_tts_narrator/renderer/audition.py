"""Interactive terminal casting and local playback, with no UI dependencies."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata

from .reference_parts import clips as voice_clips
from . import playback_speed
from .workflow import DesignerUnavailable, VerificationUnavailable
from .local_designers import SPECS as LOCAL_DESIGNERS
from .model_setup import ModelSetup, ModelSetupError


def display(value):
    """Keep names and model metadata from becoming terminal escape sequences."""
    return "".join(c if c in "\n\t" or (ord(c) >= 32 and not 127 <= ord(c) < 160)
                   else " " for c in str(value))


class AudioPlayer:
    """Plays one file at a time with the configured player, at the shared 1x/2x speed.

    The speed (``playback_speed.SHARED`` unless ``speed`` is given) changes
    tempo, never pitch: ``afplay`` gets its own time-pitch rate options, and
    any other player gets a temporary FFmpeg ``atempo`` copy (``ffmpeg``, else
    the one on PATH) with a descriptive name, removed when playback ends.
    Calls are serialized, so ``restart`` from a UI thread never lets a worker
    thread's ``poll`` see a gap between the old and the new process.

    Under another front end (``tui_support.playback_host``: a web job) no player
    process ever starts: the file plays there, at that front end's own speed.
    ``interrupted`` says the person stopped the last playback before its end.
    """

    def __init__(self, command, *, normalizer=None, speed=None, ffmpeg=None):
        from .playback_speed import PlaybackSpeed, SHARED
        if speed is not None and not isinstance(speed, PlaybackSpeed):
            raise ValueError("Playback speed must be a PlaybackSpeed")
        self.command = list(command)
        self.normalizer = normalizer
        self.speed = speed if speed is not None else SHARED
        self.ffmpeg = ffmpeg
        self.process = None
        self.errors = None
        self.source = None
        self.interrupted = False
        self._hosted = None  # the playback on another front end (``tui_support.playback_host``)
        self._tempo_dir = None
        self._lock = threading.RLock()

    def prepare(self, path):
        """Prepare a playback copy without changing the saved clone reference."""
        source = Path(path).resolve()
        from .stored_audio import tool_path
        if self.normalizer is not None:
            return tool_path(self.normalizer.prepare(source))
        return tool_path(source)

    def _uses_afplay(self):
        return Path(self.command[0]).name == "afplay"

    def _tempo_copy(self, path, rate):
        """A temporary pitch-preserving copy at ``rate`` for players without their own rate option."""
        ffmpeg = self.ffmpeg or shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError("Playing at 2x needs afplay or FFmpeg on PATH; press > to return to 1x")
        self._tempo_dir = tempfile.TemporaryDirectory(prefix="epub-tts-narrator-listening-speed-")
        copy = Path(self._tempo_dir.name) / f"{path.stem}-{rate:g}x-speed-listening-copy.wav"
        from .interrupts import run_tool
        try:
            run_tool([ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-loglevel", "error", "-n",
                      "-i", str(path), "-map", "0:a:0", "-vn", "-af", f"atempo={rate:g}",
                      "-c:a", "pcm_s16le", "-f", "wav"], timeout=120, output=copy)
        except ValueError as exc:
            self._drop_tempo_copy()
            raise ValueError(f"Could not prepare {rate:g}x playback: {display(str(exc)[-500:])}") from exc
        return copy

    def _drop_tempo_copy(self):
        if self._tempo_dir is not None:
            self._tempo_dir.cleanup()
            self._tempo_dir = None

    def start(self, path):
        with self._lock:
            self.stop()
            self.interrupted = False
            from epub_tts_narrator.tui_support import active_playback_host
            host = active_playback_host()
            if host is not None:
                self._hosted = host(path)
                return
            source = path
            path = self.prepare(path)
            if not path.is_file():
                raise ValueError("The voice sample is missing")
            executable = shutil.which(self.command[0])
            if executable is None:
                raise ValueError("Audio player not found; set casting.player in the TOML configuration")
            rate = self.speed.rate
            options = []
            if rate != 1:
                if self._uses_afplay():
                    options = ["-r", f"{rate:g}", "-q", "1"]  # Apple's spectral time-pitch keeps pitch.
                else:
                    path = self._tempo_copy(path, rate)
            self.errors = tempfile.TemporaryFile()
            try:
                self.process = subprocess.Popen(
                    [executable, *self.command[1:], *options, str(path)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self.errors,
                    shell=False,
                )
            except BaseException:
                self.errors.close()
                self.errors = None
                self._drop_tempo_copy()
                raise
            self.source = source

    def _finish(self, status, *, stopped=False):
        self.errors.seek(0)
        error = self.errors.read(4096).decode("utf-8", errors="replace").strip()
        self.errors.close()
        self.errors = None
        self.process = None
        self.source = None
        self._drop_tempo_copy()
        if status and not stopped:
            raise ValueError(f"Audio playback failed ({status}): {display(error)}")

    def _poll_hosted(self):
        how = self._hosted.poll()
        if how is None:
            return True
        self._hosted = None
        if how not in {"finished", "stopped"}:
            raise ValueError("The audio could not be played")
        self.interrupted = how == "stopped"
        return False

    def poll(self):
        with self._lock:
            if self._hosted is not None:
                return self._poll_hosted()
            if self.process is None:
                return False
            status = self.process.poll()
            if status is None:
                return True
            self._finish(status)
            return False

    def wait(self):
        # Polled rather than blocking, so a restart at a new speed is waited for too.
        while self.poll():
            time.sleep(0.05)

    def restart(self):
        """Play the current file again from its start (at the current speed); False when nothing plays."""
        with self._lock:
            if self.process is None or self.source is None or self.process.poll() is not None:
                return False
            self.start(self.source)
            return True

    def stop(self):
        with self._lock:
            if self._hosted is not None:
                hosted, self._hosted = self._hosted, None
                hosted.stop()
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                self._finish(self.process.returncode, stopped=True)


def _label(row):
    if row.get("label"):
        return row["label"]
    names = row["characters"]
    return ", ".join(names) if names else ", ".join(row["roles"]) or row["voice_id"]


def _cell_width(text):
    return sum(0 if unicodedata.combining(character) else
               2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1
               for character in text)


def _wrap_menu_text(text, width, *, prefix="", indent=""):
    """Wrap complete sanitized text by terminal cells, including long names."""
    lines, line = [], prefix
    for word in display(text).split():
        addition = ("" if line.endswith(" ") else " ") + word
        if line.strip() and _cell_width(line + addition) <= width:
            line += addition
            continue
        if line.strip() and line != prefix:
            lines.append(line.rstrip())
            line = indent
        while _cell_width(line + word) > width:
            available = max(1, width - _cell_width(line))
            end, used = 0, 0
            for character in word:
                cells = _cell_width(character)
                if end and used + cells > available:
                    break
                used += cells
                end += 1
            lines.append(line + word[:end])
            word, line = word[end:], indent
        line += word
    if line.strip():
        lines.append(line.rstrip())
    return lines


def _menu_lines(rows, width):
    """Use available columns without truncating labels or changing numbering."""
    if not rows:
        return []
    width = max(8, width)
    labels = {row["voice_id"]: _label(row) for row in rows}
    entries = []
    for index, row in enumerate(rows, 1):
        status = "" if row["selected"] else " — no sample"
        regeneration = row.get("regeneration")
        if regeneration:
            status = (" — FAILED — no active voice" if regeneration["state"] == "failed"
                      else " — needs regeneration — no active voice")
            if regeneration.get("inherited"):
                status += " — inherited"
        if row["selected"] and row["selected"].get("inherited"):
            status += " — inherited"
        if row.get("clone_stale"):
            status += " — cloned from an older recording of its main voice; G re-clones"
        canonical = row.get("canonical_voice_id", row["voice_id"])
        if canonical != row["voice_id"] and canonical in labels:
            status += " — shares " + labels[canonical]
        entries.append((index, _label(row) + status, (regeneration or {}).get("error")))
    number_width = max(3, len(str(len(rows))))
    preferred = max(24, min(36, max(_cell_width(display(text)) + number_width + 2
                                  for _, text, _ in entries)))
    gap = 3
    columns = max(1, min(len(rows), (width + gap) // (preferred + gap)))
    cell_width = (width - gap * (columns - 1)) // columns
    height = (len(rows) + columns - 1) // columns
    cells = []
    for index, text, error in entries:
        prefix = f"{index:{number_width}}. "
        indent = " " * min(len(prefix), cell_width // 2)
        lines = _wrap_menu_text(text, cell_width, prefix=prefix, indent=indent)
        cells.append(lines)
    output = []
    for row_index in range(height):
        row_cells = [cells[row_index + column * height]
                     for column in range(columns) if row_index + column * height < len(cells)]
        for line_index in range(max(map(len, row_cells))):
            parts = [cell[line_index] if line_index < len(cell) else "" for cell in row_cells]
            output.append((" " * gap).join(
                part + " " * max(0, cell_width - _cell_width(part))
                for part in parts).rstrip())
    for index, _, error in entries:
        if error:
            output.extend(_wrap_menu_text(
                f"{index}. {_label(rows[index - 1])}: {error}", width, prefix="  ", indent="  "))
    return output


# The letters after G that choose a designer; G alone is Drama 3, on this Mac.
DESIGNER_KEYS = {"g11": "elevenlabs", "gg": "gemini", "gq": "qwen3", "gf": "fireredtts3", "gm": "moss", "gz": "zonos3"}


def _designer_words(name):
    return {"local": "Drama 3", "gemini": "Gemini", "elevenlabs": "ElevenLabs"}.get(name) or LOCAL_DESIGNERS[name].label


def _menu_help_lines(width, speed="1x"):
    commands = (
        "Number: play", "E [number]: edit", "N [number]: your notes", "W [number]: pronounce a name",
        "D [source] [target]: share target's voice", "A: accents",
        "G [number]: regenerate with Drama 3",
        *(f"{key.upper()} [number]: with {_designer_words(name)}" for key, name in DESIGNER_KEYS.items()),
        "B: generate many", f">: playback speed (now {speed})", "Q: quit",
    )
    lines, line = [], ""
    for command in commands:
        combined = line + "   " + command if line else command
        if _cell_width(combined) <= width:
            line = combined
        else:
            if line:
                lines.append(line)
            wrapped = _wrap_menu_text(command, width)
            lines.extend(wrapped[:-1])
            line = wrapped[-1]
    return lines + ([line] if line else [])


def _prepare_playback_samples(player, rows, output, *, include_candidates=False, stopped=lambda: False):
    """Warm reusable playback copies, deduplicating aliases and active takes; ``stopped()`` ends it early."""
    prepare = getattr(player, "prepare", None)
    if not callable(prepare):
        return 0, 0
    samples, seen = [], set()
    for row in rows:
        voices = ([row["selected"]] if row["selected"] is not None else [])
        if include_candidates:
            voices.extend(row["candidates"])
        for voice in voices:
            for clip in voice_clips(voice):  # a voice's one recording, or each of its clips
                source = str(Path(clip["reference_audio"]).resolve())
                if source not in seen:
                    seen.add(source)
                    samples.append((row, source))
    if samples:
        output(f"Preparing voice playback: {len(samples)} sample(s).")
    failed = 0
    for index, (row, source) in enumerate(samples, 1):
        if stopped():
            return index - 1 - failed, failed
        output(f"[{index}/{len(samples)}] Preparing {_label(row)}…")
        try:
            prepare(source)
        except (ValueError, RuntimeError, OSError) as exc:
            failed += 1
            output(f"Could not prepare playback for {_label(row)}: {exc}")
    return len(samples) - failed, failed


def _warn_regenerate_all(rows, *, book_local=False):
    """Explain the replacement scope before loading any models."""
    groups = {}
    for row in rows:
        canonical = row.get("canonical_voice_id", row["voice_id"])
        groups.setdefault(canonical, []).append(row)
    lines = [
        "WARNING: regenerate-all replaces voices in the shared series voice library.",
        f"This run targets {len(groups)} distinct voices.",
        "Future renders of every book or role sharing these voice IDs will use successful "
        "replacements. Sharing may extend beyond this bundle.",
        "All targeted active voices are cleared before generation. Failed replacements have no active voice.",
        "Previous samples remain as history only; existing audiobook audio is not rewritten.",
    ]
    if book_local:
        lines = [
            "WARNING: regenerate-all creates voice overrides in this book's voices directory.",
            f"This run targets {len(groups)} distinct voices.",
            "Future renders of this book and descendants that inherit these voices will use "
            "successful replacements. Earlier books and sibling branches are unchanged.",
            "All targeted active voices are cleared before generation. Failed replacements have no active voice.",
            "Previous samples remain as history only; existing audiobook audio is not rewritten.",
        ]
    shared = {canonical: members for canonical, members in groups.items() if len(members) > 1}
    if shared:
        lines.append("Linked roles in this book (one replacement for each group):")
        for members in shared.values():
            lines.append("  " + "; ".join(_label(row) for row in members))
    # stderr remains visible when callers redirect progress output. Flush the
    # whole warning before generation can initialize a model or replace a voice.
    print(display("\n".join(lines)), file=sys.stderr, flush=True)


def run_casting(session, player, *, input_fn=None, output=print, playback_fn=None, config_path=None,
                run_external=None, requests_factory=None):
    """One menu for playback, editing, notes, accents, pronunciations, sharing, and generating voices.

    Opening it generates nothing: voices are designed with their accents, so
    a person settles accents (``A``) first, then generates one voice (``G``)
    or many (``B``). ``run_external(argv)`` runs ``pronounce`` for ``W``
    (default: a subprocess on this terminal); ``requests_factory()`` is the
    text model for revising a description after notes (default: the book's).
    """
    if input_fn is None:
        from .terminal import enable_line_editing
        enable_line_editing()
        input_fn = input
    if playback_fn is None:
        from .terminal import play_sample
        playback_fn = play_sample

    def say(text=""):
        output(display(text))

    def ask(text):
        return input_fn(display(text)).strip()

    def choose(rows, value):
        if not value.isdecimal() or not 1 <= int(value) <= len(rows):
            raise ValueError("Enter a voice number from the menu")
        return rows[int(value) - 1]

    def play(row, voice):
        say(f"Playing {_label(row)}. Press any key to stop.")
        # A voice of several clips plays them one after another; a key stops them all.
        for clip in voice_clips(voice):
            if not playback_fn(player, clip["reference_audio"]):
                break

    def selected_row(rows, value):
        if value:
            return choose(rows, value)
        if last_voice_id is not None:
            last = next((row for row in rows if row["voice_id"] == last_voice_id), None)
            if last is not None:
                return last
        value = ask("Voice number (empty cancels): ")
        return choose(rows, value) if value else None

    def linked_roles(rows, row):
        canonical = row.get("canonical_voice_id", row["voice_id"])
        return [other for other in rows
                if other["voice_id"] != row["voice_id"]
                and other.get("canonical_voice_id", other["voice_id"]) == canonical]

    def edit(row):
        def field(text):
            value = ask(text)
            if value.lower() in {"b", "/cancel"}:
                raise KeyboardInterrupt
            return value

        say("B or /cancel at any field returns to the menu without saving; Ctrl-C also cancels this edit.")
        cloned = bool(row.get("derived_from"))
        if cloned:
            # A changed voice is cloned from its main voice with this direction.
            say("Cloned from: " + str(row["derived_from"].get("voice_id")))
            say("Clone direction: " + row["prompt"])
        else:
            say("Voice prompt: " + row["prompt"])
        try:
            prompt = field(("New clone direction" if cloned else "New prompt") + " (Enter keeps current; B cancels): ")
            say("Sample script: " + row["reference_text"])
            source = row.get("sample_source", {})
            if source.get("kind") == "book_excerpt":
                say("From: " + str(source.get("chapter_title") or "book text"))
            elif source.get("kind") == "fallback":
                say("Fallback script: no suitable passage long enough for a voice reference.")
            script = field("New script (Enter keeps current; B cancels): ")
            say("Vocal traits: " + (row.get("speech_traits") or "(none)"))
            traits = field("New vocal traits (Enter keeps current; - clears; B cancels): ")
            say("Accent cue (said before every line in this voice): " + (row.get("accent") or "(none)")
                + {"assigned": " (the book's accent for this character's origin)",
                  "description": " (from the voice description)",
                  "traits": " (from the vocal traits you set)",
                  "follows": " (the accent chosen for the voice it follows)"}.get(row.get("accent_source"), ""))
            suggestion = row.get("accent_suggestion") or ""
            if suggestion and suggestion != row.get("accent"):
                say("From the description: " + suggestion)
            accent = field("New accent cue (Enter keeps current; " + ("= uses the suggestion; " if suggestion else "")
                           + "- clears; B cancels): ")
        except KeyboardInterrupt:
            say("\nEdit cancelled. No changes saved or voice generated.")
            return None
        edits = {}
        if prompt:
            edits["prompt"] = prompt
        if script:
            edits["reference_text"] = script
        if traits:
            edits["speech_traits"] = "" if traits == "-" else traits
        if accent:
            edits["accent"] = "" if accent == "-" else suggestion if accent == "=" and suggestion else accent
        if edits:
            session.update_prompt(row["voice_id"], **edits)
        return edits

    def voice_numbers(rows, text):
        """Voice numbers such as "3 5 8-10" (commas allowed) as rows, in cast order."""
        chosen = set()
        for part in text.replace(",", " ").split():
            first, dash, last = part.partition("-")
            if not first.isdecimal() or (dash and not last.isdecimal()):
                raise ValueError("Enter voice numbers such as 3 5 8-10")
            for number in range(int(first), int(last or first) + 1):
                chosen.add(choose(rows, str(number))["voice_id"])
        return [row for row in rows if row["voice_id"] in chosen]

    def designer():
        default = (getattr(session, "config", {}).get("voice_design") or {}).get("type")
        keys = {"l": "local", "g": "gemini", "e": "elevenlabs", "q": "qwen3", "f": "fireredtts3", "m": "moss",
                "z": "zonos3"}
        default = default if default in keys.values() else "local"
        value = ask("Designer: " + " / ".join(f"{key.upper()} {_designer_words(name)}" for key, name in keys.items())
                    + f" (Enter: {_designer_words(default)}; B cancels): ").lower()
        if value in {"b", "/cancel"}:
            return None
        return {"": default, **keys}.get(value) or designer()

    def prepare_untaken(rows):
        try:
            prepared = session.ensure_ready_many([row["voice_id"] for row in rows])
        except (ModelSetupError, VerificationUnavailable, DesignerUnavailable) as exc:
            say(f"Voice preparation paused: {exc}")
            return
        by_id = {row["voice_id"]: row for row in rows}
        for result in prepared:
            if result["error"] is not None:
                say(f"Could not prepare {_label(by_id[result['voice_id']])}: {result['error']}")

    def bulk(rows):
        from .cast_tui_model import bulk_rows, require_accents
        missing, untaken = bulk_rows(rows, "missing"), bulk_rows(rows, "untaken")
        value = ask(f"Generate: M every voice with no voice yet ({len(missing)}) / U every voice without an accepted "
                    f"take ({len(untaken)}; saved verified takes first) / voice numbers such as 3 5 8-10 "
                    "(empty cancels): ").strip()
        if not value:
            return
        scope = {"m": "missing", "u": "untaken"}.get(value.lower(), "chosen")
        targets = voice_numbers(rows, value) if scope == "chosen" else bulk_rows(rows, scope)
        if not targets:
            say("No voice to generate there.")
            return
        require_accents(session, targets, how="Use A to review this book's accents first.")
        if scope == "untaken":
            if ask(f"Prepare {len(targets)} voice(s)? y confirms: ").lower() != "y":
                say("Nothing generated.")
                return
            say(f"Preparing {len(targets)} voice(s)…")
            prepare_untaken(targets)
            return
        chosen_designer = designer()
        if chosen_designer is None:
            return
        replaced = [_label(row) for row in targets if row["selected"] is not None]
        say(f"Voices: {'; '.join(_label(row) for row in targets)}")
        if replaced:
            say(f"The accepted voice of {len(replaced)} of them is replaced by the new one; old takes stay.")
        if ask(f"Generate {len(targets)} voice(s) with {_designer_words(chosen_designer)}? y confirms: ").lower() != "y":
            say("Nothing generated.")
            return
        for index, row in enumerate(targets, 1):
            say(f"[{index}/{len(targets)}] Generating and verifying {_label(row)}…")
            try:
                session.regenerate(row["voice_id"], voice_designer=chosen_designer)
            except (ModelSetupError, VerificationUnavailable, DesignerUnavailable) as exc:
                say(f"Generation paused: {exc}")
                return
            except (ValueError, RuntimeError, OSError) as exc:
                say(f"Could not generate {_label(row)}: {exc}")
        say("Done generating.")

    def notes(row):
        from .character_notes import summary, validate_notes
        changed = bool(row.get("derived_from")) and row["derived_from"].get("basis") != "user"
        current = row.get("notes") or {}
        if changed:
            say("What you know about this changed voice of a character: other names the book calls it by (a later "
                "book's analysis gives lines by them to this voice). It is cloned from its main voice and takes its "
                "accent. To give it a name of its own, use rename-character with its voice ID.")
        else:
            say("What you know about this character, even beyond what this book has revealed so far. It is used for "
                "the character's accent and voice description (as a description of the character, never sent to the "
                "voice designer).")
        say("Now: " + (summary(current) or "(none)"))
        record = dict(current)
        try:
            for field, prompt in (("names", "Other or later names, comma-separated"), ("gender", "Gender"),
                                  ("origin", "Where they come from"), ("notes", "Notes")):
                shown = ", ".join(current.get("names", [])) if field == "names" else current.get(field, "")
                value = ask(f"{prompt} [{shown}] (Enter keeps; - clears; B cancels): ")
                if value.lower() in {"b", "/cancel"}:
                    raise KeyboardInterrupt
                if value == "-":
                    record.pop(field, None)
                elif value and field == "names":
                    record["names"] = list(dict.fromkeys(" ".join(name.split()) for name in value.split(",")
                                                         if name.strip()))
                elif value:
                    record[field] = " ".join(value.split())
        except KeyboardInterrupt:
            say("\nNotes unchanged.")
            return
        record = validate_notes({key: value for key, value in record.items() if value})
        if record == current:
            say("Notes unchanged.")
            return
        session.save_notes(row["voice_id"], record)
        say("Notes saved: " + (summary(record) or "(none: notes from an earlier book are cleared here)"))
        if record and row.get("accent_source") != "chosen" and not changed:
            say("This character's accent is decided again with your notes: use A (or a render does it for a "
                "voice that is already recorded).")
        if record and ask("Ask the analysis model to revise the voice description so it agrees with your notes? "
                          "y asks: ").lower() == "y":
            follow_notes(row, record)

    def follow_notes(row, record):
        from .description_revision import book_requests, revise
        from .description_revision_prompts import FOLLOW_NOTES
        requests = (requests_factory or (lambda: book_requests(session.bundle, config_path, progress=say)))()
        if requests is None:
            raise ValueError("Set provider.model in the TOML configuration to revise descriptions with a model")
        description = row.get("prompt") or row.get("description") or ""
        proposals = revise(requests, [{"voice_id": row["voice_id"], "name": _label(row), "description": description,
                                       "accent": row.get("accent") or "", "known": record}], FOLLOW_NOTES,
                           cast=[{"voice_id": other["voice_id"], "name": _label(other),
                                  "description": other.get("prompt") or other.get("description") or "",
                                  "accent": other.get("accent") or ""}
                                 for other in session.rows() if not other.get("derived_from")],
                           progress=say)
        if row["voice_id"] not in proposals:
            say("The model left the description as it is.")
            return
        say("Now:     " + description)
        say("Revised: " + proposals[row["voice_id"]])
        if ask("Save the revised description? (recordings are unchanged until you regenerate) y saves: ").lower() == "y":
            session.update_prompt(row["voice_id"], prompt=proposals[row["voice_id"]])
            say("Description saved; regenerate the voice to hear it.")
        else:
            say("Description unchanged.")

    def accents():
        from .accent_assignment import review_accent_lines
        from .accent_review import AccentPlanner
        planner = AccentPlanner(session.bundle, session.config, config_path, progress=say)
        if not planner.pending:
            say("Every voice's accent is decided elsewhere (cues chosen in casting, accents in traits you set, or "
                "earlier books); nothing to assign here. Change one voice's cue with E.")
            return
        saved = planner.load_saved()
        say(f"Accents: {len(planner.pending)} voice(s) in this book's plan"
            + (f", from the saved plan ({len(planner.groups)} group(s))" if saved else "; asking the model for a plan")
            + ".")
        if planner.notes_changed:
            say("Your notes changed since these accents were assigned: "
                + ", ".join(planner.label(voice_id) for voice_id in planner.notes_changed[:6])
                + ". Revise (I) to place them with your notes, or save (A) to keep their accents.")
        review_accent_lines(planner, saved=saved, write=say, ask=lambda prompt: input_fn(display(prompt)))

    def pronounce(row):
        from .cast_tui_model import pronounce_command
        readings = list((row.get("pronunciations") or {}).items())
        for index, (word, reading) in enumerate(readings, 1):
            say(f"  {index}. {word} — {reading}")
        value = ask("Which name? Its number, or type a word (empty cancels): ")
        if not value:
            return
        word = readings[int(value) - 1][0] if value.isdecimal() and 1 <= int(value) <= len(readings) else value
        argv = pronounce_command(session, row, word, config_path, plain=True)
        say(f"Opening pronounce for {word}; the cast menu comes back when it closes.")
        if run_external is not None:
            code = run_external(argv)
        else:
            import subprocess
            code = subprocess.run(argv, check=False).returncode
        say(f"Pronounce for {word} closed" + ("." if code in (0, 2) else f" with exit code {code}."))

    last_voice_id = None
    try:
        prepare = getattr(session, "prepare_samples", None)
        if callable(prepare):
            prepare()
        rows = session.rows()
        waiting = sum(row["selected"] is None for row in rows)
        if waiting:
            say(f"{waiting} voice(s) have no accepted voice. Nothing is generated until you ask: review accents "
                "first (A), then G generates one voice and B generates many.")
        _prepare_playback_samples(player, session.rows(), say)
        while True:
            rows = session.rows()
            ready = sum(row["selected"] is not None for row in rows)
            say(f"\nVoice casting — {ready}/{len(rows)} ready")
            width = shutil.get_terminal_size(fallback=(80, 24)).columns
            for line in _menu_lines(rows, width):
                say(line)
            for line in _menu_help_lines(max(8, width), playback_speed.label(player)):
                say(line)
            if last_voice_id is not None:
                last = next((row for row in rows if row["voice_id"] == last_voice_id), None)
                if last:
                    say(f"Without a number, E, N, W, D, G, GG, and G11 use {_label(last)}.")
            action = ask("> ").lower()
            try:
                if action == "q":
                    return
                notice = playback_speed.line_command(action, player)
                if notice is not None:
                    say(notice)
                    continue
                if action == "a":
                    accents()
                    continue
                if action == "b":
                    bulk(rows)
                    continue
                if action.startswith("n") and (action[1:].strip().isdecimal() or not action[1:].strip()):
                    row = selected_row(rows, action[1:].strip())
                    if row is not None:
                        last_voice_id = row["voice_id"]
                        notes(row)
                    continue
                if action.startswith("w") and (action[1:].strip().isdecimal() or not action[1:].strip()):
                    row = selected_row(rows, action[1:].strip())
                    if row is not None:
                        last_voice_id = row["voice_id"]
                        pronounce(row)
                    continue
                if action.startswith("d"):
                    numbers = action[1:].split()
                    if len(numbers) > 2:
                        raise ValueError("Use D source-number target-number to share the target's voice")
                    row = selected_row(rows, numbers[0] if numbers else "")
                    if row is None:
                        continue
                    value = numbers[1] if len(numbers) == 2 else ask(
                        f"Use which voice for {_label(row)}? Target number (empty cancels): ")
                    if not value:
                        continue
                    target = choose(rows, value)
                    if row["voice_id"] == target["voice_id"]:
                        raise ValueError("Choose a different target voice")
                    shared = session.share_voice(row["voice_id"], target["voice_id"])
                    last_voice_id = row["voice_id"]
                    say(f"{_label(row)} now shares {_label(target)}'s voice; no new sample was generated.")
                    affected = (shared or {}).get("affected_voice_ids", [])
                    others = [_label(other) for other in rows
                              if other["voice_id"] in affected and other["voice_id"] != row["voice_id"]]
                    if others:
                        say("Also updated linked roles: " + "; ".join(others) + ".")
                elif action.startswith("e"):
                    row = selected_row(rows, action[1:].strip())
                    if row is None:
                        continue
                    say(f"\nEdit {_label(row)}")
                    linked = linked_roles(rows, row)
                    if linked or row.get("canonical_voice_id", row["voice_id"]) != row["voice_id"]:
                        say("Description and script edits affect the shared voice" +
                            (" used by " + "; ".join(_label(other) for other in linked) if linked else "") +
                            ". Vocal traits apply only to this character.")
                    edits = edit(row)
                    if edits is None:
                        continue
                    last_voice_id = row["voice_id"]
                    if edits:
                        say("Edits saved. The saved sample is unchanged; vocal traits apply to the next render. "
                            "Description and script edits apply when you regenerate.")
                    else:
                        say("No changes saved.")
                elif action.startswith("g"):
                    # G11 is a provider command, not the compact local G 11.
                    key = next((key for key in DESIGNER_KEYS if action.startswith(key)), "g")
                    voice_designer = DESIGNER_KEYS.get(key, "local")
                    row = selected_row(rows, action[len(key):].strip())
                    if row is None:
                        continue
                    say(f"\nRegenerate {_label(row)} with {_designer_words(voice_designer)}")
                    if voice_designer == "elevenlabs":
                        say("ElevenLabs receives this voice prompt and sample script; the verified preview is saved locally for cloning.")
                        say("ElevenLabs requires a 20–1000 character voice description and a 100–1000 character sample script.")
                    if (linked_roles(rows, row)
                            or row.get("canonical_voice_id", row["voice_id"]) != row["voice_id"]):
                        say("This voice is shared. Regeneration updates every linked role.")
                    if edit(row) is None:
                        continue
                    say(f"Generating and verifying {_label(row)}…")
                    voice = session.regenerate(row["voice_id"], voice_designer=voice_designer)
                    last_voice_id = row["voice_id"]
                    from .reference_clips import clip_summary
                    say(f"New voice saved and selected: {clip_summary(voice, getattr(session, 'config', {}))}.")
                    play(row, voice)
                else:
                    row = choose(rows, action)
                    if row["selected"] is None:
                        raise ValueError("No verified sample is available; use G followed by this voice number to retry")
                    last_voice_id = row["voice_id"]
                    play(row, row["selected"])
            except (ValueError, RuntimeError, OSError) as exc:
                say(f"Action stopped: {exc}")
    except EOFError:
        say("\nCasting closed; saved voices and edits are retained.")
    finally:
        player.stop()


def _leave_scripts_missing():
    """A cast opened as a page asks the model for nothing: following a link is no request for paid work."""
    print("Some voices have no sample script yet; each is written when you generate that voice.")
    return False


def playback_normalizer(bundle, config):
    """What makes level-matched playback copies of samples, or None when turned off (``casting.normalize_samples``)."""
    settings = config.get("casting", {})
    if not settings.get("normalize_samples", True):
        return None
    from .book_context import book_store, earlier_stores
    from .loudness import SampleNormalizer
    render = config.get("render", {})
    work = render.get("work_dir") or book_store(bundle["directory"], "work_dir")
    # Earlier books of the series keep their render work in their own directory; their previews are
    # reused for the voices this book inherits.
    earlier = [earlier_work / "voice-previews" for earlier_work in earlier_stores(config, "work_dir")]
    return SampleNormalizer(
        Path(work) / "voice-previews", earlier_dirs=earlier,
        target_lufs=settings.get("sample_loudness_lufs", -20.0),
        true_peak_db=settings.get("sample_true_peak_db", -1.5),
        ffmpeg=render.get("ffmpeg", "ffmpeg"),
    )


def casting_command(args, bundle, config):
    from .casting import CastingSession
    import json

    action = args.action
    attempt_file = getattr(args, "attempt_file", None)
    keep_unselected = getattr(args, "keep_unselected", False)
    include_inherited = getattr(args, "include_inherited", False)
    speech_traits = getattr(args, "speech_traits", None)
    accent = getattr(args, "accent", None)
    pitch = getattr(args, "pitch", None)
    if include_inherited and action != "regenerate-all":
        raise ValueError("--include-inherited is used with --action regenerate-all")
    if action in {"generate", "edit", "play", "accept", "recover"} and not args.voice_id:
        raise ValueError(f"--voice-id is required for --action {action}")
    if args.candidate_id and action not in {"play", "accept"}:
        raise ValueError("--candidate-id is used with --action play or accept")
    if action == "accept" and not args.candidate_id:
        raise ValueError("--candidate-id is required for --action accept")
    if (args.prompt_file or args.text_file) and action not in {"generate", "edit"}:
        raise ValueError("--prompt-file and --text-file are used with --action generate or edit")
    if speech_traits is not None and action not in {"generate", "edit"}:
        raise ValueError("--speech-traits is used with --action generate or edit")
    if accent is not None and action not in {"generate", "edit"}:
        raise ValueError("--accent is used with --action generate or edit")
    if pitch is not None and action not in {"generate", "edit"}:
        raise ValueError("--pitch is used with --action generate or edit")
    if action == "edit" and not (args.prompt_file or args.text_file or speech_traits is not None or accent is not None
                                 or pitch is not None):
        raise ValueError("Provide --prompt-file, --text-file, --speech-traits, --accent, or --pitch to save casting edits")
    if args.voice_id and action in {"interactive", "generate-missing", "regenerate-all", "prepare-samples", "normalize-samples"}:
        raise ValueError("--voice-id is not used with this action")
    if action == "recover" and not attempt_file:
        raise ValueError("--attempt-file is required for --action recover")
    if attempt_file and action != "recover":
        raise ValueError("--attempt-file is used with --action recover")
    if keep_unselected and action != "recover":
        raise ValueError("--keep-unselected is used with --action recover")
    settings = config.get("casting", {})
    enabled = settings.get("normalize_samples", True)
    if action == "normalize-samples" and not enabled:
        raise ValueError("Sample normalization is disabled; set casting.normalize_samples = true")
    if args.voice_id and args.voice_id not in {voice["id"] for voice in bundle["cast"]["voices"]}:
        raise ValueError("Voice ID is not in the bundle cast")
    from .casting import speaking_voices
    speaking = speaking_voices(bundle)
    if args.voice_id and speaking is not None and args.voice_id not in speaking:
        raise ValueError("That voice has no lines in this book, so casting does not offer it; it is cast in a "
                         "book where the character speaks")
    if action in {"interactive", "generate-missing", "regenerate-all", "prepare-samples", "generate"} and not args.text_file:
        from epub_tts_narrator.audition_scripts import ensure_bundle_scripts
        from .book_context import voice_store
        store = voice_store(bundle, config)
        # Voices without lines here are never cast, so they need no audition script either.
        voice_ids = ([args.voice_id] if args.voice_id else
                     None if speaking is None else [voice["id"] for voice in bundle["cast"]["voices"]
                                                   if voice["id"] in speaking])
        if action == "regenerate-all" and not include_inherited:
            # Ignored references do not need new scripts or any analyzer calls.
            voice_ids = [voice["id"] for voice in bundle["cast"]["voices"]
                         if (speaking is None or voice["id"] in speaking)
                         and not (store.load(voice["id"]) or store.regeneration_status(voice["id"])
                                  or {}).get("inherited", False)]
        if voice_ids is None or voice_ids:
            from .voice_clip_counts import extra_clip_plan
            from epub_tts_narrator.tui_support import active_surface_host
            ask = _leave_scripts_missing if action == "interactive" and active_surface_host() is not None else None
            bundle = ensure_bundle_scripts(bundle, getattr(args, "config", None), canonical_id=store.canonical_id,
                                           voice_ids=voice_ids, may_ask_model=ask, extra_clips=extra_clip_plan(bundle, config, canonical_id=store.canonical_id))
    normalizer = (playback_normalizer(bundle, config)
                  if action in {"interactive", "play", "normalize-samples"} else None)
    from epub_tts_narrator.tui_support import wants_tui
    use_tui = action == "interactive" and wants_tui(args)
    session = CastingSession(bundle, config, model_setup_factory=ModelSetup)
    player = AudioPlayer(settings.get("player", ["/usr/bin/afplay"]), normalizer=normalizer)
    try:
        rows = session.rows()
        row = next((r for r in rows if r["voice_id"] == args.voice_id), None)
        if args.voice_id and row is None:
            raise ValueError("Voice ID is not in the bundle cast")
        if args.prompt_file or args.text_file or speech_traits is not None or accent is not None or pitch is not None:
            edits = {}
            if args.prompt_file:
                edits["prompt"] = args.prompt_file.read_text(encoding="utf-8")
            if args.text_file:
                edits["reference_text"] = args.text_file.read_text(encoding="utf-8")
            if speech_traits is not None:
                edits["speech_traits"] = speech_traits
            if accent is not None:
                edits["accent"] = accent
            if pitch is not None:
                edits["pitch"] = pitch
            session.update_prompt(args.voice_id, **edits)
        from epub_tts_narrator.tui_support import active_surface_host
        host = active_surface_host() if action == "interactive" and not getattr(args, "plain", False) else None
        if host is not None or action == "interactive" and use_tui:
            # The cast screen: Textual on a terminal, or the running front end's own (the web page).
            from .cast_tui_model import CastController
            controller = CastController(session, player, config_path=getattr(args, "config", None))
            book = bundle.get("source", {}).get("book", {})
            title = book.get("title") or Path(bundle["directory"]).name
            if host is not None:
                host("cast", controller, title=title)
            else:
                from .cast_tui import run_cast_tui
                run_cast_tui(controller, title=title)
            if controller.reopen:
                # Two characters were merged, say: open the cast again on the saved book.
                player.stop()
                controller.close()
                session.close()
                from .bundle import load_bundle
                if controller.open_next == "shared":
                    # The shared voices' own cast (V), and this one again when the person comes back.
                    from .shared_casting import command as open_shared
                    code, back = open_shared(args, config, book=title)
                    if back != "book":
                        return code
                return casting_command(args, load_bundle(bundle["directory"]), config)
        elif action == "interactive":
            run_casting(session, player, config_path=getattr(args, "config", None))
        elif action == "list":
            print(json.dumps([row] if row else rows, ensure_ascii=False, indent=2))
        elif action == "generate":
            candidate = session.regenerate(args.voice_id)
            from .reference_clips import clip_summary
            print(f"Voice saved and selected: {candidate['candidate_id']} ({clip_summary(candidate, session.config)})\n"
                  + "\n".join(clip["reference_audio"] for clip in voice_clips(candidate)))
        elif action == "generate-missing":
            print(f"Prepared {len(session.generate_missing())} voices for use.")
        elif action == "prepare-samples":
            print(json.dumps(session.prepare_samples(), ensure_ascii=False, indent=2))
        elif action == "refresh-prompts":
            result = session.refresh_prompts(
                voice_ids=[args.voice_id] if args.voice_id else None,
                config_path=getattr(args, "config", None))
            print(f"Refreshed voice descriptions and sample scripts for {len(result['voices'])} distinct voice(s).")
            print(f"Previous drafts and refresh details: {result['history']}")
            print("Recorded voices are unchanged. Use G/GG in casting or regenerate-all to apply the refreshed drafts.")
        elif action == "normalize-samples":
            prepared, failed = _prepare_playback_samples(
                player, rows, lambda text: print(display(text)), include_candidates=True)
            if failed:
                raise ValueError(f"Could not normalize {failed} sample(s); {prepared} playback copies are ready.")
            print(f"Normalized playback copies are ready for {prepared} sample(s).")
        elif action == "regenerate-all":
            if not include_inherited:
                skipped = {row.get("canonical_voice_id", row["voice_id"]) for row in rows
                           if (row["selected"] or row.get("regeneration") or {}).get("inherited", False)}
                rows = [row for row in rows if row.get("canonical_voice_id", row["voice_id"]) not in skipped]
                if skipped:
                    print(f"Skipped {len(skipped)} inherited voice(s). Use --include-inherited to replace them in this book.")
            if not rows:
                print("No voices to regenerate.")
                return 0
            _warn_regenerate_all(rows, book_local=getattr(session, "config", config).get("_book_local_voices", False))
            results = session.regenerate_many([row["voice_id"] for row in rows])
            by_id = {row["voice_id"]: row for row in rows}
            failed = []
            for result in results:
                if result["error"] is not None:
                    label = display(_label(by_id[result["voice_id"]]))
                    failed.append(label)
                    print(f"Could not regenerate {label}: {display(result['error'])}")
            if failed:
                raise ValueError(
                    f"{len(failed)} voices failed regeneration and have no active voice: {', '.join(failed)}. "
                    "Open casting and use G to retry them."
                )
            print(f"Regenerated {len(results)} shared character voices.")
        elif action == "edit":
            print("Casting edits saved. Vocal traits and accent cues apply to the next render; "
                  "the voice description and script apply to the next generation.")
        elif action == "accept":
            candidate = session.accept(args.voice_id, args.candidate_id)
            print(f"Accepted {candidate['candidate_id']} for {args.voice_id} in this series.")
        elif action == "recover":
            candidate = session.recover_attempt(args.voice_id, attempt_file, select=not keep_unselected)
            status = "saved without changing the active voice" if keep_unselected else "saved and selected"
            print(f"Recovered voice {status}: {candidate['candidate_id']}\n"
                  + "\n".join(clip["reference_audio"] for clip in voice_clips(candidate)))
        elif action == "play":
            if row.get("regeneration") and not args.candidate_id:
                raise ValueError("No active voice after bulk regeneration; use G in casting to retry")
            candidate = (next((c for c in row["candidates"] if c["candidate_id"] == args.candidate_id), None)
                         if args.candidate_id else row["selected"] or
                         (row["candidates"][-1] if row["candidates"] else None))
            if candidate is None:
                raise ValueError("No matching voice sample; generate one first")
            print(f"Playing {args.voice_id}: {candidate['candidate_id']}")
            for clip in voice_clips(candidate):  # its clips one after another
                player.start(clip["reference_audio"])
                player.wait()
                if player.interrupted:
                    break
        return 0
    finally:
        player.stop()
        session.close()
