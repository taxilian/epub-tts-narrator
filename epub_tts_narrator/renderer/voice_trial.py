"""Trying a voice on lines of the book without changing the book (cast ``y``).

A trial speaks a few of the book's lines in any voice: a take nobody accepted,
a shared voice, another voice of the cast or of another book. Each line is sent
to Drama 3 as a render sends it: the book's direction and performance controls,
the pronunciations a person chose, the tried voice's accent (and a changed
voice's change), its sampling, and as history the trial's own first and latest
lines before it. The voice's sound and the line's space and equipment effect
are applied to what is heard. The only thing left out is verification: one take
per line, which nothing checked.

Everything is kept in the book's ``render-work/voice-trials/ID/`` (one folder
per voice and choice of lines), never read by a render, so trying the same
again plays at once and an interrupted trial goes on where it stopped. It is
deleted from the trial's screen or by ``prune``.

``Trial`` holds the state both front ends draw (``cast_editors.trial_view``) and
knows no screen; ``CastController`` runs ``make`` as a job.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import threading

from .common import digest, read_json, write_json

VERSION = 1
FOLDER = "voice-trials"
MAX_LINES = 40
SUGGESTED = 6

WAITING, MAKING, READY, FAILED = "waiting", "making", "ready", "failed"


# Which lines ------------------------------------------------------------------------------------


def _ignored(bundle):
    from ..chapter_ignores import bundle_document, ignored_indices
    from ..line_ignores import ignored_segments
    document = bundle_document(bundle)
    return ignored_indices(bundle["directory"], document), ignored_segments(bundle["directory"], document)


def saved_book(bundle):
    """The book as it is saved now: ``bundle``, or read again when it was edited since (a line's direction or words)."""
    from .bundle import load_bundle
    manifest = read_json(Path(bundle["directory"]) / "manifest.json")
    return bundle if digest(manifest) == bundle["bundle_hash"] else load_bundle(bundle["directory"])


def _voices_of(row):
    together = row.get("simultaneous_speakers")
    return [speaker["voice_id"] for speaker in together] if together else [row.get("voice_id")]


def book_lines(bundle, *, voice_id=None, chapter=None):
    """The book's lines a trial may speak, in order: ``[{"segment_id", "chapter", "row", "text"}]``.

    ``voice_id``: only that voice's; ``chapter``: only that chapter's (its number from 1). Ignored
    chapters and lines, and lines with nothing to say (a scene break), are left out.
    """
    from ..spoken_text import build_spoken
    from .bundle import is_silent_control
    chapters, lines = _ignored(bundle)
    found = []
    for number, item in enumerate(bundle["chapters"], 1):
        if number - 1 in chapters or (chapter is not None and number != chapter):
            continue
        for row in item["rows"]:
            if row["id"] in lines or (voice_id is not None and voice_id not in _voices_of(row)):
                continue
            text = build_spoken(row)[0]
            if not is_silent_control(text):
                found.append({"segment_id": row["id"], "chapter": number, "row": row, "text": text.strip()})
    return found


def _features(line):
    """What a line shows of a voice, as the book marks it: its length, its direction, sounds, whispers, punctuation."""
    from ..spoken_text import effective_delivery
    row, words = line["row"], len(line["text"].split())
    found = {("length", "short" if words < 6 else "medium" if words < 25 else "long"): 2}
    direction = effective_delivery(row).casefold()
    if direction:
        found["directed"] = 1
    for word in direction.replace(",", " ").replace(";", " ").split():
        if len(word) > 3:
            found["direction", word] = 2
    for control in (row.get("performance_controls") or {}).get("controls", []):
        if control["kind"] == "vocalization":
            found["sound"] = 3
        elif control["kind"] == "delivery":
            found["delivery", control["tag"]] = 3
    for mark in "!?":
        if mark in line["text"]:
            found[mark] = 2
    return found


def suggested(lines, count=SUGGESTED):
    """``count`` of ``lines`` that differ most in how they are said, in the book's order: segment IDs.

    Each next line is the one showing the most the chosen ones do not (a new direction, a sound, a
    whisper, a question, another length), and of equal ones the furthest from them in the book.
    """
    usable = [line for line in lines if line["row"].get("kind") != "heading" and 2 <= len(line["text"].split()) <= 80]
    usable = usable or list(lines)
    positions = {id(line): index for index, line in enumerate(usable)}
    chosen, shown = [], set()
    while usable and len(chosen) < count:
        def worth(line):
            new = sum(weight for feature, weight in _features(line).items() if feature not in shown)
            at = positions[id(line)]
            return new, min((abs(at - positions[id(other)]) for other in chosen), default=0), -at
        best = max(usable, key=worth)
        usable = [line for line in usable if line is not best]
        chosen.append(best)
        shown |= set(_features(best))
    chosen.sort(key=lambda line: positions[id(line)])
    return [line["segment_id"] for line in chosen]


# Which voice ------------------------------------------------------------------------------------


def _tried(name, record, *, accent, sound, source):
    """``record`` as an engine takes a saved voice, however it was read."""
    from .reference_parts import clips, recording_sha256
    parts = clips(record)
    voice = {"kind": "reference", "voice_id": "voice-being-tried",
             "asset_hash": record.get("asset_hash") or digest({"voice_trial": recording_sha256(record)}),
             **({"clips": parts} if len(parts) > 1 else parts[0])}
    return {"name": name, "voice": voice, "created_with": record.get("created_with"), "accent": accent or "",
            "sound": deepcopy(sound) or {}, "source": source}


def tried_voice(session, voice_id, source):
    """The voice ``source`` names, ready to be tried for ``voice_id`` (the voice of the cast it may replace).

    ``source``: ``{"kind": "take", "take": ID}`` (one of ``voice_id``'s takes), ``{"kind": "failed", "take", "attempt_file"}``
    (a sample that failed verification), ``{"kind": "shared", "id", "sha256"}``, ``{"kind": "cast", "voice_id"}`` or
    ``{"kind": "book", "option"}`` (``CastingSession.book_voice_options``). The accent is the one the character would
    have with that voice; its sound is the character's own, except for another voice of the cast, which is heard as itself.
    """
    from .voice_sound import voice_sounds
    from .workflow import line_cues
    bundle, config, store = session.bundle, session.config, session.store
    kind = source["kind"]
    sounds = voice_sounds(bundle, config)
    own = {"sound": sounds.get(voice_id), "source": source}
    if kind in {"take", "failed"}:
        accent = line_cues(bundle, config, store=store).get(voice_id)
        name = f"{session.voice_label(voice_id)}, take {source['take']}"
        if kind == "failed":
            from .stored_audio import audio_hash
            saved = session._saved_attempt(voice_id, source["attempt_file"])
            record = {"reference_audio": str(saved["wav"]), "reference_file": Path(saved["wav"]).name,
                      "reference_sha256": audio_hash(saved["wav"]), "reference_text": saved["text"],
                      "created_with": saved["request"].get("engine")}
            return _tried(name, record, accent=accent, **own)
        record = store.load(voice_id)
        if record is None or record["candidate_id"] != source["take"]:
            record = store.load_candidate(voice_id, source["take"])
        return _tried(name, record, accent=accent, **own)
    if kind == "shared":
        from .shared_voices import as_binding
        voice = session.shared_voices().load(source["id"], expected=source.get("sha256"))
        positions, left_out = session.usable_shared_clips(voice)
        if not positions:
            raise ValueError(f"Every clip of “{voice['name']}” says a word whose reading you chose in this book "
                             f"({', '.join(dict.fromkeys(word for _, word in left_out))}), so this book cannot use it")
        return _tried(f"the shared voice “{voice['name']}”", as_binding(voice, positions), accent=voice["accent"], **own)
    if kind == "cast":
        other = source["voice_id"]
        record = store.load(other)
        if record is None:
            raise ValueError(f"{session.voice_label(other)} has no accepted take yet")
        return _tried(session.voice_label(other), record, accent=line_cues(bundle, config, store=store).get(other),
                      sound=sounds.get(other), source=source)
    if kind == "book":
        from .book_voice_copy import source_voice
        option = source["option"]
        found = source_voice(config, option["directory"], option["voice_id"])
        return _tried(f"{found['label']} from {found['book']}", found["binding"], accent=found["accent"], **own)
    raise ValueError("Unknown voice to try")


# The trial --------------------------------------------------------------------------------------


def _speaker_words(session, row):
    names = [session.voice_label(voice_id) for voice_id in _voices_of(row) if voice_id is not None]
    return " & ".join(names) or "no speaker yet"


class Trial:
    """One voice on some lines. Every change is announced to ``listeners``; ``lines`` is replaced field by field."""

    def __init__(self, session, voice_id, tried, segment_ids, *, bundle=None):
        from ..spoken_text import effective_delivery
        wanted = set(segment_ids)
        self.bundle = bundle = bundle or session.bundle
        lines = [line for line in book_lines(bundle) if line["segment_id"] in wanted]
        if not lines:
            raise ValueError("None of these lines is spoken in the book (ignored lines cannot be tried)")
        if len(lines) > MAX_LINES:
            raise ValueError(f"A trial speaks at most {MAX_LINES} lines; choose fewer")
        self.left_out = len(wanted) - len(lines)
        self.voice_id, self.tried = voice_id, tried
        self.id = digest({"version": VERSION, "voice": tried["voice"]["asset_hash"],
                          "lines": [line["segment_id"] for line in lines]})[:24]
        self.directory = Path(session.config["render"]["work_dir"]) / FOLDER / self.id
        self.lines = [{"segment_id": line["segment_id"], "chapter": line["chapter"], "row": line["row"],
                       "who": _speaker_words(session, line["row"]), "text": line["text"],
                       "direction": effective_delivery(line["row"]), "state": WAITING, "problem": "", "stopped": False,
                       "attempt": 1, "takes": [], "audio": [], "book": [], "book_whole": False} for line in lines]
        self.listeners = []
        self.usable = True         # whether it can become the character's voice (it is not already)
        self.job = None            # the job making it (``tui_jobs``), while one does
        self.problem = ""          # why no line can be made
        self._stop, self._running = threading.Event(), False
        self._lock = threading.RLock()
        self._restore()

    # State --------------------------------------------------------------------------------------

    def changed(self):
        for listener in list(self.listeners):
            listener()

    @property
    def making(self):
        """Whether lines are being made, or wait their turn to be."""
        return self._running and self.job is not None and self.job.active

    @property
    def unmade(self):
        return [position for position, line in enumerate(self.lines) if line["state"] != READY]

    def begin(self):
        """Before a job is queued to ``make``: False when one already makes every line that is missing."""
        with self._lock:
            if self.making and not self._stop.is_set():
                return False
            self._stop.clear()
            self._running, self.problem = True, ""
            return True

    def stop(self):
        """Make no more lines; the one being spoken is finished first."""
        self._stop.set()

    def redo(self, position):
        """Forget a line's take, so ``make`` speaks it again with another seed. The other lines keep theirs."""
        with self._lock:
            line = self.lines[position]
            if line["state"] == MAKING:
                raise ValueError("This line is being made now")
            line.update(attempt=line["attempt"] + 1, state=WAITING, problem="", stopped=False, takes=[], audio=[])
            self._save()
        self.changed()

    def delete(self):
        """Delete the trial's audio; the book never used it."""
        with self._lock:
            if self.making:
                raise ValueError("Lines are still being made; stop it first")
            for line in self.lines:
                line.update(state=WAITING, problem="", stopped=False, takes=[], audio=[], book=[])
            _remove(self.directory)
        self.changed()

    def _restore(self):
        try:
            saved = read_json(self.directory / "trial.json")
            attempts = {segment_id: attempt for segment_id, attempt in saved["attempts"].items()
                        if type(attempt) is int and attempt >= 1}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return
        for line in self.lines:
            line["attempt"] = attempts.get(line["segment_id"], 1)

    def _save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json(self.directory / "trial.json", {
            "format": "audiobook-voice-trial", "version": VERSION, "voice": self.tried["name"],
            "attempts": {line["segment_id"]: line["attempt"] for line in self.lines}})

    # Making it ---------------------------------------------------------------------------------

    def make(self, session):
        """Speak every line not made yet, in the book's order. Runs in a job; raises when a line could not be made."""
        failed, tried = [], set()
        try:
            with self._lock:
                self._save()
            chunks, spaces = self._plan(session)
            self._find_book_audio(session)
            while (position := self._next(tried, failed)) is not None:
                line = self.lines[position]
                self.changed()
                try:
                    takes = self._line(session, position, chunks.get(line["segment_id"], []), spaces.get(line["segment_id"]))
                except (ValueError, RuntimeError, OSError) as error:
                    from ..tui_jobs import described
                    line.update(state=FAILED, problem=described(error))
                    failed.append(error)
                    self.changed()
                    continue
                except BaseException:  # cancelled while it waited for the speech model, or the cast is closing
                    line["state"] = WAITING
                    raise
                with self._lock:
                    line.update(takes=takes, state=READY, audio=[take["audio"] for take in takes],
                                stopped=any(take["stopped"] for take in takes))
                self.changed()
        except (ValueError, RuntimeError, OSError) as error:
            from ..tui_jobs import described
            self.problem = described(error)
            raise
        finally:
            self._running = False
            self.changed()
        if failed:
            raise failed[0]

    def _next(self, tried, failed):
        """The next line to make, marked as being made; None when there is none (``begin`` then starts another job)."""
        with self._lock:
            same = len(failed) > 1 and str(failed[-1]) == str(failed[-2])  # what stops every line
            for position in self.unmade if not (self._stop.is_set() or same) else ():
                line = self.lines[position]
                if (position, line["attempt"]) not in tried:
                    tried.add((position, line["attempt"]))
                    line.update(state=MAKING, problem="", stopped=False)
                    return position
            self._running = False
            return None

    def _line(self, session, position, parts, space):
        """One line's takes, one per part a render would cut it into: the saved ones, or new ones."""
        from .continuity import ChapterContinuity
        if not parts:
            raise ValueError("This line has no words to say")
        continuity, attempt = None, self.lines[position]["attempt"]
        takes = []
        for part, chunk in enumerate(parts, 1):
            key = self._key(session, chunk, attempt, space)
            take = self._saved(key)
            if take is None:
                engine = session._get_engine()
                if isinstance(self.tried["created_with"], dict):
                    session._check_engine(self.tried["created_with"],
                                          getattr(engine, "voice_binding_identity", engine.identity))
                if continuity is None:
                    # It hears what is before it now, as a render's line does (an earlier line may be redone at any time).
                    continuity = ChapterContinuity({}, {self.voice_id: self.tried["voice"]})
                    for before in range(position):
                        self._hear(continuity, before, self.lines[before]["takes"])
                    self._hear(continuity, position, takes)
                take = self._speak(session, engine, continuity, chunk, key, position, part, len(parts), space)
            takes.append(take)
            if continuity is not None:
                self._hear(continuity, position, [take], part)
        return takes

    def _plan(self, session):
        """``({segment ID: its chunks}, {segment ID: the space the text gives it})``: this trial's lines as a render plans them.

        The rest of the book is left out as ignored lines are, so an unsettled speaker or an untagged name elsewhere stops nothing.
        """
        from ..chapter_ignores import SNAPSHOT_KEY as CHAPTERS_KEY
        from ..line_ignores import SNAPSHOT_KEY as LINES_KEY
        from .voice_sound import SNAPSHOT_KEY as SOUNDS_KEY
        from .workflow import make_render_plan
        bundle, wanted = self.bundle, {line["segment_id"] for line in self.lines}
        role = next((role["id"] for role in bundle["cast"].get("roles", []) if role.get("voice_id") == self.voice_id), None)

        def spoken(row):
            if row["id"] not in wanted:
                return row
            row = {key: value for key, value in row.items() if key not in {"simultaneous_speakers", "ensemble"}}
            return dict(row, voice_id=self.voice_id, role_id=row.get("role_id") or role)
        chapters = [dict(item, rows=[spoken(row) for row in item["rows"]]) for item in bundle["chapters"]]
        numbers = sorted({line["chapter"] for line in self.lines})
        cast = dict(bundle["cast"], voices=[{key: value for key, value in voice.items() if key != "ensemble"}
                                            for voice in bundle["cast"]["voices"]])
        config = dict(session.config)
        # Its own folder for work: the book's saved takes never change how a trial's lines are cut.
        config["render"] = dict(config["render"], chapter_numbers=numbers, paragraph_synthesis=False,
                                work_dir=str(self.directory))
        config[CHAPTERS_KEY] = frozenset(index for index in range(len(chapters)) if index + 1 not in numbers)
        config[LINES_KEY] = frozenset(row["id"] for item in chapters for row in item["rows"] if row["id"] not in wanted)
        config[SOUNDS_KEY] = {}
        config["_accent_snapshot"] = {self.voice_id: self.tried["accent"]} if self.tried["accent"] else {}
        plan = make_render_plan(dict(bundle, chapters=chapters, cast=cast), config, capabilities={"multi_speaker": False},
                                ending=False, read_only=True)
        if plan["errors"]:
            raise ValueError(plan["errors"][0])
        chunks, spaces = {}, {}
        for chapter in plan["chapters"]:
            spaces.update(chapter.get("line_spaces") or {})
            for chunk in chapter["chunks"]:
                if not chunk.get("silent_control"):
                    chunks.setdefault(chunk["segment"]["id"], []).append(chunk)
        return chunks, spaces

    def _sound(self, chunk, space):
        from .voice_sound import line_setting
        return line_setting(self.tried["sound"], space), (chunk["segment"].get("voice_effect") or {}).get("preset")

    def _key(self, session, chunk, attempt, space):
        """What makes a line's take this one: everything sent but the history, and the sound put on it."""
        from .role_sampling import chunk_overrides, narration_rule
        config = session.config
        setting, preset = self._sound(chunk, space)
        engine = {key: value for key, value in config["engine"].items() if key != "api_key"}
        return digest({"version": VERSION, "voice": self.tried["voice"]["asset_hash"], "text": chunk["spoken_text"],
                       "send": list(_send(chunk, self.voice_id)), "engine": engine, "sampling": chunk_overrides(chunk, config),
                       "rule": narration_rule(chunk, config), "seed": self._seed(session, attempt),
                       "sound": setting, "preset": preset, "sample_rate": config["render"]["sample_rate"]})[:32]

    @staticmethod
    def _seed(session, attempt):
        return (session.config["render"]["seed"] + attempt - 1) % 2**32

    def _saved(self, key):
        from .stored_audio import audio_present
        try:
            take = read_json(self.directory / f"{key}.json")
            name = take["file"]
            if Path(name).name != name or not audio_present(self.directory / name):
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return self._loaded(take)

    def _loaded(self, take):
        from .stored_audio import locate
        return dict(take, audio=str(locate(self.directory / take["file"])))

    def _speak(self, session, engine, continuity, chunk, key, position, part, parts, space):
        """One take of one chunk, as heard in the book; its record is written last."""
        from .audio_naming import descriptive_audio_filename
        from .assembly import normalize_clip
        from .continuity import is_pinnable
        from .continuity_codes import persist
        from .role_sampling import chunk_sampling
        from .stored_audio import store_quietly
        from .voice_sound import apply_sound
        config, line = session.config, self.lines[position]
        text, direction, options = _send(chunk, self.voice_id)
        owner = (self.tried["name"], line["who"], line["segment_id"] + (f" part {part}" if parts > 1 else ""), key[:12])
        raw, dry, final = (self.directory / descriptive_audio_filename(purpose, *owner, suffix=".wav") for purpose in (
            "voice-trial-engine-output", "voice-trial-without-effects", "voice-trial"))
        for path in (raw, dry, final):
            path.unlink(missing_ok=True)
        request = {"kind": "voice_trial", "key": key, "chunk": chunk}
        ffmpeg, rate = config["render"].get("ffmpeg", "ffmpeg"), config["render"]["sample_rate"]
        try:
            with (chunk_sampling(chunk, config),
                  continuity.transaction(request, pinnable=is_pinnable(chunk), position=(position, part))):
                metadata = persist(self.directory, raw, engine.synthesize(
                    text, self.tried["voice"], raw, seed=self._seed(session, line["attempt"]), direction=direction,
                    **options) or {})
            normalize_clip(raw, dry, sample_rate=rate, ffmpeg=ffmpeg)
            setting, preset = self._sound(chunk, space)
            if setting or preset:
                apply_sound(dry, final, setting or None, preset, ffmpeg=ffmpeg, sample_rate=rate)
            else:
                dry.replace(final)
        finally:
            raw.unlink(missing_ok=True)
            dry.unlink(missing_ok=True)
        store_quietly(final)
        take = {"file": final.name, "codes": metadata.get("continuity_codes"), "pinnable": is_pinnable(chunk),
                "stopped": metadata.get("finish_reason") == "silence"}
        with self._lock:
            write_json(self.directory / f"{key}.json", take)
        return self._loaded(take)

    def _hear(self, continuity, position, takes, part=1):
        """Let the lines after this one hear ``takes``, as a render's lines hear the ones before them."""
        for number, take in enumerate(takes, part):
            if take["codes"] is not None and not take["stopped"]:
                continuity.remember(self.directory, take["codes"], pinnable=take["pinnable"], voices=[self.voice_id],
                                    position=(position, number))

    # The book's own audio -------------------------------------------------------------------------

    def _find_book_audio(self, session):
        """Where the book already has a take of a line, its audio, to compare with (with that voice's own sound)."""
        from ..review_tui_render import RenderIndex
        from .voice_sound import line_setting, voice_sounds
        index = RenderIndex(self.bundle["directory"], config=session.config)
        sounds = None
        for line in self.lines:
            if line["book"]:
                continue
            try:
                found = index.chapter(line["chapter"])
                clips = found["segments"].get(line["segment_id"], [])
                if any(clip.get("voice_id") for clip in clips):
                    clips = []  # several voices say it together: no one file holds it
                paths, whole = [], False
                for clip in clips:
                    path, paragraph = _take_in_use(found["work_directory"], clip["request_hash"])
                    if path is None:
                        paths = []
                        break
                    paths.append(path)
                    whole = whole or paragraph
                if not paths:
                    continue
                if sounds is None:
                    sounds = voice_sounds(self.bundle, session.config)
                row = line["row"]
                setting = {} if whole else line_setting(sounds.get(row.get("voice_id")),
                                                        _space(row))
                preset = None if whole else (row.get("voice_effect") or {}).get("preset")
                if setting or preset:
                    paths = [self._with_sound(session, path, line, setting, preset) for path in paths]
                line.update(book=paths, book_whole=whole)
            except (OSError, ValueError, KeyError):
                continue  # the comparison is an extra: a render's own records say what is wrong with them
        self.changed()

    def _with_sound(self, session, source, line, setting, preset):
        from .audio_naming import descriptive_audio_filename
        from .stored_audio import audio_hash, audio_present, locate, store_quietly
        from .voice_sound import apply_sound
        config = session.config["render"]
        key = digest([audio_hash(source), setting, preset])[:12]
        target = self.directory / descriptive_audio_filename("book-take-with-effects", line["who"], line["segment_id"],
                                                             key, suffix=".wav")
        if not audio_present(target):
            apply_sound(source, target, setting or None, preset, ffmpeg=config.get("ffmpeg", "ffmpeg"),
                        sample_rate=config["sample_rate"])
            store_quietly(target)
        return str(locate(target))


def _space(row):
    space = (row.get("voice_space") or {}).get("space")
    return None if space == "none" else space


def _send(chunk, voice_id):
    """``(text, direction, options)`` of one single-voice chunk, as ``workflow`` gives them to the engine."""
    from .performance_compiler import performance_kwargs
    from .performance_runtime import is_expressive, synthesis_direction
    from .speech_text import trim_speech_text
    text = chunk["spoken_text"] if is_expressive(chunk) else trim_speech_text(chunk["spoken_text"])
    return text, synthesis_direction(chunk, voice_id), performance_kwargs(chunk, voice_id)


def _take_in_use(work, request_hash):
    """``(the audio of a chunk's take in use, whether it holds a whole paragraph)``; ``(None, False)`` without one."""
    from .stored_audio import locate
    from .take_review import TakeReview
    review = TakeReview(work, {"casting": {}}, None, request_hash)
    used = next((row for row in review.takes() if row["accepted"] and row["audio_path"]), None)
    if used is None:
        return None, False
    try:
        chunk = read_json(Path(work) / "clips" / request_hash / "accepted.json")["request"]["chunk"]
        whole = len(chunk.get("paragraph_turns") or []) > 1
    except (OSError, ValueError, KeyError, TypeError):
        whole = False
    return str(locate(used["audio_path"])), whole


def _remove(directory):
    """Delete one trial's folder (never through a link)."""
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError("The trial's folder is a link; it was not deleted")
    if directory.is_dir():
        shutil.rmtree(directory)
