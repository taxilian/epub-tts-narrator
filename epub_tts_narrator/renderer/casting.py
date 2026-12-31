"""Voice casting with automatic selection and immutable audition history.

Startup adopts an existing verified take or generates a missing voice. Bulk
regeneration clears its active choices first and keeps failures visible until
explicitly repaired. Browsing saved voices stays model-free.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import os
import re
import shutil
import sys
import threading
import uuid

from .audio_naming import validate_audio_filename
from ..changed_voices import names as changed_names
from .reference_parts import (alike, clip_count as clip_files, clips as voice_clips, known_audio, recording_sha256, same_recording,
                              scripts as voice_scripts, stored_recording)
from .common import digest, file_hash, read_json, write_json
from .diagnostics import configured_secrets, safe_error_text
from .quality import validate_audio, validation_key, text_confirmation_unavailable
from .take_selection import attempt_paths
from .voice_bindings import design_voice, designer_identity, make_room_for_designer, require_designer
from .voice_prompts import (MAX_PROMPT_CHARACTERS, audiobook_voice_prompt,
                           default_voice_prompt as _default_voice_prompt,
                           designer_prompt, voice_prompt_description, wants_strong_accent)
from .workflow import RenderBlocked, SpeechVerificationFailed, VerificationUnavailable, _seed, verified_take
from ..contracts import SPOKEN_KINDS


MAX_REFERENCE_CHARACTERS = 1000
MAX_PENDING_RECORD_BYTES = 4 * 1024 * 1024
MAX_PENDING_AUDIO_BYTES = 128 * 1024 * 1024


# A sample a person listened to and chose although it failed verification (``accept_rejected``).
MANUAL_ACCEPTANCE = "manual_casting_acceptance"


class CandidateRefused(RenderBlocked):
    """A saved take today's checks refuse; ``report`` says why, for a person who listened and wants it (``accept``)."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


# Failures no listening can overrule: there is no usable voice in the audio.
UNUSABLE_REASONS = frozenset({"invalid_audio", "silent_audio", "audio_too_short", "audio_too_quiet",
                              "generation_or_verification_error"})


def _unusable(report):
    """Whether a report says the audio itself is unusable ("invalid_audio: …" counts by its name)."""
    return any(part.strip() in UNUSABLE_REASONS for reason in report.get("reasons") or []
               for part in str(reason).split(":"))  # "clip 2: silent_audio" too


def is_manual_acceptance(candidate):
    """Whether a saved candidate is a person's choice of a sample that failed verification."""
    report = (candidate or {}).get("verification") or {}
    return (report.get("text_confirmation_method") == MANUAL_ACCEPTANCE
            and report.get("ordinary_verification_passed") is False
            and isinstance(((candidate or {}).get("creation") or {}).get("manual_acceptance"), dict))


def superseded_takes(candidates):
    """IDs of takes kept again as a person's choice (``CastingSession._as_chosen``): the same recording twice."""
    return {((item.get("creation") or {}).get("manual_acceptance") or {}).get("candidate_id")
            for item in candidates} - {None}


def is_persons_choice(candidate):
    """Whether a saved candidate is used because a person chose it, so the recognizer is never asked about it:
    a failed sample accepted by hand, or a person's own recording (``recorded_voices``)."""
    from .recorded_voices import is_recorded
    return is_manual_acceptance(candidate) or is_recorded(candidate)


_ATTEMPTS = {}
_ATTEMPTS_LOCK = threading.Lock()


def store_casting_workspace(directory):
    """Keep a casting take directory's remaining WAVs as exact FLAC once its take was accepted; returns them.

    Takes and joined references are stored as they are recorded; this catches
    WAVs an older version left in the directory. Raw float output stays WAV
    (FLAC cannot hold it); it is removed once its take is recorded.
    """
    from .flac_migration import wavs
    from .stored_audio import store_quietly
    directory = Path(directory)
    if directory.is_symlink() or not (directory / "accepted.json").is_file():
        return []
    return [stored for stored in (store_quietly(path) for path in wavs(directory)) if stored is not None]


def _casting_attempts(root):
    """Every saved casting attempt record under ``root``: [(path, record)], each file read again only when it changes."""
    found = []
    try:
        folders = [folder for folder in root.iterdir() if folder.is_dir() and not folder.is_symlink()]
    except OSError:
        return found
    for folder in folders:
        for _, path in attempt_paths(folder):
            if path.is_symlink():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            key = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            with _ATTEMPTS_LOCK:
                cached = _ATTEMPTS.get(path)
            if cached is None or cached[0] != key:
                try:
                    record = read_json(path)
                except (OSError, ValueError):
                    continue
                cached = (key, record if isinstance(record, dict) else {})
                with _ATTEMPTS_LOCK:
                    _ATTEMPTS[path] = cached
            found.append((path, cached[1]))
    return found


def _validate_text(value, label, limit):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    if len(value) > limit:
        raise ValueError(f"{label} must be at most {limit} characters")
    if any(ord(character) < 32 and character not in "\n\r\t" for character in value):
        raise ValueError(f"{label} contains control characters")
    return value


_WORD = re.compile(r"[^\W\d_][\w'’\-‐‑]*")


def _name_words(names):
    """The capitalized words of a character's names and aliases, each once (``Ce'Nedra``, ``Tor-Vell``)."""
    from ..name_pronunciations import name_key
    words = {}
    for name in names:
        for match in _WORD.finditer(name or ""):
            word = match.group().strip("'’-‐‑")
            if not word[:1].isupper():
                continue  # "the shape", "cowled": ordinary words keep the engine's reading
            try:
                key = name_key(word)
            except ValueError:
                continue
            words.setdefault(key, word)
    return list(words.values())


def _name_readings(directory):
    """``reading(word)``: how ``pronounce`` says a word in this book (confirmed, a draft, or the default)."""
    from ..name_pronunciations import describe_reading, effective_definitions, load_local, name_key, reading_of
    try:
        definitions, drafts = effective_definitions(directory), load_local(directory)["drafts"]
    except (OSError, ValueError) as error:
        return lambda word: f"unreadable ({error})"

    def reading(word):
        key = name_key(word)
        if key in definitions:
            origin = " (from an earlier book)" if definitions[key]["inherited"] else ""
            return describe_reading(reading_of(definitions[key])) + origin
        if key in drafts:
            return f"draft {describe_reading(reading_of(drafts[key]))}, not confirmed"
        return "engine default"
    return reading


def _pronunciations(words, readings):
    """{word: how it is said} for the words worth choosing a reading for.

    A word with a reading already is always listed; otherwise ordinary
    dictionary words in a title or epithet ("The", "Princess", "Old") are left
    out, and invented names ("Zandramas", "Garath") are listed.
    """
    from ..name_pronunciations import in_dictionary
    listed = {}
    for word in words:
        reading = readings(word)
        if reading != "engine default" or not in_dictionary(word):
            listed[word] = reading
    return listed


def speaking_voices(bundle):
    """The voice IDs with at least one line in this book, or None when the bundle carries no chapter rows.

    The analysis casts every named character so a series keeps identities,
    including characters a book only names. Casting leaves those out
    entirely: nothing of them is rendered, and a book where they speak casts
    them. Without chapter rows (a bundle loaded without its scripts) nothing
    can be told apart, so every voice counts.
    """
    counts = passage_counts(bundle)
    return None if counts is None else set(counts)


def passage_counts(bundle):
    """``{voice_id: passages}``: how many of this book's passages each voice speaks in, or None without chapter rows.

    A passage counts once for every voice heard in it: its speaker, the speakers saying it with them, and a
    group's ensemble voices (``COLLECTIVE_VOICES.md``; the line is still the group's, so the group counts too,
    even when only its members are heard).
    """
    rows = [row for chapter in bundle.get("chapters", []) for row in chapter.get("rows", [])]
    if not rows:
        return None
    from ..ensembles import lanes_of
    voices = {voice["id"]: voice for voice in bundle.get("cast", {}).get("voices", [])}
    counts = {}
    for row in rows:
        performers = [row.get("voice_id"), *(speaker.get("voice_id") for speaker in row.get("simultaneous_speakers", []))]
        heard = set()
        for voice_id in filter(None, performers):
            heard.add(voice_id)
            heard.update(lanes_of(voices[voice_id]) if voice_id in voices else ())
        for voice_id in heard:
            counts[voice_id] = counts.get(voice_id, 0) + 1
    return counts


def _require_available_confirmation(report):
    if text_confirmation_unavailable(report):
        raise VerificationUnavailable(
            "Speech text confirmation is unavailable. The saved voice was retained; "
            "rerun the same command to retry verification without regenerating it."
        )


def _recovery_inputs(request):
    """Compare saved Gemini work across known wrappers, never rewrite it.

    Gemini reuses its already-created remote voice even if another take is
    needed. Other designers may create a new voice on retry, so their prompts
    must remain exact. Recovered requests retain their original prompt/nonce.
    """
    result = {key: value for key, value in request.items() if key != "nonce"}
    designer = result.get("designer")
    if (isinstance(designer, dict) and designer.get("engine") == "gemini_voice_design"
            and isinstance(result.get("prompt"), str)):
        result["prompt"] = voice_prompt_description(result["prompt"])
    return result


def _pcm16_at(path, rate):
    """Whether ``path`` is a mono 16-bit PCM WAV at ``rate`` (what previews mix); False when absent or another format."""
    import wave
    from .stored_audio import open_wave
    try:
        with open_wave(path) as stream:
            return stream.getsampwidth() == 2 and stream.getframerate() == rate and stream.getnchannels() == 1
    except (OSError, EOFError, wave.Error, ValueError):
        return False


# One voice's settings are read, changed and saved in one go, whichever session or thread does it.
_DRAFTS = threading.RLock()


def _about_voice(method):
    """Run a per-voice method with its log lines saying whose voice it is."""
    import functools

    @functools.wraps(method)
    def wrapper(self, voice_id, *args, **kwargs):
        with self._noticing(voice_id):
            return method(self, voice_id, *args, **kwargs)
    return wrapper


# Cast rows say where a voice's cue came from (``speech_traits.accent_sources``); a voice
# following another's chosen cue is "follows", since "chosen" means this voice's own choice.
_ACCENT_SOURCE_LABELS = {"chosen": "follows", "traits": "traits", "assigned": "assigned", "inherited": "assigned",
                         "description": "description"}


class CastingSession:
    """Series-scoped casting operations shared by CLI and terminal UI."""

    def __init__(self, bundle, config, *, engine_factory=None, verifier_factory=None,
                 designer_factory=None, model_setup_factory=None, notify=print, batch_lease=None):
        from .book_context import resolve_book_config, voice_store
        config = resolve_book_config(bundle, config)
        self.bundle = deepcopy(bundle)
        self.config = deepcopy(config)
        from .config import resolve_voice_design
        self.config["voice_design"] = resolve_voice_design(config)
        self._model_setup = model_setup_factory(self.config) if model_setup_factory else None
        self._notice = threading.local()  # the voice this thread is working on, for its log lines
        self.notify = notify
        self.store = voice_store(bundle, config)
        self._engine_factory = engine_factory
        self._verifier_factory = verifier_factory
        self._designer_factory = designer_factory
        self._engine = None
        self._verifier = None
        self._actual_verifier = None
        self._verifier_runtime = None
        self._designer = None
        self._samples = {}
        self._cleanup_attempted = set()
        # Casting folders (request hashes) whose hosted Gemini voice is being made now, by this session or
        # its pool workers, which share this set: a cleanup sweep leaves them to their own generation.
        self._creations_in_progress = set()
        self._batch_lease = batch_lease
        self._lock_guard = threading.Lock()
        self._script_guard = threading.Lock()  # one request for sample scripts at a time
        self._resource_guard = threading.RLock()  # the engine and the verifier are each made once
        self._lock_holders = 0
        self._held_lock = None
        # Temporary local/G11 choices must retain the session's verifier owner.
        # Hosted designers generate several voices at once, all verified on this one thread;
        # a configured key means the cast screen may choose one for a pool.
        self._use_verifier_runtime = (
            self.config.get("voice_design", {}).get("type") in {"gemini", "elevenlabs"}
            or any(isinstance((self.config.get(name) or {}).get("api_key"), str)
                   and self.config[name]["api_key"].strip() for name in ("gemini", "elevenlabs")))
        self._closed = False
        # A person's clones (voice_clones.py, cast K) make a voice derived_from another like the analysis's.
        from .voice_clones import cast_voices
        self._profiles = {voice["id"]: deepcopy(voice) for voice in cast_voices(self.bundle, self.config)}
        if len(self._profiles) != len(bundle["cast"]["voices"]):
            raise ValueError("Duplicate voice ID in cast")
        self._passages = passage_counts(bundle)
        speaking = None if self._passages is None else set(self._passages)
        # Voices casting offers: those with lines in this book (profiles keep every voice for shared recordings).
        self._cast_ids = [voice_id for voice_id in self._profiles if speaking is None or voice_id in speaking]
        self._series_names = None   # names of other books' voices (any_voice_label), read once when needed
        self._validate_paths()

    @property
    def notice(self):
        if self.config.get("voice_design", {}).get("type") == "elevenlabs":
            return ("ElevenLabs designs a voice preview remotely from the description and sample script; "
                    "the verified recording is saved and reused locally by the audiobook engine. "
                    "No permanent ElevenLabs voice is created.")
        if self.config.get("voice_design", {}).get("type") == "gemini":
            return ("Gemini creates new voices remotely from the description and sample script; "
                    "the audiobook engine reuses their verified saved recordings locally.")
        from .local_designers import SPECS
        if self.config.get("voice_design", {}).get("type") in SPECS:
            return (f"{SPECS[self.config['voice_design']['type']].label} designs this voice on this Mac from the "
                    "description and sample script; the audiobook engine reuses the verified saved recording.")
        if (self.config.get("voice_design", {}).get("type", "engine") == "engine"
                and self.config.get("engine", {}).get("type") == "drama3_mlx"):
            return "Local Fish Audio Drama 3 designs this voice from the prompt, then reuses the saved recording."
        if self.config.get("voice_design", {}).get("type", "engine") != "engine":
            return "The voice designer applies this prompt; the audiobook engine reuses the saved reference."
        return "Creating a voice requires an engine with voice-design support or a configured voice designer."

    def _validate_paths(self):
        if self._closed:
            raise ValueError("Casting session is closed")
        expected = self.bundle["manifest"].get("provenance", {}).get("series", {}).get("series_id")
        if expected and expected != self.config["voices"]["series_id"]:
            raise ValueError("Configured voices.series_id must match the analyzer's series ID")
        from .book_context import validate_book_paths
        validate_book_paths(self.bundle, self.config)
        if self.store.directory.is_symlink():
            raise ValueError("The series voice directory must not be a symlink")
        drafts = self.store.directory / "casting-drafts"
        if drafts.is_symlink():
            raise ValueError("The casting draft directory must not be a symlink")
        audits = self.store.directory / "casting-acceptance"
        if audits.is_symlink():
            raise ValueError("The casting acceptance directory must not be a symlink")
        if (self.store.directory / "casting-refreshes").is_symlink():
            raise ValueError("The casting refresh directory must not be a symlink")

    def unheard_reason(self, voice_id):
        """Why ``voice_id`` gets no recording of its own: a group heard only as its characters
        (``ensembles.unheard_lead``) whose recording no other voice uses; else None."""
        from ..ensembles import unheard_lead
        profile = self._profiles.get(voice_id)
        if not unheard_lead(profile) or any(other != voice_id and self.store.canonical_id(other) == voice_id
                                            for other in self._cast_ids):
            return None
        count = len(profile["ensemble"]["members"])
        return (f"{self.voice_label(voice_id)} is heard only as its {count} characters, so its own voice is never "
                "played and needs no recording; C changes the group's voices")

    def _require_heard(self, voice_id):
        reason = self.unheard_reason(voice_id)
        if reason:
            raise ValueError(reason)

    def _profile(self, voice_id):
        if not isinstance(voice_id, str) or voice_id not in self._profiles:
            raise ValueError("Voice ID is not in the bundle cast")
        canonical = self.store.canonical_id(voice_id)
        profile = deepcopy(self._profiles.get(canonical, self._profiles[voice_id]))
        profile["id"] = canonical
        return profile

    #: A new take is only a try: ``regenerate`` never puts it in use (the shared voices, ``shared_casting``).
    tries = False

    @contextmanager
    def _locked(self):
        """Hold the voice store's lease. Threads of this one session share it.

        The lease keeps other processes out; inside this session a screen
        saves while voices generate. A generation reads its voice's settings
        once, as it starts, and never writes over a later change
        (``_keep_draft``); what it would put its own take over (the take in
        use, whose recording a voice uses) the screen saves after it.
        """
        if self._batch_lease is not None:
            self._batch_lease.require_active()
            yield
            return
        with self._lock_guard:
            if self._lock_holders == 0:
                self._validate_paths()
                lock = self.store.lock()
                try:
                    from ..voice_profile_guard import require_valid_profiles
                    require_valid_profiles(self.bundle["directory"])
                    self.store.persist_aliases()
                except BaseException:
                    lock.rmdir()
                    raise
                self._held_lock = lock
            self._lock_holders += 1
        try:
            yield
        finally:
            with self._lock_guard:
                self._lock_holders -= 1
                if self._lock_holders == 0:
                    lock, self._held_lock = self._held_lock, None
                    lock.rmdir()

    def _draft_path(self, voice_id):
        voice_id = self.store.canonical_id(voice_id)
        return self.store.directory / "casting-drafts" / (digest(voice_id)[:24] + ".json")

    def _sample_default(self, voice_id):
        from .samples import select_sample
        canonical = self.store.canonical_id(voice_id)
        if canonical not in self._samples:
            # A later book may expose only an alias while the series store
            # retains a canonical voice ID from an earlier cast.
            present_id = next(item for item in self._profiles
                              if self.store.canonical_id(item) == canonical)
            self._samples[canonical] = select_sample(
                self.bundle, present_id, canonical_id=self.store.canonical_id,
                fallback_text=self.config["voices"]["reference_text"])
        return deepcopy(self._samples[canonical])

    def _is_generic_script(self, text):
        from .config import DEFAULTS
        return text.strip() in {
            DEFAULTS["voices"]["reference_text"].strip(),
            self.config["voices"]["reference_text"].strip(),
        }

    def _sample_draft(self, prompt, text, source, voice_id):
        from .samples import sample_word_count
        # Present old drafts without application framing; stored requests and
        # selected recordings retain their original provenance unchanged.
        prompt = voice_prompt_description(prompt)
        # A user-entered script or an established book excerpt survives later
        # books. Legacy defaults and short automatic scripts acquire a fuller
        # audition. This never edits a saved audio transcript or cloning audio.
        if source is not None and (source.get("kind") == "user" or
                (source.get("kind") in {"book_excerpt", "book_excerpts", "casting_script"}
                 and sample_word_count(text) >= 25)):
            return {"prompt": prompt, "reference_text": text, "sample_source": deepcopy(source)}
        if source is None and not self._is_generic_script(text):
            return {"prompt": prompt, "reference_text": text, "sample_source": {"kind": "user"}}
        sample = self._sample_default(voice_id)
        source = sample["source"]
        if sample["reference_text"] != text:
            source["replaces_reference_text"] = text
        return {"prompt": prompt, "reference_text": sample["reference_text"], "sample_source": source}

    def _draft(self, voice_id, selected=None):
        """The voice's next generation: prompt, sample script and, for a changed voice with one, its ``pitch``.

        A changed voice's ``pitch`` (semitones, 0 = unshifted) is a person's
        choice when they made one, else the one its recording was made with,
        else the analysis's ``derived_from.pitch``; absent when none applies.
        ``tuning`` (``zonos_voice``) is present when a ZONOS3 model makes its next
        clips instead of a Drama 3 clone.
        """
        draft = self._draft_without_pitch(voice_id, selected)
        derived = self._profile(voice_id).get("derived_from")
        if not isinstance(derived, dict):
            draft.pop("pitch", None)
            draft.pop("tuning", None)
            return draft
        if not self._draft_path(self.store.canonical_id(voice_id)).exists():
            # Never edited here: made again the way its recording was made.
            made = ((selected or {}).get("creation") or {}).get("derived_from")
            from .zonos_voice import valid_tuning
            if isinstance(made, dict) and valid_tuning(made.get("tuning")):
                draft["tuning"] = deepcopy(made["tuning"])
        if "pitch" not in draft:
            made = ((selected or {}).get("creation") or {}).get("derived_from")
            pitch = made.get("pitch") if isinstance(made, dict) else None
            pitch = pitch if type(pitch) is int else derived.get("pitch")
            if type(pitch) is int:
                draft["pitch"] = pitch
        return draft

    def _draft_without_pitch(self, voice_id, selected=None):
        profile = self._profile(voice_id)
        voice_id = self.store.canonical_id(voice_id)
        path = self._draft_path(voice_id)
        if not path.exists() and not path.is_symlink():
            creation = selected.get("creation", {}) if selected else {}
            text = (creation.get("requested_reference_text", voice_scripts(selected)[0])
                    if selected else self.config["voices"]["reference_text"])
            prompt = creation.get("requested_description")
            derived = profile.get("derived_from") if isinstance(profile.get("derived_from"), dict) else None
            if derived:
                # A clone's "prompt" is the change it is cloned with (e edits it), never its description:
                # the one its recording was made with, else the analysis's or a person's.
                made = creation.get("derived_from") if isinstance(creation.get("derived_from"), dict) else {}
                prompt = made.get("instruction") or derived["instruction"]
            if prompt is None:
                prompt = _default_voice_prompt(profile)
            from .samples import MissingSampleScript
            try:
                return self._sample_draft(
                    prompt, text,
                    creation.get("sample_source"), voice_id)
            except MissingSampleScript:
                if not derived:
                    raise
                # The same person: their main voice's audition script serves the clone.
                base = self._draft(derived["voice_id"], self.store.load(derived["voice_id"]))
                return {"prompt": prompt, "reference_text": base["reference_text"],
                        "sample_source": deepcopy(base["sample_source"])}
        if path.is_symlink() or not path.is_file():
            raise ValueError("Casting draft must be a regular file")
        record = read_json(path)
        keys = {"format", "version", "series_id", "voice_id", "prompt", "reference_text", "sha256"}
        if isinstance(record, dict) and record.get("version") == 2:
            keys.add("sample_source")
            if "pitch" in record:
                keys.add("pitch")  # a changed voice's chosen pitch (``pitch_shift``)
            if "tuning" in record:
                keys.add("tuning")  # a changed voice made with ZONOS3: its settings (``zonos_voice``)
            if "extra_scripts" in record:
                keys.add("extra_scripts")  # a person's scripts for clips 2 and on (cast s)
        if not isinstance(record, dict) or set(record) != keys:
            raise ValueError("Invalid casting draft")
        if "pitch" in record:
            from .pitch_shift import valid_pitch
            if record["pitch"] != 0 and not valid_pitch(record["pitch"]):
                raise ValueError("Invalid casting draft pitch")
        if "tuning" in record:
            from .zonos_voice import valid_tuning
            if not valid_tuning(record["tuning"]):
                raise ValueError("Invalid casting draft tuning")
        payload = {key: value for key, value in record.items() if key != "sha256"}
        if (record["format"] != "audiobook-casting-draft" or type(record["version"]) is not int
                or record["version"] not in {1, 2} or record["series_id"] != self.store.series_id
                or record["voice_id"] != voice_id or record["sha256"] != digest(payload)):
            raise ValueError("Casting draft identity or checksum changed")
        _validate_text(record["prompt"], "Voice prompt", MAX_PROMPT_CHARACTERS)
        _validate_text(record["reference_text"], "Sample text", MAX_REFERENCE_CHARACTERS)
        source = record.get("sample_source")
        if record["version"] == 2 and (
                not isinstance(source, dict) or source.get("kind") not in {
                    "user", "book_excerpt", "book_excerpts", "casting_script", "fallback"}):
            raise ValueError("Invalid casting sample source")
        draft = self._sample_draft(record["prompt"], record["reference_text"], source, voice_id)
        if "extra_scripts" in record:
            extras = record["extra_scripts"]
            if not isinstance(extras, list) or not all(isinstance(text, str) for text in extras):
                raise ValueError("Invalid casting draft clip scripts")
            for text in extras:
                _validate_text(text, "Sample text", MAX_REFERENCE_CHARACTERS)
            draft["extra_scripts"] = list(extras)
        return {**draft, **{key: deepcopy(record[key]) for key in ("pitch", "tuning") if key in record}}

    def _keep_draft(self, voice_id, draft):
        """Save the settings a generation just read, unless a person changed them since: theirs stay."""
        with _DRAFTS:
            if self._draft(voice_id, self.store.load(voice_id)) == draft:
                self._save_draft(voice_id, draft)

    def _save_draft(self, voice_id, draft):
        if not isinstance(self._profile(voice_id).get("derived_from"), dict):
            draft = {key: value for key, value in draft.items() if key not in ("pitch", "tuning")}
        voice_id = self.store.canonical_id(voice_id)
        payload = {
            "format": "audiobook-casting-draft", "version": 2,
            "series_id": self.store.series_id, "voice_id": voice_id, **draft,
        }
        record = {**payload, "sha256": digest(payload)}
        path = self._draft_path(voice_id)
        if path.exists():
            previous = read_json(path)
            if previous == record:
                return False
            # Reading or generating from a legacy draft removes its wrapper in
            # memory. That presentation-only change must not rewrite the file.
            if (isinstance(previous, dict) and isinstance(previous.get("prompt"), str)
                    and previous.get("sha256") == digest({
                        key: value for key, value in previous.items() if key != "sha256"})
                    and {key: value for key, value in previous.items() if key not in {"prompt", "sha256"}}
                    == {key: value for key, value in record.items() if key not in {"prompt", "sha256"}}
                    and voice_prompt_description(previous["prompt"]) == record["prompt"]):
                return False
        write_json(path, record)
        return True

    def prepare_samples(self):
        """Save excerpt defaults without loading a model or replacing a voice."""
        from .samples import MissingSampleScript, shared_candidates
        prepared, seen = [], set()
        with self._locked(), shared_candidates():
            self._retry_gemini_cleanup()
            for voice_id in self._cast_ids:
                canonical = self.store.canonical_id(voice_id)
                if canonical in seen:
                    continue
                seen.add(canonical)
                try:
                    draft = self._draft(voice_id, self.store.load(voice_id))
                except MissingSampleScript:
                    continue  # the cast was opened without it; written when asked for (write_missing_script)
                changed = self._save_draft(voice_id, draft)
                prepared.append({"voice_id": canonical, "updated": changed, **deepcopy(draft)})
        return prepared

    def write_missing_script(self, voice_id, *, config_path=None):
        """Have the analysis model write this voice's sample script when it has none, and keep it as its draft.

        A cast opened as a page makes no such request
        (``audition._leave_scripts_missing``); generating the voice asks for
        its script. Returns whether one was written.
        """
        from epub_tts_narrator.audition_scripts import ensure_bundle_scripts
        from .samples import MissingSampleScript
        from .voice_clip_counts import extra_clip_plan
        try:
            self._draft(voice_id, self.store.load(voice_id))
            return False
        except MissingSampleScript:
            pass  # looked at again once no other request writes scripts
        with self._script_guard:
            try:
                self._draft(voice_id, self.store.load(voice_id))
                return False
            except MissingSampleScript as missing:
                wanted = list(dict.fromkeys([voice_id, missing.voice_id]))
            prepared = ensure_bundle_scripts(
                self.bundle, config_path, canonical_id=self.store.canonical_id, voice_ids=wanted, progress=self.notify,
                extra_clips=extra_clip_plan(self.bundle, self.config, canonical_id=self.store.canonical_id))
            with self._locked():
                self.bundle = deepcopy(prepared)
                self._samples.clear()
                # Saved as a draft, so a pool's own sessions read it too.
                with _DRAFTS:
                    self._save_draft(voice_id, self._draft(voice_id, self.store.load(voice_id)))
        return True

    def refresh_prompts(self, *, voice_ids=None, config_path=None):
        """Explicitly replace local draft directions and scripts, never recordings."""
        from epub_tts_narrator.audition_scripts import ensure_bundle_scripts
        from epub_tts_narrator.voice_prompt_refresh import refresh_bundle_prompts
        from .samples import MissingSampleScript, select_sample

        selected = list(self._cast_ids) if voice_ids is None else list(dict.fromkeys(voice_ids))
        # A clone has a direction, not a design description; refreshing would replace it.
        selected = [voice_id for voice_id in selected
                    if not isinstance(self._profiles.get(voice_id, {}).get("derived_from"), dict)]
        if not selected:
            raise ValueError("Choose at least one voice to refresh (cloned voices keep their directions)")
        with self._script_guard, self._locked():
            groups, current_prompts, previous = {}, {}, {}
            for voice_id in selected:
                profile = self._profile(voice_id)
                canonical = profile["id"]
                if canonical in groups:
                    continue
                groups[canonical] = voice_id
                path = self._draft_path(voice_id)
                saved = self.store.load(voice_id)
                try:
                    current_prompts[canonical] = self._draft(voice_id, saved)["prompt"]
                except MissingSampleScript:
                    # _draft validates an existing record before selecting a
                    # replacement sample. Missing speech must not discard an
                    # independently useful edited voice direction.
                    current_prompts[canonical] = voice_prompt_description(
                        read_json(path)["prompt"] if path.exists() else
                        (saved or {}).get("creation", {}).get("requested_description")
                        or _default_voice_prompt(profile))
                previous[canonical] = read_json(path) if path.exists() else None
            self.notify(f"Refreshing descriptions and sample scripts for {len(groups)} voice(s); "
                        "this replaces their local casting drafts, including custom edits.")
            from .character_notes import character_notes
            # A person's notes about these characters, only when there are some (calls are otherwise unchanged).
            listener_notes = {voice_id: record for voice_id, record in character_notes(self.bundle, self.config).items()
                              if voice_id in selected or self.store.canonical_id(voice_id) in groups}
            descriptions = refresh_bundle_prompts(
                self.bundle, config_path, canonical_id=self.store.canonical_id,
                voice_ids=selected, current_prompts=current_prompts, progress=self.notify,
                **({"listener_notes": listener_notes} if listener_notes else {}))
            prepared = ensure_bundle_scripts(
                self.bundle, config_path, canonical_id=self.store.canonical_id,
                voice_ids=selected, refresh=True, progress=self.notify)
            drafts = {}
            for canonical, voice_id in groups.items():
                sample = select_sample(prepared, voice_id, canonical_id=self.store.canonical_id)
                prompt = audiobook_voice_prompt(descriptions["prompts"][canonical]["description"])
                _validate_text(sample["reference_text"], "Sample text", MAX_REFERENCE_CHARACTERS)
                drafts[canonical] = {"prompt": prompt, "reference_text": sample["reference_text"],
                                     "sample_source": deepcopy(sample["source"])}
            # All model results and selections validate before the first draft
            # changes. Keep old drafts for explicit recovery and rollback on I/O.
            history = self.store.directory / "casting-refreshes" / (uuid.uuid4().hex + ".json")
            self.store._prepare_directory(history.parent)
            audit = {"format": "audiobook-casting-refresh", "version": 1, "status": "prepared",
                     "series_id": self.store.series_id, "created_at": datetime.now(timezone.utc).isoformat(),
                     "descriptions": descriptions, "previous_drafts": previous, "drafts": drafts}
            write_json(history, audit)
            updated = []
            try:
                for canonical, draft in drafts.items():
                    # Include a path before writing in case replacement succeeds
                    # but the writer is interrupted immediately afterward.
                    updated.append(canonical)
                    self._save_draft(groups[canonical], draft)
                write_json(history, dict(audit, status="complete"))
            except BaseException:
                for canonical in reversed(updated):
                    path = self._draft_path(canonical)
                    if previous[canonical] is None:
                        path.unlink(missing_ok=True)
                    else:
                        write_json(path, previous[canonical])
                raise
            self.bundle = deepcopy(prepared)
            self._samples.clear()
            return {"voices": list(groups), "history": str(history)}

    @property
    def notify(self):
        """Log a line; while a voice is being worked on, the line says whose voice it is."""
        target = self._notify_target
        label = getattr(self._notice, "label", None)
        if not label:
            return target
        return lambda message: target(f"{label}: {message}")

    @notify.setter
    def notify(self, value):
        self._notify_target = value

    @contextmanager
    def _noticing(self, voice_id):
        """Label this thread's log lines with the voice's character and ID (an outer label is kept)."""
        if getattr(self._notice, "label", None):
            yield
            return
        try:
            name = self.voice_label(voice_id)
        except Exception:  # a label must never stop the work it describes
            name = voice_id
        self._notice.label = voice_id if name == voice_id else f"{name} ({voice_id})"
        try:
            yield
        finally:
            self._notice.label = None

    def any_voice_label(self, voice_id):
        """``voice_label`` for any voice of the series: a voice only another book has is named by its
        characters (or the roles on it) there, with that book's title; its ID only when no book names it."""
        if voice_id in self._profiles or not isinstance(voice_id, str):
            return self.voice_label(voice_id)
        if self._series_names is None:
            self._series_names = self._other_books_voice_names()
        return self._series_names.get(voice_id, voice_id)

    def _other_books_voice_names(self):
        """``{voice_id: "Name (from Title)"}`` for the voices of the series' other books, nearest book first."""
        from ..analysis_directory import _completed_directory
        try:
            _, registry, _ = _completed_directory(Path(self.bundle["directory"]).resolve())
        except (OSError, ValueError, KeyError):
            return {}
        names = {}
        for book in reversed((registry or {}).get("books") or []):
            cast = book.get("cast") or {}
            people = {row["id"]: row["name"] for row in cast.get("characters", [])}
            title = (book.get("book") or {}).get("title") or ""
            for voice in cast.get("voices", []):
                if voice["id"] in names:
                    continue
                characters = [row["name"] for row in cast.get("characters", []) if row.get("voice_id") == voice["id"]]
                narrators = [people[role["character_id"]] for role in cast.get("roles", [])
                             if role.get("voice_id") == voice["id"] and role.get("kind") == "narration"
                             and role.get("character_id") in people]
                name = (", ".join(dict.fromkeys(characters))
                        or (", ".join(dict.fromkeys(narrators)) + " (narration)" if narrators else ""))
                if name:
                    names[voice["id"]] = f"{name} (from {title})" if title else name
        return names

    def voice_label(self, voice_id):
        """Who a voice is for, as the cast list names it ("Mara", "Mara (age: …)", "Echo (narration)")."""
        from epub_tts_narrator.narration_identity import author_narrator_name
        cast = self.bundle["cast"]
        character_names = {character["id"]: character["name"] for character in cast["characters"]}
        profile = self._profiles.get(voice_id)
        if profile is None:
            return voice_id
        characters = [character["name"] for character in cast["characters"]
                      if character.get("voice_id") == voice_id]
        roles = [role for role in cast["roles"] if role.get("voice_id") == voice_id]
        derived = profile.get("derived_from") if isinstance(profile.get("derived_from"), dict) else None
        from ..ensembles import pool_label
        pool = pool_label(cast, voice_id)
        if characters:
            label = ", ".join(characters)
        elif pool is not None:
            # A pool voice designed for one group: its lead is voice 1.
            label = pool
        elif derived:
            base_names = [character["name"] for character in cast["characters"]
                          if character.get("voice_id") == derived.get("voice_id")]
            base_label = ", ".join(base_names) or derived.get("voice_id")
            # The same words the speaker lists use for this state; "cloned from" is the status note.
            from ..speaker_decisions import _role_label
            label = _role_label({"kind": "dialogue", "character_id": "base", "voice_id": voice_id},
                                {"base": {"name": base_label}}, self.bundle["source"]["book"], [profile])
        else:
            narrators = list(dict.fromkeys(
                character_names[role["character_id"]] for role in roles
                if role.get("kind") == "narration" and role.get("character_id") in character_names))
            authors = list(dict.fromkeys(
                name for role in roles
                if (name := author_narrator_name(role, self.bundle["source"]["book"])) is not None))
            prefix, colon, _ = profile["description"].partition(":")
            prefix = prefix.strip()
            from epub_tts_narrator.narrator_review import viewpoint_of
            followed = list(dict.fromkeys(character_names[found] for role in roles
                                          if (found := viewpoint_of(role)) in character_names))
            if followed:
                label = ", ".join(followed) + " (viewpoint narrator)"
            elif narrators:
                label = ", ".join(narrators) + " (narration)"
            elif authors:
                label = ", ".join(authors) + " (author)"
            elif colon and 0 < len(prefix) <= 60:
                label = prefix.removesuffix(" voice")
            else:
                label = ", ".join(dict.fromkeys(role["kind"].capitalize() for role in roles)) or voice_id
        return label

    def rows(self):
        from .samples import shared_candidates
        with shared_candidates():
            return self._rows()

    def unused_rows(self):
        """The voices the cast list leaves out, for its show-all view.

        This book's voices with no line in it (every action works on them: they are in the cast), then
        the characters only earlier books of the series have, as read-only rows (``earlier_book``: the
        nearest such book's title) to see and listen to; choosing one in ``d``/``K``/``C`` takes it in.
        """
        from .samples import shared_candidates
        own = [voice_id for voice_id in self._profiles if voice_id not in self._cast_ids]
        with shared_candidates():
            rows = [dict(row, unused=True) for row in self._rows(own)]
        return rows + self._earlier_rows()

    def _earlier_rows(self):
        from ..analysis_directory import _completed_directory
        from ..earlier_cast import by_voice
        try:
            document, registry, _ = _completed_directory(Path(self.bundle["directory"]).resolve())
        except (OSError, ValueError, KeyError):
            return []
        rows = []
        for voice_id, records in by_voice(document, registry).items():
            voice, name, book = records["voice"], records["character"]["name"], records["book"]
            try:
                selected = self.store.load(voice_id)
            except (OSError, ValueError):
                selected = None
            rows.append({
                "voice_id": voice_id, "canonical_voice_id": voice_id, "label": name,
                "group": None, "ensemble": deepcopy(voice.get("ensemble")), "member_of": None,
                "derived_from": None, "clone_stale": False, "clone_pending": False,
                "characters": [name], "roles": [], "description": voice.get("description", ""),
                "speech_traits": "", "accent": "", "accent_book": book, "accent_automatic": False,
                "accent_source": "", "accent_notes_changed": False,
                "reference_clips": {"count": clip_files(selected) if selected else 1,
                                    "source": "earlier book", "designer_records_several": False},
                "prompt": voice.get("description", ""),
                "reference_text": voice_scripts(selected)[0] if selected else "",
                "sample_source": {"kind": "earlier_book", "book": book}, "accent_suggestion": "",
                "notes": {}, "pronunciations": [], "notes_source": "",
                "selected": selected, "regeneration": None, "candidates": [], "rejected": [], "notice": "",
                "earlier_book": book, "unused": True,
            })
        return rows

    def _rows(self, voice_ids=None):
        from epub_tts_narrator.narration_identity import author_narrator_name
        from .speech_traits import effective_speech_traits
        from .samples import MissingSampleScript
        self._validate_paths()
        cast = self.bundle["cast"]
        character_names = {character["id"]: character["name"] for character in cast["characters"]}
        traits = effective_speech_traits(self.bundle, self.config, self._profiles.values())
        from .speech_traits import accent_overrides, accent_sources, suggest_accent
        # The cue a render uses and who decided it (an assignment made with other notes is still the
        # voice's accent until reassigned).
        sources = accent_sources(self.bundle, self.config, store=self.store)
        accents = {voice_id: source["accent"] for voice_id, source in sources.items()}
        chosen_accents = accent_overrides(self.bundle, self.config, include_cleared=True)
        from .speech_traits import earlier_books
        accent_books = earlier_books(self.bundle, self.config, store=self.store)
        from .character_notes import character_notes, own_character_notes, stale_assignments
        notes_changed = stale_assignments(self.bundle, self.config)
        notes = character_notes(self.bundle, self.config)
        own_notes = own_character_notes(self.bundle, self.config)
        readings = _name_readings(self.bundle["directory"])
        from .config import designer_records_several_clips
        from .voice_clip_counts import clip_choice, clip_overrides
        clip_counts = clip_overrides(self.bundle, self.config)
        several_clips = designer_records_several_clips(self.config)
        attempts = self._attempts_by_voice()
        origin_of = self._origins(accent_books)
        from .pitch_shift import recording_pitch
        from .voice_sound import own_voice_sounds, voice_sounds
        sounds = voice_sounds(self.bundle, self.config, include_cleared=True)
        own_sounds = own_voice_sounds(self.bundle, self.config)
        from .murmur import beds_by_voice
        murmur_beds = beds_by_voice(self.bundle)
        # Why a voice uses another's recording, for what D says: a person's link, or the cast's tie; and
        # the voices a person gave their own recording (voice-aliases.json own_voices).
        from .voice_bindings import linked_voices
        own_links = dict((self.store.alias_loader() if self.store.alias_loader is not None else None) or {})
        own_choices = self.store.own_voices()
        cast_links = linked_voices(cast)
        # What the review when cast opened measured of each recording (``reference_levels.review_book``).
        from .reference_levels import noise_warning, saved_checks
        checked = saved_checks(self.store)
        rows = []
        for voice_id in (self._cast_ids if voice_ids is None else voice_ids):
            profile = self._profiles[voice_id]
            selected = self.store.load(voice_id)
            try:
                draft = self._draft(voice_id, selected)
            except MissingSampleScript as exc:
                # Listing, playback, and loudness normalization need no model
                # call or new script. Generation still uses _draft directly
                # and cannot synthesize an unprepared placeholder.
                creation = selected.get("creation", {}) if selected else {}
                draft = {
                    "prompt": voice_prompt_description(creation.get(
                        "requested_description", _default_voice_prompt(self._profile(voice_id)))),
                    "reference_text": voice_scripts(selected)[0] if selected else "",
                    "sample_source": {"kind": "unprepared", "reason": str(exc)},
                }
            characters = [character["name"] for character in cast["characters"]
                          if character.get("voice_id") == voice_id]
            roles = [role for role in cast["roles"] if role.get("voice_id") == voice_id]
            derived = profile.get("derived_from") if isinstance(profile.get("derived_from"), dict) else None
            label = self.voice_label(voice_id)
            clone_stale = clone_pending = pitch_stale = False
            if derived and selected is not None:
                cloned = selected.get("creation", {}).get("derived_from", {})
                # A voice a person chose to clone keeps the recording it had until a clone is accepted.
                clone_pending = not isinstance(cloned, dict) or cloned.get("voice_id") is None
                base_now = self.store.load(derived.get("voice_id"))
                clone_stale = bool(not clone_pending and base_now
                                   and not same_recording(base_now, cloned.get("reference_sha256")))
                # Its recording was cloned at another pitch shift than the one set now (P, or the analysis's),
                # or shifted with an earlier transform (pitch_shift.METHOD).
                from .pitch_shift import METHOD as PITCH_METHOD
                # One made with ZONOS3 has its pitch in its own settings.
                pitch_stale = bool(not clone_pending and isinstance(cloned, dict)
                                   and not cloned.get("tuning") and not draft.get("tuning") and (
                    (cloned.get("pitch") or 0) != (draft.get("pitch") or 0)
                    or (cloned.get("pitch") and cloned.get("pitch_method") != PITCH_METHOD)))
            own = next((character for character in cast["characters"] if character.get("voice_id") == voice_id), None)
            rows.append({
                "voice_id": voice_id,
                # How many passages it speaks in: the cast list puts the busiest voices first.
                "passages": (self._passages or {}).get(voice_id, 0),
                "canonical_voice_id": self.store.canonical_id(voice_id),
                "label": label,
                # Who the voice it speaks with, or was cloned from, is: the list names it, never by its ID.
                "canonical_label": self.any_voice_label(self.store.canonical_id(voice_id)),
                "derived_label": self.any_voice_label(derived.get("voice_id")) if derived else None,
                "own_link": voice_id in own_links, "cast_link": voice_id in cast_links,
                "own_choice": voice_id in own_choices,
                # Collective voices (COLLECTIVE_VOICES.md): analysis's proposal, a person's ensemble, a pool voice.
                "group": deepcopy((own or {}).get("group")),
                "ensemble": deepcopy(profile.get("ensemble")),
                "member_of": profile.get("member_of"),
                "derived_from": deepcopy(derived),
                # A changed voice's pitch shift for its next clone (semitones; cast e sets it).
                "pitch": draft.get("pitch") if derived else None,
                # Its ZONOS3 settings when that makes its next clips (None: a Drama 3 clone), the last ones tried
                # with each model, and why a model cannot be used here ("" when it can).
                "tuning": deepcopy(draft.get("tuning")) if derived else None,
                "last_tunings": self._last_tunings(voice_id, draft) if derived else {},
                "base_clips": self._base_clips(derived),
                "clone_stale": clone_stale,
                "pitch_stale": pitch_stale,
                # How far a person shifted its finished recording (shift_pitch); the shift of the base recording
                # a changed voice is cloned from is "pitch".
                "recording_pitch": recording_pitch(selected),
                # How it sounds once recorded (voice_sound): effect, strength, space; "" source when none is chosen.
                "sound": deepcopy(sounds.get(voice_id) or {}),
                "sound_source": ("" if voice_id not in sounds else "this book" if voice_id in own_sounds
                                 else "earlier book"),
                "clone_pending": clone_pending,
                # The book's crowd murmurs of this group (``murmurs``): made here, never by render.
                "murmurs": self._murmur_rows(murmur_beds.get(voice_id, [])),
                "characters": characters,
                "roles": [role["id"] for role in roles],
                "description": profile["description"],
                "speech_traits": traits[voice_id],
                "accent": accents.get(voice_id, ""),
                # A voice from an earlier book: its accent is that book's (A changes it there).
                "accent_book": (accent_books.get(voice_id) or {}).get("title"),
                "accent_automatic": voice_id not in chosen_accents and bool(accents.get(voice_id)),
                # chosen | assigned | traits | description | follows (another voice's chosen cue) | "" (none).
                "accent_source": ("chosen" if voice_id in chosen_accents else "" if voice_id not in sources
                                  else _ACCENT_SOURCE_LABELS[sources[voice_id]["source"]]),
                # Assigned with other notes than the character has now: reassigned by accents BOOK or the next render.
                "accent_notes_changed": voice_id not in chosen_accents and voice_id in notes_changed
                                        and sources.get(voice_id, {}).get("source") in ("assigned", "inherited")
                                        and "follows" not in sources[voice_id],
                "reference_clips": dict(zip(("count", "source"), clip_choice(
                    self.bundle, self.config, voice_id, canonical_id=self.store.canonical_id,
                    overrides=clip_counts)), designer_records_several=several_clips),
                **draft,
                "accent_suggestion": suggest_accent(draft.get("prompt") or profile["description"]),
                # A person's own knowledge of the character (character_notes.py), or of a changed voice.
                "notes": deepcopy(notes.get(voice_id) or {}),
                # How each of the character's names is said (``pronounce``), for the cast screen's w.
                "pronunciations": _pronunciations(_name_words(
                    [name for character in cast["characters"] if character.get("voice_id") == voice_id
                     for name in [character["name"], *character.get("aliases", [])]]
                    + changed_names(profile) + (notes.get(voice_id) or {}).get("names", [])), readings),
                # Where the voice came from: the passage that made it (voice_origins).
                "origin": origin_of(voice_id),
                "notes_source": ("" if not notes.get(voice_id)
                                 else "this book" if voice_id in own_notes else "earlier book"),
                "selected": selected,
                # Why its recording may be noisy, until a person accepts it again; None otherwise.
                "noise": (noise_warning(selected, (checked.get(selected.get("asset_hash")) or {}).get("clips"))
                          if selected is not None else None),
                "regeneration": self.store.regeneration_status(voice_id),
                "candidates": self.store.list_candidates(voice_id),
                # Samples that failed verification, kept for a person to listen to and accept (accept_rejected).
                "rejected": self.rejected_takes(voice_id, attempts),
                "notice": self.notice,
            })
        return rows

    def _last_tunings(self, voice_id, draft):
        """``{engine: tuning}`` to start each ZONOS3 model's settings from: the draft's, else its newest take's."""
        from .zonos_voice import valid_tuning
        found = {}
        for candidate in self.store.list_candidates(voice_id):
            made = (candidate.get("creation") or {}).get("derived_from")
            if isinstance(made, dict) and valid_tuning(made.get("tuning")):
                found[made["tuning"]["engine"]] = deepcopy(made["tuning"])
        if draft.get("tuning"):
            found[draft["tuning"]["engine"]] = deepcopy(draft["tuning"])
        return found

    def _base_clips(self, derived):
        """How many clips a changed voice's main voice has (0 while it has no recording)."""
        base = self.store.load(derived["voice_id"]) if derived else None
        return clip_files(base) if base is not None else 0

    def _origins(self, earlier):
        """``voice_id -> text``: where each voice came from, with its chapter and paragraph
        (``voice_origins.describe``); ``earlier`` names the earlier book a carried voice is from."""
        from ..voice_origins import describe, places
        if "chapters" not in self.bundle:
            return lambda voice_id: ""
        document = {"source": self.bundle["source"], "cast": self.bundle["cast"],
                    "segments": [row for chapter in self.bundle["chapters"] for row in chapter["rows"]],
                    "provenance": (self.bundle.get("manifest") or {}).get("provenance") or {}}
        found = places(document)
        return lambda voice_id: describe(document, voice_id, found,
                                         earlier_book=(earlier.get(voice_id) or {}).get("title"))

    def share_voice(self, voice_id, target_voice_id):
        """Use another row's voice through book-local policy, preserving both casts.

        Link the requested IDs rather than their canonical roots: repointing an
        existing alias must not redirect its former target and unrelated rows.
        Existing dependents of the source do follow its new target. Recordings,
        drafts, and character identities remain intact for explicit reversal.

        The shared voice starts with the target's accent cue, saved as its own
        choice so ``A`` can still change it apart from the target; an accent a
        person already chose for it is kept.
        """
        from .book_aliases import edit_book_aliases
        from ..voice_profile_guard import require_valid_profiles

        self._validate_paths()
        self._profile(voice_id)
        self._profile(target_voice_id)
        if voice_id == target_voice_id:
            raise ValueError("Choose a different voice to share")
        before = {item: self.store.canonical_id(item) for item in self._profiles}
        if before[voice_id] == before[target_voice_id]:
            raise ValueError("These entries already share the same voice; reversing the link could create a cycle")
        require_valid_profiles(self.bundle["directory"])
        from .speech_traits import accent_cues, accent_overrides, earlier_book, save_accent
        chosen = accent_overrides(self.bundle, self.config, include_cleared=True)
        if voice_id not in chosen and earlier_book(self.bundle, self.config, voice_id, store=self.store) is not None:
            # An earlier book's voice keeps that book's accent (inherited, or none): never this book's choice.
            chosen[voice_id] = accent_cues(self.bundle, self.config, store=self.store).get(voice_id) or ""
        target_cue = accent_cues(self.bundle, self.config, store=self.store).get(target_voice_id) or ""
        # The session's own hold on the voice store, which it shares with a voice being made here.
        with self._locked():
            result = edit_book_aliases(self.bundle, self.config, assignments=((voice_id, target_voice_id),),
                                       store_held=True)
        self._samples.clear()
        accent = {"accent": chosen[voice_id], "accent_kept": True} if voice_id in chosen else None
        if accent is None:
            # The book-local accent file has its own lock; the voice store is left as the sharing left it.
            save_accent(self.bundle, self.config, voice_id, target_cue)
            accent = {"accent": target_cue, "accent_kept": False}
        after = {item: self.store.canonical_id(item) for item in self._profiles}
        return {**result, "voice_id": voice_id, "target_voice_id": target_voice_id,
                "canonical_voice_id": after[voice_id], **accent,
                "affected_voice_ids": [item for item in self._profiles if before[item] != after[item]]}

    def stop_sharing(self, voice_id):
        """Give ``voice_id`` its own recording instead of another voice's.

        A link chosen in this book (``d``) is removed. Any other tie (the cast
        ties a character's narration to that character's voice, an earlier
        book saved a link) stays where it is and this book records the
        person's choice to give the voice its own recording
        (``voice-aliases.json`` ``own_voices``; later books inherit it, ``d``
        ties it again). Such a voice keeps the accent cue it had, saved as its
        own choice, so ``A`` can change it apart from the other voice; an
        accent a person already chose for it is kept. Recordings, drafts and
        character identities are unchanged, as with ``share_voice``.
        """
        from .book_aliases import edit_book_aliases
        from ..voice_profile_guard import require_valid_profiles

        self._validate_paths()
        self._profile(voice_id)
        before = {item: self.store.canonical_id(item) for item in self._profiles}
        if before[voice_id] == voice_id:
            raise ValueError("This voice already has its own recording; d makes it share another's")
        require_valid_profiles(self.bundle["directory"])
        local = dict(edit_book_aliases(self.bundle, self.config)["local"] or {})
        if voice_id in local:
            with self._locked():
                result = edit_book_aliases(self.bundle, self.config, removals=(voice_id,), store_held=True)
            accent = {}
        else:
            from .speech_traits import accent_cues, accent_overrides, earlier_book, save_accent
            chosen = accent_overrides(self.bundle, self.config, include_cleared=True)
            cue = accent_cues(self.bundle, self.config, store=self.store).get(voice_id) or ""
            if voice_id not in chosen and earlier_book(self.bundle, self.config, voice_id, store=self.store) is not None:
                chosen[voice_id] = cue   # an earlier book's voice keeps that book's accent: never this book's choice
            with self._locked():
                result = edit_book_aliases(self.bundle, self.config, own=(voice_id,), store_held=True)
            if voice_id in chosen:
                accent = {"accent": chosen[voice_id], "accent_kept": True}
            else:
                # Until now it took the other voice's accent; it keeps that cue as its own.
                save_accent(self.bundle, self.config, voice_id, cue)
                accent = {"accent": cue, "accent_kept": False}
        self._samples.clear()
        after = {item: self.store.canonical_id(item) for item in self._profiles}
        return {**result, **accent, "voice_id": voice_id, "canonical_voice_id": after[voice_id],
                "own": voice_id not in local,
                "affected_voice_ids": [item for item in self._profiles if before[item] != after[item]]}

    def clone_voice(self, voice_id, base_voice_id, instruction):
        """Make ``voice_id`` by cloning ``base_voice_id``'s recording with ``instruction`` (``voice_clones``).

        Its recording, if any, stays in use until a clone is accepted; the
        direction becomes its draft's prompt, which ``e`` edits and ``g`` clones with.
        """
        from .voice_clones import derived_profile, save_clone
        self._validate_paths()
        self._profile(voice_id)
        self._profile(base_voice_id)
        with self._locked():
            clone = save_clone(self.bundle, self.config, voice_id, base_voice_id, instruction,
                               canonical_id=self.store.canonical_id)
            self._profiles[voice_id] = derived_profile(self._profiles[voice_id], clone)
            self._samples.clear()
            draft = self._draft(voice_id, self.store.load(voice_id))
            self._save_draft(voice_id, {**draft, "prompt": clone["instruction"]})
        return {"voice_id": voice_id, "derived_from": deepcopy(self._profiles[voice_id]["derived_from"])}

    def stop_cloning(self, voice_id):
        """Make a voice a person cloned a voice of its own again: designed from its description next time."""
        from .voice_clones import stop_clone
        self._validate_paths()
        profile = self._profile(voice_id)
        if (profile.get("derived_from") or {}).get("basis") != "user":
            raise ValueError("This voice is not cloned by a person's choice")
        with self._locked():
            stop_clone(self.bundle, self.config, voice_id)
            original = next(voice for voice in self.bundle["cast"]["voices"] if voice["id"] == voice_id)
            self._profiles[voice_id] = deepcopy(original)
            self._samples.clear()
            draft = self._draft(voice_id, self.store.load(voice_id))
            self._save_draft(voice_id, {**draft, "prompt": _default_voice_prompt(self._profiles[voice_id])})
        return {"voice_id": voice_id}

    def book_voice_options(self, voice_id):
        """Recordings the series' other books chose for their voices, for ``voice_id`` (``book_voice_copy``)."""
        from .book_voice_copy import voice_options
        self._validate_paths()
        self._copyable(voice_id)
        return voice_options(self.bundle, self.config, voice_id, store=self.store)

    def join_plan(self, voice_id, option):
        """What choosing ``option`` (from ``book_voice_options``) for ``voice_id`` does (``book_voice_copy.plan_join``)."""
        from .book_voice_copy import plan_join
        self._validate_paths()
        self._copyable(voice_id)
        return plan_join(self.bundle, self.config, voice_id, option, store=self.store)

    def join(self, plan, progress=None):
        """Do a ``join_plan``; True when the cast changed, so a screen reopens on the saved book."""
        from .book_voice_copy import apply_join
        return apply_join(self, plan, progress=progress or self.notify)

    def _copyable(self, voice_id):
        profile = self._profile(voice_id)
        if profile.get("derived_from"):
            raise ValueError("This voice is cloned from another voice; a changed voice follows its main voice, "
                             "and a clone you chose (K) stops with K first")
        if self.store.canonical_id(voice_id) != voice_id:
            raise ValueError("This voice uses another voice's recording; stop sharing it (D) first")
        return profile

    @_about_voice
    def copy_book_voice(self, voice_id, directory, source_voice_id):
        """Give ``voice_id`` the recording another book of the series chose for ``source_voice_id``.

        The recording is copied byte for byte as a new take of this voice (its
        transcript, verification and engine record kept, ``creation.copied_from_book``
        saying where it came from) and accepted as ``accept`` does. Its accent
        cue and speech traits become this book's choices for this voice, and the
        description it was made with becomes this voice's draft. The other book,
        the analysis and the lines are unchanged; the old take stays a candidate.
        """
        from .book_voice_copy import copied_creation, source_voice
        self._validate_paths()
        profile = self._copyable(voice_id)
        if Path(directory).resolve() == Path(self.bundle["directory"]).resolve():
            raise ValueError("Choose a voice from another book; d shares a voice of this book")
        source = source_voice(self.config, directory, source_voice_id)
        self.notify(f"Copying {source['label']}'s voice from {source['book']}")
        accepted = self._take_recording(voice_id, profile, source, copied_creation(source, directory, source_voice_id),
                                        same=f"This voice already uses that recording of {source['label']}")
        return {"voice_id": voice_id, "candidate_id": accepted["candidate_id"], "book": source["book"],
                "label": source["label"], "accent": source["accent"], "speech_traits": source["speech_traits"]}

    def _take_recording(self, voice_id, profile, source, creation, *, same, level=False):
        """Copy ``source``'s recording in as ``voice_id``'s accepted take, with its accent, traits and description.

        ``source``: ``{"binding", "accent", "speech_traits", "prompt"}``, from another book (``copy_book_voice``)
        or the shared voices (``import_shared_voice``); ``same`` is said when the voice already has that recording.
        """
        from .speech_traits import save_accent, save_speech_traits
        binding = source["binding"]
        with self._locked():
            selected = self.store.load(voice_id)
            if selected is not None and alike(selected, binding):
                raise ValueError(same)
            candidate = self._copy_recording(voice_id, deepcopy(profile), binding, creation, level=level)
            accepted = self._accept_chosen(voice_id, candidate["candidate_id"])
            from .speech_traits import earlier_book
            if earlier_book(self.bundle, self.config, voice_id, store=self.store) is None:  # else it keeps its earlier book's accent
                save_accent(self.bundle, self.config, voice_id, source["accent"])
            if source["speech_traits"]:
                save_speech_traits(self.bundle, self.config, voice_id, source["speech_traits"])
            draft = self._draft(voice_id, accepted)
            prompt = source["prompt"][:MAX_PROMPT_CHARACTERS]
            self._save_draft(voice_id, {**draft, "prompt": prompt})
            self._samples.clear()
        return accepted

    def _copy_recording(self, voice_id, profile, binding, creation, *, level=False):
        return self.store.publish_candidate(
            voice_id, profile, stored_recording(binding), None, deepcopy(binding["created_with"]),
            deepcopy(binding["verification"]), creation, candidate_id=uuid.uuid4().hex, level=level)

    # The samples' loudness (``reference_levels``) ------------------------------

    def uneven_samples(self):
        """This book's own voices whose sample is not at every voice's loudness, furthest off first:
        ``[{"voice_id", "lufs", "gain_db"}]``, and how many more are an earlier book's. Reads every sample."""
        from .reference_levels import sample_level
        found, earlier = [], 0
        for voice_id in dict.fromkeys(self.store.canonical_id(voice_id) for voice_id in self._cast_ids):
            binding = self.store.load(voice_id)
            level = sample_level(binding) if binding is not None else None
            if level is None or not level["gain_db"]:
                continue
            if binding.get("inherited"):
                earlier += 1
            else:
                found.append({"voice_id": voice_id, **level})
        return sorted(found, key=lambda item: -abs(item["gain_db"])), earlier

    def level_samples(self, voice_ids):
        """Bring these voices' samples to every voice's loudness; returns the voices changed. No model runs."""
        from .reference_levels import level_voice
        self._validate_paths()
        changed = []
        with self._locked():
            for voice_id in voice_ids:
                if level_voice(self.store, self.store.canonical_id(voice_id)) is not None:
                    changed.append(voice_id)
            self._samples.clear()
        return changed

    # Shared voices (``shared_voices``) ----------------------------------------

    def shared_voices(self):
        """The shared voices' library; ``ValueError`` when its folder is not set or lies in a book."""
        from .shared_voices import library_for
        return library_for(self.config, self.bundle)

    def shareable_voice(self, voice_id, *, words=None):
        """What publishing ``voice_id`` copies, and the words its questions start from; changes nothing.

        ``{"voice_id", "name", "description", "accent", "speech_traits", "recording", "recording_sha256",
        "created_with", "verification", "creation", "source"}``. A voice using another's recording
        shares that recording, with the accent this voice speaks with. ``words``: the clips' words a
        person just gave (``sample_clips``), not saved yet; ``recording`` is then only the words kept.
        """
        from .book_voice_copy import _title
        from .shared_voices import original_scripts
        from .speech_traits import accent_cues, effective_speech_traits
        self._validate_paths()
        profile, name = self._profile(voice_id), self.voice_label(voice_id)
        binding = self.store.load(self.store.canonical_id(voice_id))
        if binding is None:
            raise ValueError(f"{name} has no accepted take yet: accept one before publishing it")
        # A clone's own description is how it differs from its base voice, which says little without that voice.
        description = profile["description"] if profile.get("derived_from") else self._draft(voice_id, binding)["prompt"]
        return {"voice_id": voice_id, "name": name, "description": description,
                "accent": accent_cues(self.bundle, self.config, store=self.store).get(voice_id) or "",
                "speech_traits": effective_speech_traits(self.bundle, self.config, self._profiles.values())[voice_id] or "",
                "recording": (original_scripts(self.bundle, self.config, binding, name=name) if words is None
                              else [{"text": text} for text in words if text]),
                "recording_sha256": recording_sha256(binding), "created_with": binding["created_with"],
                "verification": binding["verification"], "creation": binding.get("creation") or {},
                "source": {"kind": "book", "book": _title(self.bundle, self.bundle["directory"]), "character": name}}

    @_about_voice
    def publish_shared_voice(self, voice_id, *, name, description, replace=None, expected_recording=None,
                             words=None, expected_candidate_id=None):
        """Copy ``voice_id``'s accepted recording to the shared voices; this book is only read.

        ``replace``: the shared voice it takes the place of. ``expected_recording``: the recording
        the person was asked about; another one accepted since is refused. ``words``: the clips'
        words the person gave for a recording with no record of them, saved in this book first
        (``correct_sample_text`` with ``expected_candidate_id``).
        """
        if words is not None:
            self.correct_sample_text(voice_id, words, expected_candidate_id=expected_candidate_id)
        found = self.shareable_voice(voice_id)
        if expected_recording is not None and found["recording_sha256"] != expected_recording:
            raise ValueError(f"{found['name']} has another accepted take now; publish it again")
        published = self.shared_voices().publish(
            found["recording"], name=name, description=description, replace=replace,
            **{key: found[key] for key in ("accent", "speech_traits", "source", "created_with", "verification",
                                           "creation")})
        self.notify(f"Published {found['name']} to the shared voices as “{published['name']}”")
        return published

    def import_refused(self, voice_id):
        """Why ``voice_id`` cannot be given a shared voice now, else None; asked before any dialog."""
        from ..analysis_revision import save_blocked
        reason = self.unheard_reason(voice_id)
        if reason:
            return reason
        try:
            self._copyable(voice_id)
        except ValueError as error:
            return str(error)
        return save_blocked([self.bundle["directory"]], "shared-voice", action="importing a voice")

    def usable_shared_clips(self, voice):
        """``shared_voices.usable_clips`` for this book: the clips an import copies, and the ones it leaves out."""
        from .shared_voices import usable_clips
        return usable_clips(self.bundle, voice)

    @_about_voice
    def import_shared_voice(self, voice_id, shared_id, *, expected=None):
        """Give ``voice_id`` a shared voice: its clips copied in and accepted, with its accent and description.

        The character keeps its name, lines and identity; its old take stays
        among its takes; the shared voice is unchanged. ``expected``: the
        shared record's ``sha256`` the person chose.
        """
        from .shared_voices import as_binding
        self._validate_paths()
        reason = self.import_refused(voice_id)
        if reason:
            raise ValueError(reason)
        voice = self.shared_voices().load(shared_id, expected=expected)
        positions, left_out = self.usable_shared_clips(voice)
        if not positions:
            raise ValueError(f"Every clip of “{voice['name']}” says a word whose reading you chose in this book "
                             f"({', '.join(dict.fromkeys(word for _, word in left_out))}), so this book cannot use it")
        binding = as_binding(voice, positions)
        self.notify(f"Copying the shared voice “{voice['name']}” into this book")
        accepted = self._take_recording(
            voice_id, self._profile(voice_id), {"binding": binding, "accent": voice["accent"],
                                                "speech_traits": voice["speech_traits"], "prompt": voice["description"]},
            binding["creation"], same=f"This voice already uses the shared voice “{voice['name']}”", level=True)
        return {"voice_id": voice_id, "candidate_id": accepted["candidate_id"], "name": voice["name"],
                "accent": voice["accent"], "clips": len(positions)}

    @_about_voice
    def shift_pitch(self, voice_id, semitones):
        """Make a voice of its own lower or higher: its recording shifted ``semitones`` becomes its accepted take.

        Drama 3 copies pitch from the recording, so any voice's pitch is moved
        there (``pitch_shift``: pitch, formants a third as far, a lowered voice's
        intonation flattened). The shift is always made from the unshifted
        recording (the one an earlier shift was made from), verified again and
        accepted like any take; 0 accepts the unshifted recording again (an
        earlier book's, by giving up this book's own choice). Every line of the
        voice is rendered again with it; the old take stays among its takes.
        A changed voice ZONOS3 made is shifted the same way, on top of its own
        settings; one Drama 3 cloned is cloned again from its shifted base
        instead (P). A voice using another voice's recording stops sharing first.
        """
        from .pitch_shift import METHOD, PITCH_LIMIT, pitch_words, recording_pitch, shifted_reference, valid_pitch
        from .reference_clips import recheck_voice
        from .speech_traits import accent_cues, earlier_book, save_accent
        self._validate_paths()
        profile = self._profile(voice_id)
        if not isinstance(profile.get("derived_from"), dict) or not self._finished_recording(voice_id):
            profile = self._copyable(voice_id)
        if semitones != 0 and not valid_pitch(semitones):
            raise ValueError(f"A pitch shift is a whole number of semitones up to {PITCH_LIMIT} either way")
        with self._locked():
            selected = self.store.load(voice_id)
            if selected is None:
                raise ValueError(f"{self.voice_label(voice_id)} has no accepted take yet: its pitch is shifted "
                                 "from its accepted recording, so accept one first")
            if selected.get("inherited") and recording_pitch(selected):
                raise ValueError("Its recording is an earlier book's, shifted in that book: change its pitch there")
            if recording_pitch(selected) == semitones:
                raise ValueError(f"Its recording is already {pitch_words(semitones)}")
            source = self._unshifted(voice_id, selected)
            if semitones == 0:
                if source.get("inherited"):
                    self.store.withdraw(voice_id, selected["asset_hash"],
                                        recording_sha256=recording_sha256(source))
                else:
                    self._accept_chosen(voice_id, source["candidate_id"])
                self._samples.clear()
                return {"voice_id": voice_id, "pitch": 0}
            # An earlier book's voice becomes this book's own: it keeps the accent it has now.
            accent = (accent_cues(self.bundle, self.config, store=self.store).get(voice_id) or ""
                      if earlier_book(self.bundle, self.config, voice_id, store=self.store) is not None else None)
            self.notify(f"Shifting {self.voice_label(voice_id)}'s recording {pitch_words(semitones)}")
            shifted = shifted_reference(source, semitones, self.store.directory / "pitch-shifted-references")
            verifier = self._get_verifier()
            self.notify("Checking the shifted recording")
            # A voice of several clips is shifted clip by clip, each kept as its own file (pitch_shift).
            report = recheck_voice(shifted, verifier, self.config["quality"], verification=source.get("verification"))
            if not report.get("passed"):
                _require_available_confirmation(report)
                raise RenderBlocked(f"The recording shifted {pitch_words(semitones)} failed verification: "
                                    + ", ".join(report.get("reasons") or ["unknown"]))
            reference_text = " ".join(voice_scripts(source))  # the same words, shifted
            creation = {key: deepcopy(value) for key, value in (source.get("creation") or {}).items()
                        if key not in {"manual_acceptance", "pitch_shift", "copied_from_book", "shared_voice",
                                       "sample_level"}}  # another recording now, not this one at another level
            creation.update({
                "pitch_shift": {"semitones": semitones, "method": METHOD, "source": {
                    "candidate_id": None if source.get("inherited") else source.get("candidate_id"),
                    "inherited": bool(source.get("inherited")), "asset_hash": source["asset_hash"],
                    "reference_sha256": recording_sha256(source)}},
                "validation_key": validation_key(reference_text, verifier, self.config["quality"],
                                                 purpose="reference"),
                "verifier": verifier.identity, "quality": deepcopy(self.config["quality"]),
                "created_at": datetime.now(timezone.utc).isoformat()})
            candidate = self.store.publish_candidate(
                voice_id, deepcopy(profile), stored_recording(shifted), None,
                deepcopy(source["created_with"]), report, creation, candidate_id=uuid.uuid4().hex, level=True)
            self._accept_locked(voice_id, candidate["candidate_id"])
            if accent is not None and earlier_book(self.bundle, self.config, voice_id, store=self.store) is None:
                save_accent(self.bundle, self.config, voice_id, accent)
            self._samples.clear()
        return {"voice_id": voice_id, "pitch": semitones, "candidate_id": candidate["candidate_id"]}

    def set_voice_sound(self, voice_id, value):
        """Save a voice's sound (``voice_sound``: effect, strength, space) for this book; ``None`` inherits again.

        Nothing is generated or rendered again: the chapters this voice speaks in
        are put together again from their takes at the next render.
        """
        from .voice_sound import save_voice_sound
        self._profile(voice_id)
        with self._locked():
            save_voice_sound(self.bundle, self.config, voice_id, value)
        return value

    def effect_preview(self, voice_id, setting, *, pitch=0):
        """A listening copy of one of the voice's accepted book takes from its current recording (else that recording) with ``setting``.

        ``pitch`` shifts that audio itself for a rough idea (a render clones new
        takes from the shifted recording instead). Returns ``(path, what)``,
        ``what`` saying which audio it is. Nothing is synthesized or kept for rendering.
        """
        from .voice_sound import listening_take, preview
        self._profile(voice_id)
        selected = self.store.load(voice_id)
        if selected is None:
            raise ValueError(f"{self.voice_label(voice_id)} has no accepted recording to listen to yet")
        source = listening_take(self.config["render"].get("work_dir"), voice_id, selected["asset_hash"])
        what = "one of its takes in the book"
        if source is None:
            source, what = (voice_clips(selected)[0]["reference_audio"],
                            "its recording (no take in the book is spoken from this recording yet)"
                            if clip_files(selected) == 1 else
                            "the first of its clips (no take in the book is spoken from this recording yet)")
        path = preview(source, self.store.directory / "voice-effect-previews", voice_id, setting or None,
                       pitch=pitch, ffmpeg=self.config["render"].get("ffmpeg", "ffmpeg"),
                       sample_rate=self.config["render"]["sample_rate"])
        return path, what

    def next_scripts(self, voice_id):
        """The scripts the next generation of ``voice_id`` reads, clip by clip (cast ``s``).

        ``{"voice_id", "clips": [{"text", "yours", "source"}], "several"}``: clip 1 is the draft's script,
        the rest what the next generation would choose (a person's own first); ``several`` is false when
        the voice is made from one clip. ``source`` names where an unchosen script comes from.
        """
        canonical = self.store.canonical_id(voice_id)
        draft = self._draft(voice_id, self.store.load(canonical))
        extras = self._next_extra_scripts(voice_id, draft)
        first = draft["sample_source"] or {}
        clips = [{"text": draft["reference_text"], "yours": first.get("kind") == "user", "source": first.get("kind")}]
        clips += [{"text": extra["text"], "yours": extra["source"].get("kind") == "user",
                   "source": extra["source"].get("kind")} for extra in extras]
        return {"voice_id": canonical, "clips": clips, "several": len(clips) > 1}

    def _next_extra_scripts(self, voice_id, draft):
        """What clips 2 and on of ``voice_id``'s next generation read, as ``[{"text", "source"}]``.

        A changed voice with no script of its own reads its base voice's first one (``_draft``), and so the rest
        of what the base voice's recording reads too.
        """
        from . import reference_clips
        derived = self._profile(voice_id).get("derived_from")
        base = self.store.load(derived["voice_id"]) if isinstance(derived, dict) else None
        if base is not None and not draft.get("extra_scripts"):
            creation, (first, *more) = base.get("creation") or {}, voice_scripts(base)
            if draft["reference_text"] in (first, creation.get("requested_reference_text")):
                source = creation.get("sample_source") or {"kind": "fallback"}
                return [{"text": text, "source": deepcopy(source)} for text in more]
        return reference_clips.planned_scripts(self.config, self.bundle, voice_id, self.store.canonical_id,
                                               draft["sample_source"], draft.get("extra_scripts", ()))

    def set_next_scripts(self, voice_id, texts):
        """Save a person's scripts for the next generation, one per clip (cast ``s``).

        Clip 1 becomes the draft's script when it changed; the rest are kept as
        the person's (``extra_scripts``) when any of them changed, so they never
        change under them. A script saying a word whose reading a person chose is
        refused: the designer would say it its own way.
        """
        from .samples import ruled_word_in, ruled_words
        texts = [" ".join(text.split()) for text in texts]
        ruled = ruled_words(self.bundle, said_as=False)  # a say-as word is read as its spelling
        for number, text in enumerate(texts, 1):
            _validate_text(text, f"Clip {number}'s script", MAX_REFERENCE_CHARACTERS)
            word = ruled_word_in(text, ruled)
            if word:
                raise ValueError(f"Clip {number}'s script says {word!r}, a word whose reading you chose: the "
                                 "designer would say it its own way, and the voice would learn that")
        current = self.next_scripts(voice_id)["clips"]
        if len(texts) != len(current):
            raise ValueError("Give one script per clip")
        with self._locked(), _DRAFTS:
            draft = self._draft(voice_id, self.store.load(self.store.canonical_id(voice_id)))
            if texts[0] != draft["reference_text"]:
                draft["reference_text"] = texts[0]
                draft["sample_source"] = {"kind": "user"}
            if texts[1:] != [clip["text"] for clip in current[1:]]:
                draft["extra_scripts"] = texts[1:]
            self._save_draft(voice_id, draft)
        return self.next_scripts(voice_id)

    def sample_clips(self, voice_id):
        """What ``voice_id``'s accepted sample is sent to Drama 3 with, clip by clip (cast ``T``).

        ``{"voice_id", "candidate_id", "clips": [{"index", "text", "heard", "source", "recorded"}], "editable", "reason"}``:
        ``voice_id`` is the voice owning the recording (a shared voice's own),
        ``editable`` false with ``reason`` when the text is corrected elsewhere,
        ``recorded`` false for a clip with no record of the words it read: its text
        is what the recognizer heard, until a person confirms it.
        """
        from .sample_scripts import clips_of, saved_scripts
        canonical = self.store.canonical_id(voice_id)
        selected = self.store.load(canonical)
        if selected is None:
            raise ValueError(f"{self.voice_label(voice_id)} has no accepted take yet: accept one first")
        reason = None
        if selected.get("inherited"):
            reason = "Its recording is an earlier book's: correct its words in that book's cast"
        return {"voice_id": canonical, "candidate_id": selected.get("candidate_id"),
                "clips": clips_of(selected, saved_scripts(self.bundle, self.config, selected)[0]),
                "editable": reason is None, "reason": reason}

    def sample_clip_audio(self, voice_id, position):
        """One clip's own file (0-based) of the accepted sample; its one recording when it has one clip."""
        from .sample_scripts import clip_audio, saved_scripts
        canonical = self.store.canonical_id(voice_id)
        selected = self.store.load(canonical)
        if selected is None:
            raise ValueError(f"{self.voice_label(voice_id)} has no accepted take yet")
        return clip_audio(selected, position, self.store.directory / "sample-clip-previews", canonical,
                          saved_scripts(self.bundle, self.config, selected)[0])

    def correct_sample_text(self, voice_id, texts, *, expected_candidate_id=None):
        """A person's correction of the words the accepted sample says (cast ``T``); returns the new candidate ID.

        ``texts``: one per clip, ``""`` leaves that clip out. The same recording
        becomes the accepted take with these words (``sample_scripts.corrected``);
        the old take stays among the takes. Every line of the voice is rendered
        again when its words changed, since a sample's words are part of each take.
        For a recording with no record of its words this also confirms the ones left as they are.
        """
        from .samples import ruled_words
        from .sample_scripts import clips_of, corrected, saved_scripts
        self._validate_paths()
        canonical = self.store.canonical_id(voice_id)
        with self._locked():
            selected = self.store.load(canonical)
            if selected is None:
                raise ValueError(f"{self.voice_label(voice_id)} has no accepted take yet")
            if selected.get("inherited"):
                raise ValueError("Its recording is an earlier book's: correct its words in that book's cast")
            if expected_candidate_id is not None and selected.get("candidate_id") != expected_candidate_id:
                raise ValueError("Its accepted take changed while you were editing; open its sample text again")
            source = None
            shift = (selected.get("creation") or {}).get("pitch_shift")
            if isinstance(shift, dict) and not (shift.get("source") or {}).get("inherited"):
                source = self._unshifted(canonical, selected)
            scripts, _ = saved_scripts(self.bundle, self.config, selected)
            confirmed = [clip["text"] for clip in clips_of(selected, scripts)] == list(texts)
            candidate_id = corrected(self.store, canonical, selected, list(texts),
                                     ruled=ruled_words(self.bundle), source=source, scripts=scripts)
        self.notify(f"The words {self.voice_label(voice_id)}'s sample says are recorded" if confirmed else
                    f"{self.voice_label(voice_id)}'s sample now says the words you gave; its lines are "
                    "rendered again with it")
        return candidate_id

    def _finished_recording(self, voice_id):
        """Whether a changed voice's pitch is moved in the recording it has (ZONOS3 made it, or makes its next one,
        or a person modified it from another take), not by cloning it again from a shifted base."""
        if self.store.canonical_id(voice_id) != voice_id:
            return False
        from .pitch_shift import recording_pitch
        selected = self.store.load(voice_id)
        creation = (selected or {}).get("creation") or {}
        made = creation.get("derived_from")
        return bool(selected is not None and (creation.get("modified_from") or self._draft(voice_id, selected).get("tuning") or recording_pitch(selected)
                                              or (isinstance(made, dict) and made.get("tuning"))))

    def _unshifted(self, voice_id, selected):
        """The recording ``selected`` was shifted from (``shift_pitch``), or ``selected`` itself when it is not shifted."""
        shift = (selected.get("creation") or {}).get("pitch_shift")
        if not isinstance(shift, dict):
            return selected
        source = shift.get("source") or {}
        if source.get("inherited"):
            canonical = self.store.canonical_id(voice_id)
            for parent in self.store.parents:
                binding = parent._load_local(canonical)
                if binding is not None:
                    return dict(binding, inherited=True)
            raise ValueError("The earlier book's recording this voice was shifted from is no longer there; "
                             "generate the voice again (g)")
        return self.store.load_candidate(voice_id, source["candidate_id"])

    def take_book_recording(self, directory, voice_id):
        """Make a later book's own recording of ``voice_id`` this book's accepted take of the same voice ID.

        Cast F, before this book's entry becomes that later book's character: the voice need not
        be in this book's cast yet. Copied byte for byte (``copy_book_voice``) and accepted;
        nothing is done when this book already has that recording as its own.
        """
        from .book_voice_copy import copied_creation, source_voice
        self._validate_paths()
        source = source_voice(self.config, directory, voice_id)
        binding = source["binding"]
        with self._locked():
            selected = self.store.load(voice_id)
            if (selected is not None and not selected.get("inherited")
                    and recording_sha256(selected) == recording_sha256(binding)):
                return selected
            self.notify(f"Copying {source['label']}'s voice from {source['book']}")
            candidate = self._copy_recording(voice_id, deepcopy(binding.get("profile")), binding,
                                             copied_creation(source, directory, voice_id))
            return self._accept_chosen(voice_id, candidate["candidate_id"])

    def set_reference_clips(self, voice_id, count):
        """Choose how many clips this voice records next time; ``None`` uses the default."""
        from .voice_clip_counts import save_clip_count
        self._profile(voice_id)
        canonical = self.store.canonical_id(voice_id)
        save_clip_count(self.bundle, self.config, canonical if canonical in self._profiles else voice_id, count)

    def save_notes(self, voice_id, record):
        """Save a person's notes about a voice's character for this book (``{}`` clears inherited notes).

        Nothing is regenerated. A character whose accent was assigned with
        other notes keeps that accent but is due to be reassigned with these
        notes (``accents BOOK``, or before a render for a recorded voice);
        until then a voice not yet recorded is not designed.
        """
        self._profile(voice_id)
        from .character_notes import save_character_notes
        with self._locked():
            save_character_notes(self.bundle, self.config, voice_id, record)
        return record

    def update_prompt(self, voice_id, prompt=None, reference_text=None, speech_traits=None, accent=None,
                      accent_in_earlier_book=False, pitch=None, tuning=None):
        """``accent_in_earlier_book``: the person was told the accent of a voice from an earlier book is
        saved in that book (``speech_traits.save_earlier_accent``); without it such a save is refused.
        ``pitch``: a changed voice's shift in semitones for its next clone (0 = its base recording unshifted).
        ``tuning``: a changed voice's ZONOS3 settings (``zonos_voice``) for its next clips; ``""`` goes back to
        cloning it with Drama 3."""
        profile = self._profile(voice_id)
        if tuning is not None:
            from .zonos_voice import make_tuning
            if not isinstance(profile.get("derived_from"), dict):
                raise ValueError("Only a changed voice (made from another voice) can be tuned")
            tuning = make_tuning(tuning["values"], tuning["engine"]) if tuning else ""
        if pitch is not None:
            from .pitch_shift import PITCH_LIMIT, valid_pitch
            if not isinstance(profile.get("derived_from"), dict):
                raise ValueError("Only a changed voice (cloned from another voice) has a pitch shift")
            if pitch != 0 and not valid_pitch(pitch):
                raise ValueError(f"Pitch must be a whole number of semitones from -{PITCH_LIMIT} to {PITCH_LIMIT}")
        requested_id = voice_id
        if speech_traits is not None and speech_traits != "":
            from ..speech_traits import validate_speech_traits
            validate_speech_traits(speech_traits)
        if accent is not None and accent != "":
            from .speech_traits import validate_accent
            validate_accent(accent)
        if accent is not None:
            # The accent cue is the logical voice's render choice, saved apart
            # from its draft; nothing is regenerated.
            with self._locked():
                from .speech_traits import save_accent, save_earlier_accent
                if accent_in_earlier_book:
                    save_earlier_accent(self.bundle, self.config, requested_id, accent)
                else:
                    save_accent(self.bundle, self.config, requested_id, accent)
            if prompt is None and reference_text is None and speech_traits is None and pitch is None and tuning is None:
                return {"accent": accent}
        if prompt is not None:
            _validate_text(prompt, "Voice prompt", MAX_PROMPT_CHARACTERS)
        if reference_text is not None:
            _validate_text(reference_text, "Sample text", MAX_REFERENCE_CHARACTERS)
        with self._locked(), _DRAFTS:
            from .speech_traits import save_speech_traits
            if (prompt is None and reference_text is None and speech_traits is not None and pitch is None
                    and tuning is None):
                save_speech_traits(self.bundle, self.config, requested_id, speech_traits)
                return {"speech_traits": speech_traits}
            draft = self._draft(voice_id, self.store.load(voice_id))
            voice_id = self.store.canonical_id(voice_id)
            if prompt is not None:
                draft["prompt"] = prompt
            if reference_text is not None:
                draft["reference_text"] = reference_text
                draft["sample_source"] = {"kind": "user"}
            if pitch is not None:
                draft["pitch"] = pitch
            if tuning is not None:
                draft.pop("tuning", None)
                if tuning:
                    draft["tuning"] = tuning
            _validate_text(draft["prompt"], "Voice prompt", MAX_PROMPT_CHARACTERS)
            _validate_text(draft["reference_text"], "Sample text", MAX_REFERENCE_CHARACTERS)
            path = self._draft_path(voice_id)
            previous = path.read_bytes() if path.exists() else None
            changed = self._save_draft(voice_id, draft)
            try:
                if speech_traits is not None:
                    save_speech_traits(self.bundle, self.config, requested_id, speech_traits)
            except BaseException:
                # A locked/invalid trait sidecar must not leave a half-saved
                # interactive edit. The voice-store lock protects this draft.
                if changed:
                    if previous is None:
                        path.unlink(missing_ok=True)
                    else:
                        from .common import write_private
                        write_private(path, previous.decode("utf-8"))
                raise
        return {**deepcopy(draft), **({"speech_traits": speech_traits} if speech_traits is not None else {}),
                **({"accent": accent} if accent is not None else {})}

    def prepare_models(self, *, generation=False):
        """CLI-only setup happens before changing selections or calling a designer."""
        from epub_tts_narrator.tui_support import claim_speech_model
        with self._sharing():
            claim_speech_model()
        if self._model_setup is not None:
            self._model_setup.ensure("engine")
            self._model_setup.ensure("verification")
            if generation:
                self._model_setup.ensure("voice_design")

    def _sharing(self):
        """Whether this cast's speech is made on the shared speech server, so it claims no model place of its own."""
        from epub_tts_narrator.tui_support import shares_speech_server
        from .served_design import uses_served_engine
        return shares_speech_server(self._engine_factory is None and uses_served_engine(self.config))

    def verify_on_one_thread(self):
        """A screen saves beside its generations, so whatever checks a recording does it on one shared thread."""
        if self._verifier is None and self._batch_lease is None:
            self._use_verifier_runtime = True

    def _get_engine(self):
        with self._resource_guard:
            return self._made_engine()

    def _made_engine(self):
        if self._engine is None:
            if self._model_setup is not None:
                self._model_setup.ensure("engine")
            factory = self._engine_factory
            if factory is None:
                from .served_design import served_engine, uses_served_engine
                if uses_served_engine(self.config):
                    # The shared local worker (started if none runs), never a second copy of the model.
                    with self._sharing():
                        self._engine = served_engine(self.config, notify=self.notify)
                    return self._engine
                from .engines import create_engine
                factory = create_engine
            self._engine = factory(deepcopy(self.config["engine"]))
        return self._engine

    def _create_verifier(self):
        if self._verifier_factory is None:
            from .verification import create_verifier
            with self._sharing():
                return create_verifier(
                    self.config["verification"], self.config.get("jev"), self.config.get("provider"))
        return self._verifier_factory(
            self.config["verification"]["model"], language=self.config["verification"]["language"])

    def _get_verifier(self):
        with self._resource_guard:
            return self._made_verifier()

    def _made_verifier(self):
        if self._verifier is None:
            if self._model_setup is not None:
                self._model_setup.ensure("verification")
            if self._batch_lease is not None or not self._use_verifier_runtime:
                self._verifier = self._create_verifier()
            else:
                from .casting_batch import _BatchVerifier, _Fatal
                from .local_runtime import LocalRuntime
                self._verifier_runtime = LocalRuntime(name="audiobook-casting-verification")
                self._actual_verifier = self._verifier_runtime.run(self._create_verifier)
                self._verifier = _BatchVerifier(
                    self._actual_verifier, self._verifier_runtime, _Fatal())
        return self._verifier

    def _batch_verifier(self, fatal):
        if self._verifier is None and self._batch_lease is None:
            # A screen may start a hosted pool in a session whose own designer
            # is local: its verifier lives on the shared thread from now on.
            self._use_verifier_runtime = True
        self._get_verifier()
        if self._verifier_runtime is None:
            raise RenderBlocked("This casting session already verified voices on another thread; "
                                "reopen casting to generate several voices at once")
        from .casting_batch import _BatchVerifier
        return _BatchVerifier(self._actual_verifier, self._verifier_runtime, fatal)

    def _get_designer(self):
        engine = self._get_engine()
        settings = self.config.get("voice_design", {"type": "engine"})
        if settings["type"] == "engine":
            try:
                return require_designer(engine)
            except ValueError as exc:
                raise RenderBlocked(str(exc)) from exc
        if self._designer is None:
            if self._model_setup is not None:
                self._model_setup.ensure("voice_design")
            if self._designer_factory is not None:
                self._designer = self._designer_factory(deepcopy(settings))
            else:
                from .voice_design import create_designer
                self._designer = create_designer(deepcopy(settings), self.config, notify=self.notify)
        try:
            return require_designer(engine, self._designer)
        except ValueError as exc:
            raise RenderBlocked(str(exc)) from exc

    def _check_designer(self):
        """Refuse before any selection changes when a local designer cannot be used at all."""
        from .local_designers import is_local
        if not is_local(self.config.get("voice_design", {}).get("type")):
            return
        designer = self._get_designer()
        make_room_for_designer(designer, self._get_engine())
        check = getattr(designer, "check", None)
        if callable(check):
            check()

    # A group's crowd murmur: made, remade and looked into here, never by render (``murmur``) -----------

    def _murmur_assets(self, spans):
        """Each murmur voice's accepted recording, or ValueError naming how many still have none."""
        voice_ids = {voice_id for span in spans for voice_id in span["voices"]}
        assets = {voice_id: self.store.load(self.store.canonical_id(voice_id)) for voice_id in voice_ids}
        missing = [voice_id for voice_id, asset in assets.items() if asset is None]
        if missing:
            raise ValueError(f"Accept a take for every voice of the group first ({len(missing)} still without one)")
        return assets

    def _murmur_rows(self, beds):
        from .murmur import bed_status
        rows = []
        for bed in beds:
            span = bed["span"]
            row = {"passages": bed["passages"], "line": bool(span.get("line_text")), "voices": len(span["voices"])}
            try:
                assets = self._murmur_assets([span])
            except ValueError as exc:
                rows.append({**row, "status": "needs_voices", "error": str(exc), "audio_file": None, "lines": []})
                continue
            rows.append({**row, **bed_status(span, assets, self.config, self.config["render"]["work_dir"])})
        return rows

    def murmurs(self, voice_id):
        """The book's murmur beds for this group: ``[{"passages", "line", "status", "error", "audio_file", "lines"}]``.

        ``status`` as ``murmur.bed_status``, or ``needs_voices`` while a voice
        of the group has no accepted take; ``line`` says whether the bed
        repeats a book line rather than generic talk.
        """
        from .murmur import group_beds
        self._profile(voice_id)
        return self._murmur_rows(group_beds(self.bundle, voice_id))

    @_about_voice
    def make_murmur(self, voice_id, *, fresh=False):
        """Make (``fresh``: remake, with new takes of every line) each of this group's murmur beds.

        Its lines are verified like a chapter's; a bed that fails or stays
        intelligible is recorded so, with its takes, for the person to look
        into (``murmurs``, ``murmur_takes``). Returns ``murmurs(voice_id)``.
        """
        from .murmur import group_beds, make_bed
        self._profile(voice_id)
        beds = group_beds(self.bundle, voice_id)
        if not beds:
            raise ValueError("The book has no crowd murmur for this group")
        assets = self._murmur_assets([bed["span"] for bed in beds])
        engine, verifier = self._get_engine(), self._get_verifier()
        with self._locked():
            for bed in beds:
                make_bed(bed["span"], assets, engine, verifier, self.config, self.config["render"]["work_dir"],
                         notify=self.notify, fresh=fresh)
        return self.murmurs(voice_id)

    def murmur_takes(self, voice_id):
        """Every take of this group's murmur lines, by line and round: ``[{"label", "review"}]``.

        ``review`` is a ``take_review.TakeReview`` (listen, mark good or bad,
        use one), as for a passage in the run shell; a remade bed uses a
        take chosen here. Lines a bed has not reached yet have none.
        """
        from .take_review import TakeReview
        work = Path(self.config["render"]["work_dir"])
        reviews = []
        for number, bed in enumerate(self.murmurs(voice_id), 1):
            for line_number, line in enumerate(bed["lines"], 1):
                for round_number, request_hash in enumerate(line["rounds"], 1):
                    directory = work / "murmur-takes" / request_hash
                    if not directory.is_dir():
                        continue
                    label = (f"{self.voice_label(line['voice_id'])}, line {line_number}"
                             + (f" of bed {number}" if len(bed["lines"]) and number > 1 else "")
                             + (f", round {round_number}" if len(line["rounds"]) > 1 else ""))
                    reviews.append({"label": label, "review": TakeReview(
                        work, self.config, None, request_hash, directory=directory,
                        note="Chosen by a person for a crowd murmur in cast")})
        return reviews

    def hear_ensemble(self, voice_id, *, murmur=False):
        """A listening preview of a group's ensemble: one of its book lines, or 10 s of its murmur.

        Each of the group's accepted voices says the group's first line (its
        audition script when it has none); lane modes are mixed by the group's
        recipe, one-voice modes play the voices one after another. ``murmur``
        makes a short murmur loop instead. A preview, never a take: nothing is
        verified, kept for rendering, or changed in the book.
        """
        from array import array
        from ..ensembles import LANE_MODES, ensemble, lanes_of, recipe_for
        from ..spoken_text import build_spoken
        from .audio_naming import descriptive_audio_filename
        from .lane_mix import mix_arrays, plan_lanes
        from .murmur import _samples, _write, build_loop, lane_texts
        from .stored_audio import audio_hash, locate, store_quietly
        profile = self._profile(voice_id)
        chosen = ensemble(profile)
        if not chosen or not chosen.get("members"):
            raise ValueError("This voice has no ensemble yet: press C to set up its voices")
        lanes = lanes_of(profile)[:8]
        missing = [lane for lane in lanes if self.store.load(lane) is None]
        if missing:
            raise ValueError(f"Accept a take for every voice of the group first ({len(missing)} still without one)")
        rows = [row for chapter in self.bundle.get("chapters", []) for row in chapter.get("rows", [])
                if row.get("voice_id") == voice_id and row.get("kind") in SPOKEN_KINDS]
        line = build_spoken(rows[0])[0].strip().strip("\"“”‘’'") if rows else ""
        line = line or self._draft(voice_id, self.store.load(voice_id))["reference_text"]
        from .bundle import split_pieces
        mode = chosen["mode"]
        pieces = [line[start:end].strip() for start, end in split_pieces(line, 400)] if mode == "split" else []
        if mode == "split" and len(pieces) < 2:
            mode = "staggered"  # one piece: the same words staggered, as rendering does
        rate = self.config["render"]["sample_rate"]
        directory = self.store.directory / "ensemble-auditions"
        directory.mkdir(parents=True, exist_ok=True)
        engine = self._get_engine()
        with self._locked():
            takes = []
            for number, lane in enumerate(lanes):
                texts = (lane_texts(number, 2) if murmur else
                         pieces[number::len(lanes)] if mode == "split" else [line])
                lane_takes = []
                for index, text in enumerate(texts):
                    path = directory / descriptive_audio_filename(
                        "ensemble-audition-take", lane, f"n{index}", digest([lane, text])[:12], suffix=".wav")
                    if not _pcm16_at(path, rate):
                        # The engine writes its own format (Drama 3: float32 at its own rate); the
                        # preview mixes 16-bit PCM at the render rate, as rendering does after normalizing.
                        raw = directory / descriptive_audio_filename(
                            "ensemble-audition-engine-output", lane, f"n{index}", digest([lane, text])[:12],
                            suffix=".wav")
                        if path.exists():
                            path.replace(raw)  # left by an earlier preview in the engine's format
                        if not raw.exists():
                            engine.synthesize(text, self.store.load(lane), raw, seed=self.config["render"]["seed"],
                                              direction="talking quietly to a neighbour" if murmur else "")
                        if _pcm16_at(raw, rate):
                            raw.replace(path)
                        else:
                            from .assembly import normalize_clip
                            normalize_clip(raw, path, sample_rate=rate,
                                           ffmpeg=self.config["render"].get("ffmpeg", "ffmpeg"))
                            raw.unlink(missing_ok=True)
                        store_quietly(path)  # each lane take is kept as its exact FLAC
                    lane_takes.append(_samples(path))
                takes.append(lane_takes)
        key = digest([voice_id, lanes, murmur, line, chosen.get("mode"), chosen.get("mix")])[:16]
        output = directory / descriptive_audio_filename(
            "murmur-audition" if murmur else "ensemble-audition", voice_id, key, suffix=".wav")
        if murmur:
            loop = build_loop(takes, key, rate, 2800.0)
            mixed = loop[:int(10 * rate)]
        elif mode == "split":
            # Each piece by the next voice, starting before the one before ends (as a chapter is composed).
            from .assembly import _overlay
            mixed, start, length = array("h"), 0, 0
            for index in range(len(pieces)):
                take = takes[index % len(lanes)][index // len(lanes)]
                start = start + length - round(0.4 * length)
                _overlay(mixed, take.tobytes(), start)
                length = len(take)
        elif mode in LANE_MODES:
            sources = [lane_takes[0] for lane_takes in takes]
            plan = plan_lanes([{"audio_sha256": digest(list(source))} for source in sources], sources,
                              recipe_for(mode, chosen.get("mix") if mode == chosen["mode"] else None), rate)
            mixed, _, _ = mix_arrays(sources, plan, rate)
        else:
            gap = array("h", [0] * int(0.4 * rate))
            mixed = array("h")
            for lane_takes in takes:
                mixed.extend(lane_takes[0])
                mixed.extend(gap)
        locate(output).unlink(missing_ok=True)
        _write(output, mixed, rate)
        store_quietly(output)  # kept as its exact FLAC; players restore it (``stored_audio.tool_path``)
        audio_hash(output)
        return output

    @_about_voice
    def generate(self, voice_id):
        """Save a verified candidate without changing the active selection."""
        self._profile(voice_id)
        with self._locked():
            if self._batch_lease is None:
                self._retry_gemini_cleanup(voice_id)
            return self._generate_locked(voice_id)

    def _release_gemini_voice(self, designer, directory, request, *, preserve_error=False):
        """Finish one hosted voice's lifecycle without discarding its local take."""
        release = getattr(designer, "release_voice", None)
        if not callable(release):
            return True
        directory = Path(directory)
        marker_path = directory / "gemini-cleanup-pending.json"
        was_cleaned = (directory / "gemini-voice-cleanup.json").exists()
        try:
            released = release(directory)
            if marker_path.is_symlink():
                raise ValueError("Gemini cleanup retry marker must not be a symlink")
            marker_path.unlink(missing_ok=True)
        except (Exception, KeyboardInterrupt) as exc:
            self._cleanup_attempted.add(str(marker_path))
            detail = safe_error_text(exc, secrets=configured_secrets(self.config))
            try:
                if (directory.is_symlink() or not directory.is_dir()
                        or marker_path.is_symlink() or digest(request) != directory.name):
                    raise ValueError("Cannot safely save the Gemini cleanup retry marker")
                marker = {
                    "format": "audiobook-gemini-cleanup-pending", "version": 1,
                    "request_hash": directory.name, "series_id": request["series_id"],
                    "voice_id": request["voice_id"],
                }
                write_json(marker_path, dict(marker, sha256=digest(marker)))
            except (OSError, ValueError, KeyError) as marker_error:
                detail += "\nCleanup retry could not be saved: " + safe_error_text(
                    marker_error, secrets=configured_secrets(self.config))
            self.notify(
                "Warning: Gemini remote voice cleanup failed. Saved local recordings remain available. "
                f"Rerun the cast command to retry cleanup; inspect {directory}.\n{detail}")
            if isinstance(exc, KeyboardInterrupt) and not preserve_error:
                raise
            return False
        if released and not was_cleaned:
            self.notify("Removed temporary Gemini voice(s): " + ", ".join(released)
                        + ". Saved recordings remain available locally.")
        return True

    @contextmanager
    def _gemini_cleanup_designer(self, request):
        """Use the creation's model to reconcile an ambiguous remote outcome."""
        identity = request.get("designer")
        if (not isinstance(identity, dict) or identity.get("engine") != "gemini_voice_design"
                or not isinstance(identity.get("model"), str)):
            raise ValueError("Gemini cleanup requires the original designer identity")
        if (self._designer is not None
                and self._designer.identity.get("engine") == "gemini_voice_design"
                and self._designer.identity.get("model") == identity["model"]):
            yield self._designer
            return
        with self._using_voice_designer("gemini"):
            self.config["voice_design"]["model"] = identity["model"]
            from .voice_design import create_designer
            factory = self._designer_factory or create_designer
            self._designer = factory(deepcopy(self.config["voice_design"]))
            yield self._designer

    def _retry_gemini_cleanup(self, voice_id=None):
        """Finish this book's hosted creations after success, failure, or a crash."""
        from .gemini_voice_design import _read_state

        root = Path(self.config["render"]["work_dir"]) / "casting-candidates"
        target = self.store.canonical_id(voice_id) if voice_id is not None else None
        directories = {path.parent for path in root.glob("*/gemini-cleanup-pending.json")}
        for filename in ("gemini-voice-cleanup-request.json", "gemini-voice.json", "gemini-voice-pending.json"):
            directories.update(path.parent for path in root.glob("*/" + filename)
                               if not (path.parent / "gemini-voice-cleanup.json").exists())
        for directory in sorted(directories):
            marker_path = directory / "gemini-cleanup-pending.json"
            if str(marker_path) in self._cleanup_attempted or directory.name in self._creations_in_progress:
                continue
            try:
                if (root.is_symlink() or directory.is_symlink()
                        or not re.fullmatch(r"[0-9a-f]{64}", directory.name)):
                    raise ValueError("Invalid Gemini cleanup directory")
                request_path = directory / "casting-request.json"
                from_attempt = not request_path.exists() and not request_path.is_symlink()
                if from_attempt:
                    request_path = next((first for _, first in attempt_paths(directory)), request_path)
                if (request_path.is_symlink() or not request_path.is_file()
                        or request_path.stat().st_size > MAX_PENDING_RECORD_BYTES):
                    raise ValueError("Gemini cleanup requires its original casting request")
                request = read_json(request_path)
                if from_attempt:
                    request = request.get("request") if isinstance(request, dict) else None
                if (not isinstance(request, dict) or digest(request) != directory.name
                        or request.get("kind") != "casting_candidate"
                        or not isinstance(request.get("series_id"), str)
                        or not isinstance(request.get("voice_id"), str)
                        or not isinstance(request.get("designer"), dict)
                        or request["designer"].get("engine") != "gemini_voice_design"
                        or not isinstance(request["designer"].get("model"), str)):
                    raise ValueError("Gemini cleanup does not match its casting request")
                if (request["series_id"] != self.store.series_id
                        or request.get("source_fingerprint") != self.bundle["manifest"]["source_fingerprint"]
                        or target is not None and self.store.canonical_id(request["voice_id"]) != target):
                    continue
                if marker_path.exists() or marker_path.is_symlink():
                    if (marker_path.is_symlink() or not marker_path.is_file()
                            or marker_path.stat().st_size > MAX_PENDING_RECORD_BYTES):
                        raise ValueError("Gemini cleanup retry marker must be a bounded regular file")
                    marker = read_json(marker_path)
                    if not isinstance(marker, dict) or set(marker) != {
                            "format", "version", "request_hash", "series_id", "voice_id", "sha256"}:
                        raise ValueError("Invalid Gemini cleanup retry marker")
                    payload = {key: value for key, value in marker.items() if key != "sha256"}
                    if (marker["format"] != "audiobook-gemini-cleanup-pending"
                            or type(marker["version"]) is not int or marker["version"] != 1
                            or marker["sha256"] != digest(payload)
                            or marker["request_hash"] != directory.name
                            or marker["series_id"] != request["series_id"]
                            or marker["voice_id"] != request["voice_id"]):
                        raise ValueError("Gemini cleanup retry identity or checksum changed")
                fingerprint = digest({"designer": request["designer"], "description": request.get("prompt")})
                for filename in ("gemini-voice.json", "gemini-voice-pending.json", "gemini-voice-cleanup-request.json"):
                    state_path = directory / filename
                    if state_path.exists() or state_path.is_symlink():
                        _read_state(state_path, fingerprint)
                self._cleanup_attempted.add(str(marker_path))
                with self._gemini_cleanup_designer(request) as designer:
                    if not callable(getattr(designer, "release_voice", None)):
                        raise ValueError("Configured Gemini designer does not support remote voice cleanup")
                    self._release_gemini_voice(designer, directory, request)
            except (ValueError, RuntimeError, OSError) as exc:
                self._cleanup_attempted.add(str(marker_path))
                self.notify(f"Warning: Could not retry Gemini voice cleanup at {directory}: "
                            + safe_error_text(exc, secrets=configured_secrets(self.config)))

    def _prepare_gemini_request(self, request, directory, *, fresh=False):
        """Reconnect interrupted work, or deliberately start a fresh voice.

        Startup releases earlier hosted creations while retaining their local
        recordings. Explicit regeneration always requests a fresh voice. Legacy
        repaired pending IDs remain recoverable if a designer has no cleanup API.
        """
        from .gemini_voice_design import (
            GeminiVoiceDesigner, _read_state, _write_state, _VOICE_ID,
        )

        root = directory.parent
        if root.is_symlink():
            raise RenderBlocked("The casting candidate directory must not be a symlink")
        recoveries = []
        recovery_prompt = None
        for pending_path in sorted(root.glob("*/gemini-voice-pending.json")):
            previous_directory = pending_path.parent
            request_path = previous_directory / "casting-request.json"
            try:
                if (previous_directory.is_symlink() or pending_path.is_symlink()
                        or not pending_path.is_file()):
                    raise ValueError
                # Older attempts saved the request after the first failure.
                # New candidates persist it before sending any remote request.
                if not request_path.exists():
                    request_path = attempt_paths(previous_directory)[0][1]
                    if (request_path.is_symlink() or not request_path.is_file()
                            or request_path.stat().st_size > 4 * 1024 * 1024):
                        raise ValueError
                    previous = read_json(request_path)["request"]
                else:
                    if (request_path.is_symlink() or not request_path.is_file()
                            or request_path.stat().st_size > 4 * 1024 * 1024):
                        raise ValueError
                    previous = read_json(request_path)
                if (not isinstance(previous, dict) or digest(previous) != previous_directory.name
                        or previous.get("kind") != "casting_candidate"
                        or not isinstance(previous.get("voice_id"), str)
                        or not isinstance(previous.get("series_id"), str)):
                    raise ValueError
            except (OSError, ValueError, TypeError, KeyError, IndexError, StopIteration):
                if not os.path.lexists(pending_path):
                    # A voice generated beside this one: its creation finished, and its worker removed
                    # the record, after the listing above. Nothing is pending there any more.
                    continue
                # Its record is unreadable, so nothing says which voice it was for: said once, never a reason
                # to stop making others.
                if str(pending_path) not in self._cleanup_attempted:
                    self._cleanup_attempted.add(str(pending_path))
                    self.notify(f"Warning: an interrupted Gemini voice creation left a record that cannot be read "
                                f"({pending_path}), so it was skipped. If Gemini made that voice, it is still in "
                                "your Google AI Studio account.")
                continue
            if (previous["series_id"] != request["series_id"]
                    or previous.get("source_fingerprint") != request.get("source_fingerprint")
                    or self.store.canonical_id(previous["voice_id"]) != request["voice_id"]):
                continue
            retry_path = previous_directory / "gemini-cleanup-pending.json"
            cleanup_path = previous_directory / "gemini-voice-cleanup.json"
            designer = self._get_designer()
            if cleanup_path.exists() or cleanup_path.is_symlink():
                # The designer validates the tombstone before treating this as
                # completed. Retained pending/state files are historical only.
                with self._gemini_cleanup_designer(previous) as original_designer:
                    if not self._release_gemini_voice(original_designer, previous_directory, previous):
                        raise RenderBlocked(f"Gemini cleanup must finish before casting can resume: {previous_directory}")
                continue
            fingerprint = digest({"designer": previous.get("designer"),
                                  "description": previous.get("prompt")})
            pending = _read_state(pending_path, fingerprint)
            state_path = previous_directory / "gemini-voice.json"
            # A crash after saving the returned ID can leave both files. The
            # completed state is authoritative and requires no remote request.
            state = (_read_state(state_path, fingerprint)
                     if state_path.exists() or state_path.is_symlink() else pending)
            remote_id = state.get("voice_id")
            known_id = isinstance(remote_id, str) and _VOICE_ID.fullmatch(remote_id)
            if fresh and known_id:
                # Explicit recasting may proceed despite a known ID's failed
                # deletion; its durable cleanup marker remains for next time.
                continue
            if (str(retry_path) in self._cleanup_attempted
                    and (retry_path.exists() or (previous_directory / "gemini-voice-cleanup-request.json").exists())):
                raise RenderBlocked(
                    f"Gemini cleanup is still pending for a previous creation of this voice: "
                    f"{previous_directory}. This run already retried the remote deletion and failed; "
                    "the cleanup warning above carries the provider error. Fix its cause and rerun to "
                    "retry. After confirming in Google AI Studio that the pending voice does not exist, "
                    "removing that directory's gemini-voice-pending.json clears the state.")
            if not known_id:
                if callable(getattr(designer, "release_voice", None)):
                    with self._gemini_cleanup_designer(previous) as original_designer:
                        if not self._release_gemini_voice(original_designer, previous_directory, previous):
                            raise RenderBlocked(f"Gemini cleanup must finish before requesting another voice: {previous_directory}")
                    continue
                display_name = "Audiobook voice " + digest(str(previous_directory.resolve()))[:16]
                raise RenderBlocked(GeminiVoiceDesigner._pending_message(pending_path, display_name))
            if (previous.get("designer") != request["designer"]
                    or not isinstance(previous.get("prompt"), str)
                    or voice_prompt_description(previous["prompt"]) != voice_prompt_description(request["prompt"])):
                raise RenderBlocked(
                    f"The repaired Gemini creation at {pending_path} belongs to a different "
                    "voice prompt or Gemini configuration. Restore those settings to finish "
                    "this recovery before requesting a new voice."
                )
            if recovery_prompt is not None and recovery_prompt != previous["prompt"]:
                raise RenderBlocked("Multiple repaired Gemini voices have different original prompts; inspect their pending files")
            recovery_prompt = previous["prompt"]
            recoveries.append((pending_path, remote_id, fingerprint, previous_directory.name))
        if len({item[1] for item in recoveries}) > 1:
            raise RenderBlocked(
                "Multiple different repaired Gemini voices exist for this character. "
                "Inspect the pending files before choosing which remote voice to recover."
            )
        if recoveries and recovery_prompt != request["prompt"]:
            # Reconnecting an existing remote voice must retain the exact
            # description that created it, not claim newly added context.
            request = dict(request, prompt=recovery_prompt)
            directory = directory.parent / digest(request)
        if directory.exists() or directory.is_symlink():
            raise RenderBlocked("Casting candidate directory already exists")
        # Before the folder exists, so no cleanup sweep ever finds it unmarked; _generate_locked unmarks it.
        self._creations_in_progress.add(directory.name)
        directory.mkdir(parents=True)
        write_json(directory / "casting-request.json", request)
        if not recoveries:
            return request, directory
        pending_path, remote_id, fingerprint, previous_hash = recoveries[0]
        recovered = {
            "version": 1, "request_fingerprint": fingerprint, "voice_id": remote_id,
            "recovered_from_pending": True, "recovered_from_request_hash": previous_hash,
        }
        # The new request and its remote ID are both durable before resolving
        # any original pending marker. Keep the source ID as an audit record.
        _write_state(directory / "gemini-voice.json", recovered)
        for pending_path, remote_id, fingerprint, previous_hash in recoveries:
            state_path = pending_path.parent / "gemini-voice.json"
            if not state_path.exists():
                _write_state(state_path, {
                    "version": 1, "request_fingerprint": fingerprint, "voice_id": remote_id,
                    "recovered_from_pending": True, "recovered_to_request_hash": directory.name,
                })
            pending_path.unlink()
        self.notify("Recovered the existing Gemini voice; no new remote voice will be created.")
        return request, directory

    def _pending_confirmation(self, request, root):
        """Find one unpublished, intact take awaiting only external verification."""
        root = Path(root).absolute()
        if any(path.is_symlink() for path in (root, *root.parents)):
            raise RenderBlocked("Pending casting verification cannot follow symlink directories")
        if not root.exists():
            return None
        if not root.is_dir():
            raise RenderBlocked("The casting candidate directory must be a directory")

        def read_record(path):
            if (path.is_symlink() or not path.is_file()
                    or path.stat().st_size > MAX_PENDING_RECORD_BYTES):
                raise ValueError("unsafe record")
            record = read_json(path)
            if not isinstance(record, dict):
                raise ValueError("invalid record")
            return record

        saved = self.store.list_candidates(request["voice_id"])
        published_ids = {item["candidate_id"] for item in saved}
        published_hashes = {item.get("creation", {}).get("request_hash") for item in saved}
        current = _recovery_inputs(request)
        matches = []
        for directory in sorted(root.iterdir()):
            if directory.is_symlink():
                raise RenderBlocked("Pending casting verification cannot follow symlink directories")
            if not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", directory.name):
                continue
            accepted = directory / "accepted.json"
            if accepted.exists() or accepted.is_symlink() or directory.name in published_hashes:
                continue
            paths = attempt_paths(directory)
            if not paths:
                continue
            path = paths[-1][1]
            try:
                record = read_record(path)
                report = record.get("report", {})
                if (not text_confirmation_unavailable(report)
                        or report.get("purpose") != "reference" or report.get("passed") is not False):
                    continue
                previous = record.get("request")
                if (not isinstance(previous, dict) or record.get("request_hash") != digest(previous)
                        or digest(previous) != directory.name
                        or not isinstance(previous.get("nonce"), str)
                        or not re.fullmatch(r"[0-9a-f]{32}", previous["nonce"])):
                    raise ValueError("request checksum")
                if previous["nonce"] in published_ids:
                    continue
                if _recovery_inputs(previous) != current:
                    continue
                attempt = record.get("attempt")
                if (type(attempt) is not int or not 1 <= attempt <= 10
                        or path.name != f"attempt-{attempt:03d}.json"
                        or type(record.get("seed")) is not int
                        or record.get("seed") != _seed(previous["base_seed"], previous, attempt)
                        or report.get("expected_text") != previous["text"]):
                    raise ValueError("attempt identity")
                name = validate_audio_filename(record.get("audio_file"), suffix=".wav")
                wav = directory / name
                from .stored_audio import audio_hash, locate
                kept = locate(wav)  # the take as recorded, or its exact FLAC
                if (kept.is_symlink() or not kept.is_file()
                        or not 0 < kept.stat().st_size <= MAX_PENDING_AUDIO_BYTES
                        or not isinstance(record.get("audio_sha256"), str)
                        or not re.fullmatch(r"[0-9a-f]{64}", record["audio_sha256"])
                        or audio_hash(wav) != record["audio_sha256"]):
                    raise ValueError("audio checksum")
                generated = record.get("engine_metadata")
                if (not isinstance(generated, dict) or generated.get("description_applied") is not True
                        or generated.get("requested_description", previous["prompt"]) != previous["prompt"]
                        or generated.get("reference_text", previous["text"]) != previous["text"]):
                    raise ValueError("voice description")
                if previous["prompt"] != request["prompt"]:
                    # Another take may be needed after re-verification. Reusing
                    # an older wrapper is safe only if Gemini will reuse the
                    # already-created remote voice instead of designing anew.
                    from .gemini_voice_design import GeminiVoiceError, _read_state, _VOICE_ID
                    state_path = directory / "gemini-voice.json"
                    if not (state_path.exists() or state_path.is_symlink()):
                        state_path = directory / "gemini-voice-pending.json"
                        if not (state_path.exists() or state_path.is_symlink()):
                            continue
                    fingerprint = digest({"designer": previous["designer"], "description": previous["prompt"]})
                    try:
                        state = _read_state(state_path, fingerprint)
                    except GeminiVoiceError as exc:
                        raise ValueError("Gemini voice state") from exc
                    remote_id = state.get("voice_id")
                    if (not isinstance(remote_id, str) or not _VOICE_ID.fullmatch(remote_id)
                            or any(key in generated and generated[key] != remote_id
                                   for key in ("remote_voice_id", "external_voice_id"))):
                        raise ValueError("Gemini remote voice identity")
                durable_request = directory / "casting-request.json"
                if (durable_request.exists() or durable_request.is_symlink()) and read_record(durable_request) != previous:
                    raise ValueError("durable request checksum")
                matches.append((directory, previous, attempt))
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                raise RenderBlocked(
                    f"Cannot safely resume pending voice verification at {path}; "
                    "inspect its request and audio before generating another voice."
                ) from None
        if len(matches) > 1:
            raise RenderBlocked("Multiple matching voice samples await verification; inspect the casting candidates before choosing one")
        return matches[0] if matches else None

    def _unfinished_elevenlabs_request(self, request, root):
        """Resume an unpublished preview request after interruption, never recast it.

        A new explicit regeneration gets a new nonce. Startup may recover the
        newest unfinished request only when every other request field matches.
        This includes the exact script, prompt, source book, and voice identity.
        """
        root = Path(root).absolute()
        if any(path.is_symlink() for path in (root, *root.parents)):
            raise RenderBlocked("ElevenLabs casting recovery cannot follow symlink directories")
        if not root.exists():
            return None
        if not root.is_dir():
            raise RenderBlocked("The casting candidate directory must be a directory")
        published = self.store.list_candidates(request["voice_id"])
        published_ids = {candidate["candidate_id"] for candidate in published}
        published_hashes = {candidate.get("creation", {}).get("request_hash") for candidate in published}
        current = {key: value for key, value in request.items() if key != "nonce"}
        matches = []
        for directory in root.iterdir():
            if directory.is_symlink():
                raise RenderBlocked("ElevenLabs casting recovery cannot follow symlink directories")
            if (not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", directory.name)
                    or directory.name in published_hashes):
                continue
            path = directory / "casting-request.json"
            if not path.exists() and not path.is_symlink():
                continue
            try:
                if (path.is_symlink() or not path.is_file()
                        or path.stat().st_size > MAX_PENDING_RECORD_BYTES):
                    raise ValueError("unsafe request")
                previous = read_json(path)
                if not isinstance(previous, dict):
                    raise ValueError("invalid request")
                if previous.get("designer", {}).get("engine") != "elevenlabs_voice_design":
                    continue
                if (previous.get("kind") != "casting_candidate"
                        or digest(previous) != directory.name
                        or not isinstance(previous.get("nonce"), str)
                        or not re.fullmatch(r"[0-9a-f]{32}", previous["nonce"])):
                    raise ValueError("request identity")
                if (previous["nonce"] in published_ids
                        or {key: value for key, value in previous.items() if key != "nonce"} != current):
                    continue
                matches.append((path.stat().st_mtime_ns, directory.name, directory, previous))
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
                raise RenderBlocked(
                    f"Cannot safely resume ElevenLabs casting at {path}; "
                    "inspect its request and preview cache before generating another voice."
                ) from None
        if not matches:
            return None
        # An explicit later G11 supersedes earlier unfinished requests with the
        # same inputs. A stable tie-breaker handles coarse filesystem clocks.
        _, _, directory, previous = max(matches, key=lambda item: item[:2])
        return directory, previous

    @_about_voice
    def _clone_locked(self, voice_id, profile, change=None):
        """A changed voice: cloned from its base voice's selected reference (or a take modified: ``change``)."""
        from .workflow import derive_voice_take
        draft = None if change else self._draft(voice_id, self.store.load(voice_id))
        base, text, _extra = self._changed_from(voice_id, profile, draft, change)
        instruction, pitch = (change["instruction"], change["pitch"]) if change else (draft["prompt"], draft.get("pitch"))
        engine, verifier = self._get_engine(), self._get_verifier()
        binding_identity = getattr(engine, "voice_binding_identity", engine.identity)
        if draft is not None:
            self._keep_draft(voice_id, draft)
        voice_id = self.store.canonical_id(voice_id)
        nonce = uuid.uuid4().hex
        from .speech_traits import accent_cues
        try:
            accent = accent_cues(self.bundle, self.config, store=self.store).get(voice_id)
        except (ValueError, OSError):
            accent = None
        wav, accepted, _request, metadata = derive_voice_take(
            engine, verifier, self.config, base, change["profile"] if change else profile, text,
            Path(self.config["render"]["work_dir"]) / "casting-candidates",
            series_id=self.store.series_id, voice_id=voice_id, notify=self.notify, nonce=nonce,
            instruction=instruction, accent=accent, pitch=pitch)
        metadata.update(candidate_id=nonce, created_at=datetime.now(timezone.utc).isoformat(),
                        **({} if change else {"sample_source": deepcopy(draft["sample_source"])}))
        self._say_modified(metadata, change)
        return self.store.publish_candidate(voice_id, deepcopy(profile), wav, metadata["reference_text"],
                                            binding_identity, accepted["report"], metadata, candidate_id=nonce,
                                            level=True)

    def _changed_from(self, voice_id, profile, draft, change=None):
        """What a changed voice's take is made from: ``(recording, first script, the others as {"text", "source"})``.

        Its main voice's accepted recording, read in this voice's next scripts; for a take a person
        modifies (``change``, see ``modify_take``), that take's own recording and the words it reads.
        """
        if change:
            first, *others = voice_scripts(change["source"])
            source = (change["source"].get("creation") or {}).get("sample_source") or {"kind": "fallback"}
            return change["source"], first, [{"text": text, "source": deepcopy(source)} for text in others]
        base_id = profile["derived_from"]["voice_id"]
        base = self.store.load(base_id)
        if base is None:
            raise RenderBlocked(f"Voice {voice_id} is made from {base_id}; cast {base_id} first.")
        from .samples import as_spoken, scripts_as_spoken
        return (base,
                _validate_text(as_spoken(self.bundle, draft["reference_text"]), "Sample text", MAX_REFERENCE_CHARACTERS),
                scripts_as_spoken(self.bundle, self._next_extra_scripts(voice_id, draft)))

    @staticmethod
    def _say_modified(metadata, change):
        """Record a take made from another take as that (``modified_from``), leaving what its voice is as it was.

        A changed voice's keeps the main voice and change its source was made with (``derived_from``: every
        line is directed with that change), and any other voice's stays a voice of its own.
        """
        if not change:
            return
        source = change["source"].get("creation") or {}
        made = metadata.pop("derived_from")
        metadata["modified_from"] = {
            "candidate_id": change["source"]["candidate_id"],
            **{key: value for key, value in made.items() if key not in ("voice_id", "kind")}}
        metadata["note"] = "Made from another take of this voice; listening determines suitability."
        for key in ("derived_from", "requested_description", "sample_source"):
            metadata.pop(key, None)
            if key in source:
                metadata[key] = deepcopy(source[key])

    @_about_voice
    def modify_take(self, voice_id, take_id, *, instruction, pitch=None, tuning=None):
        """Make another take of this voice by changing one of its own takes, whatever kind of voice it is.

        The same ways a changed voice is made from its main voice (Drama 3 with a direction and a pitch shift,
        or ``tuning``: ZONOS3), started from the take's recording. The new take only joins the others, in a
        book too: it is used when a person accepts it. The voice's own settings stay as they are.
        """
        profile = self._profile(voice_id)
        self._require_heard(voice_id)
        if self.store.canonical_id(voice_id) != voice_id:
            raise ValueError("This voice uses another voice's recording: modify that voice's takes, or stop sharing it "
                             "first")
        instruction = _validate_text(instruction, "Voice prompt", MAX_PROMPT_CHARACTERS)
        if tuning:
            from .zonos_voice import make_tuning
            tuning = make_tuning(tuning["values"], tuning["engine"])
        self.prepare_models(generation=True)
        if tuning:
            self._maker(tuning)
        with self._locked():
            source = self.store.load_candidate(voice_id, take_id)
            change = {"source": source, "instruction": instruction, "pitch": pitch, "tuning": tuning, "profile": {
                **profile, "derived_from": {"voice_id": voice_id, "kind": "modified", "instruction": instruction}}}
            return (self._tune_locked if tuning else self._clone_locked)(voice_id, profile, change)

    def _maker(self, tuning, clips=()):
        """What makes a changed voice's clips with ZONOS3 (``zonos_voice.Maker``); refused when it cannot be used."""
        from .zonos_voice import Maker
        maker = Maker(self.config, clips, tuning, notify=self.notify)
        make_room_for_designer(maker, self._get_engine())
        maker.check()
        return maker

    def _check_maker(self, voice_id):
        """Refuse before any selection changes when a changed voice's own model cannot be used at all."""
        if isinstance(self._profile(voice_id).get("derived_from"), dict):
            tuning = self._draft(voice_id, self.store.load(voice_id)).get("tuning")
            if tuning:
                self._maker(tuning)

    @_about_voice
    def _tune_locked(self, voice_id, profile, change=None):
        """A changed voice made with ZONOS3 (``draft["tuning"]``): its own scripts, read in its base voice, changed.

        The model only hears the base voice's clips; what is read is this voice's scripts (``next_scripts``, cast
        ``s``). Each becomes a clip of this voice, checked like any designed voice's (``reference_clips.add_clips``:
        one that fails is left out, their levels are matched). ``change``: a take modified (``modify_take``).
        """
        from . import reference_clips
        from .reference_levels import read_samples
        from .samples import as_spoken
        from .workflow import derived_direction
        from .zonos_voice import maker_name
        draft = None if change else self._draft(voice_id, self.store.load(voice_id))
        tuning = change["tuning"] if change else draft["tuning"]
        model, instruction = maker_name(tuning), change["instruction"] if change else draft["prompt"]
        made_as = change["profile"] if change else profile
        base, text, extra_scripts = self._changed_from(voice_id, profile, draft, change)
        heard = []
        for clip, script in zip(voice_clips(base), voice_scripts(base), strict=True):
            samples, rate = read_samples(clip["reference_audio"])
            heard.append({"audio": clip["reference_audio"], "seconds": len(samples) / rate,
                          "text": _validate_text(as_spoken(self.bundle, script), "Sample text",
                                                 MAX_REFERENCE_CHARACTERS)})
        maker = self._maker(tuning, heard)
        engine, verifier = self._get_engine(), self._get_verifier()
        binding_identity = getattr(engine, "voice_binding_identity", engine.identity)
        if draft is not None:
            self._keep_draft(voice_id, draft)
        voice_id = self.store.canonical_id(voice_id)
        nonce = uuid.uuid4().hex
        request = {"kind": "tune_voice", "engine": maker.identity, "series_id": self.store.series_id, "voice_id": voice_id,
                   "profile": profile, "text": text, "tuning": tuning,
                   "base": {"voice_id": base["voice_id"], "reference_sha256": recording_sha256(base)},
                   "base_seed": self.config["render"]["seed"], "nonce": nonce}
        if extra_scripts:
            request["reference_clips"] = extra_scripts
        directory = Path(self.config["render"]["work_dir"]) / "casting-candidates" / digest(request)
        self.notify(f"Making {voice_id} with {model}: {1 + len(extra_scripts)} script(s) read in "
                    + ("the voice of one of its takes" if change else f"{base['voice_id']}'s voice"))
        try:
            wav, accepted = verified_take(
                text, lambda path, seed: maker.speak_clip(None, text, path, seed=seed),
                directory, request, verifier, self.config, notify=self.notify, purpose="reference")
            recording, accepted, clips = reference_clips.add_clips(
                wav, accepted, extra_scripts, designer=maker,
                prompt=None, directory=directory, request=request, verifier=verifier, config=self.config,
                label=profile.get("name") or voice_id, notify=self.notify)
        finally:
            maker.release_model()
        reference_text = " ".join(clip["text"] for clip in recording)  # every clip's script, for the key
        metadata = {
            **accepted.get("engine_metadata", {}), **reference_clips.creation_metadata(clips),
            "method": "tuned_clips", "candidate_id": nonce, "created_at": datetime.now(timezone.utc).isoformat(),
            "description_applied": True, "designer": maker.identity, "engine": deepcopy(engine.identity),
            "derived_from": {"voice_id": base["voice_id"], "reference_sha256": recording_sha256(base),
                             "kind": made_as["derived_from"]["kind"], "instruction": instruction,
                             "direction": derived_direction(made_as["derived_from"], instruction),
                             "tuning": deepcopy(tuning)},
            "requested_description": profile["description"], "requested_reference_text": text,
            **({} if change else {"sample_source": deepcopy(draft["sample_source"])}),
            **({"reference_text": reference_text} if len(recording) == 1 else {}),
            "note": f"{model} read this voice's scripts in the base voice with these settings; listening determines "
                    "suitability.",
            "seed": accepted["seed"], "request_hash": accepted["request_hash"],
            "verifier": deepcopy(verifier.identity), "quality": deepcopy(self.config["quality"]),
            "validation_key": validation_key(reference_text, verifier, self.config["quality"], purpose="reference"),
        }
        self._say_modified(metadata, change)
        candidate = self.store.publish_candidate(voice_id, deepcopy(profile), recording, None, binding_identity,
                                                 accepted["report"], metadata, candidate_id=nonce, level=True)
        store_casting_workspace(directory)
        return candidate

    @_about_voice
    def _generate_locked(self, voice_id, *, fresh=False):
        profile = self._profile(voice_id)
        if not isinstance(profile.get("derived_from"), dict):
            # Designed with its accent, so a person decides accents first (before any model loads).
            from . import accent_readiness
            accent_readiness.require(self.bundle, self.config, [voice_id])
        self.prepare_models(generation=True)
        if isinstance(profile.get("derived_from"), dict):
            if self._draft(voice_id, self.store.load(voice_id)).get("tuning"):
                return self._tune_locked(voice_id, profile)
            return self._clone_locked(voice_id, profile)
        draft = self._draft(voice_id, self.store.load(voice_id))
        prompt = audiobook_voice_prompt(_validate_text(draft["prompt"], "Voice prompt", MAX_PROMPT_CHARACTERS))
        from .character_notes import character_notes, description_conflict
        conflict = description_conflict(prompt, character_notes(self.bundle, self.config).get(voice_id))
        if conflict:
            self.notify(str(conflict))
        # A say-as word is spoken (and kept) as its chosen spelling (samples.as_spoken).
        from .samples import as_spoken, scripts_as_spoken
        text = _validate_text(as_spoken(self.bundle, draft["reference_text"]), "Sample text", MAX_REFERENCE_CHARACTERS)
        engine, designer = self._get_engine(), self._get_designer()
        # The voice is designed with the accent its lines will be cued with, so the recording and the cue agree;
        # Gemini and the local designers are asked for a strong one, since a subtle accent is lost when Drama 3
        # clones the voice.
        from .speech_traits import accent_cues, with_accent
        accented = with_accent(prompt, accent_cues(self.bundle, self.config, store=self.store).get(voice_id, ""),
                               strong=wants_strong_accent(designer_identity(designer)))
        # A description already at the length limit is designed as written; the cue still opens every line.
        prompt = accented if len(accented) <= MAX_PROMPT_CHARACTERS else prompt
        # Hosted design receives a description it can accept for any character;
        # the draft keeps the user's own words.
        prompt = designer_prompt(prompt, designer_identity(designer))
        binding_identity = getattr(engine, "voice_binding_identity", engine.identity)
        verifier = self._get_verifier()
        self._keep_draft(voice_id, draft)
        voice_id = self.store.canonical_id(voice_id)
        nonce = uuid.uuid4().hex
        request = {
            "kind": "casting_candidate", "nonce": nonce, "engine": engine.identity,
            "designer": designer_identity(designer),
            "series_id": self.store.series_id, "voice_id": voice_id, "profile": profile,
            "prompt": prompt, "text": text, "base_seed": self.config["render"]["seed"],
            "sample_source": deepcopy(draft["sample_source"]),
            "source_fingerprint": self.bundle["manifest"]["source_fingerprint"],
        }
        from . import reference_clips
        extra_scripts = reference_clips.plan_scripts(self.config, request["designer"], self.bundle, voice_id,
                                                     self.store.canonical_id, draft["sample_source"],
                                                     draft.get("extra_scripts", ()))
        if extra_scripts:
            # More clips of the same hosted voice, each kept as its own file (reference_clips).
            request["reference_clips"] = scripts_as_spoken(self.bundle, extra_scripts)
        directory = Path(self.config["render"]["work_dir"]) / "casting-candidates" / digest(request)
        try:
            pending = None if fresh else self._pending_confirmation(request, directory.parent)
            if pending is not None:
                directory, request, resume_attempt = pending
                nonce = request["nonce"]
                self._creations_in_progress.add(directory.name)
                self.notify("Retrying verification of the saved voice sample; no new voice is being generated.")
            else:
                resume_attempt = None
                if not fresh and self.config.get("voice_design", {}).get("type") == "elevenlabs":
                    unfinished = self._unfinished_elevenlabs_request(request, directory.parent)
                    if unfinished is not None:
                        directory, request = unfinished
                        nonce = request["nonce"]
                        self.notify("Resuming the saved ElevenLabs voice request.")
            if pending is None and self.config.get("voice_design", {}).get("type") == "gemini":
                request, directory = self._prepare_gemini_request(request, directory, fresh=fresh)
            if self.config.get("voice_design", {}).get("type") == "elevenlabs":
                durable_request = directory / "casting-request.json"
                if durable_request.exists() or durable_request.is_symlink():
                    if (durable_request.is_symlink() or not durable_request.is_file()
                            or durable_request.stat().st_size > MAX_PENDING_RECORD_BYTES
                            or read_json(durable_request) != request):
                        raise RenderBlocked("Saved ElevenLabs casting request changed")
                else:
                    write_json(durable_request, request)
            prompt = request["prompt"]
            if pending is None:
                self.notify(f"Generating a voice sample using {designer.identity.get('model', 'configured designer')}")
            take_config = self.config
            cleaned_pending = pending is not None and (directory / "gemini-voice-cleanup.json").exists()
            if cleaned_pending:
                # Recheck the existing WAV before deciding whether another
                # voice is needed. Never synthesize from a deleted hosted ID.
                from .gemini_voice_design import _read_state
                cleanup = _read_state(directory / "gemini-voice-cleanup.json", digest({
                    "designer": request["designer"], "description": request["prompt"]}))
                if cleanup.get("remote_deleted") is not True:
                    raise RenderBlocked("Invalid Gemini voice cleanup record")
                take_config = deepcopy(self.config)
                take_config["render"]["max_attempts"] = resume_attempt
            make_room_for_designer(designer, engine)
            try:
                wav, accepted = verified_take(
                    text, lambda path, seed: design_voice(designer, prompt, text, path, seed=seed),
                    directory,
                    request, verifier, take_config, notify=self.notify, purpose="reference", resume_attempt=resume_attempt,
                )
            except SpeechVerificationFailed:
                if not cleaned_pending:
                    raise
                self.notify("The saved sample failed verification and its temporary Gemini voice was removed; "
                            "creating a fresh voice sample.")
                return self._generate_locked(voice_id, fresh=True)
            if accepted.get("engine_metadata", {}).get("description_applied") is not True:
                raise RenderBlocked("Saved generation has no evidence that the voice description was applied")
            clips, recording = [], [{"audio": wav, "text": text}]
            if request.get("reference_clips"):
                try:
                    recording, accepted, clips = reference_clips.add_clips(
                        wav, accepted, request["reference_clips"], designer=designer, prompt=prompt,
                        directory=directory, request=request, verifier=verifier, config=self.config,
                        label=profile.get("name") or voice_id, notify=self.notify)
                except reference_clips.FreshVoiceRequired:
                    self.notify("This voice's temporary hosted voice was removed before all of its reference "
                                "clips were made; creating a fresh voice.")
                    return self._generate_locked(voice_id, fresh=True)
            reference_text = " ".join(clip["text"] for clip in recording)  # every clip's script, for the key
            metadata = {
                **accepted.get("engine_metadata", {}),
                **reference_clips.creation_metadata(clips),
                "method": "casting_candidate", "candidate_id": nonce,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "requested_description": prompt,
                "requested_reference_text": text,
                "sample_source": deepcopy(draft["sample_source"]),
                **({"reference_text": reference_text} if len(recording) == 1 else {}),
                "description_applied": True,
                "voice_design_supported": True,
                "designer": designer_identity(designer),
                "engine": deepcopy(request["engine"]),
                "note": "The voice designer received the character description; listening determines casting suitability.",
                "seed": accepted["seed"], "request_hash": accepted["request_hash"],
                "verifier": deepcopy(verifier.identity), "quality": deepcopy(self.config["quality"]),
                "validation_key": validation_key(reference_text, verifier, self.config["quality"],
                                                 purpose="reference"),
            }
            candidate = self.store.publish_candidate(
                voice_id, deepcopy(profile), recording, None, binding_identity,
                accepted["report"], metadata, candidate_id=nonce, level=True)
            # The voice store has its own copies now; this workspace's takes and clips
            # are kept as exact FLAC for listening and recovery.
            store_casting_workspace(directory)
            return candidate
        finally:
            if self.config.get("voice_design", {}).get("type") == "gemini":
                self._release_gemini_voice(designer, directory, request,
                                           preserve_error=sys.exception() is not None)
            release_model = getattr(designer, "release_model", None)
            if callable(release_model):
                release_model()  # a local designer's memory is free again before anything else loads
            self._creations_in_progress.discard(directory.name)

    @_about_voice
    def ensure_ready(self, voice_id):
        """Reuse an active voice, adopt the latest saved take, or create one.

        Existing active voices win even when a newer unselected candidate exists.
        Selecting a previously saved candidate applies the same identity and
        verification checks as an explicit selection. A generation interrupted
        after publishing its candidate can therefore be resumed without another
        synthesis request.
        """
        self._profile(voice_id)
        with self._locked():
            if self._batch_lease is None:
                self._retry_gemini_cleanup(voice_id)
            selected = self.store.load(voice_id)
            if selected is not None:
                return selected
            self._require_heard(voice_id)
            regeneration = self.store.regeneration_status(voice_id)
            if regeneration is not None:
                raise RenderBlocked(
                    f"Voice {voice_id} regeneration is {regeneration['state']}; no active voice. "
                    "Generate it again in cast (G)."
                )
            candidates = self.store.list_candidates(voice_id)
            designed = [candidate for candidate in candidates if candidate.get("description_applied") is True]
            candidate = designed[-1] if designed else self._generate_locked(voice_id)
            return self._accept_locked(voice_id, candidate["candidate_id"])

    @contextmanager
    def _using_voice_designer(self, choice):
        """Select a designer for one action, preserving the session default."""
        if choice is None:
            yield
            return
        from .config import select_voice_designer
        settings = select_voice_designer(self.config, choice)["voice_design"]
        original_settings = self.config["voice_design"]
        original_designer = self._designer
        self.config["voice_design"] = settings
        self._designer = None
        try:
            yield
        finally:
            temporary_designer = self._designer
            self.config["voice_design"] = original_settings
            self._designer = original_designer
            if temporary_designer is not original_designer and temporary_designer is not self._engine:
                close = getattr(temporary_designer, "close", None)
                if callable(close):
                    close()

    def _batch_worker(self, lease, resources, designer=None):
        """A private session for one batch slot; ``designer`` picks its hosted designer (default: this session's)."""
        config = self.config
        if designer is not None:
            from .config import select_voice_designer
            config = select_voice_designer(self.config, designer)
        worker = CastingSession(
            self.bundle, config,
            engine_factory=lambda _: resources.engine,
            verifier_factory=lambda *_args, **_kwargs: resources.verifier,
            designer_factory=self._designer_factory,
            notify=self.notify, batch_lease=lease,
        )
        worker._creations_in_progress = self._creations_in_progress
        worker.tries = self.tries
        return worker

    def _batch_representatives(self, voice_ids):
        representatives = []
        seen = set()
        for voice_id in voice_ids:
            self._profile(voice_id)
            canonical = self.store.canonical_id(voice_id)
            if canonical not in seen:
                seen.add(canonical)
                representatives.append({"voice_id": voice_id, "canonical_voice_id": canonical})
        return representatives

    def _serial_many(self, representatives, *, regenerate):
        if regenerate:
            self.begin_regeneration([row["voice_id"] for row in representatives])
        else:
            with self._locked():
                self._retry_gemini_cleanup()
        from .casting_batch import ordinary_error
        results = []
        for row in representatives:
            selected, error = None, None
            try:
                selected = (self.regenerate(row["voice_id"]) if regenerate
                            else self.ensure_ready(row["voice_id"]))
            except (Exception, KeyboardInterrupt) as exc:
                if not ordinary_error(exc):
                    raise
                error = exc
            results.append({**row, "selected": selected, "error": error})
        return results

    def _many(self, voice_ids, *, regenerate):
        voice_ids = list(voice_ids)
        derived = [voice_id for voice_id in voice_ids
                   if isinstance(self._profile(voice_id).get("derived_from"), dict)]
        if derived:
            # Changed voices are cloned from their base voices, so bases go first.
            bases = [voice_id for voice_id in voice_ids if voice_id not in derived]
            results = self._many(bases, regenerate=regenerate) if bases else []
            results += self._serial_many(self._batch_representatives(derived), regenerate=regenerate)
            order = {voice_id: index for index, voice_id in enumerate(voice_ids)}
            return sorted(results, key=lambda row: order.get(row["voice_id"], len(order)))
        from .casting_batch import concurrency, run_designer_batch
        designer = self.config.get("voice_design", {}).get("type")
        if len(voice_ids) > 1 and concurrency(self.config, designer) > 1:
            with self._locked():
                representatives = self._batch_representatives(voice_ids)
                return run_designer_batch(
                    self, representatives, regenerate=regenerate, worker_factory=self._batch_worker,
                    designer=designer)
        return self._serial_many(self._batch_representatives(voice_ids), regenerate=regenerate)

    def ensure_ready_many(self, voice_ids):
        """Prepare canonical voices in input order, continuing ordinary failures."""
        return self._many(voice_ids, regenerate=False)

    def regenerate_many(self, voice_ids):
        """Invalidate every target before generating any canonical replacement."""
        return self._many(voice_ids, regenerate=True)

    def begin_regeneration(self, voice_ids):
        """Clear all bulk targets before synthesis, preserving their casting edits."""
        self.prepare_models(generation=True)
        if any(not isinstance(self._profile(voice_id).get("derived_from"), dict) for voice_id in voice_ids):
            self._check_designer()
        for voice_id in voice_ids:
            self._check_maker(voice_id)
        with self._locked():
            self._invalidate_regeneration_targets(voice_ids)

    def _invalidate_regeneration_targets(self, voice_ids):
        drafts = {}
        for voice_id in voice_ids:
            self._profile(voice_id)
            canonical = self.store.canonical_id(voice_id)
            if canonical not in drafts:
                draft = self._draft(voice_id, self.store.load(voice_id))
                _validate_text(draft["prompt"], "Voice prompt", MAX_PROMPT_CHARACTERS)
                _validate_text(draft["reference_text"], "Sample text", MAX_REFERENCE_CHARACTERS)
                drafts[canonical] = (voice_id, draft)
        # Preflight every target before removing any active selection. A
        # selected reference may be the only source of custom casting edits.
        # Saved under this book's voice ID: a shared voice's canonical ID may
        # be an earlier book's voice, outside this book's cast.
        for voice_id, draft in drafts.values():
            self._save_draft(voice_id, draft)
        for canonical in drafts:
            self.store.invalidate(canonical)

    @_about_voice
    def regenerate(self, voice_id, *, voice_designer=None):
        """Create a fresh voice and select its verified reference under one lock."""
        self._profile(voice_id)
        self._require_heard(voice_id)
        # A declined download must not clear inherited failed selections or
        # change their status. Resolve temporary G/GG/G11 settings first.
        with self._using_voice_designer(voice_designer):
            self.prepare_models(generation=True)
            if not isinstance(self._profile(voice_id).get("derived_from"), dict):
                self._check_designer()
            self._check_maker(voice_id)
            with self._locked():
                if self._batch_lease is None:
                    self._retry_gemini_cleanup(voice_id)
                regeneration = self.store.regeneration_status(voice_id)
                if regeneration and regeneration["inherited"]:
                    # A retry in a descendant owns its new state, never the parent's.
                    self._save_draft(voice_id, self._draft(voice_id))
                    self.store.invalidate(voice_id)
                try:
                    candidate = self._generate_locked(voice_id, fresh=True)
                    # A try joins the takes and changes nothing else: a person keeps the one they want.
                    selected = (candidate if self.tries and not regeneration
                                else self._accept_locked(voice_id, candidate["candidate_id"]))
                except (Exception, KeyboardInterrupt) as exc:
                    if regeneration and self.store.regeneration_status(voice_id):
                        error = ("Regeneration interrupted." if isinstance(exc, KeyboardInterrupt)
                                 else safe_error_text(exc, secrets=configured_secrets(self.config)))
                        self.store.mark_regeneration_failed(voice_id, error.strip() or type(exc).__name__)
                    raise
                remote_id = selected.get("creation", {}).get("remote_voice_id")
                if remote_id:
                    self.notify(f"{'Made' if selected is candidate else 'Selected'} Gemini voice ID: {remote_id}")
                return selected

    def _saved_attempt(self, voice_id, attempt_path):
        """A saved casting take's record, checked against its hashes, this series, voice and cast profile."""
        profile = self._profile(voice_id)
        voice_id = self.store.canonical_id(voice_id)
        path = Path(attempt_path).absolute()
        if (path.is_symlink() or not path.is_file()
                or any(parent.is_symlink() for parent in path.parents)):
            raise ValueError("Casting attempt must be a regular, nonsymlink file")
        original_hash = file_hash(path)
        record = read_json(path)
        if not isinstance(record, dict) or not isinstance(record.get("request"), dict):
            raise ValueError("Invalid casting attempt record")
        request = record["request"]
        if record.get("request_hash") != digest(request):
            raise ValueError("Casting attempt request checksum changed")
        if (request.get("kind") != "casting_candidate"
                or request.get("series_id") != self.store.series_id
                or request.get("voice_id") != voice_id):
            raise ValueError("Casting attempt belongs to a different series or voice")
        if request.get("profile") != profile:
            raise ValueError("Casting attempt character profile does not match this cast")
        prompt = _validate_text(request.get("prompt"), "Voice prompt", MAX_PROMPT_CHARACTERS)
        text = _validate_text(request.get("text"), "Sample text", MAX_REFERENCE_CHARACTERS)
        if (type(record.get("attempt")) is not int or record["attempt"] < 1
                or type(record.get("seed")) is not int or not 0 <= record["seed"] < 2**32):
            raise ValueError("Invalid casting attempt number or seed")
        name = record.get("audio_file")
        if (not isinstance(name, str) or not name or name != Path(name).name
                or "\\" in name or not name.endswith(".wav")):
            raise ValueError("Invalid casting attempt audio path")
        wav = path.parent / name
        from .stored_audio import audio_hash as stored_hash, audio_present
        # A take whose voice was saved is kept as its exact FLAC (``stored_audio``).
        if not audio_present(wav):
            raise ValueError("Casting attempt audio must be a regular, nonsymlink file")
        audio_hash = record.get("audio_sha256")
        if (not isinstance(audio_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", audio_hash)
                or stored_hash(wav) != audio_hash):
            raise ValueError("Casting attempt audio checksum changed")
        generated = record.get("engine_metadata", {})
        if (not isinstance(generated, dict) or generated.get("description_applied") is not True
                or generated.get("requested_description", prompt) != prompt
                or generated.get("reference_text", text) != text):
            raise RenderBlocked("Casting attempt has no matching applied voice description")
        return {"voice_id": voice_id, "path": path, "original_hash": original_hash, "record": record,
                "request": request, "prompt": prompt, "text": text, "name": name, "wav": wav,
                "audio_hash": audio_hash, "generated": generated}

    def _publish_attempt(self, saved, report, verifier, binding_identity, *, method, note, extra=None):
        """Save a checked attempt as a candidate (once: the same attempt and decision give the same candidate)."""
        voice_id, record, request = saved["voice_id"], saved["record"], saved["request"]
        reference_text = saved["text"]  # the script, never the recognizer's words
        from .stored_audio import audio_hash
        if file_hash(saved["path"]) != saved["original_hash"] or audio_hash(saved["wav"]) != saved["audio_hash"]:
            raise RenderBlocked("Casting attempt changed while it was being verified")
        identity = ({"recovered_casting_attempt": record, "reference_text": reference_text}
                    if method == "recovered_casting_candidate" else
                    {"manual_casting_acceptance": record, "reference_text": reference_text})
        candidate_id = digest(identity)[:32]
        candidate = next((item for item in self.store.list_candidates(voice_id)
                          if item["candidate_id"] == candidate_id), None)
        provenance = {
            "attempt_file": str(saved["path"]), "attempt_sha256": saved["original_hash"],
            "request_hash": record["request_hash"], "attempt": record["attempt"],
            "audio_file": saved["name"], "audio_sha256": saved["audio_hash"],
        }
        if candidate is None:
            metadata = {
                **deepcopy(saved["generated"]),
                "method": method, "candidate_id": candidate_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "requested_description": saved["prompt"], "description_applied": True,
                "requested_reference_text": saved["text"], "reference_text": reference_text,
                **({"sample_source": deepcopy(request["sample_source"])}
                   if "sample_source" in request else {}),
                "voice_design_supported": True, "seed": record["seed"],
                "request_hash": record["request_hash"], "recovered_from": provenance,
                "designer": deepcopy(request.get("designer", {})),
                "engine": deepcopy(request["engine"]),
                "verifier": deepcopy(verifier.identity) if verifier is not None else None,
                "quality": deepcopy(self.config["quality"]),
                "validation_key": (validation_key(reference_text, verifier, self.config["quality"], purpose="reference")
                                   if verifier is not None else None),
                "note": note, **(extra or {}),
            }
            candidate = self.store.publish_candidate(
                voice_id, deepcopy(request["profile"]), saved["wav"], reference_text, binding_identity,
                report, metadata, candidate_id=candidate_id, level=True)
        elif (not same_recording(candidate, saved["audio_hash"])
              or candidate["reference_text"] != reference_text
              or candidate.get("creation", {}).get("recovered_from", {}).get("attempt_sha256")
              != saved["original_hash"]):
            raise RenderBlocked("Recovered candidate provenance does not match the saved attempt")
        return candidate

    @_about_voice
    def recover_attempt(self, voice_id, attempt_path, *, select=True):
        """Recheck and preserve a saved casting take without synthesizing again.

        Recovery binds the original request and normalized audio to their saved
        hashes. It never edits the rejected attempt or replaces an existing
        candidate. Selecting a recovered take also requires the current draft to
        match, so recovering an older experiment cannot silently undo later edits.
        """
        with self._locked():
            saved = self._saved_attempt(voice_id, attempt_path)
            voice_id, request, text, prompt = saved["voice_id"], saved["request"], saved["text"], saved["prompt"]
            if select:
                draft = self._draft(voice_id, self.store.load(voice_id))
                script_matches = (draft["reference_text"] == text or
                                  draft["sample_source"].get("replaces_reference_text") == text)
                # The attempt holds the prompt its designer received (see designer_prompt).
                sent = designer_prompt(draft["prompt"], request.get("designer"))
                if voice_prompt_description(sent) != voice_prompt_description(prompt) or not script_matches:
                    raise RenderBlocked("Casting attempt does not match the current prompt and sample text")
            engine, verifier = self._get_engine(), self._get_verifier()
            binding_identity = getattr(engine, "voice_binding_identity", engine.identity)
            self._check_engine(request.get("engine", {}), binding_identity)
            self.notify("Rechecking the saved voice sample")
            report = validate_audio(saved["wav"], text, verifier, self.config["quality"], purpose="reference")
            if not report.get("passed"):
                _require_available_confirmation(report)
                raise RenderBlocked("Saved voice sample failed current verification: "
                                    + ", ".join(report.get("reasons", [])))
            candidate = self._publish_attempt(
                saved, report, verifier, binding_identity, method="recovered_casting_candidate",
                note="Recovered without resynthesis after rechecking the original saved take.")
            if not select:
                return candidate
            return self._accept_locked(voice_id, candidate["candidate_id"])

    def _attempts_by_voice(self):
        """Every saved casting attempt record of this series, by the voice it was made for (one scan)."""
        found = {}
        for path, record in _casting_attempts(Path(self.config["render"]["work_dir"]) / "casting-candidates"):
            request = record.get("request") or {}
            if request.get("kind") == "casting_candidate" and request.get("series_id") == self.store.series_id:
                found.setdefault(request.get("voice_id"), []).append((path, record))
        return found

    def rejected_takes(self, voice_id, attempts=None):
        """This voice's saved samples that failed verification, newest first, for a person to listen to and accept.

        ``[{"take_id", "attempt_file", "audio", "created", "designer", "reasons", "detail"}]``:
        takes made for this voice with its current character profile, whose audio
        is still saved, and that are not already one of its candidates. Reading
        them makes no model call. ``attempts`` is ``_attempts_by_voice()``, when
        the caller lists several voices.
        """
        # The profile by this book's voice ID: an inherited voice's canonical ID is an earlier book's.
        profile = self._profile(voice_id)
        voice_id = self.store.canonical_id(voice_id)
        attempts = self._attempts_by_voice() if attempts is None else attempts
        published = {checksum for candidate in self.store.list_candidates(voice_id) for checksum in known_audio(candidate)}
        found = []
        for path, record in attempts.get(voice_id, []):
            request, report = record.get("request") or {}, record.get("report") or {}
            if (request.get("profile") != profile
                    or report.get("passed") is True or text_confirmation_unavailable(report)
                    or not isinstance(record.get("audio_file"), str)
                    or record.get("audio_sha256") in published
                    or (record.get("engine_metadata") or {}).get("description_applied") is not True):
                continue
            audio = path.parent / Path(record["audio_file"]).name
            from .stored_audio import audio_present
            if not audio_present(audio):
                continue
            from .workflow import _verification_failure_detail
            found.append({"take_id": "r" + digest(str(path))[:11], "attempt_file": str(path), "audio": str(audio),
                          "created": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                          "designer": str((request.get("designer") or {}).get("engine") or ""),
                          "reasons": list(report.get("reasons") or []),
                          "detail": _verification_failure_detail(report)})
        return sorted(found, key=lambda item: item["created"], reverse=True)

    @_about_voice
    def accept_rejected(self, voice_id, attempt_path):
        """Use a saved sample that failed verification, because a person listened and chose it.

        It is checked again under today's rules first and, if it passes, saved as an
        ordinary recovered candidate. Otherwise it is saved as the person's choice
        (``manual_casting_acceptance``): the report keeps the original failure,
        says ordinary verification did not pass, and the script stays the
        sample's text. Audio that cannot be used at all (empty, silent, corrupt)
        is never accepted.
        """
        with self._locked():
            saved = self._saved_attempt(voice_id, attempt_path)
            engine = self._get_engine()
            binding_identity = getattr(engine, "voice_binding_identity", engine.identity)
            self._check_engine(saved["request"].get("engine", {}), binding_identity)
            failed = saved["record"].get("report") or {}
            if _unusable(failed):
                raise RenderBlocked("This sample's audio cannot be used: " + ", ".join(failed["reasons"]))
            verifier = report = None
            try:
                verifier = self._get_verifier()
                self.notify("Rechecking the saved voice sample under the current rules")
                report = validate_audio(saved["wav"], saved["text"], verifier, self.config["quality"],
                                        purpose="reference")
            except (RuntimeError, ValueError, OSError) as error:
                self.notify(f"Could not recheck it ({type(error).__name__}); using it as your choice")
            if report is not None and report.get("passed"):
                candidate = self._publish_attempt(
                    saved, report, verifier, binding_identity, method="recovered_casting_candidate",
                    note="Recovered without resynthesis after rechecking the original saved take.")
            else:
                current = report if report is not None else failed
                if _unusable(current):
                    raise RenderBlocked("This sample's audio cannot be used: " + ", ".join(current["reasons"]))
                chosen = {**deepcopy(current), "passed": True, "reasons": [], "purpose": "reference",
                          "expected_text": saved["text"], "reference_text": saved["text"],
                          "reference_text_adjusted": False,
                          "text_confirmation_method": MANUAL_ACCEPTANCE, "ordinary_verification_passed": False,
                          "original_failed_report": deepcopy(failed),
                          **({"current_failed_report": deepcopy(report)} if report is not None else {})}
                candidate = self._publish_attempt(
                    saved, chosen, verifier, binding_identity, method=MANUAL_ACCEPTANCE,
                    note="A person listened and chose this sample although it failed verification.",
                    extra={"manual_acceptance": {"version": 1, "reasons": list(current.get("reasons") or []),
                                                 "at": datetime.now(timezone.utc).isoformat()}})
                self.notify("Accepted as your choice; it did not pass verification ("
                            + ", ".join(current.get("reasons") or []) + ")")
            return self._accept_locked(saved["voice_id"], candidate["candidate_id"])

    def generate_missing(self):
        """Make each unselected voice ready, reusing saved candidates first (only voices with lines; see ``rows``)."""
        results = self.ensure_ready_many([
            row["voice_id"] for row in self.rows() if row["selected"] is None
            and self.unheard_reason(row["voice_id"]) is None])
        for result in results:
            error = result["error"]
            if error is not None:
                raise error
        return [result["selected"] for result in results]

    @_about_voice
    def accept(self, voice_id, candidate_id):
        """Use a saved take because a person chose it, checked again first when the checks have changed since it was made.

        Today's checks never overrule a person who listened: a take they refuse is kept as the
        person's choice (``manual_acceptance``), with what they found, as ``accept_rejected`` keeps
        a failed one. Only audio that cannot be used at all (empty, silent, corrupt) is refused.
        """
        self._profile(voice_id)
        with self._locked():
            return self._accept_chosen(voice_id, candidate_id)

    def _accept_chosen(self, voice_id, candidate_id):
        """``_accept_locked`` for a take a person chose (``accept``)."""
        from .reference_levels import noise_report
        candidate = self.store.load_candidate(voice_id, candidate_id)
        # Asked before the ordinary check, which measures only a voice of one clip: a book's voices
        # are warned about (``reference_levels.review_book``) until a person has accepted the noise.
        report = noise_report(candidate) if candidate is not None else None
        if report is None:
            try:
                return self._accept_locked(voice_id, candidate_id)
            except CandidateRefused as refused:
                report = refused.report
                if _unusable(report):
                    raise
        return self._accept_locked(voice_id, self._as_chosen(voice_id, candidate, report)["candidate_id"])

    def _as_chosen(self, voice_id, candidate, report):
        """A saved take again as a person's choice although today's checks refuse it (once per take).

        Saved takes never change, so it is a copy; the original stays, and lists leave it out
        (``superseded_takes``).
        """
        from .reference_levels import REASON, describe_worst
        engine = self._get_engine()
        self._check_engine(candidate.get("created_with", {}),
                           getattr(engine, "voice_binding_identity", engine.identity))
        chosen_id = digest({"manual_acceptance_of": candidate["asset_hash"], "reasons": report["reasons"]})[:32]
        chosen = next((item for item in self.store.list_candidates(voice_id)
                       if item["candidate_id"] == chosen_id), None)
        if chosen is None:
            verification = {
                **deepcopy(candidate["verification"]), "passed": True, "reasons": [], "purpose": "reference",
                "text_confirmation_method": MANUAL_ACCEPTANCE, "ordinary_verification_passed": False,
                "current_failed_report": deepcopy(report)}
            creation = {**deepcopy(candidate.get("creation") or {}), "manual_acceptance": {
                "version": 1, "reasons": list(report["reasons"]), "candidate_id": candidate["candidate_id"],
                "asset_hash": candidate["asset_hash"], "at": datetime.now(timezone.utc).isoformat()}}
            chosen = self.store.publish_candidate(
                voice_id, deepcopy(candidate.get("profile")), stored_recording(candidate), None,
                deepcopy(candidate["created_with"]), verification, creation, candidate_id=chosen_id)
        noisy = any(REASON in reason for reason in report["reasons"])
        self.notify("Accepted as your choice, although today's checks refuse it: "
                    + (describe_worst(candidate) if noisy else ", ".join(report["reasons"])))
        return chosen

    @_about_voice
    def discard_takes(self, voice_id, take_ids):
        """Delete takes of this voice, saved ones and ones that failed verification, with what they were made in.

        All or none: the voice in use is refused, and so is a take another kept one was shifted from
        (``shift_pitch`` goes back to it) or whose hosted voice is not released yet. Returns how many went.
        """
        from .prune import _hosted_voice_pending
        self._profile(voice_id)
        with self._locked():
            own = self.store.canonical_id(voice_id)
            candidates = {item["candidate_id"]: item for item in self.store.list_candidates(own)}
            failed = {item["take_id"]: Path(item["attempt_file"]) for item in self.rejected_takes(voice_id)}
            wanted = list(dict.fromkeys(take_ids))
            # A take kept again as a person's choice goes with its original, which no list shows.
            wanted += [item for item in superseded_takes(candidates[take] for take in wanted if take in candidates)
                       if item in candidates and item not in wanted]
            if any(take not in candidates and take not in failed for take in wanted):
                raise ValueError("That take is no longer there")
            if any((candidates.get(take) or {}).get("selected") for take in wanted):
                raise ValueError("The take in use cannot be discarded: use another take first")
            work = Path(self.config["render"]["work_dir"]) / "casting-candidates"

            def workspaces(candidate):
                """The casting folders a take's clips were made in."""
                creation = candidate.get("creation") or {}
                return {name for name in (creation.get("request_hash"), *(
                    clip.get("request_hash") for clip in creation.get("reference_clips") or [] if isinstance(clip, dict)))
                    if isinstance(name, str) and re.fullmatch(r"[0-9a-f]{64}", name)}
            kept = [item for take, item in candidates.items() if take not in wanted]
            sources = {((item.get("creation") or {}).get("pitch_shift") or {}).get("source", {}).get("candidate_id")
                       for item in kept}
            if sources & set(wanted):
                raise ValueError("Another take is this one with its pitch shifted, and needs it to be shifted again: "
                                 "discard that one too, or keep both")
            in_use = set().union(*map(workspaces, kept)) if kept else set()
            folders = {work / name for take in wanted if take in candidates
                       for name in workspaces(candidates[take]) - in_use}
            if any(_hosted_voice_pending(folder) for folder in {*folders, *(
                    failed[take].parent for take in wanted if take in failed)}):
                raise ValueError("A take's copy at the voice service is not deleted yet; try again after the next "
                                 "voice is made")
            for take in wanted:
                if take in candidates:
                    self.store.discard_candidate(own, take)
                else:
                    self._discard_attempt(failed[take])
            for folder in folders:
                # Its unfinished-looking folder would otherwise be made into the same take again.
                if folder.is_dir() and not folder.is_symlink():
                    shutil.rmtree(folder)
        return len(set(take_ids))

    @staticmethod
    def _discard_attempt(path):
        """Delete one failed attempt and its audio; the folder goes with its last attempt."""
        folder = path.parent
        for item in list(folder.iterdir()):
            if item.is_file() and re.match(re.escape(path.stem) + r"(?!\d)", item.name):
                item.unlink()
        if not attempt_paths(folder):
            shutil.rmtree(folder)

    @_about_voice
    def _accept_locked(self, voice_id, candidate_id):
        from .stored_audio import audio_hash
        voice_id = self.store.canonical_id(voice_id)
        selected = self.store.load(voice_id)
        candidate = self.store.load_candidate(voice_id, candidate_id)
        if candidate is None:
            raise ValueError("Voice candidate does not exist")
        engine = self._get_engine()
        manual = is_persons_choice(candidate)
        # A person's choice needs no verifier: it is never rechecked.
        verifier = None if manual else self._get_verifier()
        created = candidate.get("created_with", {})
        identity = engine.identity
        self._check_engine(created, getattr(engine, "voice_binding_identity", identity))
        creation = candidate.get("creation", {})
        key = (creation.get("validation_key") if manual else
               validation_key(" ".join(voice_scripts(candidate)), verifier, self.config["quality"], purpose="reference"))
        if manual:
            # A person listened and chose it although it failed verification, or recorded it themselves.
            report = candidate["verification"]
        elif (creation.get("validation_key") == key and creation.get("quality") == self.config["quality"]
                and creation.get("verifier") == verifier.identity
                and candidate["verification"].get("passed") is True):
            report = candidate["verification"]
        else:
            self.notify("Rechecking it against the current verification settings")
            from .reference_clips import recheck_voice
            report = recheck_voice(candidate, verifier, self.config["quality"])
            if not report.get("passed"):
                _require_available_confirmation(report)
                raise CandidateRefused(
                    "Voice candidate failed current verification: " + ", ".join(report["reasons"]), report)
            # What the recognizer heard is only the check's record; the sample keeps the words it read.
        # Store the decision's evidence independently of the immutable take.
        audit = {
            "format": "audiobook-casting-acceptance", "version": 1,
            "series_id": self.store.series_id, "voice_id": voice_id,
            "candidate_id": candidate_id, "asset_hash": candidate["asset_hash"],
            # One recording's checksum, or each of a voice's clips', as the files are now.
            "reference_sha256": (audio_hash(candidate["reference_audio"]) if clip_files(candidate) == 1
                                 else [audio_hash(clip["reference_audio"]) for clip in voice_clips(candidate)]),
            "previous_asset_hash": selected["asset_hash"] if selected else None,
            "engine": identity, "verifier": verifier.identity if verifier is not None else creation.get("verifier"),
            "quality": self.config["quality"],
            **({"basis": candidate["verification"]["text_confirmation_method"]} if manual else {}),
            "validation_key": key, "report": report,
        }
        write_json(self.store.directory / "casting-acceptance" / (uuid.uuid4().hex + ".json"), audit)
        return self.store.select_candidate(
            voice_id, candidate_id, expected_asset_hash=selected["asset_hash"] if selected else None)

    @staticmethod
    def _check_engine(created, identity):
        if not isinstance(created, dict):
            raise RenderBlocked("Candidate has no playback engine identity")
        # Older records and saved attempt requests carry the execution model.
        # Normalize only known compatible Drama 3 ports when the current engine
        # explicitly advertises the portable reference binding. Keep requests
        # unchanged so interrupted casting still matches its original hash.
        if (identity == {"engine": "drama3_mlx", "model": "fishaudio/drama-3"}
                and created.get("engine") == "drama3_mlx_audio"):
            from .drama3_models import get_drama3_model
            try:
                compatible = get_drama3_model(created.get("model")).runtime == "mlx_audio"
            except ValueError:
                compatible = False
            if compatible:
                created = {**created, **identity}
        from .recorded_voices import RECORDED_BY, fits_engine
        if not fits_engine(created, identity):
            raise RenderBlocked("Candidate was created for a different engine or model")
        if created.get("engine") == RECORDED_BY["engine"]:
            return  # a person's recording: no engine made it, so any may read it
        if ("checkpoint_files_sha256" in identity
                and created.get("checkpoint_files_sha256") != identity["checkpoint_files_sha256"]):
            raise RenderBlocked("Candidate was created with different model weights")

    def close(self):
        if self._closed:
            return
        self._closed = True
        resources = ((self._designer,) if self._batch_lease is not None
                     else (self._designer, self._engine, self._verifier))
        for resource in resources:
            close = getattr(resource, "close", None)
            if callable(close):
                close()
        if self._verifier_runtime is not None:
            self._verifier_runtime.close()
