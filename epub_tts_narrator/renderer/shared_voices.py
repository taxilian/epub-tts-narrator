"""The shared voices: voices kept outside every book, for any book to use (cast ``S``, ``I`` and ``V``).

``[voices] shared_directory`` (default ``shared-voices`` beside the configuration
file) holds one folder per voice, named by its random ID::

    shared-voices/<32 hex digits>/voice.json
    shared-voices/<32 hex digits>/<name>-shared-reference-clip-1-of-3.flac …

``voice.json`` is one record, checked whole on every read::

    {"format": "audiobook-shared-voice", "version": 1, "id", "name", "description", "accent",
     "speech_traits", "source", "clips": [{"file", "sha256", "text"}], "created_with", "verification",
     "creation", "published_at", "updated_at", "sha256"}

Each clip is its own file, kept as exact FLAC (``stored_audio``: ``file`` is
its logical ``.wav`` name), with the script it read, never a transcript.
``source`` says who the voice comes from, for people to read; its ``kind`` is
``"book"`` (``{"kind", "book", "character"}``), ``"made"`` (``{"kind"}``: made
here from a description), ``"recorded"`` (``{"kind"}``: a person's own recordings,
``recorded_voices``) or ``"changed"`` (``{"kind", "voice"}``: made here from the
shared voice of that name). Another kind of voice is another ``kind`` with its own
fields in the same record; a kind this program does not know is listed but not used.

A shared voice stands alone. Publishing copies the bytes out of the book and
importing copies them into one (``CastingSession.publish_shared_voice``,
``import_shared_voice``), so changing or deleting a book never changes a shared
voice, nor the other way round. Names are unique (any case), and a taken one is
replaced only when the caller names the voice it replaces. The cast opened on the
shared voices (``shared_casting``) changes one in place (``update``), under its
own ID; its takes live in ``.casting`` beside the voices. A voice that cannot
be read or has a missing or damaged clip is listed with its ``problem`` beside
the others, and can still be removed.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import tempfile
import uuid

from .common import digest, read_json, write_json
from .reference_parts import clip_count, recording_sha256
from .voice_prompts import MAX_PROMPT_CHARACTERS

FORMAT = "audiobook-shared-voice"
VERSION = 1
RECORD = "voice.json"
MAX_NAME_CHARACTERS = 80
MAX_CLIPS = 3
SOURCE_FIELDS = {"book": ("book", "character"), "made": (), "recorded": (), "changed": ("voice",)}
_FIELDS = {"format", "version", "id", "name", "description", "accent", "speech_traits", "source", "clips",
           "created_with", "verification", "creation", "published_at", "updated_at", "sha256"}
# What of a recording's creation record means the same in any book. Everything else names files, takes
# or voices of the book it was made in (a pitch shift's source take, a clone's base voice, a casting attempt).
_PORTABLE = ("designer", "created_at", "requested_description", "description_applied", "validation_key", "quality",
             "verifier", "manual_acceptance", "sample_level")

BUSY = "Another program is changing the shared voices; try again in a moment"


def library_for(config, bundle=None):
    """The configured shared voices; ``ValueError`` when the folder is not set or lies in (or around) a book."""
    value = (config.get("voices") or {}).get("shared_directory")
    root = Path(value) if value else None
    if root is None or not root.is_absolute():
        raise ValueError("No folder for shared voices is set: set shared_directory under [voices] in the TOML "
                         "configuration")
    if any((folder / "manifest.json").exists() for folder in (root, *root.parents)):
        raise ValueError("voices.shared_directory is inside a book: choose a folder outside every book, so the "
                         "shared voices outlive it")
    used = [(config.get("voices") or {}).get("directory"), (config.get("render") or {}).get("work_dir"),
            (config.get("render") or {}).get("output_dir"), (bundle or {}).get("directory")]
    for folder in (Path(path).resolve() for path in used if path):
        if folder == root or folder in root.parents or root in folder.parents:
            raise ValueError("voices.shared_directory overlaps a book's own folders: choose a folder of its own")
    return SharedVoices(root)


def check_name(value):
    """A shared voice's name as it is kept (single spaces), or ``ValueError``."""
    name = " ".join(value.split()) if isinstance(value, str) else ""
    if not name:
        raise ValueError("Give the shared voice a name")
    if len(name) > MAX_NAME_CHARACTERS:
        raise ValueError(f"A shared voice's name is at most {MAX_NAME_CHARACTERS} characters")
    if not name.isprintable():
        raise ValueError("A shared voice's name cannot contain control characters")
    return name


def check_description(value):
    """A shared voice's description as it is kept, or ``ValueError``."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        raise ValueError("Describe the voice, so a person choosing it knows how it sounds")
    if len(text) > MAX_PROMPT_CHARACTERS:
        raise ValueError(f"A description is at most {MAX_PROMPT_CHARACTERS} characters")
    if any(ord(character) < 32 and character not in "\n\t" for character in text):
        raise ValueError("A description cannot contain control characters")
    return text


def clips_words(count):
    return f"{count} clip{'' if count == 1 else 's'}"


def source_words(voice):
    """Where a shared voice comes from, in words: ``"from Mara in The Harbor"``; "" when its record does not say."""
    source = voice.get("source") or {}
    if source.get("kind") == "book":
        return f"from {source['character']} in {source['book']}"
    if source.get("kind") == "changed":
        return f"made from “{source['voice']}”"
    return {"made": "made among the shared voices", "recorded": "recorded by a person"}.get(source.get("kind"), "")


def portable_creation(creation):
    """The part of a recording's creation record that means the same outside its book."""
    return {key: deepcopy(creation[key]) for key in _PORTABLE if key in (creation or {})}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate(record, voice_id):
    from ..speech_traits import validate_speech_traits
    from .audio_naming import validate_audio_filename
    from .speech_traits import validate_accent
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("its record is not a shared voice's")
    if type(record.get("version")) is not int or record["version"] < 1:
        raise ValueError("its record has no valid version")
    source = record.get("source")
    kind = source.get("kind") if isinstance(source, dict) else None
    if record["version"] > VERSION or (isinstance(kind, str) and kind not in SOURCE_FIELDS):
        raise ValueError("it was saved by a newer version of this program")
    if record.get("sha256") != digest({key: value for key, value in record.items() if key != "sha256"}):
        raise ValueError("its record was changed or damaged")
    if set(record) != _FIELDS or record["id"] != voice_id:
        raise ValueError("its record is not valid")
    if (kind is None or set(source) != {"kind", *SOURCE_FIELDS[kind]}
            or not all(isinstance(source[key], str) and source[key].strip() for key in SOURCE_FIELDS[kind])):
        raise ValueError("its record does not say where it comes from")
    if check_name(record["name"]) != record["name"] or check_description(record["description"]) != record["description"]:
        raise ValueError("its name or description is not valid")
    if record["accent"] != "":
        validate_accent(record["accent"])
    if record["speech_traits"] != "":
        validate_speech_traits(record["speech_traits"])
    if (not all(isinstance(record[key], dict) for key in ("created_with", "verification", "creation"))
            or record["verification"].get("passed") is not True):
        raise ValueError("its recording has no verification record")
    if not all(isinstance(record[key], str) and record[key] for key in ("published_at", "updated_at")):
        raise ValueError("its record has no valid dates")
    clips = record["clips"]
    if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_CLIPS:
        raise ValueError("its record does not list its clips")
    for clip in clips:
        if (not isinstance(clip, dict) or set(clip) != {"file", "sha256", "text"}
                or not isinstance(clip["text"], str) or not clip["text"].strip()
                or not isinstance(clip["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", clip["sha256"])):
            raise ValueError("its record does not list its clips")
        validate_audio_filename(clip["file"], suffix=".wav")
    if len({clip["file"].casefold() for clip in clips}) != len(clips):
        raise ValueError("its record lists one clip file twice")
    return record


def _loaded(folder, record):
    """``record`` with its clips as a loaded voice's (``reference_parts``): one recording, or ``clips``."""
    parts = [{"reference_audio": str(folder / clip["file"]), "reference_file": clip["file"],
              "reference_sha256": clip["sha256"], "reference_text": clip["text"]} for clip in record["clips"]]
    voice = {key: value for key, value in deepcopy(record).items() if key != "clips"}
    return {**voice, **(parts[0] if len(parts) == 1 else {"clips": parts}), "problem": None}


def _check_audio(voice):
    from .reference_parts import clips
    from .stored_audio import audio_exists, audio_hash
    parts = clips(voice)
    for number, clip in enumerate(parts, 1):
        name = f"clip {number} of {len(parts)}" if len(parts) > 1 else "its clip"
        if not audio_exists(clip["reference_audio"]):
            raise ValueError(f"{name} is missing")
        try:
            whole = audio_hash(clip["reference_audio"]) == clip["reference_sha256"]
        except (OSError, ValueError, RuntimeError):
            whole = False
        if not whole:
            raise ValueError(f"{name} is damaged")


class SharedVoices:
    """The shared voices in one folder. Reading takes no lock; every change is made under one."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def _folder(self, voice_id):
        if not isinstance(voice_id, str) or not re.fullmatch(r"[0-9a-f]{32}", voice_id):
            raise ValueError("That is not a shared voice")
        return self.directory / voice_id

    def _locked(self):
        from .run_locks import BRIEF_WAITS, holding
        self.directory.mkdir(parents=True, exist_ok=True)
        return holding(self.directory / ".shared-voices.lock", busy=BUSY, waits=BRIEF_WAITS)

    def _read(self, voice_id):
        folder = self._folder(voice_id)
        path = folder / RECORD
        if folder.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("its record is missing")
        try:
            record = read_json(path)
        except (OSError, ValueError):
            raise ValueError("its record cannot be read") from None
        return _loaded(folder, _validate(record, voice_id))

    def voices(self, *, check_audio=True):
        """Every shared voice by name, a damaged one with its ``problem`` (and no ``clips`` to play).

        ``check_audio=False`` reads only the records (names, recordings), not the clips' bytes.
        """
        found = []
        try:
            names = sorted(item.name for item in self.directory.iterdir()
                           if re.fullmatch(r"[0-9a-f]{32}", item.name) and item.is_dir() and not item.is_symlink())
        except FileNotFoundError:
            return []
        for voice_id in names:
            voice = None
            try:
                voice = self._read(voice_id)
                if check_audio:
                    _check_audio(voice)
            except ValueError as error:
                known = {key: voice[key] for key in ("name", "description", "accent", "source")} if voice else {
                    "name": f"Unreadable voice {voice_id[:8]}", "description": "", "accent": "", "source": {}}
                voice = {"id": voice_id, **known, "problem": str(error)}
            found.append(voice)
        return sorted(found, key=lambda voice: (voice["name"].casefold(), voice["id"]))

    def load(self, voice_id, *, expected=None):
        """One shared voice with every clip checked; ``ValueError`` in plain words when it cannot be used.

        ``expected``: the record's ``sha256`` a person was shown; a voice changed since is refused.
        """
        if not self._folder(voice_id).is_dir():
            raise ValueError("That shared voice is no longer there")
        name = "That shared voice"
        try:
            voice = self._read(voice_id)
            name = f"The shared voice “{voice['name']}”"
            _check_audio(voice)
        except ValueError as error:
            raise ValueError(f"{name} cannot be used: {error}") from None
        if expected is not None and voice["sha256"] != expected:
            raise ValueError(f"{name} was changed meanwhile; choose it again")
        return voice

    def _sweep(self):
        """Remove what an interrupted publication or removal left behind (the caller holds the lock)."""
        for item in self.directory.iterdir():
            if item.name.startswith((".publishing-", ".removing-")) and item.is_dir() and not item.is_symlink():
                shutil.rmtree(item, ignore_errors=True)

    def require_free(self, name, *, besides=None):
        """``ValueError`` when another shared voice has this name."""
        for voice in self.voices(check_audio=False):
            if voice["id"] != besides and voice["name"].casefold() == name.casefold():
                raise ValueError(f"There is already a shared voice named “{voice['name']}”")

    def _copy_clips(self, recording, folder, temporary, name, *, mark=""):
        """Copy ``recording``'s clips into ``folder`` as FLAC, one file each; the record's ``clips``."""
        from .audio_naming import descriptive_audio_filename
        from .stored_audio import copy_audio, store
        clips = []
        for number, clip in enumerate(recording, 1):
            file = descriptive_audio_filename(
                f"shared-reference-clip-{number}-of-{len(recording)}{mark}", name, suffix=".wav")
            copy_audio(clip["audio"], folder / file, expected_sha256=clip["sha256"], staging=temporary)
            if store(folder / file, expected_sha256=clip["sha256"]) is None:
                raise ValueError(f"Clip {number} cannot be kept as FLAC, so it cannot be shared")
            clips.append({"file": file, "sha256": clip["sha256"], "text": clip["text"]})
        return clips

    def _write(self, folder, record):
        payload = {key: value for key, value in record.items() if key != "sha256"}
        record = {**payload, "sha256": digest(payload)}
        _validate(record, record["id"])
        write_json(folder / RECORD, record)

    def publish(self, recording, *, name, description, accent, speech_traits, source, created_with, verification,
                creation, replace=None, voice_id=None):
        """Copy a voice's clips in as a new shared voice; returns it loaded.

        ``recording``: ``[{"audio", "text", "sha256"}]``, one per clip. ``replace``:
        the ID of the shared voice this one takes the place of. The new voice is
        complete before the old one is removed, and a taken name is refused otherwise.
        ``voice_id``: the unused ID a voice made in ``shared_casting`` already has; its clips are kept
        exactly as they are there, any other's at every voice's loudness (``reference_levels``).
        """
        name, description = check_name(name), check_description(description)
        level = voice_id is None
        with self._locked():
            self._sweep()
            if replace is not None and not self._folder(replace).is_dir():
                raise ValueError("The shared voice to replace is no longer there; publish it again")
            self.require_free(name, besides=replace)
            voice_id, now = voice_id or uuid.uuid4().hex, _now()
            if self._folder(voice_id).exists():
                raise ValueError("That shared voice is already there")
            with tempfile.TemporaryDirectory(prefix=".publishing-", dir=self.directory) as temporary:
                staged = Path(temporary) / voice_id
                staged.mkdir()
                if level:
                    from .reference_levels import level_recording, levelled_creation
                    recording, change = level_recording(recording, temporary, name)
                    if change is not None:
                        creation = levelled_creation(creation, change)
                clips = self._copy_clips(recording, staged, temporary, name)
                self._write(staged, {
                    "format": FORMAT, "version": VERSION, "id": voice_id, "name": name, "description": description,
                    "accent": accent or "", "speech_traits": speech_traits or "", "source": dict(source),
                    "clips": clips, "created_with": deepcopy(created_with), "verification": deepcopy(verification),
                    "creation": portable_creation(creation), "published_at": now, "updated_at": now})
                staged.rename(self.directory / voice_id)
            if replace is not None:
                self._delete(replace)
        return self.load(voice_id)

    def edit(self, voice_id, *, name=None, description=None, expected=None):
        """Change a shared voice's name or description; its clips, and every book using it, stay as they are."""
        with self._locked():
            voice = self._read(voice_id)
            if expected is not None and voice["sha256"] != expected:
                raise ValueError(f"The shared voice “{voice['name']}” was changed meanwhile; choose it again")
            record = read_json(self._folder(voice_id) / RECORD)
            if name is not None:
                record["name"] = check_name(name)
                self.require_free(record["name"], besides=voice_id)
            if description is not None:
                record["description"] = check_description(description)
            record["updated_at"] = _now()
            self._write(self._folder(voice_id), record)
        return self._read(voice_id)

    def update(self, voice_id, recording, *, description, accent, speech_traits, created_with, verification, creation,
               expected=None):
        """Give a shared voice another recording, accent or description in place: its ID, name and source stay
        (but a voice made here is "recorded" only while its recording is a person's).

        ``recording`` as ``publish`` takes it. New clip files are written beside
        the old ones, the record then names them, and only then are the old
        files deleted, so an interruption leaves one whole voice. ``expected``:
        the record's ``sha256`` the change was made from; one changed since is refused.
        """
        description = check_description(description)
        folder = self._folder(voice_id)
        with self._locked():
            self._sweep()
            voice = self._read(voice_id)
            if expected is not None and voice["sha256"] != expected:
                raise ValueError(f"The shared voice “{voice['name']}” was changed meanwhile")
            record = read_json(folder / RECORD)
            before = record["clips"]
            with tempfile.TemporaryDirectory(prefix=".publishing-", dir=self.directory) as temporary:
                staged = Path(temporary) / voice_id
                staged.mkdir()
                # The recording is part of the names, so new files never meet the ones still in use.
                mark = "-recording-" + digest([clip["sha256"] for clip in recording])[:8]
                clips = self._copy_clips(recording, staged, temporary, voice["name"], mark=mark)
                for path in staged.iterdir():
                    path.replace(folder / path.name)
            record.update(clips=clips, description=description, accent=accent or "", speech_traits=speech_traits or "",
                          created_with=deepcopy(created_with), verification=deepcopy(verification),
                          creation=portable_creation(creation), updated_at=_now())
            if record["source"]["kind"] in ("made", "recorded"):
                from .recorded_voices import is_recorded
                record["source"] = {"kind": "recorded" if is_recorded(record) else "made"}
            self._write(folder, record)
            kept = {Path(clip["file"]).stem for clip in clips}
            for clip in before:
                if Path(clip["file"]).stem not in kept:
                    for path in folder.glob("*"):
                        if path.stem == Path(clip["file"]).stem:
                            path.unlink(missing_ok=True)
        return self.load(voice_id)

    def remove(self, voice_id):
        """Delete a shared voice, a damaged one too. Books that imported it keep their own copy."""
        with self._locked():
            self._sweep()
            if not self._folder(voice_id).is_dir():
                raise ValueError("That shared voice is no longer there")
            self._delete(voice_id)

    def _delete(self, voice_id):
        # Renamed first, so an interrupted deletion never leaves half a voice in the list.
        with tempfile.TemporaryDirectory(prefix=".removing-", dir=self.directory, ignore_cleanup_errors=True) as folder:
            self._folder(voice_id).rename(Path(folder) / voice_id)


# A book's voice out and in ----------------------------------------------------------------------------


def original_scripts(bundle, config, binding, *, name):
    """A saved voice's clips with the words each was asked to read: ``[{"audio", "text", "sha256"}]``.

    Never the recognizer's transcript: a sample with no record of its script is refused.
    """
    from .reference_parts import clips
    from .sample_scripts import _joined, saved_scripts
    scripts, restored = saved_scripts(bundle, config, binding)
    if not scripts or None in scripts:
        raise ValueError(f"{name}'s recording has no record of the words it read, and a shared voice needs them: "
                         "add them first")
    parts = clips(binding)
    if len(parts) == 1:  # one file, also when an older version joined several clips into it
        scripts = [_joined(scripts) if restored else parts[0]["reference_text"]]
    return [{"audio": part["reference_audio"], "text": text, "sha256": part["reference_sha256"]}
            for part, text in zip(parts, scripts)]


def usable_clips(bundle, voice):
    """``(positions, left_out)``: the shared voice's clips this book may use, and ``[(number, word)]`` for the rest.

    A clip saying a word whose reading a person chose in this book is left out, as every
    sample's is (``sample_scripts``): Drama 3 would copy the clip's own way of saying it.
    """
    from .reference_parts import scripts
    from .samples import ruled_word_in, ruled_words
    ruled = ruled_words(bundle)
    words = [ruled_word_in(text, ruled) for text in scripts(voice)]
    return ([index for index, word in enumerate(words) if word is None],
            [(index + 1, word) for index, word in enumerate(words) if word is not None])


def as_binding(voice, positions):
    """The shared voice as a saved recording of only the clips at ``positions`` (``reference_parts``)."""
    from .reference_parts import clips
    parts = [clips(voice)[index] for index in positions]
    verification, creation = deepcopy(voice["verification"]), deepcopy(voice["creation"])
    if len(parts) < clip_count(voice):
        if isinstance(verification.get("clips"), list):
            verification["clips"] = [verification["clips"][index] for index in positions
                                     if index < len(verification["clips"])]
        text = " ".join(part["reference_text"] for part in parts)
        for key in ("reference_text", "expected_text"):
            if key in verification:
                verification[key] = text
    creation["shared_voice"] = {
        "version": 1, "id": voice["id"], "name": voice["name"], "source": deepcopy(voice["source"]),
        "recording_sha256": recording_sha256(voice), "clips": [index + 1 for index in positions]}
    return {**(parts[0] if len(parts) == 1 else {"clips": parts}), "created_with": deepcopy(voice["created_with"]),
            "verification": verification, "creation": creation}
