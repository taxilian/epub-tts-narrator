"""A shared voice made from recordings of a person: no voice designer and no speech model makes it.

Each clip is an audio file and the words read in it. ``read_clip`` checks one
file by its content, never by its name, and keeps a copy as the 44.1 kHz,
16-bit mono clip every voice sample is (exact FLAC, ``stored_audio``); the file
given is only read. A lossy file (MP3, AAC, Opus…) is refused, since what it
lost would be copied into every line. ``clip_warnings`` and
``together_warnings`` say in plain words what a person may want to record
again (clipping, noise, too quiet, too short…); only audio with nothing to
hear, or too long for a voice sample, is refused. ``publish`` makes the shared
voice (``shared_voices``), for every way in: ``audiobook-render
add-shared-voice``, the terminal's cast and the web page's recorder.

The words given are the clip's script. The recognizer may be asked what it
hears (``heard_words``), and only warns.

A ``Recordings`` folder (``<shared voices>/.casting/recordings``) keeps what is
not a voice yet: one ``Recording`` per voice being recorded, saved after every
change, so a closed page or a failed save loses no clip.

A recorded voice's record says so: ``creation.designer`` and ``created_with``
are ``RECORDED_BY`` (``fits_engine``: no engine made it, so any may read it)
and its verification's method is ``METHOD``. A person's own recording is their
choice, like a sample accepted by hand: it is never transcribed again to be
accepted, nor left out for its noise.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import threading
import uuid

from .common import read_json, write_json

RECORDED_BY = {"engine": "person_recording", "model": "a person's own recording"}
METHOD = "recorded_by_a_person"
SOURCE = {"kind": "recorded"}
CLIPS = 3
MAX_WORDS_CHARACTERS = 1000        # as casting.MAX_REFERENCE_CHARACTERS
MAX_FILE_BYTES = 128 * 1024 * 1024
SAMPLE_RATE = 44100

# What ffprobe calls audio that loses nothing. PCM's companded kinds (A-law, µ-law) do lose some, and WavPack has a
# lossy mode ffprobe does not tell apart.
_LOSSLESS = {"flac", "alac", "tta", "ape"}
_COMPANDED = {"pcm_alaw", "pcm_mulaw", "pcm_vidc"}
_FORMATS = "wav,w64,aiff,au,caf,flac,mov,tta,ape,mp3,aac,ogg,matroska,wv,asf"
_CODEC_WORDS = {"mp3": "MP3", "aac": "AAC", "opus": "Opus", "vorbis": "Ogg Vorbis", "wmav2": "WMA", "wavpack": "WavPack"}
ACCEPTED = "WAV, AIFF, FLAC or Apple Lossless (ALAC)"

RECORD_SECONDS = 110                # where the page's recorder stops by itself, below the longest sample allowed
WANTED_SECONDS = (10, 20)
SHORT_SECONDS, LONG_SECONDS = 6.0, 45.0
QUIET_DBFS = -40.0                 # the speech level of a clip recorded too far away or turned down
LOW_RATE = 32000                   # below it, consonants' highest sounds are missing
CLIPPED_FRACTION = 0.00005         # about two samples a second at full scale
LEVEL_GAP_DB = 6.0
WORDS_PER_SECOND = (1.0, 5.0)      # outside it, the clip and its words probably do not match

# Read by nobody else's book: a story, a talk and a feeling, about fifteen to twenty seconds each.
SCRIPTS = (
    "The last ferry left the harbor just before dark, and I stood on the pier until its lights were gone. Behind me "
    "the shops were closing, one by one. Somebody laughed, a door shut, and then there was only the water, moving "
    "quietly under the boards.",
    "All right, listen, because I'll only explain this once. Take the north road, not the short one, whatever the map "
    "says. You'll pass a yellow house with a broken gate. Knock twice, wait, and ask for Judith. And please, for once "
    "in your life, don't be late!",
    "Did you really think I wouldn't notice? I found the letters this morning, every one of them, tied up with blue "
    "ribbon at the back of the drawer. I'm not angry. I was, for about an hour. Mostly I just wish you had trusted me "
    "enough to say it out loud.",
)


class NotUsable(ValueError):
    """A file that cannot be a clip; its text says why, for the person who gave it."""


def is_recorded(voice):
    """Whether a saved voice or take is a person's own recording."""
    return ((voice or {}).get("verification") or {}).get("text_confirmation_method") == METHOD


def fits_engine(created_with, identity):
    """Whether a voice saved ``created_with`` one engine may be read by the engine with ``identity``."""
    created_with = created_with or {}
    return (created_with.get("engine") == RECORDED_BY["engine"]
            or all(created_with.get(key) == identity.get(key) for key in ("engine", "model")))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _seconds(value):
    return f"{value:.0f} second{'' if round(value) == 1 else 's'}"


def check_words(value):
    """The words a clip says, as they are kept (single spaces), or ``ValueError``."""
    text = " ".join(value.split()) if isinstance(value, str) else ""
    if not re.search(r"\w", text):
        raise ValueError("Give the words this clip says")
    if len(text) > MAX_WORDS_CHARACTERS:
        raise ValueError(f"A clip's words are at most {MAX_WORDS_CHARACTERS} characters")
    if not text.isprintable():
        raise ValueError("A clip's words cannot contain control characters")
    return text


def given_path(value):
    """The file a person typed, pasted or dragged into a terminal: without its quotes or escapes, ``~`` filled in."""
    text = str(value).strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    path = Path(text).expanduser()
    if not path.exists() and "\\" in text:
        path = Path(re.sub(r"\\(.)", r"\1", text)).expanduser()   # a dragged file's spaces come escaped
    return path


# One file ---------------------------------------------------------------------------------------------


def _own_copy(source, folder, limit):
    """Copy a regular file of at most ``limit`` bytes into ``folder``; what is checked is then what is used."""
    source = Path(source)
    try:
        descriptor = os.open(source, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        raise NotUsable("There is no such file") from None
    except OSError as error:
        raise NotUsable(f"The file cannot be read: {error.strerror or 'unknown error'}") from None
    copy = Path(folder) / "recording-as-given"
    kind = os.fstat(descriptor)
    if not stat.S_ISREG(kind.st_mode):
        os.close(descriptor)
        raise NotUsable("That is not a file")
    with os.fdopen(descriptor, "rb") as stream:
        if kind.st_size == 0:
            raise NotUsable("The file is empty")
        if kind.st_size > limit:
            raise NotUsable(f"The file is larger than {limit // (1024 * 1024)} MB; one clip is far smaller")
        with copy.open("xb") as target:
            shutil.copyfileobj(stream, target, 1 << 20)
    return copy


def _probe(path, ffprobe):
    import json
    from .assembly import ChapterAudioFailed, _run
    try:
        found = json.loads(_run([ffprobe, "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", _FORMATS,
                                 "-select_streams", "a:0", "-show_entries",
                                 "stream=codec_name,sample_rate,channels,bits_per_raw_sample,bits_per_sample,sample_fmt"
                                 ":format=duration", "-of", "json", str(path)], timeout=60))
    except (ChapterAudioFailed, UnicodeError, json.JSONDecodeError):
        found = {}
    streams = found.get("streams") or []
    if not streams or not streams[0].get("codec_name"):
        raise NotUsable(f"That is not an audio file this program can read; give {ACCEPTED}")
    return streams[0], found.get("format") or {}


def _original(stream):
    """What the given file was, as it is recorded: ``{"codec", "sample_rate", "channels", "bits"}``."""
    def number(key):
        try:
            return int(stream.get(key) or 0)
        except (TypeError, ValueError):
            return 0
    return {"codec": stream["codec_name"], "sample_rate": number("sample_rate"), "channels": number("channels"),
            "bits": number("bits_per_raw_sample") or number("bits_per_sample")}


def read_clip(path, folder, *, config, name="voice", number=1, limit=MAX_FILE_BYTES):
    """Keep a copy of the recording at ``path`` in ``folder`` as one clip; ``NotUsable`` says why it cannot be one.

    ``{"audio", "sha256", "seconds", "original", "metrics", "noise"}``: ``audio``
    is the clip's logical WAV, kept as FLAC (``stored_audio``).
    """
    from .assembly import ChapterAudioFailed, normalize_clip
    from .audio_naming import descriptive_audio_filename
    from .casting import UNUSABLE_REASONS
    from .common import file_hash
    from .quality import acoustic_check, validate_policy
    from .reference_levels import measure_file
    from .stored_audio import store
    render, policy = config["render"], validate_policy(config.get("quality"))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reading-", dir=folder) as temporary:
        source = _own_copy(path, temporary, limit)
        stream, container = _probe(source, render["ffprobe"])
        original = _original(stream)
        codec = original["codec"]
        if codec in _COMPANDED or not (codec in _LOSSLESS or codec.startswith("pcm_")):
            raise NotUsable(f"This is a lossy recording ({_CODEC_WORDS.get(codec, codec)}): part of the sound is gone, "
                            f"and every line would be spoken like that. Give {ACCEPTED}, saved so by the recorder "
                            "itself; converting this file does not bring the sound back")
        longest = policy["max_duration_seconds"]
        try:
            length = float(container.get("duration") or 0)
        except (TypeError, ValueError):
            length = 0.0
        too_long = f"A clip is at most {_seconds(longest)} long"
        if length > longest:
            raise NotUsable(f"{too_long}; this one is {_seconds(length)}")
        wav = Path(temporary) / descriptive_audio_filename(f"recorded-reference-clip-{number}-{uuid.uuid4().hex[:8]}",
                                                           name, suffix=".wav")
        try:
            normalize_clip(source, wav, sample_rate=SAMPLE_RATE, ffmpeg=render["ffmpeg"])
            metrics, reasons = acoustic_check(wav, policy)
        except (ChapterAudioFailed, ValueError, OSError, EOFError):
            raise NotUsable("The recording could not be read; it may be damaged or hold no sound") from None
        if "audio_too_long" in reasons:
            raise NotUsable(too_long)
        if UNUSABLE_REASONS.intersection(reasons):
            raise NotUsable("There is nothing to hear in this recording: check the microphone, and that it is not muted")
        checksum, kept = file_hash(wav), folder / wav.name
        noise = measure_file(wav)
        if store(wav, expected_sha256=checksum) is None:
            raise NotUsable("The recording could not be kept as FLAC")
        from .stored_audio import stored_path
        stored_path(wav).rename(stored_path(kept))
    return {"audio": str(kept), "sha256": checksum, "seconds": round(metrics["duration_seconds"], 2),
            "original": original, "metrics": metrics, "noise": noise}


# What a person may want to record again ------------------------------------------------------------------


def speech_level(clip):
    """How loud the speech is, in dBFS (the whole clip's level when its pauses cannot be told apart)."""
    return clip["noise"]["speech_dbfs"] if clip["noise"] else clip["metrics"]["rms_dbfs"]


def clip_warnings(clip, text):
    """What is wrong enough with one clip to say, in plain words; the person decides."""
    from .quality import QUALITY_DEFAULTS
    from .reference_levels import noisy
    metrics, seconds, rate = clip["metrics"], clip["seconds"], clip["original"]["sample_rate"]
    found = []
    if metrics["clipped_fraction"] >= CLIPPED_FRACTION:
        found.append("It is too loud in places and distorts there: move back from the microphone, or turn it down.")
    if speech_level(clip) < QUIET_DBFS:
        found.append("It is very quiet: move closer to the microphone, or turn it up.")
    if noisy(clip["noise"]):
        found.append(f"There is noise behind the voice (only {clip['noise']['noise_margin_db']:.0f} dB below it), and "
                     "every line would have it too: try a quieter room, away from fans and computers.")
    if metrics["longest_internal_silence_seconds"] > QUALITY_DEFAULTS["max_internal_silence_seconds"]:
        found.append(f"It has a pause of {_seconds(metrics['longest_internal_silence_seconds'])} in it.")
    if seconds < SHORT_SECONDS:
        found.append(f"It is only {_seconds(seconds)} long: ten to twenty seconds carry a voice better.")
    elif seconds > LONG_SECONDS:
        found.append(f"It is {_seconds(seconds)} long: ten to twenty seconds are enough.")
    if 0 < rate < LOW_RATE:
        found.append(f"It was recorded at {rate / 1000:g} kHz, so its highest sounds are missing. A Bluetooth headset "
                     "does that: use the device's own microphone, or a wired one.")
    if text and seconds:
        pace = len(text.split()) / seconds
        if not WORDS_PER_SECOND[0] <= pace <= WORDS_PER_SECOND[1]:
            found.append(f"It has {len(text.split())} words in {_seconds(seconds)}: check that it says exactly the words "
                         "given.")
    return found


def together_warnings(clips):
    """What is said about a voice's clips side by side; ``clips`` in order, ``None`` for one not recorded."""
    levels = [(number, speech_level(clip)) for number, clip in enumerate(clips, 1) if clip]
    if len(levels) < 2:
        return []
    (quiet, low), (loud, high) = min(levels, key=lambda item: item[1]), max(levels, key=lambda item: item[1])
    return ([f"Clip {loud} is {high - low:.0f} dB louder than clip {quiet}. Louder clips are turned down to the quietest "
             "one when the voice is saved; clips recorded alike sound more like one voice."]
            if high - low > LEVEL_GAP_DB else [])


def heard_words(clip, text, verifier):
    """``{"same", "heard"}``: what the recognizer hears in a clip, beside the words given. It changes neither."""
    from .quality import compare_words
    from .stored_audio import materialize
    transcribe = getattr(verifier, "transcribe_reference", None)
    if not callable(transcribe):
        transcribe = verifier.transcribe
    with materialize(clip["audio"]) as wav:
        result = transcribe(wav)
    heard = " ".join(str(result.get("text") if isinstance(result, dict) else result or "").split())
    return {"same": compare_words(text, heard)["wer"] == 0, "heard": heard}


# The voice ---------------------------------------------------------------------------------------------


def _levelled(clips, folder, name):
    """The clips at the quietest one's speech level, as every voice's are; one that needs it is a new file."""
    from .audio_naming import descriptive_audio_filename
    from .common import file_hash
    from .reference_levels import matched_gains, read_samples, scaled, write_wav
    gains = matched_gains([clip["noise"]["speech_dbfs"] for clip in clips]) if all(
        clip["noise"] for clip in clips) else [0.0] * len(clips)
    result = []
    for number, (clip, gain) in enumerate(zip(clips, gains), 1):
        if gain:
            wav = Path(folder) / descriptive_audio_filename(f"level-matched-recorded-clip-{number}", name, suffix=".wav")
            samples, rate = read_samples(clip["audio"])
            write_wav(wav, scaled(samples, gain), rate)
            clip = {**clip, "audio": str(wav), "sha256": file_hash(wav)}
        result.append((clip, gain))
    return result


def publish(library, clips, *, name, description, accent="", speech_traits=""):
    """Make a shared voice of a person's recordings; returns it loaded (``SharedVoices.publish``).

    ``clips``: ``[{**read_clip(...), "text"}]``, one to three, in order.
    """
    from ..speech_traits import validate_speech_traits
    from .shared_voices import check_description, check_name
    from .speech_traits import validate_accent
    name, description = check_name(name), check_description(description)
    accent, speech_traits = accent.strip(), speech_traits.strip()
    if accent:
        validate_accent(accent)
    if speech_traits:
        validate_speech_traits(speech_traits)
    if not 1 <= len(clips) <= CLIPS:
        raise ValueError(f"A voice has one to {CLIPS} clips")
    clips = [dict(clip, text=check_words(clip["text"])) for clip in clips]
    known = {}
    for number, clip in enumerate(clips, 1):
        if clip["sha256"] in known:
            raise ValueError(f"Clips {known[clip['sha256']]} and {number} are the same recording")
        known[clip["sha256"]] = number
    now = _now()
    with tempfile.TemporaryDirectory(prefix="recorded-voice-") as temporary:
        levelled = _levelled(clips, temporary, name)
        return library.publish(
            [{key: clip[key] for key in ("audio", "text", "sha256")} for clip, _gain in levelled],
            name=name, description=description, accent=accent, speech_traits=speech_traits, source=SOURCE,
            created_with=RECORDED_BY, creation={"designer": RECORDED_BY, "created_at": now, "description_applied": False},
            verification={
                "passed": True, "reasons": [], "purpose": "reference", "text_confirmation_method": METHOD,
                "ordinary_verification_passed": False,   # nobody but the person who gave them vouches for the words
                "clips": [{"original": clip["original"], "seconds": clip["seconds"], "metrics": clip["metrics"],
                           "noise": clip["noise"], "gain_db": gain, "warnings": clip_warnings(clip, clip["text"]),
                           **({"heard": clip["heard"]} if clip.get("heard") else {})} for clip, gain in levelled]})


# Voices being recorded ----------------------------------------------------------------------------------


class Recording:
    """One voice being recorded: its name, description, accent, and up to three clips' words and recordings.

    ``clips``: ``[{"text", "take"}]``, always three; ``take`` is ``read_clip``'s
    result with the words shown while it was recorded (``read``), or None. Every
    change is on disk when its method returns.
    """

    FORMAT = "audiobook-voice-recording"

    def __init__(self, folder, record):
        self.folder, self.record = Path(folder), record
        self._guard = threading.RLock()
        self.gone = False          # saved as a voice, or discarded
        self.listeners = []        # told when the recognizer's answer arrived, which no key press waits for

    id = property(lambda self: self.record["id"])
    name = property(lambda self: self.record["name"])
    clips = property(lambda self: self.record["clips"])

    @property
    def recorded(self):
        return [position for position, clip in enumerate(self.clips) if clip["take"]]

    @property
    def begun(self):
        """Whether closing it would lose something: a clip recorded, or a text of the person's own."""
        return bool(self.recorded) or tuple(clip["text"] for clip in self.clips) != SCRIPTS

    def _still_here(self):
        if self.gone:
            raise ValueError("This recording was saved or discarded meanwhile")

    def _save(self, **changes):
        self._still_here()
        self.record = {**self.record, **changes, "updated_at": _now()}
        self.folder.mkdir(parents=True, exist_ok=True)
        write_json(self.folder / "recording.json", self.record)

    def _change(self, position, **changes):
        if type(position) is not int or not 0 <= position < CLIPS:
            raise ValueError("There is no such clip")
        clips = [dict(clip) for clip in self.clips]
        before = clips[position]["take"]
        clips[position].update(changes)
        self._save(clips=clips)
        after = clips[position]["take"]
        if before and (after is None or after["file"] != before["file"]):
            from .stored_audio import remove_audio
            remove_audio(self.folder / before["file"])

    def rename(self, name):
        from .shared_voices import check_name
        with self._guard:
            self._save(name=check_name(name))

    def set_text(self, position, text):
        with self._guard:
            text = check_words(text)
            take = self.clips[position]["take"]
            if take and take.get("heard"):
                take = {key: value for key, value in take.items() if key != "heard"}  # it was compared with other words
            self._change(position, text=text, take=take)

    def put(self, position, path, *, config, limit=MAX_FILE_BYTES):
        """Take the file at ``path`` as clip ``position``'s recording, in place of the one it had."""
        with self._guard:
            self._still_here()
            text = self.clips[position]["text"]
            clip = read_clip(path, self.folder, config=config, name=self.name, number=position + 1, limit=limit)
            taken = {key: value for key, value in clip.items() if key != "audio"}
            self._change(position, take={**taken, "file": Path(clip["audio"]).name, "read": text})

    def clear(self, position):
        with self._guard:
            self._change(position, take=None)

    def audio(self, position):
        """Clip ``position``'s own file, to listen to."""
        take = self.clips[position]["take"]
        if not take:
            raise ValueError("This clip is not recorded yet")
        return self.folder / take["file"]

    def set_heard(self, position, sha256, heard):
        """Keep what the recognizer heard, when the clip is still the one it listened to."""
        with self._guard:
            take = self.clips[position]["take"]
            if take and take["sha256"] == sha256 and not self.gone:
                self._change(position, take={**take, "heard": heard})
        for listener in list(self.listeners):
            listener()

    def takes(self):
        """The clips recorded, in order, as ``publish`` takes them."""
        return [{**self.clips[position]["take"], "audio": str(self.audio(position)), "text": self.clips[position]["text"]}
                for position in self.recorded]

    def warnings(self, position):
        clip = self.clips[position]
        take = clip["take"]
        if not take:
            return []
        changed = (["Its words were changed after it was recorded: record it again unless it says exactly these."]
                   if take["read"] != clip["text"] else [])
        return changed + clip_warnings(take, clip["text"])

    def discard(self):
        with self._guard:
            self.gone = True
            shutil.rmtree(self.folder, ignore_errors=True)

    def publish(self, library):
        """Make it a shared voice, and only then forget it here; returns the voice."""
        with self._guard:
            self._still_here()
            if not self.recorded:
                raise ValueError("Record at least one clip first")
            voice = publish(library, self.takes(), name=self.name, description=self.record["description"],
                            accent=self.record["accent"])
            self.discard()
        return voice


class Recordings:
    """The voices being recorded in one folder. One program at a time uses it (``shared_casting.Workspace``)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._open = {}
        self._guard = threading.Lock()

    def new(self, *, name, description, accent=""):
        from .shared_voices import check_description, check_name
        recording_id = uuid.uuid4().hex
        recording = Recording(self.folder / recording_id, {
            "format": Recording.FORMAT, "version": 1, "id": recording_id, "name": check_name(name),
            "description": check_description(description), "accent": accent.strip(),
            "clips": [{"text": text, "take": None} for text in SCRIPTS]})
        with self._guard:      # on disk from its first change on: one left untouched leaves nothing behind
            self._open[recording_id] = recording
        return recording

    def kept(self):
        """The recordings begun that are not a voice yet, newest first."""
        found = []
        for path in sorted(self.folder.glob("*/recording.json")):
            recording = self.get(path.parent.name)
            if recording is not None and recording.begun:
                found.append(recording)
        return sorted(found, key=lambda recording: recording.record["updated_at"], reverse=True)

    def get(self, recording_id):
        """One recording, the same object for everybody; None when it is gone or cannot be read."""
        with self._guard:
            folder = self.folder / recording_id
            known = self._open.get(recording_id)
            if known is not None:
                return None if known.gone else known
            try:
                record = read_json(folder / "recording.json")
                usable = (record["format"] == Recording.FORMAT and record["version"] == 1 and record["id"] == recording_id
                          and len(record["clips"]) == CLIPS)
            except (OSError, ValueError, KeyError, TypeError):
                return None
            if not usable:
                return None
            from .stored_audio import audio_exists
            for clip in record["clips"]:
                if clip["take"] and not audio_exists(folder / clip["take"]["file"]):
                    clip["take"] = None
            recording = self._open[recording_id] = Recording(folder, record)
            return recording


# ``audiobook-render add-shared-voice`` ------------------------------------------------------------------


def original_words(clip):
    """What a clip was recorded as: ``"18 seconds, 48 kHz, 24-bit FLAC"``."""
    original = clip["original"]
    codec = original["codec"]
    kind = "uncompressed" if codec.startswith("pcm_") else {"flac": "FLAC", "alac": "Apple Lossless", "tta": "TTA",
                                                            "ape": "Monkey's Audio"}.get(codec, codec)
    bits = f"{original['bits']}-bit " if original["bits"] else ""
    return f"{_seconds(clip['seconds'])}, {original['sample_rate'] / 1000:g} kHz, {bits}{kind}"


def _given_words(value):
    """``--clip``'s words: as typed, or read from the text file after an ``@``."""
    if not value.startswith("@"):
        return check_words(value)
    path = given_path(value[1:])
    try:
        return check_words(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as error:
        raise ValueError(f"The words in {path} cannot be read: {error}") from None


def add_arguments(command):
    command.add_argument("--name", required=True, help="What people see when they choose a voice, e.g. \"Old innkeeper\"")
    command.add_argument("--description", required=True, help="How the voice sounds, for people choosing one")
    command.add_argument("--accent", default="", help="Short accent cue a book says before every line in this voice")
    command.add_argument("--speech-traits", default="", help="How it speaks whatever the mood")
    command.add_argument("--clip", nargs=2, action="append", required=True, metavar=("FILE", "WORDS"),
                         help=f"One recording ({ACCEPTED}; never a lossy file such as MP3) and exactly the words read in "
                              f"it, or @TEXTFILE holding them; give it up to {CLIPS} times. The file is only read")
    command.add_argument("--check-words", action="store_true",
                         help="Also have the recognizer listen and say where it hears other words (loads its model); the "
                              "words given are kept either way")
    command.add_argument("--yes", action="store_true", help="Save it although something about the recordings was said")


def command(args, config):
    """Make a shared voice of the recordings named; the exit code (2: nothing saved)."""
    import sys
    from .shared_casting import workspace_config
    from .shared_voices import check_name, clips_words, library_for
    if len(args.clip) > CLIPS:
        raise ValueError(f"A voice has one to {CLIPS} clips")
    library = library_for(workspace_config(config))
    name = check_name(args.name)
    library.require_free(name)
    scripts, clips, said = [_given_words(words) for _, words in args.clip], [], []
    with tempfile.TemporaryDirectory(prefix="recorded-voice-") as temporary:
        for number, ((file, _), text) in enumerate(zip(args.clip, scripts), 1):
            try:
                clip = {**read_clip(given_path(file), temporary, config=config, name=name, number=number), "text": text}
            except NotUsable as error:
                raise ValueError(f"Clip {number} ({file}): {error}") from None
            clips.append(clip)
            print(f"Clip {number}: {original_words(clip)}")
            said += [f"Clip {number}: {warning}" for warning in clip_warnings(clip, text)]
        said += together_warnings(clips)
        if args.check_words:
            from .verification import create_verifier
            verifier = create_verifier(config["verification"], config.get("jev"), config.get("provider"))
            try:
                for number, clip in enumerate(clips, 1):
                    clip["heard"] = heard_words(clip, clip["text"], verifier)
                    if not clip["heard"]["same"]:
                        said.append(f"Clip {number}: the recognizer heard other words: {clip['heard']['heard']}")
            finally:
                close = getattr(verifier, "close", None)
                if callable(close):
                    close()
        for words in said:
            print(words)
        if said and not args.yes:
            if not sys.stdin.isatty():
                raise ValueError("Nothing was saved. Add --yes to save it like this")
            if input("Save it like this? [y/N] ").strip().casefold() not in ("y", "yes"):
                print("Nothing was saved.")
                return 2
        voice = publish(library, clips, name=name, description=args.description, accent=args.accent,
                        speech_traits=args.speech_traits)
    print(f"“{voice['name']}” is a shared voice now, with {clips_words(len(clips))}: any book can import it "
          f"({library.directory / voice['id']})")
    return 0
