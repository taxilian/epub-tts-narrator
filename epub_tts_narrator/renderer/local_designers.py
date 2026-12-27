"""Speech models that run on this Mac beside Drama 3: four voice designers, and ZONOS3-Mini for changed voices.

Each makes a character's voice from its description, as Gemini and ElevenLabs
do, and Drama 3 clones the result. They share one path: a ``Spec`` here says
where a model's files are, what it needs and how to install it, and a runner in
``local_designer_models`` loads it and speaks. Casting, the config and every
front end know only the names in ``SPECS``: Qwen3-TTS, FireRedTTS3,
MOSS-VoiceGenerator and ZONOS3-Small. ZONOS3-Mini (``CHANGERS``) designs
nothing, so it is never offered as a designer: it says another voice's clips
again, changed (``change``, for ``zonos_voice``), in the same kind of process.

A model runs in a process of its own (``local_designer_worker``), for two
reasons. Its Python packages may differ from the renderer's (``python``), and
its memory is certainly given back when the process ends, which matters because
only one large speech model may be loaded on the machine (``speech_memory``):
the process is started under that rule's exclusive lock, holds the lock until
it ends, and is ended as soon as one voice's clips are made.

``serve`` installs what is missing by itself, in the background (``model_downloads``,
``model_install``), except a model whose section says ``enabled = false``: that
one is turned off, neither installed nor used.

A model that is not installed, or cannot be loaded because another one is, stops
the generation with ``DesignerUnavailable``, which says what to do. No other
designer is ever used in its place.
"""

from __future__ import annotations

import contextlib
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time

from .engines import EngineError, _seed

ADAPTER_VERSION = 1
LOAD_SECONDS, REQUEST_SECONDS = 900, 900
MAX_DESCRIPTION, MAX_TEXT = 4000, 1000
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Part:
    """One download: a model repository, or a program's source, kept in its own folder."""
    setting: str       # its key in the designer's TOML section
    repo: str
    revision: str
    default: str       # its folder, relative to the TOML
    files: tuple       # what must be there; weights with an index must have every shard
    size: str
    include: tuple = ()   # download only these (empty: the whole repository)
    source: bool = False  # a git repository of code rather than a Hugging Face model
    remote: str = ""      # the repository's folder its files are taken from, which ours leaves out
    checksums: dict = field(default_factory=dict)  # only these files are downloaded, with these SHA-256


@dataclass(frozen=True)
class Spec:
    name: str
    label: str
    parts: tuple
    needs_gb: float    # memory asked for before it starts: what it was measured using at most, and a little more
    modules: tuple     # files its Python environment must have, under site-packages
    python: str | None = None         # its environment, relative to the TOML; None: this program's own
    requirements: str | None = None   # what is installed into that environment
    options: dict = field(default_factory=dict)  # further TOML settings, and their defaults
    runner: str = ""
    setup: str | None = None          # a script of ours that installs all of it into the checkpoint's parent folder

    @property
    def engine(self):
        return f"{self.name}_voice_design"

    @property
    def settings(self):
        return {"enabled": True, "python": self.python, **{part.setting: part.default for part in self.parts}, **self.options}


SPECS = {spec.name: spec for spec in (
    Spec("qwen3", "Qwen3-TTS", (
        Part("checkpoint", "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
             "7d3824abff87e49756bb0f83fb5411de75d160c4", "models/qwen3-voice-design",
             ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json", "model.safetensors",
              "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"), "4.5 GB"),),
         needs_gb=11, modules=("mlx_audio/tts/models/qwen3_tts/qwen3_tts.py", "soundfile.py"),
         options={"language": "English", "temperature": 0.7, "max_tokens": 2048},
         runner="epub_tts_narrator.renderer.local_designer_models:Qwen3"),
    Spec("fireredtts3", "FireRedTTS3", (
        Part("checkpoint", "FireRedTeam/FireRedTTS3", "dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610",
             "models/fireredtts3-instruct",
             ("fireredtts3_instruct/config.json", "fireredtts3_instruct/model.safetensors", "redae/config.json",
              "redae/model.safetensors", "text_tokenizer/tokenizer.json", "text_tokenizer/tokenizer_config.json"),
             "12.3 GB", include=("fireredtts3_instruct/*", "redae/*", "text_tokenizer/*")),
        Part("source", "https://github.com/FireRedTeam/FireRedTTS3", "7a1f3a7282ff184cc1c7f070556baaf5f08b5216",
             "models/fireredtts3-source", ("fireredtts3/llm/fireredtts3_instruct.py", "fireredtts3/redae/redae.py"),
             "2 MB", source=True)),
         needs_gb=16, modules=("torch/__init__.py", "torchaudio/__init__.py", "transformers/__init__.py",
                               "einops/__init__.py", "soundfile.py"),
         python=".venv-voice-fireredtts3/bin/python", requirements="voice-designers-fireredtts3.requirements.txt",
         runner="epub_tts_narrator.renderer.local_designer_models:FireRedTTS3"),
    Spec("moss", "MOSS-VoiceGenerator", (
        Part("checkpoint", "OpenMOSS-Team/MOSS-VoiceGenerator", "702ec467e43d4eb8c1ab48acc1de2f4c6455305c",
             "models/moss-voice-generator", ("config.json", "tokenizer.json", "model.safetensors"), "4.3 GB"),
        Part("audio_tokenizer", "OpenMOSS-Team/MOSS-Audio-Tokenizer", "3cd226ba2947efa357ef453bcad111b6eafba782",
             "models/moss-audio-tokenizer", ("config.json", "model.safetensors.index.json"), "7.1 GB")),
         needs_gb=14, modules=("mlx_audio/tts/models/moss_tts_delay/__init__.py", "soundfile.py"),
         python=".venv-voice-designers/bin/python", requirements="voice-designers-mlx.requirements.txt",
         runner="epub_tts_narrator.renderer.local_designer_models:Moss"),
    Spec("zonos3", "ZONOS3-Small", (
        Part("checkpoint", "mlx-community/ZONOS3-Small-nvfp4", "e6c2dd6044cc5b5419e3d71c2edeb87c72d4ed96",
             "models/zonos3-small-nvfp4", ("config.json", "tokenizer.json", "model.safetensors.index.json",
                                           "codec/config.json", "codec/model.safetensors"), "40.4 GB"),),
         needs_gb=46, modules=("mlx_audio/tts/models/zonos3_small/model.py", "soundfile.py"),
         options={"temperature": 0.75},
         python=".venv-voice-designers/bin/python", requirements="voice-designers-mlx.requirements.txt",
         runner="epub_tts_narrator.renderer.local_designer_models:Zonos3"),
)}

#: Models that only change a voice there is already: no designer, so in no list of designers.
CHANGERS = {spec.name: spec for spec in (
    Spec("zonos3_mini", "ZONOS3-Mini", (
        Part("checkpoint", "Zyphra/ZONOS3-Mini", "8843977b1f3340c2bd8d7082692809ad5189e33c", "models/zonos3-mini/models",
             ("backbone-ptq.gguf", "zac-keep2.gguf", "spk-encoder.gguf", "steer.gguf"), "2.4 GB", remote="gguf",
             checksums={
                 "backbone-ptq.gguf": "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
                 "zac-keep2.gguf": "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd",
                 "spk-encoder.gguf": "9539f340b70be246005403b9c254732e180e85e0b3c57fb1973f0d6bc6c59bdc",
                 "steer.gguf": "6e8e3f86e89a09801ce083b9286f43263ec696acfaff72e25aca537aa9efa90c"}),),
         needs_gb=5, modules=("__editable__.zonos3_mlx-0.1.0.pth", "soundfile.py"),
         python="models/zonos3-mini/env/bin/python", setup="scripts/setup_zonos3_mini.py",
         runner="epub_tts_narrator.renderer.local_designer_models:Zonos3Mini"),
)}


def spec_of(name):
    return SPECS.get(name) or CHANGERS[name]


def settings_of(name, config):
    """One model's settings from the whole configuration, its defaults filled in."""
    return {**spec_of(name).settings, **config.get(name, {})}


def is_local(kind):
    return kind in SPECS


def path_settings(name):
    """The settings of one designer's TOML section that are paths."""
    return ("python", *(part.setting for part in spec_of(name).parts))


def resolve_paths(name, settings, base):
    """``settings`` with its paths made absolute, from the TOML's folder.

    ``python`` keeps its links: a virtual environment's interpreter is a link to the
    system's, and following it would leave the environment.
    """
    result = dict(settings)
    for key in path_settings(name):
        value = result.get(key)
        if value is None and key == "python":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}.{key} must be a nonempty path")
        path = Path(base) / Path(value).expanduser()
        result[key] = os.path.abspath(path) if key == "python" else str(path.resolve())
    return result


def check_settings(name, settings):
    """Validate the settings that are not paths."""
    if type(settings.get("enabled", True)) is not bool:
        raise ValueError(f"{name}.enabled must be true or false")
    for key, default in spec_of(name).options.items():
        value = settings.get(key, default)
        if isinstance(default, str):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name}.{key} must be nonempty text")
        elif key == "temperature":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 2:
                raise ValueError(f"{name}.temperature must be positive and at most 2")
        elif key == "max_tokens" and (type(value) is not int or not 128 <= value <= 4096):
            raise ValueError(f"{name}.max_tokens must be an integer from 128 through 4096")


# What is installed -----------------------------------------------------------


def _python(settings):
    return Path(settings.get("python") or sys.executable)


def _site_packages(python):
    return sorted((Path(python).parent.parent / "lib").glob("python3*/site-packages"))


def _present(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def unfinished(target):
    """The mark beside a folder or environment that ``model_install`` has begun and not finished."""
    target = Path(target)
    return target.with_name(f".{target.name.lstrip('.')}.unfinished")


def estimated_gb(spec):
    """How much of ``spec`` there is to download, in GB, from its parts' sizes."""
    return sum(float(number) / (1 if unit == "GB" else 1000)
               for number, unit in (part.size.split() for part in spec.parts))


def _environment(settings):
    return _python(settings).parent.parent


def _environment_ready(spec, settings, *, whole=False):
    """Whether its Python environment has what it needs. ``whole``: although it is still marked as unfinished."""
    python = _python(settings)
    return ((whole or not unfinished(_environment(settings)).exists()) and _present(python)
            and any(all(_present(site / module) for module in spec.modules) for site in _site_packages(python)))


def _missing_files(part, folder):
    """The files of ``part`` that are not in ``folder`` yet (an index's shards included)."""
    folder = Path(folder)
    if unfinished(folder).exists():
        return list(part.files)
    missing = [name for name in part.files if not _present(folder / name)]
    for name in part.files:
        if name.endswith(".index.json") and name not in missing:
            try:
                shards = set(json.loads((folder / name).read_text(encoding="utf-8"))["weight_map"].values())
            except (OSError, ValueError, KeyError, AttributeError):
                missing.append(name)
                continue
            missing += [shard for shard in sorted(shards) if not _present((folder / name).parent / shard)]
    return missing


def missing(name, settings):
    """What this designer still needs, as ``[(words, [command, ...])]``; empty once it can be used."""
    spec, found = spec_of(name), []
    python, environment = _python(settings), _environment(settings)
    ready = _environment_ready(spec, settings)
    if spec.setup is not None:
        part, = spec.parts
        if ready and not _missing_files(part, settings[part.setting]):
            return []
        return [(f"its files and its own Python environment (about {part.size})", [
            f"{shlex.quote(sys.executable)} {shlex.quote(str(ROOT / spec.setup))} "
            + shlex.quote(str(Path(settings[part.setting]).parent))])]
    if not ready:
        if spec.requirements is None:
            found.append(("its Python packages", [
                f"uv pip install --python {shlex.quote(str(python))} -r "
                + shlex.quote(str(ROOT / "renderer.requirements.txt"))]))
        else:
            commands = [] if _present(python) else [f"uv venv --python 3.12 {shlex.quote(str(environment))}"]
            commands.append(f"uv pip install --python {shlex.quote(str(python))} -r "
                            + shlex.quote(str(ROOT / spec.requirements)))
            found.append(("its own Python environment", commands))
    for part in spec.parts:
        folder = settings[part.setting]
        if not _missing_files(part, folder):
            continue
        target = shlex.quote(str(folder))
        if part.source:
            found.append((f"its program ({part.size})", [f"git clone {part.repo} {target}",
                                                         f"git -C {target} checkout {part.revision}"]))
        else:
            hf = Path(sys.executable).parent / "hf"
            include = "".join(f" --include {shlex.quote(pattern)}" for pattern in part.include)
            found.append((f"{part.repo} ({part.size})", [
                f"{shlex.quote(str(hf))} download {part.repo} --revision {part.revision}{include} --local-dir {target}"]))
    return found


class NotUsable(str):
    """Why a model cannot be used, in full; ``short`` is a few words of it for a list."""

    def __new__(cls, short, words):
        self = super().__new__(cls, words)
        self.short = short
        return self


def not_installed(name, settings):
    """Why this model cannot be used on this Mac (``NotUsable``), or ``None`` when it can.

    Turned off, being downloaded by the speech server, or not installed, then with the commands that install it.
    """
    label = spec_of(name).label
    if settings.get("enabled") is False:
        return NotUsable(
            "turned off in the configuration",
            f"{label} is turned off in the configuration ([{name}] enabled = false), so it is neither downloaded nor "
            "used. Remove that line, then restart the speech server and this program, to use it")
    needs = missing(name, settings)
    if not needs:
        return None
    from .model_downloads import progress_of
    now = progress_of(name, settings)
    if now is not None and now["state"] != "failed":
        return NotUsable(now["words"], f"{label} is not ready yet: {now['words']}. The speech server on this Mac "
                                       "installs it in the background; choose it again once that is done")
    commands = [command for _words, commands in needs for command in commands]
    return NotUsable(
        "not installed" if now is None else now["words"],
        f"{label} is not installed on this Mac: it still needs " + ", ".join(words for words, _commands in needs) + ". "
        + (f"Its last download stopped: {now['error']}. " if now is not None else "")
        + "The speech server downloads it in the background when it next starts. To install it yourself instead, run "
          "these in a terminal:\n" + "\n".join(commands))


# The designer ----------------------------------------------------------------


def _unavailable(message):
    from .workflow import DesignerUnavailable
    return DesignerUnavailable(message)


def _check_words(value, label, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise EngineError(f"{label} must contain 1 through {limit} characters")
    if any(ord(char) < 32 and char not in "\n\r\t" for char in value):
        raise EngineError(f"{label} contains control characters")
    if any(marker in value for marker in ("<|", "|>")):
        raise EngineError(f"{label} contains model control syntax")


class LocalDesigner:
    """One local model as a voice designer: the contract Gemini's and ElevenLabs' designers have.

    ``create_voice`` designs a voice speaking the first script; ``speak_clip``
    has that same voice, from the first clip's recording, speak another one. The
    ``CHANGERS`` have ``change`` instead.
    """

    capabilities = {"voice_design": True}

    def __init__(self, name, settings, *, program=None, notify=None, settle=0):
        self._settle = settle     # seconds a model unloaded just now may take to give its memory back
        self.spec = spec_of(name)
        unknown = set(settings) - set(self.spec.settings)
        if unknown:
            raise EngineError(f"Unknown {self.spec.label} settings")
        self.settings = {**self.spec.settings, **settings}
        check_settings(name, self.settings)
        self._program = program   # the whole configuration, to see whether Drama 3's local server is loaded
        self._notify = notify
        self._process = None
        self._replies = None
        self._errors = []
        self._identity = None

    @property
    def identity(self):
        """What made a voice: the model's files, its program and its settings, never where they are."""
        if self._identity is None:
            files, revisions = {}, {}
            for part in self.spec.parts:
                folder = Path(self.settings[part.setting])
                if part.source:
                    files[part.setting] = _source_digest(folder)
                else:
                    files[part.setting], revisions[part.setting] = _model_files(folder)
            self._identity = {
                "engine": self.spec.engine, "adapter_version": ADAPTER_VERSION, "model": self.spec.parts[0].repo,
                "model_revisions": revisions, "model_files": files, "packages": _packages(_python(self.settings)),
                **{key: self.settings[key] for key in self.spec.options},
                "output_encoding": "wav-float32-mono",
            }
        return deepcopy(self._identity)

    def check(self):
        """Refuse before anything is changed: not installed, or another speech model is loaded."""
        words = not_installed(self.spec.name, self.settings)
        if words:
            raise _unavailable(words)
        if self._process is None:
            self._hold().release()

    def _hold(self):
        from .speech_memory import ModelInUse, hold_for_designer
        try:
            return hold_for_designer(self.spec.label, needs_gb=self.spec.needs_gb, config=self._program,
                                     settle=self._settle)
        except ModelInUse as exc:
            raise _unavailable(str(exc)) from None

    def create_voice(self, description, text, output_path, *, seed):
        _check_words(description, "Voice description", MAX_DESCRIPTION)
        return self._speak({"op": "design"}, description, text, output_path, seed,
                           "prompt_conditioned_voice_design")

    def speak_clip(self, description, text, output_path, *, seed, first):
        """Another reference clip: the voice of ``first`` (its recording ``audio`` and script ``text``) speaking ``text``."""
        if not isinstance(first, dict) or not first.get("audio") or not first.get("text"):
            raise EngineError("The first reference clip's recording is needed for this voice's other clips")
        from .stored_audio import materialize
        with materialize(first["audio"]) as recording:
            return self._speak({"op": "continue", "first_audio": str(Path(recording).resolve()),
                                "first_text": first["text"]},
                               description, text, output_path, seed, "prompt_conditioned_voice_continuation")

    def change(self, tuning, clips, text, output_path, *, seed):
        """The voice of the recordings ``clips``, changed as ``tuning`` says (``zonos_voice``), saying ``text``."""
        from .stored_audio import materialize
        from .zonos_voice import request_for, words
        with contextlib.ExitStack() as files:
            recordings = [str(Path(files.enter_context(materialize(clip))).resolve()) for clip in clips]
            return self._speak({"op": "change", "recordings": recordings, "request": request_for(text, tuning, seed)},
                               words(tuning), text, output_path, seed, "changed_voice")

    def _speak(self, request, description, text, output_path, seed, method):
        _check_words(text, "Sample text", MAX_TEXT)
        _seed(seed)
        output_path = Path(output_path)
        if output_path.exists():
            raise EngineError(f"Audio output already exists: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            reply = self._ask({**request, "description": description, "text": text, "seed": seed,
                               "output": str(output_path.resolve())}, REQUEST_SECONDS)
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
        rate, count = reply.get("sample_rate"), reply.get("sample_count")
        if type(rate) is not int or rate <= 0 or type(count) is not int or count < math.ceil(rate * 0.1):
            output_path.unlink(missing_ok=True)
            raise EngineError(f"{self.spec.label} returned empty or malformed audio")
        return {"creation_method": method, "description_applied": True, "requested_description": description,
                "designer": self.identity, "reference_text": text, "sample_rate": rate, "sample_count": count,
                "duration_seconds": count / rate, "seed": seed,
                "generation_seconds": reply.get("seconds"), "peak_memory_gb": reply.get("peak_memory_gb")}

    # The model's process ------------------------------------------------------

    def load(self):
        """Start the model's process, unless it runs."""
        if self._process is not None and self._process.poll() is not None:
            self._kill()
        if self._process is None:
            self._start()

    def _start(self):
        words = not_installed(self.spec.name, self.settings)
        if words:
            raise _unavailable(words)
        hold = self._hold()
        if self._notify is not None:
            self._notify(f"Loading {self.spec.label} on this Mac.")
        try:
            environment = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
                           "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
            # Its own session: Ctrl-C in the terminal is this program's to handle, which then ends the model.
            self._process = subprocess.Popen(
                [str(_python(self.settings)), "-m", "epub_tts_narrator.renderer.local_designer_worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(ROOT),
                env=environment, pass_fds=(hold.fileno(),), start_new_session=True, text=True, encoding="utf-8")
        except OSError as exc:
            raise EngineError(f"Could not start {self.spec.label}: {exc}") from exc
        finally:
            hold.release()  # the process has the lock now, until it ends; not started, nobody has
        process, replies, errors = self._process, queue.Queue(), []
        self._replies, self._errors = replies, errors

        def read():
            with process.stdout:
                for line in process.stdout:
                    replies.put(line)
            replies.put(None)

        def listen():
            # Kept in memory only: a library's messages may hold the text being spoken, which no log may.
            with process.stderr:
                for line in process.stderr:
                    errors.append(line)
                    del errors[:-40]
        for target in (read, listen):
            threading.Thread(target=target, daemon=True, name=f"{self.spec.name}-voice-designer").start()
        self._send({"runner": self.spec.runner, "settings": {**self.settings, "python": None}})
        self._reply(LOAD_SECONDS, "load")

    def _send(self, message):
        try:
            self._process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            pass  # it has ended: reading its answer says how

    def _reply(self, seconds, doing):
        from .interrupts import stop_if_requested
        deadline = time.monotonic() + seconds
        try:
            while True:
                stop_if_requested()
                try:
                    line = self._replies.get(timeout=0.25)
                    break
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        raise EngineError(f"{self.spec.label} did not {doing} within {seconds // 60} minutes")
            if line is None:
                raise EngineError(self._ended(doing))
            reply = json.loads(line)
        except ValueError as exc:
            self._kill()
            raise EngineError(f"{self.spec.label} gave an unreadable answer") from exc
        except BaseException:
            self._kill()  # stopped, silent or gone: nothing of it may stay in memory
            raise
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            error = reply.get("error") if isinstance(reply, dict) else None
            if doing == "load":
                self._kill()
            raise EngineError(f"{self.spec.label} could not {doing}: {error or 'unknown error'}")
        return reply

    def _ended(self, doing):
        try:
            code = self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            code = None
        if code is not None and -code == signal.SIGKILL:
            return f"{self.spec.label} was ended by the system while it was to {doing}, usually for lack of memory"
        last = next((line.strip() for line in reversed(self._errors) if line.strip()), "")
        return f"{self.spec.label} ended before it could {doing}" + (f": {last[:400]}" if last else "")

    def _ask(self, request, seconds):
        self.load()
        self._send(request)
        return self._reply(seconds, "make the recording")

    def release_model(self):
        """End the model's process and wait until its memory is free; the next voice starts it again."""
        process = self._process
        if process is None:
            return
        try:
            process.stdin.close()  # its request loop ends
            process.wait(timeout=20)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        self._kill()

    close = release_model

    def _kill(self):
        process, self._process, self._replies = self._process, None, None
        if process is None:
            return
        if process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        try:
            process.stdin.close()
        except (OSError, ValueError):
            pass


def _model_files(folder):
    """``({file: checksum}, revision)`` of a downloaded model, from Hugging Face's own download records.

    40 GB are not read again for every voice: the record beside each download has its
    published checksum. A file without one is told by its size.
    """
    folder, files, revisions = Path(folder), {}, set()
    if not folder.is_dir():
        return files, None
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if name.startswith(".") or path.suffix not in {".safetensors", ".json", ".txt", ".gguf"} or not path.is_file():
            continue
        try:
            commit, etag = (folder / ".cache/huggingface/download" / f"{name}.metadata").read_text(
                encoding="utf-8").splitlines()[:2]
            revisions.add(commit)
        except (OSError, ValueError):
            etag = None
        files[name] = f"{path.stat().st_size}" + (f":{etag}" if etag else "")
    return files, revisions.pop() if len(revisions) == 1 else None


def _source_digest(folder):
    folder = Path(folder)
    total = hashlib.sha256()
    for path in sorted(folder.rglob("*.py")):
        total.update(path.relative_to(folder).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return total.hexdigest()


def _packages(python):
    versions = {}
    for site in _site_packages(python):
        for name in ("mlx_audio", "mlx", "torch", "transformers", "zonos3_mlx"):
            for found in site.glob(f"{name}-*.dist-info"):
                versions[name.replace("_", "-")] = found.name[len(name) + 1:-len(".dist-info")]
    return versions
