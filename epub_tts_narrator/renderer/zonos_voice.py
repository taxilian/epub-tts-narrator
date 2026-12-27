"""Changed voices made with ZONOS3: Mini's controls or Small's instruction, and the process that says the clips.

A changed voice (``derived_from``: the same person older, hoarse, a creature's
growl) can be cloned by Drama 3 from its main voice's recording with the change
as a direction. Two open models by Zyphra (Apache 2.0) can instead say each of
the main voice's clips again, same words, changed; the clips they make become
the changed voice's recording, and Drama 3 still renders the book.

* **ZONOS3-Mini** has dials (``CONTROLS``): age, pitch, huskiness and so on.
  Ranges, tested ranges and measured effects are Zyphra's own (the steering
  bundle's ``ui`` block). It keeps the voice but not the recording's delivery.
* **ZONOS3-Small** has none: it hears one recording of the voice and follows a
  written instruction.

A tuning is ``{"engine": "zonos3_mini" | "zonos3_small", "values": {...}}``
holding only what a person chose; it is saved with the voice's draft and with
every take made from it. ``TuningDraft`` is the dials' editor state,
Textual-free. ``ZONOS3_MINI.md`` holds the facts and what was heard.

Each model has its own Python environment, so nothing of it enters the
renderer's. ``Maker`` starts one process for one voice, whose memory is free
again when it ends; ``free_the_mac`` runs first, because two speech models at
once have crashed this machine.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .engines import EngineError

MINI, SMALL = "zonos3_mini", "zonos3_small"
MODELS = {MINI: "Zyphra/ZONOS3-Mini", SMALL: "mlx-community/ZONOS3-Small-nvfp4"}
NAMES = {MINI: "ZONOS3-Mini", SMALL: "ZONOS3-Small"}
VERSION = 1  # part of every request: raise it when the same tuning would make other audio
MODEL_FILES = ("backbone-ptq.gguf", "zac-keep2.gguf", "spk-encoder.gguf", "steer.gguf")
TIMEOUT_SECONDS = 900  # loading a model, or saying one clip
MAX_INSTRUCTION = 1000
SETUP = "python scripts/setup_zonos3_mini.py"


@dataclass(frozen=True)
class Control:
    """One dial. ``below``/``above``: the steering directions a value under/over 0 turns up, with their weights."""
    id: str
    group: str
    label: str
    words: tuple           # what a value below and above 0 is called; one-sided dials have ("", word)
    low: float
    high: float
    step: float
    tested: tuple          # the range Zyphra found safe; beyond it the voice may break up or become another's
    below: dict = field(default_factory=dict)
    above: dict = field(default_factory=dict)
    help: str = ""


def _one(control_id, group, label, word, high, tested, direction, help, step=0.5):
    return Control(control_id, group, label, ("", word), 0, high, step, (0, tested), {}, {direction: 1}, help)


def _two(control_id, group, label, words, low, high, tested, direction, help, step=0.5):
    return Control(control_id, group, label, words, low, high, step, tested, {direction: 1}, {direction: 1}, help)


CONTROLS = (
    _two("age", "Who", "Age", ("younger", "older"), -3, 3, (-2, 2), "identity.age",
         "2 moves the apparent age by 10 to 30 years. At 3 younger a man's voice starts to sound like a woman's."),
    _two("gender", "Who", "Gender", ("more masculine", "more feminine"), -3, 3, (-2, 2), "identity.gender",
         "2 is enough to turn a man's voice into a woman's or the reverse; small steps only lean that way."),
    _two("pitch", "Who", "Pitch", ("lower", "higher"), -3, 3, (-2, 2), "pitch.pitch",
         "2 is about 20 Hz lower or 40 Hz higher, still the same kind of voice."),
    _two("intonation", "Who", "Intonation", ("more monotone", "more varied"), -3, 3, (-2, 2), "pitch.pitch_range",
         "How far the melody of the speech moves, at the same average pitch."),
    _one("deep", "Texture", "Deep", "deeper", 6, 4, "texture.deep", "Deeper and a little huskier, about 17 Hz lower at 4."),
    _one("husky", "Texture", "Husky", "huskier", 6, 4, "texture.husky", "Breathy roughness; keeps the person recognisable."),
    _one("raspy", "Texture", "Raspy", "raspier", 6, 4, "texture.raspy",
         "Hoarse, gravelly. Of the textures it changes the voice the most."),
    _one("soft", "Texture", "Soft", "softer", 6, 4, "texture.soft", "Gentler and quieter (about 7 dB at 4)."),
    _one("bright", "Texture", "Bright", "brighter", 6, 4, "texture.shrill", "Shriller, about 40 Hz higher at 4."),
    _one("authority", "Texture", "Authority", "more commanding", 6, 4, "texture.authoritative", "Firmer, more commanding."),
    Control("projection", "Delivery", "Projection", ("toward a whisper", "louder"), -3, 4, 0.5, (-1.5, 2),
            {"delivery.whisper": 1}, {"delivery.loud": 1},
            "Below 0 moves toward a whisper (from about 2 some words get lost); above 0 projects, then shouts."),
    _two("pace", "Delivery", "Pace", ("slower", "faster"), -3, 3, (-2, 2), "delivery.tempo",
         "1 slower takes about half as long again; 2 faster takes about two thirds of the time, and is also louder "
         "and higher."),
    _two("chatty", "Delivery", "Read or chatty", ("more carefully read", "more conversational"), -5, 5, (-4, 4),
         "delivery.conversational", "Careful reading below 0; spontaneous, less enunciated speech above it.", 1),
    _two("hesitation", "Delivery", "Hesitation", ("more fluent", "more hesitant"), -8, 16, (-8, 8),
         "disfluency.disfluent", "8 more hesitant adds pauses and stumbles; by 16 it drops words.", 2),
    _two("liveliness", "Delivery", "Liveliness", ("flatter", "livelier"), -16, 16, (-8, 8), "expressive.expressive",
         "8 livelier is higher, slower and far more varied.", 2),
    _two("valence", "Mood", "Negative or positive", ("more negative", "more positive"), -6, 6, (-4, 4), "mood.valence",
         "How pleasant the feeling is, apart from how strong.", 1),
    _two("arousal", "Mood", "Calm or excited", ("calmer", "more excited"), -6, 6, (-4, 4), "mood.arousal",
         "How much energy the feeling has.", 1),
    _one("angry", "Mood", "Angry", "angrier", 6, 4, "emotions.angry", "Heard as anger only some of the time, even at 4.", 1),
    _one("happy", "Mood", "Happy", "happier", 6, 4, "emotions.happy", "Clearly heard at 4.", 1),
    _one("sad", "Mood", "Sad", "sadder", 8, 6, "emotions.sad", "A light touch; lowers the energy.", 1),
    _one("serene", "Mood", "Calm", "more serene", 8, 6, "emotions.serene", "Clearly heard at 4.", 1),
    _one("scared", "Mood", "Scared", "more scared", 14, 12, "emotions.scared", "Faint: even 12 is seldom heard as fear.", 2),
    _one("confused", "Mood", "Confused", "more confused", 4, 3, "emotions.confused", "A light touch.", 1),
    Control("room", "Recording", "Room", ("more like a phone", "more like a studio"), -4, 6, 1, (-2, 4),
            {"room.clean": 1}, {"room.clean": 1},
            "How clean the recording sounds. Drama 3 copies the sound of a recording, so below 0 every line has it."),
)
BY_ID = {control.id: control for control in CONTROLS}

# Each accent's words, how well it is heard, and its steering directions with their weights.
ACCENTS = {
    "american": ("North American", "strong", {"accents_en.american": 1}),
    "british": ("English", "strong", {"accents_en.british": 1}),
    "scottish": ("Scottish", "faint", {"accents_en.scottish": 1}),
    "irish": ("Irish", "faint", {"accents_en.irish": 1}),
    "welsh": ("Welsh", "strong", {"accents_en.welsh": 1}),
    "australian": ("Australian", "strong", {"accents_en.australian": 1}),
    "indian": ("Indian", "strong", {"accents_en.indian": 1}),
    "hindi": ("Hindi", "strong", {"accents_l1.hin": 1}),
    "spanish": ("Spanish", "strong", {"accents_l1.spa": 1}),
    "french": ("French", "strong", {"accents_l1.fra": 1}),
    "portuguese": ("Portuguese", "strong", {"accents_l1.por": 1}),
    "german": ("German", "strong", {"accents_l1.deu": 1}),
    "vietnamese": ("Vietnamese", "faint", {"accents_l1.vie": 1}),
    "polish": ("Polish", "faint", {"accents_l1.pol": 1}),
    "mandarin": ("Mandarin", "strong", {"mandarin.cmn": 1, "mandarin_hidden.cmn": 1 / 3}),
}
ACCENT_LIMIT, ACCENT_TESTED, ACCENT_STEP, ACCENT_DEFAULT = 2, 1.5, 0.25, 1.0


def accent_limit(accent):
    return 1.5 if accent == "mandarin" else ACCENT_LIMIT


VARIATIONS = (0.5, 0.6, 0.75, 0.9, 1.0)
VARIATION_DEFAULT = 0.75
VARIATION_WORDS = ((0.75, "As usual"), (0.5, "Steadier: tries differ less"), (1.0, "Freer: tries differ more"))

# ``accent`` and what follows are choices, not dials.
SETTINGS = {
    "accent": ("Accent", "Accent"), "accent_strength": ("Accent", "Accent strength"),
    "variation": ("How it is made", "Variation"),
}
FIELDS = tuple(control.id for control in CONTROLS) + tuple(SETTINGS)
LABELS = {**{control.id: control.label for control in CONTROLS}, **{key: entry[1] for key, entry in SETTINGS.items()}}
GROUPS = {**{control.id: control.group for control in CONTROLS}, **{key: entry[0] for key, entry in SETTINGS.items()}}
DEFAULTS = {**{control.id: 0 for control in CONTROLS}, "accent": None, "accent_strength": ACCENT_DEFAULT,
            "variation": VARIATION_DEFAULT}


def _number(value):
    """A whole number as an int, so a tuning reads and hashes one way."""
    return int(value) if float(value).is_integer() else float(value)


def _steps(low, high, step):
    count = round((high - low) / step)
    return [_number(low + index * step) for index in range(count + 1)]


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def normalized_values(values):
    """``values`` checked, holding only what differs from the default; ``ValueError`` names a wrong one."""
    if not isinstance(values, dict):
        raise ValueError("A tuning must be a table of controls")
    result = {}
    for key, value in values.items():
        if key in BY_ID:
            control = BY_ID[key]
            if not _is_number(value) or not control.low <= value <= control.high:
                raise ValueError(f"{control.label} must be a number from {control.low:g} to {control.high:g}")
            value = _number(value)
        elif key == "accent":
            if value is not None and value not in ACCENTS:
                raise ValueError("Accent must be one of " + ", ".join(ACCENTS))
        elif key == "accent_strength":
            limit = accent_limit(values.get("accent"))
            if not _is_number(value) or not 0 < value <= limit:
                raise ValueError(f"Accent strength must be above 0 and at most {limit:g}")
            value = _number(value)
        elif key == "variation":
            if not _is_number(value) or not 0.1 <= value <= 1.5:
                raise ValueError("Variation must be a number from 0.1 to 1.5")
        else:
            raise ValueError(f"ZONOS3-Mini has no control {key!r}")
        if value != DEFAULTS[key]:
            result[key] = value
    if "accent" not in result:
        result.pop("accent_strength", None)
    return {key: result[key] for key in FIELDS if key in result}


def small_values(values):
    """ZONOS3-Small's values checked: an instruction, and how freely it reads when not as usual."""
    if not isinstance(values, dict) or set(values) - {"instruction", "variation"}:
        raise ValueError("ZONOS3-Small takes an instruction and a variation")
    instruction = values.get("instruction")
    instruction = " ".join(instruction.split()) if isinstance(instruction, str) else ""
    if not instruction:
        raise ValueError("Say how the voice should change")
    if len(instruction) > MAX_INSTRUCTION:
        raise ValueError(f"The instruction must be at most {MAX_INSTRUCTION} characters")
    variation = normalized_values({"variation": values.get("variation", VARIATION_DEFAULT)})
    return {"instruction": instruction, **variation}


def make_tuning(values, engine=MINI):
    return {"engine": engine, "values": {MINI: normalized_values, SMALL: small_values}[engine](values)}


def valid_tuning(tuning):
    """Whether ``tuning`` is one this version can use (a saved draft's or take's)."""
    if not isinstance(tuning, dict) or set(tuning) != {"engine", "values"} or tuning["engine"] not in MODELS:
        return False
    try:
        return make_tuning(tuning["values"], tuning["engine"]) == tuning
    except ValueError:
        return False


def doses(values):
    """The steering directions ``values`` turn up, as ZONOS3-Mini's ``controls``."""
    result = {}
    for control in CONTROLS:
        value = values.get(control.id, 0)
        if not value:
            continue
        directions = control.above if value > 0 else control.below
        # A dial with one direction runs it both ways; one with two turns each up only.
        sign = value if control.below == control.above else abs(value)
        for direction, weight in directions.items():
            result[direction] = _number(sign * weight)
    if values.get("accent"):
        for direction, weight in ACCENTS[values["accent"]][2].items():
            result[direction] = _number(round(values.get("accent_strength", ACCENT_DEFAULT) * weight, 4))
    return result


def request_for(text, tuning, seed):
    """The generation request for one clip saying ``text``."""
    values = tuning["values"]
    if tuning["engine"] == SMALL:
        return {"text": text, "instruct": values["instruction"], "seed": seed,
                "temperature": values.get("variation", VARIATION_DEFAULT)}
    request = {"text": text, "language": "en_us", "stream": False, "seed": seed, "speaker_mode": "embedding",
               "temperature": values.get("variation", VARIATION_DEFAULT)}
    controls = doses(values)
    if controls:
        # At full strength throughout: the released steering file has no ``steer_release``, so its engine
        # refuses a ``steer_hold`` below 1.
        request["controls"] = controls
    return request


def maker_name(tuning):
    """The model a tuning is for: "ZONOS3-Mini"."""
    return NAMES[tuning["engine"]]


def value_words(key, value):
    """One setting's value for a person: "2 older", "none", "Scottish"."""
    if key in BY_ID:
        control = BY_ID[key]
        if not value:
            return "as it is"
        words = f"{abs(value):g} {control.words[value > 0]}"
        return words if control.tested[0] <= value <= control.tested[1] else words + " (past the tested range)"
    if key == "accent":
        return "as it is" if value is None else ACCENTS[value][0] + (" (faint)" if ACCENTS[value][1] == "faint" else "")
    if key == "accent_strength":
        return f"{value:g}" + (" (past the tested range)" if value > ACCENT_TESTED else "")
    return f"{value:g}" + (" (usual)" if value == VARIATION_DEFAULT else "")


def words(tuning):
    """A tuning in one line: "2 older, 1.5 huskier"."""
    values = (tuning or {}).get("values") or {}
    said = []
    if (tuning or {}).get("engine") == SMALL:
        free = f" (variation {values['variation']:g})" if "variation" in values else ""
        return f"“{values['instruction']}”{free}"
    for key in FIELDS:
        if key not in values or key == "accent_strength":
            continue
        if key == "accent":
            said.append(f"{ACCENTS[values[key]][0]} accent {values.get('accent_strength', ACCENT_DEFAULT):g}")
        elif key in SETTINGS:
            said.append(f"{LABELS[key].lower()} {values[key]:g}")
        else:
            said.append(value_words(key, values[key]))
    return ", ".join(said) or "no control moved"


class TuningDraft:
    """One changed voice's tuning as the editor holds it, before anything is made.

    Starts from the voice's last tuning, so trying again means moving one dial.
    The same shape as ``cast_tui_model.EffectsDraft``: fields with options, one step at a time.
    """

    FIELDS = FIELDS
    LABELS = LABELS
    GROUPS = GROUPS
    DEFAULTS = DEFAULTS

    def __init__(self, tuning=None, *, base="its main voice", clips=1, direction=""):
        """``direction``: what Drama 3 is told on every line of this voice, whichever way its clips are made."""
        self.base, self.clips, self.direction = base, clips, " ".join(str(direction or "").split())
        self.values = {**DEFAULTS, **((tuning or {}).get("values") or {})}
        self.original = dict(self.values)

    def options(self, name):
        """``[(value, words)]`` the setting can take, in order; a saved value between steps is kept among them."""
        if name in BY_ID:
            control = BY_ID[name]
            values = _steps(control.low, control.high, control.step)
        elif name == "accent":
            values = [None, *ACCENTS]
        elif name == "accent_strength":
            values = _steps(ACCENT_STEP, accent_limit(self.values["accent"]), ACCENT_STEP)
        elif name == "variation":
            values = list(VARIATIONS)
        else:
            raise ValueError("Unknown control")
        if name != "accent" and self.values[name] not in values:
            values = sorted([*values, self.values[name]])
        return [(value, value_words(name, value)) for value in values]

    def editable(self, name):
        return name != "accent_strength" or self.values["accent"] is not None

    def refusal(self, name):
        """Why ``name`` cannot change now, or None."""
        return None if self.editable(name) else "Choose an accent first: the strength belongs to it"

    def value(self, name):
        return self.values[name]

    def set(self, name, value):
        if name not in self.FIELDS:
            raise ValueError("Unknown control")
        if not self.editable(name):
            raise ValueError(self.refusal(name))
        if value not in [option for option, _ in self.options(name)]:
            raise ValueError("Choose one of its values")
        self.values[name] = value
        self._fit_accent()

    def _fit_accent(self):
        """An accent tested only up to a lower strength keeps within it."""
        self.values["accent_strength"] = min(self.values["accent_strength"], accent_limit(self.values["accent"]))

    def put_back(self, name):
        """One setting back to its default."""
        self.values[name] = self.DEFAULTS[name]
        self._fit_accent()

    def step(self, name, delta):
        """Move a setting ``delta`` options along, stopping at its ends; False when it did not move."""
        if not self.editable(name):
            return False
        values = [value for value, _ in self.options(name)]
        index = max(0, min(len(values) - 1, values.index(self.values[name]) + delta))
        if values[index] == self.values[name]:
            return False
        self.values[name] = values[index]
        self._fit_accent()
        return True

    def value_text(self, name):
        return value_words(name, self.values[name]) if self.editable(name) else "—"

    def help_text(self, name):
        if name in BY_ID:
            control = BY_ID[name]
            tested = (f"tested up to {control.tested[1]:g}" if not control.low else
                      f"tested from {abs(control.tested[0]):g} {control.words[0]} to {control.tested[1]:g} {control.words[1]}")
            return f"{control.help} ({tested}; more can break the voice up or make it someone else's.)"
        return {
            "accent": "Pushes the speech toward this accent. The accent every line is directed with (A) stays as it is, "
                      "so choose the same one or leave this alone.",
            "accent_strength": f"How far; tested up to {ACCENT_TESTED:g}.",
            "variation": "How freely it reads: lower is steadier, higher differs more from one try to the next.",
        }[name]

    @property
    def tuning(self):
        return make_tuning(self.values)

    @property
    def changed(self):
        return normalized_values(self.values) != normalized_values(self.original)

    def reset(self):
        """Every setting back to its default."""
        self.values = dict(DEFAULTS)

    def summary(self):
        """What making it does."""
        count = f"{self.clips} clips are" if self.clips != 1 else "one clip is"
        lines = [f"{self.base}'s {count} said again, the same words: {words(self.tuning)}."]
        if not doses(self.tuning["values"]):
            lines.append("No control is moved yet, so it would be the same voice speaking again.")
        if self.direction:
            lines.append(f"In the book, every line of this voice is still directed: {self.direction}.")
        return lines


# The process -----------------------------------------------------------------------------------------

def folder(config, engine=MINI):
    """The model's folder: ZONOS3-Mini's holds its environment too."""
    default = {MINI: "models/zonos3-mini", SMALL: "models/zonos3-small-nvfp4"}[engine]
    return Path((config.get(engine) or {}).get("directory") or default)


def _python(config, engine):
    home = (folder(config) / "env" if engine == MINI else
            Path((config.get(SMALL) or {}).get("environment") or "models/zonos3-small-env"))
    return home / "bin" / "python"


def missing(config, engine=MINI):
    """Why ``engine`` cannot be used here, or None when it is installed."""
    home = folder(config, engine)
    if engine == MINI:
        ready = all((home / "models" / name).is_file() for name in MODEL_FILES)
        words = f"run {SETUP} (about 2.4 GB: the model and its own Python packages)"
    else:
        ready = (home / "config.json").is_file() and any(home.glob("*.safetensors"))
        words = "its files (about 40 GB) go in [zonos3_small] directory and its Python packages in environment"
    return None if ready and _python(config, engine).exists() else f"it is not installed: {words}"


# Programs that hold a speech model of their own.
_MODEL_PROGRAM = re.compile(
    r"(?:epub_tts_narrator\.renderer|audiobook-render)\s+(serve|render|create-voices)\b|(zonos_worker)\.py"
    r"|(zonos3_mlx)\b|scripts/\w+_experiment\.py\s+(\w+)")


def model_programs(listing, own=()):
    """``["render (pid 12)"]``: running programs that hold a speech model, from ``ps -Ao pid=,command=``."""
    found = []
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        program = command.split(" ", 1)[0].rsplit("/", 1)[-1].lower()
        # A shell or an editor that only names such a command holds no model.
        if not pid.isdigit() or int(pid) in own or not ("python" in program or "audiobook-render" in program):
            continue
        match = _MODEL_PROGRAM.search(command)
        if match:
            found.append(f"{next(group for group in match.groups() if group)} (pid {pid})")
    return found


def running_model_programs():
    import os
    from .interrupts import run_subprocess
    result = run_subprocess(["ps", "-Ao", "pid=,command="], capture_output=True, timeout=30, check=True)
    return model_programs(result.stdout.decode("utf-8", errors="replace"), {os.getpid()})


def free_the_mac(config, notify=None, *, programs=None):
    """Make sure no other speech model is loaded, or raise saying which one is.

    The local Drama 3 server that a cast, preview or render started by itself is
    stopped, but only when no render is running and nothing has used it for a
    minute (``auto_serve``'s own rule: less may be the pause between two of a
    render's requests); the next line that needs it starts it again. One a
    person started, and every other program, are never touched.
    """
    from . import auto_serve
    from .served_design import uses_served_engine

    def refuse_beside(others):
        if others:
            raise EngineError("Another speech model is loaded: " + ", ".join(others) + ". Two at once can crash this "
                              "Mac, so this voice was not made; try again when it is done")
    listed = programs or running_model_programs
    refuse_beside([name for name in listed() if not name.startswith("serve ")])
    if uses_served_engine(config):
        status = auto_serve.server_status(config)
        if status["state"] == "loading":
            raise EngineError("The local Drama 3 server is still loading. Two speech models at once can crash this "
                              "Mac, so try again when it is ready")
        if status["state"] == "ready" and status.get("spawned"):
            idle = (status.get("health") or {}).get("idle_seconds")
            if not _is_number(idle) or idle < auto_serve.REPLACE_IDLE_SECONDS:
                raise EngineError("The local Drama 3 server was in use less than a minute ago, and another program may "
                                  "still need it. Two speech models at once can crash this Mac, so this voice was not "
                                  "made; try again in a minute")
            try:
                auto_serve.stop_server(config, notify=notify)
            except auto_serve.AutoServeError as error:
                raise EngineError(f"{error}. Two speech models at once can crash this Mac, so this voice was not "
                                  "made; try again when it is done") from None
    refuse_beside(listed())


def identity(engine=MINI):
    return {"engine": engine, "model": MODELS[engine], "version": VERSION}


class Maker:
    """One model's process, saying one changed voice's clips from its base voice's recordings ``clips``.

    A context manager: the model is loaded on entering and gone on leaving. ``speak_clip`` is what
    ``reference_clips.add_clips`` asks for every clip after the first. ZONOS3-Mini hears every clip of
    the base voice; ZONOS3-Small hears one, the same for every clip it makes, so they sound alike.
    """

    def __init__(self, config, clips, tuning):
        self.config, self.tuning, self.engine = config, tuning, tuning["engine"]
        self.clips = [str(clip) for clip in clips]
        self.identity, self.name = identity(self.engine), NAMES[self.engine]
        self._process = None
        self._heard = b""

    def __enter__(self):
        import os
        import subprocess
        import tempfile
        home = folder(self.config, self.engine)
        environment = {**{key: os.environ[key] for key in ("HOME", "PATH", "TMPDIR", "LANG") if key in os.environ},
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        self._errors = tempfile.TemporaryFile()  # kept off the log: a library may print the text it speaks
        try:
            self._process = subprocess.Popen(
                [str(_python(self.config, self.engine)), "-I", str(Path(__file__).with_name("zonos_worker.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errors, env=environment)
        except OSError as error:
            self._errors.close()
            raise EngineError(f"{self.name} could not start: {type(error).__name__}") from None
        try:
            self._ask({"engine": self.engine, "clips": self.clips,
                       "model": str(home / "models" / MODEL_FILES[0] if self.engine == MINI else home)},
                      "be loaded")
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *_error):
        self._stop()

    def _stop(self):
        import subprocess
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.kill()
            process.wait()
        process.stdout.close()
        self._errors.close()

    def _ask(self, message, doing):
        """One line to the process and its one-line answer; a process that fails or hangs is ended."""
        import os
        import select
        import time
        process = self._process
        if process is None:
            raise EngineError(f"{self.name} is not running")
        deadline = time.monotonic() + TIMEOUT_SECONDS
        try:
            process.stdin.write(json.dumps(message).encode() + b"\n")
            process.stdin.flush()
            while b"\n" not in self._heard:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([process.stdout], [], [], left)[0]:
                    process.kill()
                    raise EngineError(f"{self.name} gave no answer within {TIMEOUT_SECONDS // 60} minutes")
                part = os.read(process.stdout.fileno(), 65536)
                if not part:
                    raise BrokenPipeError
                self._heard += part
            line, _, self._heard = self._heard.partition(b"\n")
            answer = json.loads(line)
        except (OSError, ValueError):
            process.kill()
            raise EngineError(f"{self.name} could not {doing}: its process ended "
                              f"(code {process.wait()})") from None
        if not answer.get("ok"):
            raise EngineError(f"{self.name} could not {doing}: {answer.get('error') or 'no reason given'}")
        return answer

    def speak_clip(self, prompt, text, output, *, seed, first=None):
        """Say ``text``; its WAV is ``output``."""
        output = Path(output)
        if output.exists():
            raise EngineError(f"Audio output already exists: {output}")
        answer = self._ask({"request": request_for(text, self.tuning, seed), "output": str(output)}, "say the clip")
        return {**self.identity, "description_applied": True, "seed": seed,
                "duration_seconds": answer.get("duration_seconds"), "sample_rate": answer.get("sample_rate")}


def heard_clips(engine, clips, seconds):
    """The base voice's recordings ``engine`` hears: every one, or ZONOS3-Small's one, the longest."""
    if engine == MINI:
        return list(clips)
    return [clips[max(range(len(clips)), key=lambda index: seconds[index])]]
