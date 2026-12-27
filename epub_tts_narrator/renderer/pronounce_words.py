"""The pronounce screens' actions and questions, for every front end (stdlib).

``pronounce`` (``name_pronunciation_tool.NameTool``) and the listening queue
(``pronunciation_review_queue``) read complete line commands (``e M AY1 L``,
``s 7``); a screen offers their actions, asks what an action needs (a typed
reading, parts of speech), and builds the command (``command``). The
terminal's ``pronounce_tui`` and the web's ``web/pronounce_surface`` both draw
these: the words and the commands live here once.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFINE_ACTIONS = [
    ("p", "▶  Play the test sentence"),
    ("b", "▶  Hear the engine's own reading (no tag)"),
    ("a", "✓  Accept this reading"),
    ("i", "✎  Describe how it should sound…"),
    ("n", "↻  Ask for a different guess"),
    ("e", "⌨  Edit the phonemes…"),
    ("r", "Aa Say it as another spelling…"),
    ("s", "☰  Choose the parts of speech…"),
    ("q", "✗  Quit (a reading you did not accept is discarded)"),
]
# The same while the reading shown is the one already saved: nothing is there to accept or lose.
SAVED_LABELS = {"a": "✓  Keep this reading", "q": "✗  Close (nothing changes)"}
# A word with no reading yet: every way to give it one, none of them done until it is chosen.
FIRST_ACTIONS = [
    ("n", "↻  Let the model guess"),
    ("i", "✎  Describe how it should sound…"),
    ("r", "Aa Say it as another spelling…"),
    ("e", "⌨  Type the phonemes…"),
    ("b", "▶  Hear the engine's own reading (no tag)"),
    ("s", "☰  Choose the parts of speech…"),
    ("q", "✗  Close (nothing changes)"),
]
NO_READING = "none chosen yet"
FIRST_HELP = ("↑↓ choose · Enter does it · N guess · I describe · R spelling · E phonemes · B engine's reading · "
              "S parts of speech · Space stops audio · Q close")
TAG_ACTIONS = [("y", "✓  Yes, this use gets the reading"), ("n", "✗  No, keep the default reading here"),
               ("", "→  Keep as labelled"), ("q", "■  Stop tagging")]
QUEUE_ACTIONS = [
    ("s", "▶  Start listening here (each word twice, then accepted)"),
    ("play", "▶  Play this word in its book sentence"),
    ("b", "▶  Hear the engine's own reading"),
    ("e", "Aa Say it as a spelling…"),
    ("p", "⌨  Edit the phonemes…"),
    ("c", "✓  Confirm the current choice"),
    ("i", "✗  Keep the engine's default reading"),
    ("r", "↺  Reset to the inherited choice"),
    ("o", "↻  Mark for listening again"),
    ("o all", "↻  Mark every entry for listening again"),
    ("q", "■  Quit (everything is saved)"),
]
QUEUE_COMMANDS = frozenset(key for key, _ in QUEUE_ACTIONS)
DEFINE_HELP = ("↑↓ choose · Enter does it · P play · B engine's reading · A accept · I describe · N another guess · "
               "E phonemes · R spelling · S parts of speech · Space stops audio · Q quit")
TAG_HELP = "↑↓ choose · Enter does it · Y yes · N no · Q stop tagging"
STILL_WORKING = "Still working; Space stops audio."
PLAYING = "▶ Playing… Space stops."
QUEUE_PLAYING = "▶ Listening… any key interrupts and goes back five words."


@dataclass(frozen=True)
class Typed:
    """An action that needs typed words first: a one-line box with this title, start value and help."""
    title: str
    value: str
    help: str
    check: object = None                  # check(text) raising ValueError with the reason, or None


@dataclass(frozen=True)
class Parts:
    """An action that needs parts of speech marked first (one at least)."""
    chosen: tuple


def actions(state):
    """``[(key, label)]`` the screen offers for the tool's current ``state`` (``NameTool.report``)."""
    state = state or {}
    if state.get("kind") == "tag":
        return TAG_ACTIONS
    if state and not has_reading(state):
        return FIRST_ACTIONS
    if state.get("saved"):
        return [(key, SAVED_LABELS.get(key, label)) for key, label in DEFINE_ACTIONS]
    return DEFINE_ACTIONS


def has_reading(state):
    """Whether the word on screen has a reading, saved or being tried."""
    return bool(state.get("phonemes") or state.get("say_as"))


def help_text(state):
    state = state or {}
    if state.get("kind") == "tag":
        return TAG_HELP
    return DEFINE_HELP if not state or has_reading(state) else FIRST_HELP


def needs(state, key):
    """What ``pronounce``'s action ``key`` asks first (``Typed`` or ``Parts``), or None when it is a command."""
    state = state or {}
    if state.get("kind") == "tag":
        return None
    if key == "i":
        return Typed("How should it sound?", "", "e.g. more like sal-vuh-TORE-ee · Enter asks the model · Escape cancels")
    if key == "e":
        return Typed("Phonemes (CMU Arpabet; | splits groups, e.g. M AY1 L | K IY1)", state.get("phonemes") or "",
                     "Enter saves and plays · Escape cancels", name_reading_check("e"))
    if key == "r":
        return Typed(f"Say {state.get('name', 'it')} as this spelling", state.get("say_as") or "",
                     "e.g. mile-key · Enter saves and plays · Escape cancels", name_reading_check("r"))
    if key == "s":
        return Parts(tuple(state.get("parts", [])))
    return None


def command(state, key, value=None):
    """The complete line command ``pronounce`` reads for action ``key`` (with what ``needs`` asked), or None."""
    state = state or {}
    if state.get("kind") == "tag":
        return key if key in {"y", "n", "", "q"} else None
    if key in {"i", "e", "r"}:
        return f"{key} {value}" if value else None
    if key == "s":
        return f"s {parts_words(value)}" if value else None
    return key if key in {"p", "b", "a", "n", "q"} else None


def part_options(chosen=()):
    """The parts of speech to mark (``[(part, label)]``) and which are marked now."""
    from ..name_pronunciations import PART_LABELS, PARTS_OF_SPEECH
    chosen = set(chosen)
    return [(part, PART_LABELS[part]) for part in PARTS_OF_SPEECH], [part for part in PARTS_OF_SPEECH if part in chosen]


PARTS_TITLE = "Which uses get this reading?"
PARTS_TOO_FEW = "Mark at least one part of speech."


def parts_words(parts):
    """Marked parts as ``pronounce``'s ``s`` command reads them ("proper noun, adjective")."""
    from ..name_pronunciations import PART_LABELS, PARTS_OF_SPEECH
    parts = list(parts)
    if not parts:
        raise ValueError(PARTS_TOO_FEW)
    unknown = [part for part in parts if part not in PART_LABELS]
    if unknown:
        raise ValueError("Choose from the parts of speech")
    return ", ".join(PART_LABELS[part] for part in PARTS_OF_SPEECH if part in set(parts))


def define_heading(title, state):
    forms = ", ".join(f"{count} {form}" for form, count in state["forms"].items())
    return f"{title} · {state['name']} · {state['uses']} use(s) in this book ({forms})"


def tag_heading(title, state):
    return f"{title} · {state['name']} · use {state['index']} of {state['total']} to decide"


def tag_question(state):
    return f"Should this use of {state['name']} get its reading ({state['parts']})?"


def sentence_pieces(sentence, spans):
    """The test sentence as ``[(text, marked)]``: every use that gets the reading marked."""
    pieces, cursor = [], 0
    for start, end, _ in sorted(spans):
        pieces.append((sentence[cursor:start], False))
        pieces.append((sentence[start:end], True))
        cursor = end
    pieces.append((sentence[cursor:], False))
    return [piece for piece in pieces if piece[0]]


# The listening queue -------------------------------------------------------------------------------

QUEUE_HELP_KEYS = ("↑↓ entries · Tab to actions · S listen from here · P phonemes · E spelling · B engine's reading · "
                   "C confirm · I keep default · R reset · O listen again (Shift+O all) · Q quit")


def queue_heading(title, state):
    rows = len(state["rows"])
    return f"{title} · {state['queued']} of {rows} entr{'y' if rows == 1 else 'ies'} await listening"


def queue_detail(row):
    """One entry's detail as ``[(text, tone)]`` lines (tone "", "warn", "dim", "fail")."""
    if row is None:
        return [("No pronunciation entries.", "dim")]
    lines = [(f"{row['number']}. {row['word']}", "bold"), (f"Now: {row['description']}", ""),
             (f"Status: {row['status']}", "")]
    if row["queued"]:
        lines.append(("Awaits listening", "warn"))
    if row["proposal"]:
        lines.append(("A guessed proposal: play it and confirm it yourself", "dim"))
    if row["error"]:
        lines.append((f"Audio unavailable: {row['error']}", "fail"))
    return lines


def queue_needs(key, row):
    """What the queue's action ``key`` asks first for entry ``row`` (``Typed``), or None."""
    if key in {"e", "p"} and row is not None:
        title = ("Say {word} as this spelling" if key == "e" else "Phonemes for {word} (CMU Arpabet)").format(word=row["word"])
        return Typed(title, "", "Enter saves and plays it · Escape cancels", word_reading_check(key))
    return None


def queue_command(key, row, value=None):
    """The queue's line command for ``key`` on entry ``row`` (with what ``queue_needs`` asked), or None."""
    if key not in QUEUE_COMMANDS:
        return None
    if key in {"q", "o all"}:
        return key
    if row is None:
        return None
    number = str(row["number"])
    if key == "play":
        return number
    if key in {"e", "p"}:
        return f"{key} {number} {value}" if value else None
    return f"{key} {number}"


def queue_resume_index(state, previous=None, current=None):
    """Which entry to highlight: where listening resumes after a walk, else the one highlighted."""
    moved = previous is None or previous.get("resume") != state.get("resume")
    count = len(state["rows"])
    if not count:
        return None
    wanted = next((row["number"] - 1 for row in state["rows"]
                   if row["word"] == (state.get("resume") or state.get("last"))), 0)
    return wanted if moved or current is None or current >= count else current


def name_reading_check(key):
    """The check ``pronounce`` applies to a typed reading (``e`` phonemes, ``r`` spelling), or None."""
    from ..name_pronunciations import normalize_phonemes, normalize_say_as, validate_reading

    def check(text):
        if not text.strip():
            return  # empty cancels
        if key == "e":
            validate_reading({"phonemes": normalize_phonemes(text)})
        else:
            validate_reading({"say_as": normalize_say_as(text)})
    return check if key in {"e", "r"} else None


def word_reading_check(key):
    """The listening queue's check for a typed reading (``e`` spelling, ``p`` phonemes)."""
    from .pronunciation_review import _pronunciation

    def check(text):
        value = text.strip()
        if value:
            _pronunciation(say_as=value) if key == "e" else _pronunciation(phonemes=value)
    return check
