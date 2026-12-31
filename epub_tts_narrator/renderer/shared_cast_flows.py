"""The actions of the cast opened on the shared voices (``shared_casting``): cast's own that need no book, and
what only shared voices have: making a new one, its name, its description, its removal.
"""

from __future__ import annotations

from dataclasses import replace

from epub_tts_narrator.ui_flows import (Cancelled, Choice, Confirm, Done, FlowSpec, Open, Option, Refused, Run, Text,
                                        act, registry)

from . import cast_flows
from .cast_flows import DESCRIBE_HELP, _installed, _refusing, _row, _with, change_settings, designer_options
from .cast_tui_model import FIELDS, display, label, shifts_recording

SAVES = "Ctrl+S goes on · Escape cancels"
SCRIPTS = 3


@_refusing
def new_voice(ctl, target):
    bases = ctl.bases((target or {}).get("voice_id"))
    way = yield Choice("Make a new shared voice", [
        Option("description", "From a description", "You say how it sounds; a voice designer makes it"),
        Option("voice", "From another shared voice",
               "Give one of them another accent, age, pitch or manner; the one it starts from is not changed" if bases
               else "Not available: no shared voice has an accepted take yet", disabled=not bases),
        Option("recordings", "From recordings of a person",
               "Somebody reads three short texts; their recordings are the voice, and no model makes it"),
    ], filterable=False)
    return (yield from {"description": _from_description, "voice": _from_voice,
                        "recordings": _from_recordings}[way](ctl, bases))


def _name(ctl):
    name = yield Text("Name the new shared voice", single_line=True, validate=ctl.session.check_new_name,
                      help="What people see when they choose a voice for a book, e.g. “Old innkeeper”. " + SAVES)
    return ctl.session.check_new_name(name)


def _accent(ctl, name, suggested, help_text):
    return (yield Text(f"{FIELDS['accent']} — {display(name)}", suggested, single_line=True,
                       validate=lambda value: ctl.validate_field({}, "accent", value.strip()),
                       help=help_text + " Empty means no accent cue. " + SAVES)).strip()


def _description(name, initial, help_text):
    from .shared_voices import check_description
    return check_description((yield Text(f"Describe “{display(name)}”", initial, validate=check_description,
                                         help=help_text + " " + SAVES)))


def _from_description(ctl, _bases):
    from .speech_traits import suggest_accent
    name = yield from _name(ctl)
    description = yield from _description(
        name, "", "How the voice sounds: gender, age, pitch, texture, pace, manner. The voice designer makes it from this, "
                  "and people choosing a voice read it.")
    accent = yield from _accent(ctl, name, suggest_accent(description),
                                "A short cue such as \"heavy Brooklyn accent\". The voice is designed with it, and a book "
                                "that imports the voice says it before every line.")
    traits = (yield Text(f"{FIELDS['speech_traits']} — {display(name)}",
                         validate=lambda value: ctl.validate_field({}, "speech_traits", value.strip()),
                         help="How it speaks whatever the mood, e.g. \"clipped consonants, unhurried\". Empty means none. "
                              + SAVES)).strip()
    how = yield Choice(f"What should {display(name)}'s clips read?", [
        Option("own", "I type the scripts", f"One to {SCRIPTS} of them, one clip each"),
        Option("model", "The text model writes them", "From the description, when the voice is generated"),
    ], filterable=False)
    scripts = []
    while how == "own" and len(scripts) < SCRIPTS:
        text = " ".join((yield Text(
            f"Script {len(scripts) + 1} of up to {SCRIPTS} — {display(name)}", validate=_script(ctl, required=not scripts),
            help="Two or three sentences the voice reads aloud; its recording carries this voice into every line. "
                 + (f"Leave it empty to record {len(scripts)} clip{'' if len(scripts) == 1 else 's'}. " if scripts else "")
                 + SAVES)).split())
        if not text:
            break
        scripts.append(text)
    # Drama 3 alone makes another voice for each script (``reference_clips.keeps_one_voice``).
    designer = yield from _installed(ctl, Choice(f"Make {display(name)} now?", [
        *(Option(designer, words, "Records the first script only" if designer == "local" and len(scripts) > 1 else "")
          for designer, words in designer_options(ctl)),
        Option("later", "Not yet: only add it", f"{act('g')} makes it when you are ready")], filterable=False),
        ask_again=True)
    return Run(lambda: ctl.add_voice(name=name, description=description, accent=accent, speech_traits=traits,
                                     scripts=scripts, designer=None if designer == "later" else designer))


def _script(ctl, *, required):
    def check(value):
        if required or value.strip():
            ctl.validate_field({}, "reference_text", value)
    return check


def _from_voice(ctl, bases):
    base_id = yield Choice("Which voice should it start from?", [
        Option(row["voice_id"], label(row), " ".join(display(row["description"]).split())) for row in bases])
    base = next(row for row in bases if row["voice_id"] == base_id)
    name = yield from _name(ctl)
    accent = yield from _accent(
        ctl, name, base.get("accent") or "",
        f"{label(base)}'s accent, to keep or change. A book that imports the voice says it before every line.")
    description = yield from _description(
        name, base["description"], f"{label(base)}'s description: change it to say how the new voice sounds. People read it "
                                   "when they choose a voice; it does not change how this one is made.")
    made = yield from change_settings(ctl, ctl.planned_row(base, display(name), accent), ask_again=True)
    if made is None:
        return Cancelled()
    return Run(lambda: ctl.add_changed(base, name=name, description=description, accent=accent, **made[1]))


def _from_recordings(ctl, _bases):
    """A person's own recordings (``recorded_voices``): the clips are made in the editor ``recording`` opens, and every
    one is kept until the voice is saved, whatever closes it."""
    from .cast_editors import recording_progress
    recordings, recording = ctl.session.recordings, None
    if kept := recordings.kept():
        chosen = yield Choice("Go on with a voice that is not saved yet?", [
            *(Option(item.id, f"Go on with “{display(item.name)}”", recording_progress(item)) for item in kept),
            Option("new", "Start another one")], filterable=False)
        if chosen != "new" and (recording := recordings.get(chosen)) is None:
            return Refused("That recording was saved or discarded meanwhile")
    if recording is None:
        name = yield from _name(ctl)
        description = yield from _description(name, "", "How the voice sounds: gender, age, pitch, texture, pace, manner. "
                                                        "People choosing a voice read it; it changes nothing in the recordings.")
        accent = yield from _accent(ctl, name, "", "The person's accent as a short cue, e.g. \"heavy Brooklyn accent\". A book "
                                                   "that imports the voice says it before every line, so the accent stays.")
        recording = recordings.new(name=name, description=description, accent=accent)
    else:
        try:
            ctl.session.check_new_name(recording.name)
        except ValueError:                      # another voice took it since
            recording.rename((yield from _name(ctl)))
    saving = False
    try:
        saving = (yield Open("recording", {"recording": recording}, title=f"Record “{display(recording.name)}”")) is not None
        return Run(lambda: ctl.add_recorded(recording)) if saving else Cancelled()
    finally:
        if not saving and not recording.begun:
            recording.discard()


@_refusing
def rename_voice(ctl, target):
    row = _row(ctl, target)
    name = ctl.session.item(row["voice_id"])["name"]
    new = " ".join((yield Text(f"New name for “{display(name)}”", name, single_line=True,
                               validate=lambda value: ctl.session.check_new_name(value, besides=row["voice_id"]),
                               help="Books that use this voice are not changed. Ctrl+S saves · Escape cancels")).split())
    return Cancelled() if new == name else Run(lambda: ctl.describe_voice(row, name=new))


@_refusing
def describe(ctl, target):
    row = _row(ctl, target)
    text = yield from _description(label(row), row["description"],
                                   DESCRIBE_HELP + f" The recording stays as it is ({act('e')} edits what the next take is "
                                                   "made from).")
    return Cancelled() if text == row["description"] else Run(lambda: ctl.describe_voice(row, description=text))


@_refusing
def remove_voice(ctl, target):
    row = _row(ctl, target)
    made = [display(name) for name in ctl.session.made_from(row["voice_id"])]
    yield Confirm(f"Remove {label(row)}? {'Its clips and every' if row['published'] else 'Every'} take of it here "
                  f"{'are' if row['published'] else 'is'} deleted and cannot be brought back. "
                  + (f"{', '.join(made)} {'was' if len(made) == 1 else 'were'} made from it and "
                     f"{'keeps its' if len(made) == 1 else 'keep their'} recordings, but the next take of "
                     f"{'it' if len(made) == 1 else 'each'} is designed from its description. " if made else "")
                  + ("Books that already use it keep their own copy." if row["published"] else ""),
                  title="Remove this shared voice?", yes="Remove", no="Keep it", danger=True)
    return Run(lambda: ctl.remove_voice(row))


@_refusing
def to_book(ctl, target=None):
    return Done(value={"cast": "book"})


def _own_recording(ctl, target=None):
    """A voice whose finished recording is what ``E`` shifts (a Drama 3 clone's base is: ``P``)."""
    return _with()(ctl, target) and (not target or shifts_recording(ctl.row(target.get("voice_id") or "")))


def _kept(flow_id, **changes):
    return replace(cast_flows.FLOWS[flow_id], **changes)


FLOWS = registry(
    _kept("play"),
    _kept("generate", label="New take", button="Make a take",
          help="Make another take, as often as you like: none is used until you keep it (a changed voice is made from "
               "its original's recording each time)"),
    _kept("accept", label="Keep", button="Use this one",
          help="Use this take as the shared voice (a failed one too), and discard the others if you want"),
    _kept("discard", show=True), _kept("modify", show=True), _kept("again", show=True), _kept("discard_others"), _kept("original"),
    _kept("mark"), _kept("compare"),
    FlowSpec("new_voice", "New voice", new_voice, button="Make a new voice", scope="cast", keys="n",
             help="Make a new shared voice: from a description, from another shared voice with another accent, age or "
                  "manner, or from a person's own recordings"),
    _kept("description", label="Next take", button="What the next take is made from",
          help="Edit the description the next take is designed from (a changed voice: how it differs)"),
    _kept("script"), _kept("sample_text"), _kept("pitch"),
    _kept("effects", label="Pitch", button="Recording pitch", show=False, available=_own_recording,
          help="Shift this voice's recording lower or higher; listen before saving"),
    _kept("traits", show=False),   # the footer needs the room for making a new voice
    _kept("accent", help="Edit the accent cue a book says before every line in this voice (empty means none)"),
    FlowSpec("describe", "Describe", describe, button="Description people read", scope="voice", keys="D", show=False,
             help="Edit what people read when they choose this voice; its recording stays as it is"),
    FlowSpec("rename_voice", "Rename", rename_voice, scope="voice", keys="N", show=False,
             help="Give this shared voice another name; books that use it are not changed"),
    FlowSpec("remove_voice", "Remove", remove_voice, button="Remove this voice", scope="voice", keys="d",
             help="Remove this voice from the shared voices; books that use it keep their own copy"),
    FlowSpec("to_book", "Back to the book", to_book, scope="cast", keys="V",
             help="Close the shared voices and open the book's cast again"),
    _kept("level_samples", help="Bring the shared voices' samples to one loudness; books keep the copies they have"),
    _kept("clips"), _kept("instruct"), _kept("refresh_prompt"),
    _kept("bulk", help="Generate many voices: every one without a take, or the ones you choose"),
    _kept("retry"), _kept("cancel_job"), _kept("unload_model"),
)
#: Opened on their own (``cast shared-voices``, the web page): there is no book to go back to.
WITHOUT_BOOK = {flow_id: spec for flow_id, spec in FLOWS.items() if flow_id != "to_book"}

