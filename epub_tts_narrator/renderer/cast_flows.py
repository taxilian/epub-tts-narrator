"""Every action of the cast screen, written once as a flow (``ui_flows``) over ``cast_tui_model.CastController``.

The full-screen cast (``cast_tui.CastApp``) and the web page (``web/cast_surface``) both run these. A
flow is called as ``flow(ctl, target)``: ``target`` is ``{"voice_id", "take", "job"}`` (each may be
None), the highlighted voice, take (a candidate ID) and job. It asks first and acts last (``Run``,
on the controller's own job lanes, so every ``Run`` here is ``lane="now"``); the words are the cast
screen's own. A controller error before the acting step ends the flow as ``Refused`` with its words.

A ``Run``'s work returns the controller's result, or a ``Done`` when it has more to say once it worked:
its ``notice`` is said, and ``value={"next": FLOW_ID, "args": {...}}`` starts that flow on the same
target (with ``args`` as keywords), as the terminal does after saving notes.

``available(ctl, target=None)`` says whether a menu offers a flow (True without a target).

Screens a flow opens (``Open(what, args)``), each the terminal's own screen there:

``effects`` (E)
    args ``{"voice_id", "draft"}`` (an ``EffectsDraft``); answer: the saved draft, or None.
``tuning`` (g, a changed voice made with ZONOS3-Mini)
    args ``{"voice_id", "draft"}`` (a ``zonos_voice.TuningDraft``); answer: the draft to make the clips with,
    or None.
``scripts`` (s, when the next generation reads several clips)
    args ``{"voice_id", "draft"}`` (a ``SampleTextDraft`` of ``next_scripts``); answer: the edited
    draft or its list of texts, or None.
``sample_text`` (T)
    args ``{"voice_id", "draft"}`` (a ``SampleTextDraft`` of ``sample_text``); answer: the edited draft, or None.
``revision`` (i, and n's follow-up ``follow_notes``)
    args ``{"changes": {voice_id: [now, revised]}, "names": {voice_id: label}, "instructions"}``;
    answer: the voice IDs whose revised description is saved (a list), or None.
``murmur_takes`` (C, a group's murmur line)
    args ``{"voice_id", "label", "review"}`` (a ``take_review.TakeReview``); answer: the take row chosen
    (with its ``attempt``), or None.
``trial`` (y)
    args ``{"voice_id", "trial"}`` (a ``voice_trial.Trial``, its lines being made); answer: "use" to give the
    character the voice, or None. The screen stops the trial when it closes.
``accents`` (v)
    args ``{}``; the book's accent plan (``accent_flows``); answer: ignored.
``pronounce`` (w)
    args ``{"word", "voice_id"}``; the terminal runs ``pronounce`` for it (``CastController.pronounce_command``)
    with the cast suspended; answer: its exit code (ignored).
"""

from __future__ import annotations

from dataclasses import replace
import functools
import inspect

from epub_tts_narrator.tui_jobs import described
from epub_tts_narrator.ui_flows import (Cancelled, Choice, Confirm, Done, FlowSpec, Multi, Open, Option, Play, Refused, Run,
                                        Text, Wait, act, registry)

from .cast_tui_model import (DESIGNERS, FIELDS, candidate_rows, display, label, murmur_choices, murmur_text, take_words,
                             takes_word, tuned_pitch)
from .local_designers import CHANGERS, is_local, not_installed, settings_of, spec_of
from .reference_parts import clip_count, clips as clips_of_voice, recording_sha256, same_recording, scripts

# How a clone's change is sent (``workflow.derived_direction``), for the dialogs that edit one.
CLONE_HELP = ("Each comma-separated part becomes its own tag after the voice's accent cue, e.g. \"older, rougher, "
              "slower\" → [accent][older][rougher][slower]. Keep it light: two to four short audible qualities, "
              "no sentences or negations; at most 240 characters.")

REVISE_SCOPES = (("this", "This voice"), ("chosen", "Voices I choose… (revised together)"),
                 ("untaken", "Every voice without an accepted take"), ("all", "Every voice"))

TYPE_WORD = "\0type"   # the pronounce menu's "Another word…"

ERRORS = (ValueError, RuntimeError, OSError)


class _Refusal(Exception):
    """Ends a flow as ``Refused`` with these words."""


def _refusing(flow):
    """A flow whose controller errors (and ``_Refusal``) end it as ``Refused`` with their words."""
    @functools.wraps(flow)
    def wrapped(*args, **kwargs):
        try:
            result = flow(*args, **kwargs)
            if inspect.isgenerator(result):
                result = yield from result
            return result
        except _Refusal as refusal:
            return Refused(str(refusal))
        except ERRORS as error:
            return Refused(described(error))
    return wrapped


def _notice(work, notice):
    """``work`` that says ``notice`` once it has worked."""
    def run():
        work()
        return Done(notice)
    return run


def earlier_words(row):
    """Why an earlier book's character (listed by H) is not changed here."""
    return (f"{label(row)} is not in this book: to use it here, choose it in d (share), K (derive from) or C "
            f"(several voices) on a voice of this book; to change it, open the cast of {row['earlier_book']}")


def _row(ctl, target, *, read_only=False):
    voice_id = (target or {}).get("voice_id")
    row = ctl.row(voice_id) if voice_id is not None else None
    if row is None:
        raise _Refusal("Select a voice first")
    if row.get("earlier_book") and not read_only:
        raise _Refusal(earlier_words(row))
    return row


def _not_blocked(ctl, action, directories=None):
    reason = ctl.blocked(action, directories)
    if reason:
        raise _Refusal(reason)


def _missing_designer(ctl, name):
    """Why a local model cannot be used now and how to install it (``local_designers.not_installed``), or None."""
    if not is_local(name) and name not in CHANGERS:
        return None
    return not_installed(name, settings_of(name, getattr(ctl.session, "config", {})))


def _not_ready(words):
    """For a list: " (not installed)", " (downloading, 12 of 40 GB)", " (turned off in the configuration)", or nothing."""
    return f" ({getattr(words, 'short', 'not installed')})" if words else ""


def _require_installed(ctl, name):
    words = _missing_designer(ctl, name)
    if words:
        for line in words.splitlines():  # each command whole on its own line, to copy
            ctl.log(line, "warning")
        if "\n" not in words:              # nothing to run: turned off, or on its way
            raise _Refusal(words)
        raise _Refusal(f"{spec_of(name).label} is not installed on this Mac; the messages below say how to install it")


def _installed(ctl, question, model=lambda answer: answer, *, ask_again=False):
    """The answer to ``question``, whose answers name local models (``model``); one that is not installed is
    refused with how to install it. ``ask_again`` asks once more instead, so earlier answers are not lost."""
    while True:
        answer = yield question
        try:
            _require_installed(ctl, model(answer))
        except _Refusal as refused:
            if not ask_again:
                raise
            question = replace(question, help=f"{refused}. Choose another, or Escape cancels")
        else:
            return answer


def designer_options(ctl):
    """``[(designer, words)]``: every designer, the configured one first."""
    default = (getattr(ctl.session, "config", {}).get("voice_design") or {}).get("type")
    order = sorted(DESIGNERS, key=lambda name: name != default)
    return [(name, f"Generate {DESIGNERS[name]}" + _not_ready(_missing_designer(ctl, name)))
            for name in order]


def _designer(ctl, title):
    """Which designer makes the voice; one that is not installed says how to install it."""
    return (yield from _installed(ctl, Choice(title, designer_options(ctl), filterable=False)))


def _review(ctl, wait, instructions):
    """Wait for the model's revised descriptions, show them, and save the ones a person keeps."""
    changes = yield Wait(wait, title="Asking the model to revise descriptions", lane="ask")
    if changes is None:
        return Cancelled()  # the request failed: its job and the log say why
    if not changes:
        return Done("The model changed no description")
    names = {voice_id: label(ctl.row(voice_id) or {"voice_id": voice_id}) for voice_id in changes}
    chosen = yield Open("revision", {"changes": {voice_id: list(pair) for voice_id, pair in changes.items()},
                                     "names": names, "instructions": instructions},
                        title=f"{len(changes)} revised description(s): {instructions}")
    keep = {voice_id: changes[voice_id][1] for voice_id in chosen or [] if voice_id in changes}
    if not keep:
        return Cancelled()
    return Run(lambda: ctl.save_descriptions(keep))


# Listening ---------------------------------------------------------------------------------------


@_refusing
def play(ctl, target):
    row = _row(ctl, target, read_only=True)
    take = (target or {}).get("take")
    yield Play(ctl.sample(row, take), label(row) + (f" take {take}" if take else ""))
    return Done()


@_refusing
def mark(ctl, target):
    """Mark the highlighted take as A, the take ``compare`` plays against."""
    row, take = ctl.row((target or {}).get("voice_id") or ""), (target or {}).get("take")
    if row is None or take is None:
        return Refused("Highlight a take in the takes table (Tab) to mark it")
    return Run(lambda: ctl.mark_compare(row, take))


@_refusing
def compare(ctl, target, playing=None):
    """Play the other of take A (marked with m) and the highlighted take; ``playing``: the ``(voice_id, take)``
    now playing, so pressing it again switches to the other."""
    row, take = ctl.row((target or {}).get("voice_id") or ""), (target or {}).get("take")
    if row is None or take is None:
        return Refused("Highlight a take in the takes table (Tab) to compare")
    partner = ctl.compare_partner(row, take)
    if partner is None:
        return Refused("Mark another take of this voice with m first")
    other = partner if tuple(playing or ()) == (row["voice_id"], take) else take
    yield Play(ctl.sample(row, other), f"{label(row)} take {other}")
    return Done()


# Making and accepting a voice --------------------------------------------------------------------


@_refusing
def generate(ctl, target):
    row = _row(ctl, target)
    reason = ctl.generation_refused(row)
    if reason:
        return Refused(reason)
    if row.get("derived_from"):
        return (yield from _change_voice(ctl, row))
    designer = yield from _designer(ctl, f"Generate a new voice for {label(row)}")
    warning = ctl.regenerate_warning(row)
    if warning:
        yield Confirm(warning, title=f"Generate {label(row)} {DESIGNERS[designer]}?")
    return Run(lambda: ctl.regenerate(row, designer))


PITCH_HELP = ("Drama 3 copies pitch from the recording, so the direction alone cannot make a voice lower or higher. "
              "Semitones to shift the base voice's recording before cloning: negative is lower (-4 to -6 turns a woman's "
              "voice boyish), positive higher, 0 keeps the base voice's pitch. The formants move a third as far and a "
              "lowered voice's intonation flattens. ")
SMALL_HELP = ("In your own words: what is different about this voice, and how it speaks. For example: \"The same man thirty "
              "years older, his voice cracked and breathy, speaking slowly and stopping for breath.\" It hears one "
              "recording of the main voice and reads this voice's own sample scripts in it, as you ask. ")


def _change_voice(ctl, row):
    """A changed voice: every way that can start from another voice's recording, each asking for its own settings.

    A designer that only makes voices from a description (Gemini, ElevenLabs) is no way to change one.
    """
    made = yield from change_settings(ctl, row)
    if made is None:
        return Cancelled()
    way, settings = made
    warning = ctl.regenerate_warning(row)
    if warning:
        yield Confirm(warning, title=f"Make {label(row)} with {way}?")
    # The settings are saved by the job that makes the voice, just before it does.
    return Run(lambda: ctl.regenerate(row, "local", **settings))


def change_settings(ctl, row, *, ask_again=False):
    """Asks how to make the changed voice ``row`` from its main voice, and that way's settings.

    ``(the way's name, regenerate's settings)``, or None when left. ``row`` may be a voice not
    added yet (``shared_cast_flows``); ``ask_again`` keeps what was typed about it (``_installed``).
    """
    from .zonos_voice import LOCAL_NAMES, MINI, NAMES, SMALL
    base = ctl.base_label(row)
    details = {
        "drama3": f"Speaks the sample script in {base}'s voice, with a short direction and a pitch shift",
        MINI: f"Reads this voice's sample scripts in {base}'s voice, with dials: age, pitch, huskiness, pace, mood… Little say over the acting",
        SMALL: (f"Reads this voice's sample scripts in {base}'s voice, as a written instruction asks. No dials; "
                "needs about 42 GB of memory"),
    }
    if row.get("modifies") and row["base_clips"] > 1:
        details["drama3"] += f". Makes one clip, where this take has {row['base_clips']}"
    names = {"drama3": "Drama 3", **NAMES}
    refused = ctl.tuning_refused(row)
    missing = {way: None if way == "drama3" else _missing_designer(ctl, LOCAL_NAMES[way]) for way in names}
    now = (row.get("tuning") or {}).get("engine") or "drama3"
    ways = sorted(names, key=lambda way: way != now)  # the way it was last made comes first
    way = yield from _installed(ctl, Choice(f"Make {label(row)} from {base} with", [
        Option(way, names[way] + _not_ready(missing[way]),
               f"Not available: {refused}" if refused and way != "drama3" else details[way],
               disabled=bool(refused) and way != "drama3") for way in ways], filterable=False),
        LOCAL_NAMES.get, ask_again=ask_again)
    settings = yield from {"drama3": _clone_settings, MINI: _mini_settings, SMALL: _small_settings}[way](ctl, row)
    return None if settings is None else (names[way], settings)


def _clone_settings(ctl, row):
    title = f"{label(row)}, cloned by Drama 3"
    direction = yield Text(f"Clone direction — {title}", row.get("prompt") or "",
                           validate=lambda value: ctl.validate_field(row, "prompt", value),
                           help=CLONE_HELP + (" It changes this recording only, not how lines are directed." if row.get("modifies")
                                              else " Every line in the book is directed with it too." if ctl.in_book else "")
                                + " Ctrl+S goes on · Escape cancels")
    pitch = yield Text(f"{FIELDS['pitch']} — {title}", ctl.field_value(row, "pitch"), single_line=True,
                       validate=lambda value: ctl.validate_field(row, "pitch", value),
                       help=PITCH_HELP + "Ctrl+S saves and clones · Escape cancels")
    if row.get("modifies"):
        return {"pitch": pitch, "direction": direction}
    # What the voice is saved with now, not the take's settings this began from (``again``).
    saved = (ctl.row(row["voice_id"]) or row).get("prompt") or ""
    return {"pitch": pitch, "direction": None if direction == saved else direction,
            "tuning": "" if row.get("tuning") else None}


def _mini_settings(ctl, row):
    draft = yield Open("tuning", {"voice_id": row["voice_id"], "draft": ctl.tuning_draft(row)},
                       title=f"Tune {label(row)} with ZONOS3-Mini")
    return None if draft is None else {"tuning": draft.tuning}


def _small_settings(ctl, row):
    from .zonos_voice import SMALL, VARIATION_DEFAULT, VARIATION_WORDS, make_tuning
    last = ((row.get("last_tunings") or {}).get(SMALL) or {}).get("values") or {}
    instruction = yield Text(
        f"Instruction for ZONOS3-Small — {label(row)}", last.get("instruction") or ("" if row.get("modifies") else row.get("prompt")) or "",
        validate=lambda value: make_tuning({"instruction": value}, SMALL),
        help=SMALL_HELP + (f"In the book, every line of this voice is still directed: {row['prompt']}. "
                           if row.get("prompt") and ctl.in_book and not row.get("modifies") else "") + "Ctrl+S goes on · Escape cancels")
    usual = last.get("variation", VARIATION_DEFAULT)
    variation = yield Choice(f"How freely should it read? — {label(row)}",
                             sorted(VARIATION_WORDS, key=lambda pair: pair[0] != usual), filterable=False)
    return {"tuning": make_tuning({"instruction": instruction, "variation": variation}, SMALL)}


@_refusing
def accept(ctl, target):
    row, take = ctl.row((target or {}).get("voice_id") or ""), (target or {}).get("take")
    if row is not None and take is not None and row.get("earlier_book"):
        return Refused(earlier_words(row))
    if row is None or take is None:
        return Refused("Highlight a take in the takes table (Tab) to accept it")
    rejected = ctl.rejected_take(row, take)
    others = ctl.other_takes(row, take) if ctl.tries else []
    if others:
        in_use = any(item["accepted"] for item in others)
        failed = (f"It failed verification ({rejected['detail'] or ', '.join(rejected['reasons'])}) and is kept as your "
                  "choice. " if rejected is not None else "")
        answer = yield Choice(f"Use {take_words(ctl.take(row, take))} as the voice of {label(row)}?", [
            Option("keep", "Use it, and keep the other takes", f"{takes_word(len(others), 'other ')} to come back to"),
            Option("discard", f"Use it, and discard the other {takes_word(len(others)) if len(others) > 1 else 'take'}",
                   ("The one in use until now goes too. " if in_use else "") + "They cannot be brought back"),
        ], filterable=False, help=failed)
        return Run(lambda: ctl.keep(row, take, [item["candidate_id"] for item in others] if answer == "discard" else ()))
    if rejected is not None:
        why = rejected["detail"] or ", ".join(rejected["reasons"])
        yield Confirm(f"Take {take} failed verification ({why}).\n\nUse it as the voice of {label(row)} anyway? "
                      "It is checked again under the current rules first; if it still fails, it is kept as your "
                      "choice and never rechecked.", title="Accept a failed take?")
    else:
        yield Confirm(f"Accept take {take} as the voice of {label(row)}?\n\nIf the checks have changed since it was made "
                      "and now refuse it, it is kept as your choice.")
    return Run(lambda: ctl.accept(row, take))


@_refusing
def again(ctl, target):
    """Another try that starts from one take's settings, always from the recording that take was made from."""
    row, take = _row(ctl, target), (target or {}).get("take")
    if take is None:
        return Refused("Highlight a take in the takes table (Tab) to start from its settings")
    row = ctl.settings_of(row, take)
    return (yield from (_modify if row.get("modifies") else _change_voice)(ctl, row))


@_refusing
def modify(ctl, target):
    """A new take made from this one's own recording, in every way a changed voice can be made from its main voice."""
    row, take = _row(ctl, target), (target or {}).get("take")
    if take is None:
        return Refused("Highlight a take in the takes table (Tab) to modify it")
    return (yield from _modify(ctl, ctl.modifying(row, take)))


def _modify(ctl, row):
    made = yield from change_settings(ctl, row)
    if made is None:
        return Cancelled()
    return Run(lambda: ctl.modify(row, **made[1]))


@_refusing
def original(ctl, target):
    row = _row(ctl, target)
    yield Play(ctl.original(row), f"{ctl.base_label(row)}, the original")
    return Done()


@_refusing
def discard(ctl, target):
    row, take = _row(ctl, target), (target or {}).get("take")
    item = take is not None and ctl.take(row, take)
    if not item:
        return Refused("Highlight a take in the takes table (Tab) to discard it")
    if item["accepted"]:
        return Refused("This take is the voice in use. Use another take first, then discard this one"
                       + (f"; or {act('d')} removes the whole voice" if ctl.tries else ""))
    yield Confirm(f"Discard {take_words(item)} of {label(row)}? It cannot be brought back.",
                  title="Discard this take?", yes="Discard", no="Keep it", danger=True)
    return Run(lambda: ctl.discard(row, [take]))


@_refusing
def discard_others(ctl, target):
    row = _row(ctl, target)
    others = ctl.other_takes(row)
    if row.get("selected") is None:
        return Refused(f"None of the takes is in use yet: {act('a')} on the one you want first")
    if not others:
        return Refused(f"{label(row)} has no other take")
    yield Confirm(f"Discard {takes_word(len(others), 'other ')} of {label(row)}? The voice in use stays. The others "
                  "cannot be brought back.", title="Discard the other takes?", yes="Discard", no="Keep them", danger=True)
    return Run(lambda: ctl.discard(row, [item["candidate_id"] for item in others]))


# Editing a voice ---------------------------------------------------------------------------------


def _edit(ctl, target, field):
    row = _row(ctl, target)
    if field == "reference_text" and (row.get("tuning") or not row.get("derived_from")) and ctl.several_clips(row):
        draft = ctl.next_scripts(row)
        draft = yield Open("scripts", {"voice_id": row["voice_id"], "draft": draft},
                           title=f"Sample scripts — {label(row)}")
        if draft is None:
            return Cancelled()
        return Run(lambda: ctl.save_next_scripts(row, draft))
    title = ("Clone direction" if field == "prompt" and row.get("derived_from") else FIELDS[field])
    help_text = "Ctrl+S saves · Escape cancels"
    if field == "speech_traits":
        help_text = "Empty text means no traits for this character. " + help_text
    elif field == "accent":
        help_text = ("A short cue such as \"heavy Brooklyn accent\", said before every line in this voice; "
                     "empty means no cue for this voice. "
                     + ({"assigned": "Now the book's accent for this character's origin. ",
                        "description": "Now taken from the voice description. "}.get(row.get("accent_source"), ""))
                     + ("Pre-filled from the voice description. " if not row.get("accent")
                        and row.get("accent_suggestion") else "") + help_text)
        if row.get("accent_book"):
            # An earlier book's voice keeps that book's accent: a change is made there, never here alone.
            title = f"{FIELDS[field]} in {row['accent_book']}"
            help_text = (f"This voice is from {row['accent_book']}, so its accent is that book's: saving changes "
                         f"it in {row['accent_book']}, and this book (and any between) follow it. " + help_text)
    elif field == "pitch":
        if not row.get("derived_from"):
            return Refused("Only a changed voice (cloned from another voice) has a pitch shift")
        if tuned_pitch(row):
            return Refused(tuned_pitch(row)[:1].upper() + tuned_pitch(row)[1:])
        help_text = ("Semitones to shift the base voice's recording before cloning: negative is lower "
                     "(-4 to -6 turns a woman's voice boyish; the formants move a third as far and a lowered voice's intonation flattens), positive higher, 0 none. Drama 3 copies pitch "
                     "from the recording, so the clone direction alone cannot change it. Applies the next time "
                     "this voice is cloned (g). " + help_text)
    elif field == "prompt" and row.get("derived_from"):
        help_text = CLONE_HELP + " Applies the next time this voice is cloned (g). " + help_text
    elif field in {"prompt", "reference_text"}:
        help_text = "Applies the next time this voice is generated. " + help_text
    current = ctl.field_value(row, field) if field == "pitch" else row.get(field) or ""
    value = yield Text(f"{title} — {label(row)}", ctl.field_value(row, field), help=help_text,
                       single_line=field in {"accent", "pitch"},
                       validate=lambda value: ctl.validate_field(row, field, value))
    if value == current:
        return Cancelled()
    return Run(lambda: ctl.save_field(row, field, value))


@_refusing
def description(ctl, target):
    return (yield from _edit(ctl, target, "prompt"))


@_refusing
def script(ctl, target):
    return (yield from _edit(ctl, target, "reference_text"))


@_refusing
def pitch(ctl, target):
    return (yield from _edit(ctl, target, "pitch"))


@_refusing
def traits(ctl, target):
    return (yield from _edit(ctl, target, "speech_traits"))


@_refusing
def accent(ctl, target):
    return (yield from _edit(ctl, target, "accent"))


@_refusing
def sample_text(ctl, target):
    row = _row(ctl, target)
    draft = ctl.sample_text(row)
    draft = yield Open("sample_text", {"voice_id": row["voice_id"], "draft": draft},
                       title=f"Sample text — {label(row)}")
    if draft is None:
        return Cancelled()
    return Run(_notice(lambda: ctl.save_sample_text(row, draft),
                       "Saving the corrected words; the log says how it went"))


@_refusing
def effects(ctl, target):
    row = _row(ctl, target)
    draft = ctl.effects_draft(row)
    draft = yield Open("effects", {"voice_id": row["voice_id"], "draft": draft}, title=f"Effects — {label(row)}")
    if draft is None:
        return Cancelled()
    return Run(lambda: ctl.save_effects(row, draft))


@_refusing
def clips(ctl, target):
    row = _row(ctl, target)
    default = (getattr(ctl.session, "config", {}).get("casting") or {}).get("reference_clips", 3)
    value = yield Choice(f"Reference clips for {label(row)} (applies at the next generation)",
                         [("default", f"Default ({default})")] + [(count, f"{count} clip(s)") for count in (1, 2, 3)],
                         filterable=False)
    count = None if value == "default" else value
    return Run(lambda: ctl.set_clips(row, count))


# A person's notes, and descriptions revised by the model -----------------------------------------


@_refusing
def notes(ctl, target):
    row = _row(ctl, target)
    changed = ctl.changed_owner(row) is not None
    if row.get("member_of"):
        lead = ctl.row(row["member_of"])
        return Refused(f"Notes are about a character: add them to {label(lead) if lead else 'the group'}. "
                       f"To change how this one voice sounds, edit its description ({act('e')})")
    current = ctl.notes_text(row)
    help_text = ("What you know about this changed voice of a character. names: other names the book calls "
                 "it by, comma-separated (a later book's read gives lines by these names to this voice) · "
                 "notes: anything else about it. It is cloned from its main voice and takes its accent. "
                 "Empty clears notes inherited from an earlier book. Ctrl+S saves · Escape cancels"
                 ) if changed else (
                 "What you know about this character, even beyond what this book has revealed so far. "
                 "names: other or later names, comma-separated · gender · origin: where they come from · "
                 "notes: anything else about who they are or how they sound. Used for this character's accent "
                 "and voice description (sent to the analysis model as a description of the character, never "
                 "to the voice designer). Empty clears notes inherited from an earlier book. "
                 "Ctrl+S saves · Escape cancels")
    text = yield Text(f"Your notes — {label(row)}", current, help=help_text,
                      validate=lambda text: ctl.parse_notes(row, text))
    if text == current:
        return Cancelled()
    record = ctl.parse_notes(row, text)

    def save():
        ctl.save_notes(row, text)
        if record and row.get("accent_source") != "chosen" and not changed:
            ctl.log(f"{label(row)}'s accent is reassigned with your notes: by accents BOOK, or "
                    "before a render when the voice is already recorded.")
        if record and not row.get("derived_from"):
            return Done(value={"next": "follow_notes", "args": {"notes": text}})
        return None
    return Run(save)


@_refusing
def follow_notes(ctl, target, notes=None):
    """After notes are saved: ask the model to make the description agree with them (``notes``: their text)."""
    row = _row(ctl, target)
    record = ctl.parse_notes(row, ctl.notes_text(row) if notes is None else notes)
    yield Confirm("Ask the analysis model to revise this voice's description so it agrees with your "
                  "notes? You review the proposal before anything is saved; recordings are unchanged.",
                  title="Revise the description?")
    wait = ctl.ask_answer(lambda ready: ctl.follow_notes(row, record, ready))
    return (yield from _review(ctl, wait, "follow your notes"))


@_refusing
def instruct(ctl, target):
    row = ctl.row((target or {}).get("voice_id") or "")
    _not_blocked(ctl, "revise")
    scope = yield Choice("Revise which voices?", REVISE_SCOPES, filterable=False)
    if scope == "chosen":
        options = [(item["voice_id"], f"{label(item)} — "
                                      + (f"clone: {item.get('prompt') or ''}" if item.get("derived_from")
                                         else status)[:90])
                   for item, status, _ in ctl.visible() if item in ctl.revisable([item])]
        chosen = yield Multi("Revise which voices? (sent together)", options,
                             help="Space marks voices · Enter revises the marked ones (or the highlighted one) · "
                                  "Escape cancels")
        if not chosen:
            return Cancelled()
        rows = [ctl.row(voice_id) for voice_id in chosen if ctl.row(voice_id) is not None]
    else:
        rows = {"this": [row] if row else [],
                "untaken": [item for item in ctl.rows if item.get("selected") is None],
                "all": list(ctl.rows)}[scope]
    rows = ctl.revisable(rows)
    if not rows:
        return Refused("No voice of its own to revise there (a shared voice is revised through the voice it uses)")
    clones = sum(1 for item in rows if item.get("derived_from"))
    text = yield Text(
        f"How should {len(rows)} voice(s) change?" + (f" ({clones} cloned: their change is revised)" if clones else ""),
        "", help="e.g. \"Remove every mention of accent or regional speech; the accent cue adds it\", "
                 "\"make the women's voices lower\", \"make the young versions clearly younger than "
                 "their grown voices\". The voices are sent together, with each one's accent cue and, "
                 "for a clone, the voice it is cloned from. Names and descriptions go to the analysis "
                 "model. Ctrl+S sends · Escape cancels")
    if not text.strip():
        return Cancelled()
    wait = ctl.ask_answer(lambda ready: ctl.revise_descriptions(rows, text, ready))
    return (yield from _review(ctl, wait, text))


@_refusing
def refresh_prompt(ctl, target):
    row = _row(ctl, target)
    yield Confirm("Ask the analysis model to rewrite this voice's description and audition script? "
                  "Book text about this character is sent to the configured endpoint. "
                  "Recordings are unchanged.")
    return Run(lambda: ctl.refresh_prompt(row))


# Sharing, cloning and other books' voices --------------------------------------------------------


@_refusing
def share(ctl, target):
    row = _row(ctl, target)
    # Every voice of the series: this book's, then earlier books' characters this book lacks.
    choices = ctl.series_voices(row)
    by_id = {choice["voice_id"]: choice for choice in choices}
    target_id = yield Choice(f"Which voice should {label(row)} use?",
                             [(choice["voice_id"], choice["text"]) for choice in choices])
    return (yield from _use_voice_of(ctl, row, by_id[target_id]))


def _use_voice_of(ctl, row, other):
    """Give ``row`` another voice of the series (an entry of ``series_voices``)."""
    if other["earlier"]:
        _not_blocked(ctl, "take-in")
    taken = (f" {label(other)} joins this book's cast first (with no lines of its own)." if other["earlier"] else "")
    yield Confirm(f"{label(row)} will use {label(other)}'s recorded voice and, unless you chose "
                  f"{label(row)}'s accent yourself, its accent cue too ({act('A')} changes it for {label(row)} "
                  f"alone). No new sample is generated; {act('D')} undoes the sharing.{taken}")
    return Run(lambda: ctl.share(row, other))


@_refusing
def stop_sharing(ctl, target):
    row = _row(ctl, target)
    question = ctl.unshare_question(row)
    yield Confirm(question, title="Its own recording")
    return Run(lambda: ctl.stop_sharing(row))


@_refusing
def from_book(ctl, target):
    row = _row(ctl, target)
    wait = ctl.ask_answer(lambda ready: ctl.book_voice_options(row, ready))
    found = yield Wait(wait, title=f"Finding voices for {label(row)} in other books", lane="ask")
    if found is None:
        return Cancelled()  # the search failed: its job and the log say why
    choices, options = found
    if not choices:
        return Refused("No other book of this series has a voice of its own to give it")
    index = yield Choice(f"Which voice from another book should {label(row)} use?", choices,
                         help="Same names first · type to filter · Enter chooses · Escape cancels")
    return (yield from _use_book_voice(ctl, row, options[index]))


def _use_book_voice(ctl, row, option):
    """Give ``row`` a voice of another book (an option of ``book_voice_options``)."""
    plan = ctl.join_plan(row, option)
    if plan.merge is not None:
        _not_blocked(ctl, "merge", plan.paths)
    yield Confirm(plan.text + "\n\nSave this?",
                  title="Make them one character?" if plan.merge is not None else "Use a voice from another book?")
    return Run(lambda: ctl.join(row, plan))


# Shared voices: kept outside every book, for any book to use (``shared_voices``) ------------------


SHARED_NONE = "There are no shared voices yet. Publish, on a voice of any book, copies it there."
OPEN_SHARED = "Open the shared voices in cast: make new ones, new takes, accents…"
DESCRIBE_HELP = "Shown to whoever chooses a voice for another book: say how it sounds and what it suits."


def _shared(ctl, *, check_audio=True):
    """Every shared voice (a ``Wait``: checking each clip's audio takes a moment)."""
    voices, problem = yield Wait(lambda: ctl.shared_voices(check_audio=check_audio), title="Reading the shared voices",
                                 lane="ask")
    if problem:
        raise _Refusal(problem)
    return voices


def _shared_label(voice):
    """One shared voice on a line: name, accent, clip count and how it sounds, or why it cannot be used."""
    from .shared_voices import clips_words
    if voice["problem"]:
        return f"{display(voice['name'])} — cannot be used: {voice['problem']}"
    description = " ".join(display(voice["description"]).split())
    short = description if len(description) <= 110 else description[:110].rsplit(" ", 1)[0] + "…"
    return (f"{display(voice['name'])} — {display(voice['accent']) or 'no accent'}, "
            f"{clips_words(clip_count(voice))} — {short}")


def _shared_help(voice):
    """A shared voice in full, under its menu."""
    from .shared_voices import clips_words, source_words
    if voice["problem"]:
        return f"This voice cannot be used: {voice['problem']}."
    return (f"{display(voice['description'])}\n\nAccent: {display(voice['accent']) or 'none'} · "
            f"{clips_words(clip_count(voice))} · {display(source_words(voice))}"
            " · Space stops a playing clip")


def _listening(voice):
    """The menu entries that play a shared voice: every clip in order, or one of them with its words."""
    texts = scripts(voice)
    if len(texts) == 1:
        return [("clip-0", f"Listen: “{display(texts[0])}”")]
    return [("clips", f"Listen to all {len(texts)} clips")] + [
        (f"clip-{index}", f"Listen to clip {index + 1}: “{display(text)}”") for index, text in enumerate(texts)]


def _listen(voice, choice):
    """Play what a ``_listening`` entry names."""
    name = display(voice["name"])
    paths = [clip["reference_audio"] for clip in clips_of_voice(voice)]
    if choice == "clips":
        yield Play(paths, name)
    else:
        index = int(choice.removeprefix("clip-"))
        yield Play(paths[index], f"{name}, clip {index + 1}" if len(paths) > 1 else name)


def _free_name(voices, besides=None):
    """Checks a typed name: valid, and no other shared voice's."""
    from .shared_voices import check_name

    def check(value):
        name = check_name(value)
        if any(voice["id"] != besides and voice["name"].casefold() == name.casefold() for voice in voices):
            raise ValueError(f"There is already a shared voice named “{name}”; choose another name")
    return check


@_refusing
def publish(ctl, target):
    from .shared_voices import check_description, check_name, clips_words
    row = _row(ctl, target)
    words = ctl.words_to_confirm(row)
    if words is not None:
        words = yield Open("sample_text", {"voice_id": row["voice_id"], "draft": words},
                           title=f"Sample text — {label(row)}")
        if words is None:
            return Cancelled()
    found = ctl.shareable(row, words)
    voices = yield from _shared(ctl, check_audio=False)
    replaced = None
    same = next((voice for voice in voices if not voice["problem"]
                 and same_recording(voice, found["recording_sha256"])), None)
    if same is not None:
        again = yield Choice(
            f"This recording is already a shared voice, “{display(same['name'])}”",
            [("update", f"Publish it again in place of “{display(same['name'])}”"),
             ("new", "Publish it as another shared voice too")], filterable=False)
        replaced = same if again == "update" else None
    name = replaced["name"] if replaced else found["name"]
    accent = f"its accent ({display(found['accent'])})" if found["accent"] else "no accent cue (it has none)"
    while True:
        name = check_name((yield Text(
            f"Name for this shared voice — {label(row)}, {clips_words(len(found['recording']))}", name, single_line=True,
            validate=_free_name(voices, besides=replaced["id"]) if replaced else check_name,
            help="What people look for when they choose a voice for another book, whatever character it was here. "
                 f"Copied with it: the words each clip reads and {accent}. Ctrl+S goes on · Escape cancels")))
        taken = None if replaced else next((voice for voice in voices
                                            if voice["name"].casefold() == name.casefold()), None)
        if taken is None:
            break
        choice = yield Choice(f"There is already a shared voice named “{display(taken['name'])}”",
                              [("rename", "Choose another name"), ("replace", f"Replace it: {_shared_label(taken)}")],
                              filterable=False, help="A replaced voice is deleted from the shared voices; books that "
                                                     "use it keep their own copy")
        if choice == "replace":
            replaced = taken
            break
    description = check_description((yield Text(
        f"Describe “{display(name)}”", same["description"] if replaced and replaced is same else found["description"],
        validate=check_description, help=DESCRIBE_HELP + " Ctrl+S publishes · Escape cancels")))
    return Run(lambda: ctl.publish_shared(row, found, name, description, replaced["id"] if replaced else None,
                                          words))


@_refusing
def import_voice(ctl, target):
    row = _row(ctl, target)
    reason = ctl.import_refused(row)
    if reason:
        return Refused(reason)
    voices = yield from _shared(ctl)
    if not voices:
        return Refused(SHARED_NONE)
    while True:
        chosen = yield Choice(f"Which shared voice should {label(row)} use?",
                              [Option(voice["id"], _shared_label(voice), disabled=bool(voice["problem"]))
                               for voice in voices],
                              help="Choosing one lets you listen before it is used · type to filter · Escape cancels")
        voice = next(voice for voice in voices if voice["id"] == chosen)
        while True:
            choice = yield Choice(display(voice["name"]),
                                  [*_listening(voice), ("use", f"Use this voice for {label(row)}"),
                                   ("back", "Back to the shared voices")],
                                  filterable=False, help=_shared_help(voice))
            if choice in {"use", "back"}:
                break
            yield from _listen(voice, choice)
        if choice == "use":
            break
    return (yield from _use_shared(ctl, row, voice))


def _use_shared(ctl, row, voice):
    """Give ``row`` a shared voice."""
    reason = ctl.import_refused(row)
    if reason:
        return Refused(reason)
    yield Confirm(ctl.import_text(row, voice), title=f"Use “{display(voice['name'])}” for {label(row)}?")
    return Run(lambda: ctl.import_shared(row, voice))


@_refusing
def shared_library(ctl, target):
    from .shared_voices import check_description, check_name
    voices = yield from _shared(ctl)
    while True:
        chosen = yield Choice("Shared voices", [("", OPEN_SHARED)] + [(voice["id"], _shared_label(voice)) for voice in voices],
                              help=("" if voices else SHARED_NONE + " ") + "Voices any book can use: Import, on a voice of a book, gives it one · type to filter · "
                                   "Enter opens · Escape closes")
        if chosen == "":
            return Done(value={"cast": "shared"})  # each front end opens it its own way
        voice = next(voice for voice in voices if voice["id"] == chosen)
        name = display(voice["name"])
        while True:
            entries = [] if voice["problem"] else [*_listening(voice), ("name", "Change its name"),
                                                   ("description", "Change its description")]
            choice = yield Choice(name, [*entries, ("remove", "Remove it from the shared voices"),
                                         ("back", "Back to the shared voices")],
                                  filterable=False, help=_shared_help(voice))
            if not choice.startswith("clip"):
                break
            yield from _listen(voice, choice)
        if choice != "back":
            break
    if choice == "name":
        new = check_name((yield Text(f"New name for “{name}”", voice["name"], single_line=True,
                                     validate=_free_name(voices, besides=voice["id"]),
                                     help="Books that use this voice are not changed. Ctrl+S saves · Escape cancels")))
        return Cancelled() if new == voice["name"] else Run(lambda: ctl.edit_shared(voice, name=new))
    if choice == "description":
        text = check_description((yield Text(f"Describe “{name}”", voice["description"], validate=check_description,
                                             help=DESCRIBE_HELP + " Ctrl+S saves · Escape cancels")))
        return Cancelled() if text == voice["description"] else Run(lambda: ctl.edit_shared(voice, description=text))
    yield Confirm(f"Remove “{name}” from the shared voices? Its clips there are deleted and cannot be brought back. "
                  "Books that already use it keep their own copy.", title="Remove this shared voice?", yes="Remove",
                  no="Keep it", danger=True)
    return Run(lambda: ctl.remove_shared(voice))


@_refusing
def clone(ctl, target):
    row = _row(ctl, target)
    choices = ctl.clone_options(row)
    by_id = {choice["voice_id"]: choice for choice in choices}
    options = [(choice["voice_id"], choice["text"]) for choice in choices]
    chosen_clone = bool(row.get("derived_from"))  # only a person's clone gets this far
    if chosen_clone:
        options = [("", "Stop cloning: design this voice from its own description")] + options
    if not options:
        return Refused("No voice made on its own to clone from")
    base_id = yield Choice(f"Clone {label(row)} from which voice?", options)
    if base_id == "":
        yield Confirm(f"{label(row)} will be designed from its own description again; "
                      "its current recording stays in use until a new one is accepted.")
        return Run(lambda: ctl.stop_cloning(row))
    base = by_id[base_id]
    if base["earlier"]:
        _not_blocked(ctl, "take-in")
    text = yield Text(f"How should {label(row)} differ from {label(base)}'s voice?",
                      row["prompt"] if chosen_clone else "",
                      help=CLONE_HELP + " g then clones it from that voice's recording; its accent follows "
                                        "that voice unless you choose one (A). Ctrl+S saves · Escape cancels")
    if not text.strip():
        return Cancelled()
    return Run(lambda: ctl.clone(row, base, text))


# Characters: one character, another name ---------------------------------------------------------


@_refusing
def merge(ctl, target):
    row = _row(ctl, target)
    _not_blocked(ctl, "merge")
    options = ctl.merge_options(row)
    if not options:
        return Refused("No other character to merge with")
    other_id = yield Choice(f"Which character is the same character as {label(row)}?", options)
    # An earlier book's character has no row here; its ID stands for it (and it is always kept).
    other = ctl.row(other_id) or other_id
    plan = ctl.merge_plan(row, other)
    _not_blocked(ctl, "merge", [book.path for book in plan.books])
    if not (plan.fixed or getattr(plan, "into", "")):
        # Otherwise a character from an earlier book, or the owner of the chosen changed voice, is always kept.
        kept, absorbed = ctl.row(plan.kept["voice_id"]), ctl.row(plan.absorbed["voice_id"])
        survivors = [(kept["voice_id"], f"Keep {label(kept)} — {plan.kept_voice}, {plan.kept_lines} line(s) "
                                        f"({kept['voice_id']}; suggested because {plan.reason})"),
                     (absorbed["voice_id"], f"Keep {label(absorbed)} — {plan.absorbed_voice}, "
                                            f"{plan.absorbed_lines} line(s) ({absorbed['voice_id']})")]
        voice_id = yield Choice("Which entry is kept, with its voice, description and accent?", survivors,
                                filterable=False)
        if voice_id != kept["voice_id"]:
            plan = ctl.merge_plan(row, other, keep=absorbed)
    yield Confirm(plan.text + "\n\nSave this merge?", title="Merge characters?")
    return Run(lambda: ctl.merge(plan))


@_refusing
def remove_voice(ctl, target):
    row = _row(ctl, target)
    _not_blocked(ctl, "remove")
    removals = yield from _removals(ctl)
    return (yield from _remove(ctl, removals, [row["voice_id"]]))


def _removals(ctl):
    """What this book and the later ones need (seconds in a long series)."""
    title = "Checking which voices this book and the later ones use"
    ctl.log(title + "…")
    return (yield from _found(ctl.removals, title))


def _remove(ctl, removals, voice_ids):
    """Plan these voices' deletion, ask, then delete them."""
    plan = yield from _found(lambda: removals.plan(voice_ids), "Preparing the deletion")
    yield Confirm(plan.text, title="Delete this voice?" if len(voice_ids) == 1 else "Delete these voices?",
                  yes="Delete", no="Keep", danger=True)
    return Run(lambda: ctl.remove_voices(plan))


@_refusing
def remove_unused(ctl, target=None):
    _not_blocked(ctl, "remove")
    removals = yield from _removals(ctl)
    found, kept = yield from _found(removals.unused, "Finding the unused voices")
    from .voice_removal_command import kept_lines
    stay = "\n".join(kept_lines(kept))
    if not found:
        return Refused("\n".join(filter(None, ["There are no unused voices that started in this book.", stay])))
    here = (target or {}).get("voice_id")
    if len(found) > 1:
        which = yield Choice(f"{len(found)} voices that started in this book have no line in it. Delete which?"
                             + (f"\n{stay}" if stay else ""),
                             [("chosen", "The ones I choose…"), ("all", f"All {len(found)}")], filterable=False)
        if which == "all":
            return (yield from _remove(ctl, removals, [voice_id for voice_id, _, _ in found]))
    chosen = yield Multi(f"Delete which of this book's unused voices ({len(found)})?",
                         [Option(voice_id, display(name), display(text)) for voice_id, name, text in found],
                         selected=[voice_id for voice_id, _, _ in found if voice_id == here], minimum=1, order="options",
                         help="Space marks voices · Enter goes on with the marked ones (or the highlighted one) · "
                              "Escape cancels. You confirm before anything is deleted.")
    return (yield from _remove(ctl, removals, chosen))


@_refusing
def level_samples(ctl, target=None):
    from .reference_levels import TARGET_LUFS
    found, earlier = yield from _found(ctl.session.uneven_samples, "Measuring how loud each voice's sample is")
    stay = (f"{earlier} more voice(s) come from an earlier book: level them in that book's cast." if earlier else "")
    if not found:
        return Refused("\n".join(filter(None, ["This cast's own voice samples are all at one loudness already.", stay])))
    options = []
    for item in found:
        users = [row for row in ctl.rows if (row.get("canonical_voice_id") or row["voice_id"]) == item["voice_id"]]
        passages = sum(row.get("passages") or 0 for row in users)
        options.append(Option(
            item["voice_id"], ", ".join(label(row) for row in users) or item["voice_id"],
            f"now {item['lufs']:.0f} LUFS: {abs(item['gain_db']):.0f} dB {'louder' if item['gain_db'] > 0 else 'quieter'}"
            + (f"; {passages} passage(s) render again" if passages else "")))
    chosen = yield Multi(
        f"Bring which voice samples to one loudness ({TARGET_LUFS:.0f} LUFS)?", options,
        selected=[item["voice_id"] for item in found], minimum=1, order="options",
        help="Drama 3 speaks about as loud as the sample it copies. Only the level changes, but every line already "
             "rendered in a voice you mark is rendered again; the recording it has now stays among its takes."
             + (f" {stay}" if stay else "") + " Space marks voices · Enter levels the marked ones · Escape cancels")
    return Run(lambda: ctl.level_samples(chosen))


@_refusing
def lines(ctl, target):
    row = _row(ctl, target, read_only=True)
    return Done(detail=ctl.lines_text(row), detail_title=f"{label(row)}'s lines")


@_refusing
def rename(ctl, target):
    row = _row(ctl, target)
    _not_blocked(ctl, "rename")
    current = ctl.rename_value(row)
    changed = ctl.changed_owner(row) is not None
    name = yield Text(f"New name — {label(row)}", current, single_line=True,
                      help=("The name the book gives this changed voice (an inner dragon's name, say); a later "
                            "book's read gives lines by it to this voice. " if changed
                            else "The name as the book spells it. ") + "Ctrl+S saves · Escape cancels",
                      validate=lambda value: ctl.rename_plan(row, value))
    if not name.strip():
        return Cancelled()
    plan = ctl.rename_plan(row, name)
    yield Confirm(plan.text + "\n\nSave this name?",
                  title="Name the changed voice?" if changed else "Rename character?")
    return Run(lambda: ctl.rename(plan))


# A group heard as several voices -----------------------------------------------------------------


def _murmur(ctl, row, choice):
    """A crowd murmur choice of the group menu (``murmur_choices``): made, heard and looked into here."""
    if choice in {"bed-make", "bed-remake"}:
        return Run(_notice(lambda: ctl.make_murmur(row, fresh=choice == "bed-remake"),
                           "Recording the murmur; the log says how it went"))
    if choice == "bed-hear":
        yield Play(ctl.bed_audio(row), f"{label(row)}'s murmur")
        return Done()
    if choice == "bed-why":
        return Done(detail=murmur_text(row["murmurs"]).replace("; ", "\n\n"),
                    detail_title=f"{label(row)}'s crowd murmur")
    takes = ctl.murmur_takes(row)
    if not takes:
        return Refused("No line of its murmur has takes yet")
    number = 0
    if len(takes) > 1:
        number = yield Choice(f"Which line of {label(row)}'s murmur?",
                              [(number, entry["label"]) for number, entry in enumerate(takes)])
    entry = takes[number]
    chosen = yield Open("murmur_takes", {"voice_id": row["voice_id"], "label": entry["label"],
                                         "review": entry["review"]}, title=f"Takes — {entry['label']}")
    if chosen is None:
        return Cancelled()

    def use():
        entry["review"].accept(chosen["attempt"])
        ctl.refresh()
        return Done("Take chosen; make the murmur (C) to build it with this take")
    return Run(use)


@_refusing
def ensemble(ctl, target):
    from ..ensembles import DEFAULT_RECIPES
    from .cast_tui_model import MODE_WORDS
    row = _row(ctl, target)
    if row.get("member_of"):
        lead = ctl.row(row["member_of"])
        return Refused(f"This is one of {label(lead) if lead else 'a group'}'s voices; choose the group to change them")
    shown = ctl.ensemble_view(row)
    listen = bool(shown["ensemble"] and shown["ensemble"].get("members"))
    # Say why a save would be refused before any menu opens, unless there is something to listen to.
    if not listen:
        _not_blocked(ctl, "ensemble")
    quote = f" The book: “{shown['evidence'][0]}”." if shown["evidence"] else ""
    # A group is first offered voices of its own: the count and way of speaking the book suggests.
    proposal = " (proposed from the book)" if (shown["group"] or {}).get("proposed_voices") else ""
    start = [("own", f"Give it its own {shown['voices']} voices, {shown['mode']}{proposal}"),
             ("set", "Choose how many voices and how they speak"), ("single", "Keep it as one voice")]
    if listen:
        start = [("hear", "Listen to a line in all its voices"), ("murmur", "Listen to its murmur"),
                 ("set", "Change its voices"), ("single", "Keep it as one voice")]
    if shown.get("earlier_setup"):
        # How a person set this group up in an earlier book, offered first (book 4's four crones in book 5).
        start.insert(1 if listen else 0, ("earlier", f"As in {shown['earlier_setup']['book']}: "
                                                     f"{shown['earlier_setup']['text']}"))
    start[len(start) - 2:len(start) - 2] = murmur_choices(row.get("murmurs") or [])
    if shown.get("earlier"):
        # A character an earlier book cast in one voice keeps one voice: only undoing a setup is offered.
        start = [choice for choice in start
                 if choice[0] in {"hear", "murmur", "single", "earlier"} or choice[0].startswith("bed-")]
        if not (shown["group"] or shown["ensemble"]):
            return Refused(f"{shown['name']} is one voice in {shown['earlier']}; a character from an earlier "
                           "book of the series keeps one voice")
    choice = yield Choice(f"{shown['name']}: one voice or several?{quote}", start, filterable=False)
    if choice.startswith("bed-"):
        return (yield from _murmur(ctl, row, choice))
    if choice in {"hear", "murmur"}:
        wait = ctl.ask_answer(lambda ready: ctl.hear_ensemble(row, murmur=choice == "murmur", play=ready))
        made = yield Wait(wait, title=f"Making {label(row)}'s preview", lane="ask")
        if made is None:
            return Cancelled()
        yield Play(made[0], made[1])
        return Done()
    _not_blocked(ctl, "ensemble")
    if choice in {"earlier", "single"}:
        plan = ctl.ensemble_earlier(row) if choice == "earlier" else ctl.ensemble_decline(row)
        yield Confirm(plan.summary + "\n\nSave?", title="As in an earlier book" if choice == "earlier" else "One voice")
        return Run(lambda: ctl.save_ensemble(plan))
    voices, mode, mix, members = shown["voices"], shown["mode"], shown["mix"], []
    if choice == "set":
        proposed = (shown["group"] or {}).get("proposed_voices")
        voices = yield Choice(f"How many voices for {shown['name']}, this one included?",
                              [(count, f"{count} voices" + (" (proposed from the book)" if count == proposed else "")
                                + (" (now)" if shown["ensemble"] and count == shown["ensemble_voices"] else ""))
                               for count in range(2, 9)],
                              filterable=False, help="Enter chooses · Escape cancels")
        modes = [(mode, f"{mode}: {MODE_WORDS[mode]}") for mode in MODE_WORDS if mode != "single"]
        modes.sort(key=lambda item: item[0] != shown["mode"])
        mode = yield Choice(f"How do the {voices} voices speak?", modes, filterable=False)
        mix = None
        recipes = {"unison": ("tight", "loose", "crowd"), "staggered": ("swell", "babble", "echo"),
                   "layered": ("lead",)}.get(mode)
        if recipes:
            mix = yield Choice("How are they mixed?",
                               [("default", f"Default ({DEFAULT_RECIPES[mode]})")] + [(name, name) for name in recipes],
                               filterable=False)
            mix = None if mix == "default" else mix
        if shown["choosable"]:
            # Its own voices unless a person says some are characters the cast already has (the twins).
            whose = "named"
            if not shown["named_members"]:
                whose = yield Choice(f"Whose voices are {shown['name']}'s?",
                                     [("own", f"{voices - 1} new voice(s) of its own, beside this one"),
                                      ("named", "Some of them are characters in the cast (e.g. the twins)")],
                                     filterable=False)
            if whose == "named":
                options = [(None, "None of them: new voices for the group")] + [
                    (voice_id, f"{name} ({voice_id})" + (f"   {shown['notes'][voice_id]}"
                                                          if voice_id in shown.get("notes", {}) else ""))
                    for voice_id, name in shown["choosable"]]
                members = yield Multi(
                    f"Which characters in the cast are among the {voices} voices? Space marks several; choosing "
                    f"{voices} makes them the whole group, without {shown['name']}'s own voice", options,
                    selected=shown["named_members"])
                members = [member for member in members if member is not None]
    plan = ctl.ensemble_plan(row, voices=voices, mode=mode, mix=mix, named=members)
    yield Confirm(plan.summary + ". New voices are added to the cast to design and accept before rendering.\n\nSave?",
                  title="Several voices")
    return Run(lambda: ctl.save_ensemble(plan))


# Many voices at once ------------------------------------------------------------------------------


@_refusing
def bulk(ctl, target=None):
    missing, untaken = ctl.bulk_rows("missing"), ctl.bulk_rows("untaken")
    scope = yield Choice("Generate many voices",
                         [("missing", f"Every voice with no voice yet ({len(missing)})"),
                          *([] if ctl.tries else [
                              ("untaken", f"Every voice without an accepted take ({len(untaken)}); saved verified takes "
                                          "are used first")]),
                          ("chosen", "Voices I choose…")], filterable=False)
    voice_ids = ()
    if scope == "chosen":
        voice_ids = yield Multi("Generate which voices?",
                                [(row["voice_id"], f"{label(row)} — {status}") for row, status, _ in ctl.visible()],
                                help="Space marks voices · Enter generates the marked ones (or the highlighted one) "
                                     "· Escape cancels")
        if not voice_ids:
            return Cancelled()
    rows = ctl.bulk_rows(scope, voice_ids)
    if not rows:
        return Refused("No voice to generate there")
    undecided = ctl.undecided_accents(rows)
    if undecided:
        ctl.log(f"Not generated: {', '.join(undecided[:8])} {'has' if len(undecided) == 1 else 'have'} "
                f"no accent yet. Press {act('v')} to review the accent plan, then generate.", "warning")
        return Refused(f"Decide accents first ({len(undecided)} without one): press {act('v')}")
    if scope == "untaken":
        _require_installed(ctl, (getattr(ctl.session, "config", {}).get("voice_design") or {}).get("type"))
        yield Confirm(f"Prepare {len(rows)} voice(s) without an accepted take? Saved verified takes are used "
                      "first; the rest are generated with the default designer.", title="Generate many voices?")
        return Run(lambda: ctl.bulk_generate(scope))
    designer = yield from _designer(ctl, f"Generate {len(rows)} voice(s) with")
    replaced = [label(row) for row in rows if row.get("selected") is not None]
    warning = (f" The accepted take of {len(replaced)} of them ({', '.join(replaced[:4])}"
               f"{'…' if len(replaced) > 4 else ''}) is replaced by the new one; old takes stay."
               if replaced and not ctl.tries else "")
    yield Confirm(f"Generate {len(rows)} voice(s) {DESIGNERS[designer]}?{warning}", title="Generate many voices?")
    return Run(lambda: ctl.bulk_generate(scope, voice_ids, designer))


# Other screens: the accent plan and a name's pronunciation ---------------------------------------


def accents(ctl, target=None):
    yield Open("accents", {}, title="Accents")
    return Done()


@_refusing
def pronounce(ctl, target):
    row = _row(ctl, target)
    options = [(word, f"{word} — {reading}") for word, reading in (row.get("pronunciations") or {}).items()]
    options.append((TYPE_WORD, "Another word…"))
    word = yield Choice(f"Pronounce a name of {label(row)}", options, filterable=False)
    if word == TYPE_WORD:
        word = yield Text("Which word?", "", single_line=True,
                          help="One word as the book writes it, e.g. Zandramas. Enter opens it · Escape cancels",
                          validate=lambda text: ctl.pronounce_command(row, text))
        if not word:
            return Cancelled()
    ctl.pronounce_command(row, word)  # refused here, before anything opens
    yield Open("pronounce", {"word": word, "voice_id": row["voice_id"]}, title=f"Pronounce {word}")
    return Done()


# Jobs ---------------------------------------------------------------------------------------------


@_refusing
def retry(ctl, target):
    target = target or {}
    job = ctl.failure_to_retry(target.get("job"), target.get("voice_id"))
    if job is None:
        return Refused("No failed job to retry")
    return Run(lambda: ctl.retry(job.job_id))


@_refusing
def cancel_job(ctl, target):
    target = target or {}
    if target.get("job") is not None:
        job_id = int(target["job"])
        cancel = lambda: ctl.cancel(job_id=job_id)  # noqa: E731
    else:
        row = _row(ctl, target)
        cancel = lambda: ctl.cancel(row=row)  # noqa: E731

    def run():
        cancelled = cancel()
        return Done(f"Cancelled {len(cancelled)} job(s)") if cancelled else None
    return Run(run)


@_refusing
def unload_model(ctl, target):
    """Free the speech model's memory now; it loads again when a voice, a render or a preview next asks for it."""
    return Run(ctl.unload_speech_model)


def _has_model(ctl, target=None):
    return not target or ctl.speech_model is not None


# The registry -------------------------------------------------------------------------------------


def _found(work, title):
    """``work()``'s result, computed off the screen; its error ends the flow with its words."""
    def run():
        try:
            return work(), None
        except ERRORS as error:
            return None, described(error)
    value, problem = yield Wait(run, title=title, lane="ask")
    if problem:
        raise _Refusal(problem)
    return value


# Trying a voice on lines of the book (``voice_trial``) ----------------------------------------------


def _take_words(item):
    said = ["its voice now"] if item["accepted"] else []
    if item["verified"] != "yes":
        said.append("failed verification" if item.get("rejected") else item["verified"])
    said += [word for word in (item["created"], item["designer"]) if word]
    return f"Take {item['candidate_id'][:12]} — {', '.join(said)}"


def _take_source(ctl, row, take):
    rejected = ctl.rejected_take(row, take)
    return ({"kind": "failed", "take": take, "attempt_file": rejected["attempt_file"]} if rejected is not None
            else {"kind": "take", "take": take})


def _this_take(ctl, row, take):
    return _take_source(ctl, row, take), (None if take == _accepted(row) else
                                          lambda: accept(ctl, {"voice_id": row["voice_id"], "take": take}))


def _voice_to_try(ctl, row, take):
    """``(source, how it is given to row)`` of the voice a person chooses to try; the highlighted ``take`` is offered first."""
    name = label(row)
    takes = [("take", item["candidate_id"], _take_words(item)) for item in
             sorted(candidate_rows(row), key=lambda item: item["candidate_id"] != take)]
    chosen = yield Choice(
        f"Which voice do you want to try for {name}?",
        [((kind, value), words) for kind, value, words in takes]
        + [(("shared", ""), "A shared voice…"), (("cast", ""), "Another voice of this cast…"),
           (("book", ""), "A voice from another book of the series…")],
        help="It speaks lines of the book as a render would; nothing in the book changes · Escape cancels")
    kind, value = chosen
    if kind == "take":
        return _this_take(ctl, row, value)
    if kind == "shared":
        voices = yield from _shared(ctl)
        if not voices:
            raise _Refusal(SHARED_NONE)
        index = yield Choice(f"Which shared voice do you want to try for {name}?",
                             [Option(voice["id"], _shared_label(voice), disabled=bool(voice["problem"])) for voice in voices],
                             help="Type to filter · Escape cancels")
        voice = next(voice for voice in voices if voice["id"] == index)
        return ({"kind": "shared", "id": voice["id"], "sha256": voice["sha256"]}, lambda: _use_shared(ctl, row, voice))
    if kind == "cast":
        # An earlier book's character is tried from its book, where its accent is known.
        others = [other for other in ctl.series_voices(row) if not other["earlier"]
                  and (ctl.row(other["voice_id"]) or {}).get("selected")]
        if not others:
            raise _Refusal("No other voice of this cast has an accepted take yet")
        index = yield Choice(f"Which voice do you want to try for {name}?",
                             [(other["voice_id"], other["text"]) for other in others],
                             help="Type to filter · Escape cancels")
        other = next(other for other in others if other["voice_id"] == index)
        return {"kind": "cast", "voice_id": index}, lambda: _use_voice_of(ctl, row, other)
    options = yield from _found(lambda: ctl.session.book_voice_options(row["voice_id"]),
                                f"Finding voices for {name} in other books")
    if not options:
        raise _Refusal("No other book of this series has a voice of its own to try")
    index = yield Choice(f"Which voice from another book do you want to try for {name}?",
                         [(index, f"{option['label']} — {option['book']}  ({option['voice_id']})")
                          for index, option in enumerate(options)],
                         help="Same names first · type to filter · Escape cancels")
    return {"kind": "book", "option": options[index]}, lambda: _use_book_voice(ctl, row, options[index])


def _accepted(row):
    return next((item["candidate_id"] for item in candidate_rows(row) if item["accepted"]), None)


def _line_option(line):
    from ..spoken_text import effective_delivery
    direction = effective_delivery(line["row"])
    text = display(" ".join(line["text"].split()))
    return Option(line["segment_id"], f"Chapter {line['chapter']}: {text if len(text) <= 160 else text[:159] + '…'}"
                  + (f"  [{display(direction)}]" if direction else ""))


def _choose_lines(lines, title):
    from .voice_trial import MAX_LINES
    chosen, note = [], ""
    while True:
        chosen = yield Multi(title, [_line_option(line) for line in lines], selected=chosen, minimum=1, order="options",
                             too_few="Choose at least one line",
                             help=f"{note}Up to {MAX_LINES} lines; each hears the ones before it, as in the book · "
                                  "type to filter · Escape cancels")
        if len(chosen) <= MAX_LINES:
            return chosen
        note = f"You chose {len(chosen)}. "


def _lines_to_try(ctl, row):
    from .voice_trial import suggested
    name = label(row)
    own = yield from _found(lambda: ctl.trial_lines(voice_id=row["voice_id"]), f"Reading {name}'s lines")
    best = suggested(own)
    choice = yield Choice("Which lines do you want to hear?", [
        *([("suggested", f"{len(best)} of {name}'s lines that differ most in how they are said")] if len(best) > 1 else []),
        *([("own", f"Choose from {name}'s {len(own)} line(s)…")] if own else []),
        ("other", "Another character's lines…"), ("chapter", "Lines of one chapter, whoever says them…")],
        filterable=False, help="Escape cancels")
    if choice == "suggested":
        return best
    if choice == "own":
        return (yield from _choose_lines(own, f"Which of {name}'s lines?"))
    if choice == "other":
        others = [other for other in ctl.rows if other["voice_id"] != row["voice_id"] and other.get("passages")]
        if not others:
            raise _Refusal("No other character has lines in this book")
        other_id = yield Choice("Whose lines?", [(other["voice_id"], f"{label(other)} — {other['passages']} line(s)")
                                                 for other in others], help="Type to filter · Escape cancels")
        lines = yield from _found(lambda: ctl.trial_lines(voice_id=other_id), "Reading the lines")
        title = f"Which of {label(ctl.row(other_id))}'s lines?"
    else:
        chapters = ctl.session.bundle["chapters"]
        number = yield Choice("Which chapter?", [(index, f"{index}. {display(item['entry']['title'])}")
                                                 for index, item in enumerate(chapters, 1)],
                              help="Type to filter · Escape cancels")
        lines = yield from _found(lambda: ctl.trial_lines(chapter=number), "Reading the chapter")
        title = f"Which lines of chapter {number}?"
    if not lines:
        raise _Refusal("There are no lines to hear there (ignored lines are left out)")
    return (yield from _choose_lines(lines, title))


@_refusing
def try_voice(ctl, target):
    """Hear lines of the book in any voice, changing nothing. ``target["segments"]``: the lines, chosen where the book is read."""
    from .voice_trial import MAX_LINES
    row = _row(ctl, target)
    if len(target.get("segments") or ()) > MAX_LINES:
        return Refused(f"A trial speaks at most {MAX_LINES} lines; you chose {len(target['segments'])}")
    source, use = yield from _voice_to_try(ctl, row, target.get("take"))
    return (yield from _try(ctl, row, source, use, target.get("segments")))


@_refusing
def try_take(ctl, target):
    """Hear lines of the book in one of the voice's takes, changing nothing."""
    row = _row(ctl, target)
    source, use = _this_take(ctl, row, target["take"])
    return (yield from _try(ctl, row, source, use))


def _try(ctl, row, source, use, segments=None):
    lines = segments or (yield from _lines_to_try(ctl, row))
    trial = yield from _found(lambda: ctl.voice_trial(row, source, lines), "Preparing the lines")
    trial.usable = use is not None
    answer = yield Open("trial", {"voice_id": row["voice_id"], "trial": trial},
                        title=f"{display(trial.tried['name'])}, tried for {label(row)}")
    if answer != "use" or use is None:
        return Cancelled()
    return (yield from use())


def _in_book(ctl, target=None):
    """A voice of this book is highlighted (an earlier book's character, listed by H, is only listened to)."""
    if not target:
        return True
    row = ctl.row(target.get("voice_id") or "")
    return row is not None and not row.get("earlier_book")


def _has_take(ctl, target=None):
    return not target or (target.get("take") is not None and _in_book(ctl, target))


def _made_again(ctl, target):
    """What generating is called on a voice's own page: a changed voice says what it starts from."""
    row = ctl.row(target.get("voice_id") or "")
    if row is None or row.get("earlier_book"):
        return None
    tried = row.get("selected") is not None or row.get("candidates")
    if row.get("derived_from"):
        return f"{'Try again' if tried else 'Make it'} from {ctl.base_label(row)}"
    return "Make another take" if tried and ctl.tries else None


def _with_changed_take(ctl, target=None):
    """The take was made from another recording, which is still there to start from again."""
    if not target:
        return True
    if not _has_take(ctl, target):
        return False
    try:
        return bool(ctl.settings_of(ctl.row(target["voice_id"]), target["take"]))
    except ValueError:
        return False


def _with_own_take(ctl, target=None):
    return not target or (_has_take(ctl, target)
                          and ctl.modify_refused(ctl.row(target["voice_id"]), target["take"]) is None)


def _with_others(ctl, target=None):
    if not target:
        return True
    row = ctl.row(target.get("voice_id") or "")
    return row is not None and not row.get("earlier_book") and row.get("selected") is not None and bool(ctl.other_takes(row))


def _own_unused(ctl, target=None):
    """A voice that started in this book and has no line in it (H lists them)."""
    if not target:
        return True
    row = ctl.row(target.get("voice_id") or "")
    return (row is not None and bool(row.get("unused")) and not row.get("earlier_book")
            and ctl.from_earlier_book(row["voice_id"]) is None)


def _with(**fixed):
    def available(ctl, target=None):
        if not target:
            return True
        row = ctl.row(target.get("voice_id") or "")
        return row is not None and not row.get("earlier_book") and all(
            bool(row.get(key)) == value for key, value in fixed.items())
    return available


FLOWS = registry(
    FlowSpec("play", "Play", play, scope="voice", keys="enter,p",
             help="Play the highlighted take in Takes, else the accepted take"),
    FlowSpec("generate", "Generate", generate, scope="voice", keys="g",
             help="Generate a new voice; choose the designer (a changed voice: make it from its main "
                  "voice with Drama 3, ZONOS3-Mini's dials or an instruction to ZONOS3-Small)", available=_in_book,
             label_on=_made_again),
    FlowSpec("accept", "Accept", accept, scope="take", keys="a",
             help="Accept the highlighted take, a failed one too (Verified \"no\")", available=_has_take),
    FlowSpec("modify", "Modify", modify, button="Modify this take", scope="take", keys="Y", show=False,
             help="Make a new take from this take's own recording, changed with Drama 3, ZONOS3-Mini's dials or an "
                  "instruction to ZONOS3-Small; nothing else changes until you accept it", available=_with_own_take),
    FlowSpec("again", "Try from this", again, button="Change and try again", scope="take", keys="u", show=False,
             help="Make another take starting from this take's settings, from the same recording this one was made from "
                  "(a changed voice's original, or the take it modified), never from this take",
             available=_with_changed_take),
    FlowSpec("discard", "Discard", discard, scope="take", keys="z", show=False,
             help="Delete this take for good (never the one in use)", available=_has_take),
    FlowSpec("discard_others", "Discard others", discard_others, button="Discard the other takes", scope="voice",
             keys="Z", show=False, help="Delete every take of this voice except the one in use", available=_with_others),
    FlowSpec("original", "Original", original, button="▶ The original", scope="voice", keys="O", show=False,
             help="Listen to the voice a changed voice is made from, to compare", available=_with(derived_from=True)),
    FlowSpec("try", "Try on the book", try_voice, scope="voice", keys="y", show=False,
             help="Hear lines of the book in one of the takes, a shared voice or any other voice, before you choose it: as "
                  "a render would speak them, without changing the book", available=_in_book),
    FlowSpec("try_take", "Try on the book", try_take, scope="take", show=False,
             help="Hear lines of the book in this take, without changing the book", available=_has_take),
    FlowSpec("mark", "Mark A", mark, scope="take", keys="m", show=False,
             help="Mark the highlighted take as A for comparison",
             available=lambda ctl, target=None: not target or target.get("take") is not None),
    FlowSpec("compare", "Compare", compare, scope="take", keys="x", show=False,
             help="Play the other of take A and the highlighted take",
             available=lambda ctl, target=None: not target or target.get("take") is not None),
    FlowSpec("description", "Description", description, scope="voice", keys="e",
             help="Edit the voice description (the clone direction for a derived voice)", available=_in_book),
    FlowSpec("script", "Script", script, scope="voice", keys="s",
             help="Edit the audition scripts the next generation reads, one per clip", available=_in_book),
    FlowSpec("sample_text", "Sample text", sample_text, scope="voice", keys="T", show=False,
             help="The words the accepted sample is sent to Drama 3 with: play each clip, correct its words "
                  "or leave it out", available=_in_book),
    FlowSpec("pitch", "Pitch", pitch, scope="voice", keys="P", show=False,
             help="A changed voice's pitch shift in semitones (e.g. -5 lower), applied to the base recording "
                  "before cloning", available=_with(derived_from=True)),
    FlowSpec("traits", "Traits", traits, button="Speech traits", scope="voice", keys="t", help="Edit speech traits", available=_in_book),
    FlowSpec("effects", "Effects", effects, scope="voice", keys="E",
             help="This voice's pitch and sound: an effect (robot, ghostly, radio…) with a strength, and a "
                  "space (room, hall); listen to one of its takes with them before saving", available=_in_book),
    FlowSpec("accent", "Accent", accent, scope="voice", keys="A",
             help="Edit the accent cue said before every line in this voice (empty means none)", available=_in_book),
    FlowSpec("notes", "Notes", notes, scope="voice", keys="n",
             help="What you know about this character (later names, gender, origin, notes): used for its "
                  "accent and voice description", available=_with(member_of=False)),
    FlowSpec("follow_notes", "Revise to follow the notes", follow_notes, scope="voice", show=False, menu=False,
             help="Ask the model to make the description agree with your notes", available=_with(derived_from=False)),
    FlowSpec("accents", "Accents", accents, button="Accent plan", scope="cast", keys="v",
             help="Switch to the book's accent plan (as accents BOOK shows it), and back"),
    FlowSpec("share", "Share", share, button="Use another voice", scope="voice", keys="d", help="Use another voice's recording for this voice",
             available=_in_book),
    FlowSpec("stop_sharing", "Unshare", stop_sharing, button="Give it its own voice", scope="voice", keys="D", show=False,
             help="Give this voice its own recording", available=_in_book),
    FlowSpec("from_book", "From book", from_book, button="From another book", scope="voice", keys="F", show=False,
             help="This entry is a character another book of the series has (e.g. a disguised "
                  "character a later book names): one character, in that book's voice, which moves here",
             available=_in_book),
    FlowSpec("publish", "Publish", publish, scope="voice", keys="S", show=False,
             help="Copy this voice (its clips, the words they read, its accent and a description) to the shared "
                  "voices, where any book can use it", available=_in_book),
    FlowSpec("import_voice", "Import", import_voice, button="Import a shared voice", scope="voice", keys="I", show=False,
             help="Give this character one of the shared voices: listen to its clips, then copy it into this book",
             available=_in_book),
    FlowSpec("shared_library", "Shared voices", shared_library, scope="cast", keys="V", show=False,
             help="The voices published for any book to use: listen, change a name or description, remove one, or open "
                  "them in cast to work on them and make new ones"),
    FlowSpec("clone", "Derive from", clone, button="Derive from a voice", scope="voice", keys="K", show=False,
             help="Derive this voice from another: clone that voice's recording with your direction "
                  "(e.g. older and rougher); choose it again to change or stop it", available=_in_book),
    FlowSpec("merge", "Same as", merge, button="Same as another", scope="voice", keys="J", show=False,
             help="This character is the same character as another: merge the two cast entries into one",
             available=_in_book),
    FlowSpec("rename", "Rename", rename, scope="voice", keys="N", show=False,
             help="Give this character a new name, e.g. to fix a misspelling (later books follow; "
                  "nothing is rendered again)", available=_in_book),
    FlowSpec("remove_voice", "Delete", remove_voice, button="Delete this voice", scope="voice", keys="backspace,delete",
             show=False, help="Delete this voice from the book's cast, when no line of the book is said in it",
             available=_own_unused),
    FlowSpec("remove_unused", "Delete unused", remove_unused, button="Delete unused voices", scope="cast", keys="W",
             show=False, help="Delete the voices that started in this book and have no line in it: all, or the ones you choose"),
    FlowSpec("level_samples", "Level samples", level_samples, button="Level the voice samples", scope="cast",
             keys="equals_sign", show=False,
             help="Bring the voices' samples to one loudness, so no reader is quieter than the others"),
    FlowSpec("lines", "Lines", lines, scope="voice", keys="L", show=False,
             help="List the voice's lines in the book and how each is heard (a group's mode per line)"),
    FlowSpec("clips", "Clips", clips, button="Clip count", scope="voice", keys="c", help="Reference clip count for the next generation",
             available=_in_book),
    FlowSpec("ensemble", "Several voices", ensemble, scope="voice", keys="C", show=False,
             help="Hear a group (chorus, twins, crowd) as several voices, or keep it as one",
             available=_with(member_of=False)),
    FlowSpec("instruct", "Instruct", instruct, button="Revise descriptions", scope="cast", keys="i",
             help="Type how descriptions should change; the model revises them for you to review"),
    FlowSpec("refresh_prompt", "Rewrite", refresh_prompt, scope="voice", keys="r", show=False,
             help="Rewrite the description and script with the analysis model", available=_with(derived_from=False)),
    FlowSpec("bulk", "Bulk", bulk, button="Generate many", scope="cast", keys="B,M",
             help="Generate many voices: every one without a voice, every one without an accepted take, "
                  "or the ones you choose (accents must be decided first)"),
    FlowSpec("pronounce", "Pronounce", pronounce, scope="voice", keys="w",
             help="Choose how one of this character's names is said (opens pronounce for it)", available=_in_book),
    FlowSpec("retry", "Retry", retry, scope="job", keys="R",
             help="Retry a failed job (highlighted in Jobs, else this voice's last)",
             available=lambda ctl, target=None: bool(ctl.failures())),
    FlowSpec("unload_model", "Unload", unload_model, button="Unload the speech model", scope="cast", keys="U",
             show=False, available=_has_model, help="Free the local speech model's memory now, when nothing uses it "
                                                    "(it unloads by itself after a minute without use)"),
    FlowSpec("cancel_job", "Cancel", cancel_job, scope="job", keys="X",
             help="Cancel a job that is queued or waits for the speech model (highlighted in Jobs, else this voice's)"),
)
