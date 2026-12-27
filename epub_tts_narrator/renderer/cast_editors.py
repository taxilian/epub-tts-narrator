"""The editors a cast flow opens (``cast_flows``: ``Open`` effects, tuning, scripts, sample_text, revision; the shared
voices' recording), Textual-free.

Each front end draws them: the terminal's dialogs (``voice_effects_tui``, ``sample_text_tui``,
``recording_tui``, ``cast_tui.RevisionScreen``) and the web page (``web/editor_surfaces``). The drafts are
``cast_tui_model.EffectsDraft`` and ``SampleTextDraft``; the rules (what may be edited, what a clip
needs, what saving asks) and every word a person reads are here, so both say the same.
A piece is ``(text, tone)``, tones as ``accent_review``'s ("dim", "bold", "warn", "good", "added",
"removed").
"""

from __future__ import annotations

from .cast_tui_model import label

# Effects (E) ---------------------------------------------------------------------------------------

EFFECTS_KEYS = ("↑/↓ choose · ←/→ change · p listens with the effects (one of its takes) · d listens without them "
                "(as recorded and cloned; pitch in both) · Space stops · {speed} · x no effect · Enter saves · "
                "Escape cancels")


def effects_refusal(draft, field):
    """Why ``field`` cannot change now, or None."""
    if field == "pitch" and draft.pitch_reason:
        return f"Its pitch cannot be changed: {draft.pitch_reason}"
    if field == "strength" and draft.effect is None:
        return "Choose an effect first: strength belongs to an effect"
    return None


def listen_words(row, dry):
    return f"{label(row)} " + ("without its effects" if dry else "with its effects")


def effects_save_question(draft):
    """What saving asks first (a pitch change makes new takes of every line), or None to save at once."""
    if not draft.pitch_changed:
        return None
    return "\n".join(draft.summary()) + "\n\nSave these changes?"


EFFECTS_SAVE_TITLE = "New takes for every line"


def effects_unsaved(draft):
    return "Unsaved effects: " + " ".join(draft.summary())


# A changed voice's ZONOS3-Mini controls (g) ------------------------------------------------------------

TUNING_KEYS = ("↑/↓ choose · ←/→ change · 0 puts one back · x puts all back · Enter makes the clips · Escape cancels. "
               "Listen to the new take in Takes; g opens these settings again to try others.")
TUNING_MAKE = "Make the clips"


def tuning_unsaved(draft):
    return "Controls you moved: " + " ".join(draft.summary())


# A sample's words (T) and the next generation's scripts (s) --------------------------------------------

SCRIPT_SOURCES = {"user": "yours", "book_excerpt": "from the book", "book_excerpts": "from the book",
                  "casting_script": "written for this character", "fallback": "a default script"}


CHANGED = "changed"
LEFT_OUT = "left out of the sample"
UNRECORDED = "no record of its words: this is what the recognizer heard"
HEARD = "the recognizer heard:"


def clip_name(draft, position):
    return f"Clip {position + 1}" if len(draft.texts) > 1 else "Sample"


def sample_note(draft, row):
    """What the sample editor says about the words it edits (or why they cannot be edited)."""
    view = draft.view
    if not view["editable"]:
        return view["reason"] + "."
    if draft.unrecorded:
        note = ("There is no record of the words this recording was asked to read, so they start as what the "
                "recognizer heard, which can be wrong, names above all. Listen to each clip, correct its words to "
                "exactly what it says, then save: saving also confirms the words you leave as they are. They are "
                "sent to Drama 3 beside the recording, with every line of the voice.")
    else:
        note = ("These are the words sent to Drama 3 beside this recording, with every line of the voice: they "
                "must be what the recording says. Correcting them makes the same recording its accepted take "
                "with your words, and every line of the voice is rendered again.")
    if view["voice_id"] != row["voice_id"]:
        note += " The recording is shared: the words you save are used for every voice that uses it."
    return note


SAMPLE_KEYS = ("↑/↓ choose a clip · p plays it · a plays the whole sample · Space stops · {speed} · e edits its "
               "words · x leaves it out (or puts it back) · Ctrl+S saves · Escape cancels")
SAMPLE_EDIT_HELP = "Exactly the words this clip says, as the book spells them. Ctrl+S keeps them · Escape cancels"
SCRIPTS_NOTE = ("What the next generation (g) has the designer say, one script per clip; the clips are joined into "
                "the voice's sample. Saving records nothing and renders nothing again. The number of clips is c.")
SCRIPTS_KEYS = "↑/↓ choose a clip · e edits its script · Ctrl+S saves · Escape cancels"
SCRIPT_EDIT_HELP = ("The words the designer says for this clip: 25–60 spoken words suit a sample. "
                    "Ctrl+S keeps them · Escape cancels")


def sample_clips(draft):
    """The sample editor's clips: ``[{"position", "name", "text", "changed", "left_out", "heard", "source"}]``.

    ``source`` says that a clip's words are not recorded, until they are changed."""
    return [{"position": position, "name": clip_name(draft, position), "text": draft.texts[position],
             "changed": draft.texts[position] != draft.original[position], "left_out": not draft.texts[position],
             "heard": clip.get("heard") or "",
             "source": UNRECORDED if (not clip.get("recorded", True)
                                      and draft.texts[position] == draft.original[position]) else ""}
            for position, clip in enumerate(draft.clips)]


def script_clips(draft):
    """The scripts editor's clips, each with where its script comes from."""
    rows = []
    for position, clip in enumerate(draft.clips):
        changed = draft.texts[position] != draft.original[position]
        rows.append({"position": position, "name": f"Clip {position + 1}", "text": draft.texts[position],
                     "changed": changed, "left_out": False, "heard": "",
                     "source": "yours" if changed else SCRIPT_SOURCES.get(clip.get("source"), "chosen at generation")})
    return rows


def sample_editable(draft):
    """Why the sample's words cannot be changed, or None."""
    return None if draft.view["editable"] else draft.view["reason"]


def sample_edit_title(draft, row, position):
    name = f"clip {position + 1}" if len(draft.texts) > 1 else "the sample"
    return f"Words of {name} — {label(row)}"


def sample_edit_start(draft, position):
    return draft.texts[position] or draft.original[position]


def check_sample_words(controller, text):
    """A clip's corrected words: ``ValueError`` saying why they cannot be kept."""
    if not text.strip():
        raise ValueError("A clip needs words; leave it out with x instead")
    problem = controller.check_sample_words(text)
    if problem:
        raise ValueError(problem)


def script_edit_title(row, position):
    return f"Clip {position + 1} script — {label(row)}"


def check_script(controller, row, text):
    """A clip's script for the next generation: ``ValueError`` saying why it cannot be kept."""
    controller.validate_field(row, "reference_text", text)
    problem = controller.check_sample_words(text, next_generation=True)
    if problem:
        raise ValueError(problem.split(". Leave")[0] + ". Write the script without it")


def leave_out(draft, position):
    """Leave a clip out of the sample (or put it back); the refusal's words, or None once done."""
    reason = sample_editable(draft)
    if reason:
        return reason
    if len(draft.texts) == 1:
        return "The sample has one clip: correct its words (e), or make the voice again (g)"
    if not draft.left_out(position) and sum(bool(text) for text in draft.texts) == 1:
        return "Keep at least one clip, or make the voice again (g)"
    draft.toggle_left_out(position)
    return None


def sample_save_question(draft):
    again = ("and only lines made with exactly these clips and words keep their takes"
             if draft.unrecorded and not draft.changed else "and every line of the voice is rendered again")
    return ("\n".join(draft.summary()) + f"\n\nThe same recording becomes the accepted take with these words, {again}. "
            + ("They are saved in this book when the voice is published, after its name and description. Go on?"
               if draft.publishing else "Save?"))


def sample_save_title(draft):
    return "Record the sample's words" if draft.unrecorded else "Correct the sample's words"


def sample_unsaved(draft):
    return "Unsaved sample words: " + " ".join(draft.summary())


def scripts_unsaved(draft):
    return "Unsaved sample scripts: " + " ".join(draft.summary())


# A voice tried on lines of the book (y) -------------------------------------------------------------------

TRIAL_NOTE = ("Each line is spoken as a render would speak it: with the book's direction, the pronunciations you chose and "
              "this voice's accent and effects, after hearing the trial's lines before it. Only the check of what was said is "
              "left out, so listen for wrong words. The audiobook never uses this audio.")
TRIAL_KEYS = ("↑/↓ choose a line · p plays it · b plays the book's own take · a plays every line in turn · B every line of the "
              "book's own · n makes another take · m makes the missing lines · x stops making them · Space stops · {speed} · "
              "u uses this voice · D deletes this audio · Escape closes")
TRIAL_DELETE = "Delete this trial's audio? The book and the voice are not changed."
TRIAL_STATES = {"waiting": "not made yet", "making": "being made…", "ready": "", "failed": "failed"}


def trial_view(trial):
    """A voice trial (``voice_trial.Trial``) as both screens draw it."""
    from .voice_trial import READY, WAITING
    made, making, job = sum(line["state"] == READY for line in trial.lines), trial.making, trial.job
    summary = f"{made} of {len(trial.lines)} line(s) made"
    if making and job.state == "queued":
        summary += " · waits for the work before it"
    elif making and job.waiting:
        summary += f" · {job.waiting}"
    elif making:
        summary += " · making the rest"
    lines = []
    for position, line in enumerate(trial.lines):
        said = line["problem"] or ("waits its turn" if making and line["state"] == WAITING else TRIAL_STATES[line["state"]])
        if line["stopped"]:
            said = "It went quiet before it was finished, so its end may be missing: try another take"
        lines.append({"position": position, "place": f"Chapter {line['chapter']}", "who": line["who"], "text": line["text"],
                      "direction": line["direction"], "state": line["state"], "said": said, "ready": line["state"] == READY,
                      "book": bool(line["book"]),
                      "book_note": "the book's take is of its whole paragraph" if line["book_whole"] else ""})
    left_out = (f"Left out: {trial.left_out} of the lines you chose (ignored in this book, or with no words to say)."
                if trial.left_out else "")
    problem = trial.problem or (job.error if job is not None and job.state == "failed" and not made else "") or ""
    return {"note": TRIAL_NOTE, "summary": summary, "left_out": left_out, "problem": problem, "lines": lines,
            "making": making, "missing": len(trial.lines) - made, "usable": trial.usable, "use": "Use this voice"}


def trial_audio(trial, position=None, *, book=False):
    """The files to play: one line's, or (None) every line's in turn; ``book``: the book's own takes."""
    field = "book" if book else "audio"
    if position is not None and (type(position) is not int or not 0 <= position < len(trial.lines)):
        raise ValueError("Choose a line")
    lines = trial.lines if position is None else [trial.lines[position]]
    paths = [path for line in lines for path in line[field]]
    if not paths:
        raise ValueError("The book has no audio of its own for " + ("these lines" if position is None else "this line") + " yet"
                         if book else "Nothing is made yet" if position is None else "This line is not made yet")
    return paths


def trial_title(trial, position=None, *, book=False):
    return ("The book's own" if book else trial.tried["name"]) + (f", line {position + 1}" if position is not None else "")


# A person's recordings (the shared voices' n) ----------------------------------------------------------

RECORDING_NOTE = ("Read each text aloud as if to somebody beside you, all of them in the same quiet place and at the same "
                  "distance from the microphone. Each recording must say exactly the words above it, so change a text first "
                  "if you want other words.")
RECORDING_KEPT = "Each clip is kept as its own file, as 44.1 kHz, 16-bit FLAC, like every voice sample."
RECORDING_TIP = ("Wait a second after the recording starts before you speak, and a second after the last word before you stop "
                 "it.")
RECORDING_KEYS = ("↑/↓ choose a clip · f takes an audio file for it · e edits its words · p plays it · Space stops · "
                  "{speed} · x removes its recording · w asks the recognizer what it hears · Ctrl+S saves the voice · "
                  "Escape leaves")
RECORDING_EDIT_HELP = "Exactly the words the recording says. Ctrl+S keeps them · Escape cancels"
RECORDING_NOTHING = "Record at least one clip first"
RECORDING_SAVE_TITLE = "Save the voice like this?"
RECORDING_KEEP, RECORDING_DISCARD = "Keep them for later", "Discard them"
CHECKING_WORDS = "The recognizer listens; what it hears appears here when it is done"


def recording_file_help():
    from .recorded_voices import ACCEPTED
    return (f"The file's path: {ACCEPTED}. A lossy file such as MP3 is refused. You can drag a file here. It is only read, "
            "never changed. Enter takes it · Escape cancels")


def recording_upload_help():
    from .recorded_voices import ACCEPTED
    return f"A recording made elsewhere: {ACCEPTED}. A lossy file such as MP3, or most phones' voice memos, is refused."


def recording_progress(recording):
    count = len(recording.recorded)
    return f"{count} of {len(recording.clips)} clips recorded"


def recording_clips(recording):
    """The recording editor's clips: ``[{"position", "name", "text", "recorded", "state", "warnings", "heard", "differs"}]``."""
    from .recorded_voices import original_words
    rows = []
    for position, clip in enumerate(recording.clips):
        take = clip["take"]
        heard = (take or {}).get("heard") or {}
        rows.append({"position": position, "name": f"Clip {position + 1}", "text": clip["text"], "recorded": bool(take),
                     "state": original_words(take) if take else "not recorded yet",
                     "warnings": recording.warnings(position), "heard": heard.get("heard") or "",
                     "differs": bool(heard) and not heard["same"]})
    return rows


def recording_together(recording):
    from .recorded_voices import together_warnings
    return together_warnings([clip["take"] for clip in recording.clips])


def recording_heard(clip):
    """What the recognizer's answer says about one of ``recording_clips``, or ""."""
    if clip["differs"]:
        return f"The recognizer heard: {clip['heard']}"
    return "The recognizer heard these words." if clip["heard"] else ""


def recording_edit_title(recording, position):
    return f"Words of clip {position + 1} — {recording.name}"


def recording_save_question(recording):
    """What saving asks first: fewer than all clips, and everything said about them; "" to save at once."""
    clips, found = recording_clips(recording), []
    made = [clip for clip in clips if clip["recorded"]]
    if made and len(made) < len(clips):
        found.append(f"Only {' and '.join(clip['name'].lower() for clip in made)} "
                     f"{'is' if len(made) == 1 else 'are'} recorded, so the voice has {len(made)} "
                     f"clip{'' if len(made) == 1 else 's'}. {len(clips)} carry a voice better.")
    for clip in made:
        found += [f"{clip['name']}: {warning}" for warning in clip["warnings"]]
        if clip["differs"]:
            found.append(f"{clip['name']}: {recording_heard(clip)} The words you gave are kept.")
    return "\n".join(found + recording_together(recording))


def recording_leaving(recording):
    return (f"“{recording.name}” is not a voice yet ({recording_progress(recording)}). What you have can wait here: making a "
            "new voice from recordings offers it again.")


def recording_leaving_question(recording):
    """Leaving the terminal's dialog: ``"save"`` keeps the recordings for later, ``"discard"``, ``"stay"``."""
    from epub_tts_narrator.ui_flows import Choice, Option
    return Choice(recording_leaving(recording), [Option("save", RECORDING_KEEP), Option("discard", RECORDING_DISCARD),
                                                 Option("stay", "Stay")],
                  filterable=False, help="s keeps them · d discards · Enter chooses · Escape stays")


# The web page's recorder: what it says about the microphone (``webui/src/Recorder.tsx``), by the browser's own error
# names (``getUserMedia``) or the page's.
MICROPHONE = {
    "insecure": "This browser lets a page use the microphone only over https or on this computer itself (localhost). Open "
                "the shared https link, or this page on the computer it runs on.",
    "unsupported": "This browser cannot record uncompressed sound in a page. A current Chrome, Edge, Firefox or Safari can.",
    "NotAllowedError": "The microphone was not allowed. Allow it for this page in the browser's site settings (on an iPhone: "
                       "in the Settings app, under this browser's name), then press Record again.",
    "SecurityError": "This browser's settings do not let any page use the microphone.",
    "NotFoundError": "No microphone was found. Connect one, then press Record again.",
    "NotReadableError": "The microphone cannot be used now: another program may be using it. Close that, then press Record "
                        "again.",
    "AbortError": "The microphone stopped before it could be used. Press Record again.",
    "other": "The microphone could not be started. Press Record again, or reload the page.",
    "interrupted": "The recording was interrupted (the screen locked, a call came in, or the microphone was unplugged). It "
                   "was stopped and not kept: record this clip again.",
    "lost": "A piece of the sound may be missing: this device was too busy. Listen to the clip before you keep it.",
    "limit": "That is the longest a clip can be, so the recording stopped.",
    "silent": "No sound arrives from the microphone: check that it is not muted and that the right one is chosen.",
    "loud": "Too loud: move back a little.",
    "unsent": "This recording has not reached the server yet. It is still here: send it again, and do not close this page.",
    "sending": "Sending the recording…",
    "waiting": "Allow the microphone in the browser's question…",
}
# What the browser may do to the sound although the page asked it not to; ``on``: it says it does; ``unknown``: it does not say.
PROCESSING = {"echoCancellation": "echo cancellation", "noiseSuppression": "noise suppression",
              "autoGainControl": "automatic volume"}
PROCESSING_ON = ("This browser keeps {names} on although this page asked it not to, which can make a voice sound thinner or "
                 "uneven. Listen to the clip before you keep it.")
PROCESSING_UNKNOWN = ("This browser does not say whether {names} is off, so listen to the clip before you keep it: a voice that "
                      "sounds thin or pumps was changed on the way.")


# The model's revised descriptions (i, n's follow-up) ---------------------------------------------------

REVISION_HELP = ("Green words are added, red struck words removed · Space unmarks a voice · Enter saves the marked "
                 "descriptions as drafts (recordings are unchanged; regenerate to hear them) · Escape discards")


def word_changes(before, after):
    """``after`` as pieces: the words it added ("added"), the words it dropped ("removed"), the rest ("")."""
    import difflib
    old, new = before.split(), after.split()
    pieces = []
    for tag, first, last, start, end in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            pieces.append((" ".join(old[first:last]) + " ", "removed"))
        if tag in ("insert", "replace"):
            pieces.append((" ".join(new[start:end]) + " ", "added"))
        if tag == "equal":
            pieces.append((" ".join(new[start:end]) + " ", ""))
    return pieces
