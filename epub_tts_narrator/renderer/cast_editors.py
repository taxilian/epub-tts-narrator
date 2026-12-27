"""The editors a cast flow opens (``cast_flows``: ``Open`` effects, tuning, scripts, sample_text, revision), Textual-free.

Each front end draws them: the terminal's dialogs (``voice_effects_tui``, ``sample_text_tui``,
``cast_tui.RevisionScreen``) and the web page (``web/editor_surfaces``). The drafts are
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
