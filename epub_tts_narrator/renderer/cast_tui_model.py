"""Casting screen state and actions, independent of any terminal library.

``CastController`` wraps a ``CastingSession``: it classifies every voice,
filters the cast, describes the highlighted voice, and turns each keypress
into either an immediate read (playback) or a background job on one serial
``JobQueue`` (generation, acceptance, edits, sharing, clip counts). Running
every write on that one worker keeps the session's locks uncontended and the
screen responsive. The controller never accepts a take, creates a performer,
or regenerates a voice unless the person asked for exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time

from epub_tts_narrator.ensembles import MODE_WORDS  # noqa: F401 - shown in the cast and review-ui alike
from epub_tts_narrator.tui_jobs import QUEUED, RUNNING, JobCancelled, LoggedJobs, described, error_headline
from epub_tts_narrator.ui_flows import act

from .audition import _label, display
from .local_designers import SPECS as LOCAL_DESIGNERS


DESIGNERS = {"local": "locally with Drama 3", "gemini": "with Gemini", "elevenlabs": "with ElevenLabs",
             **{name: f"locally with {spec.label}" for name, spec in LOCAL_DESIGNERS.items()}}
SAVE_LANE, GENERATE_LANE, ASK_LANE = "save", "generate", "ask"
# Work on recordings that exist (use, copy, shift or correct one): beside everything else, several at once,
# since one may have to be checked again. Only its own voice's earlier work holds it up.
RECORDING_LANE, RECORDINGS_AT_ONCE = "recording", 4
# A job's scope ``keeps_voice``: whether it can put another take in use. A voice prepared only when it has none
# keeps one chosen before it started; a try only joins the takes.
UNTIL_STARTED, ALWAYS = "until started", "always"
# Playback copies are warmed on their own lane: nothing waits for them, and quitting does not either.
PLAYBACK_LANE = "playback"
# Each hosted designer's generations have a lane of their own; the lanes share
# one group, so Gemini and ElevenLabs voices generate beside each other.
GENERATE_LANES = {"gemini": GENERATE_LANE, "elevenlabs": "generate-elevenlabs"}
GENERATIONS = 3  # voices one hosted designer generates at once on the screen (at most casting.<designer>_concurrency)


def generation_limit(config, designer="gemini"):
    """How many of ``designer``'s generations the cast screen runs at once."""
    from .casting_batch import concurrency
    return max(1, min(GENERATIONS, concurrency(config, designer)))

# Display order when sorting by status: what needs attention first.
STATUSES = ("failed", "generating", "queued", "needs regeneration", "missing", "pending",
            "accepted", "shared", "derived", "inherited")
STATUS_FILTERS = (None, "missing", "pending", "failed", "accepted", "inherited", "derived", "shared")

FIELDS = {
    "prompt": "Voice description",
    "reference_text": "Audition script",
    "speech_traits": "Speech traits",
    "accent": "Accent cue",
    "pitch": "Pitch shift",
}


def label(row):
    return display(_label(row))


def pitch_words(semitones):
    from .pitch_shift import pitch_words as words
    return words(semitones)


def parse_pitch(value):
    """A typed pitch shift ("-3", "+2", "0") as semitones; ``ValueError`` names the allowed range."""
    from .pitch_shift import PITCH_LIMIT
    text = str(value).strip()
    try:
        semitones = int(text)
    except ValueError:
        semitones = None
    if semitones is None or abs(semitones) > PITCH_LIMIT:
        raise ValueError(f"Pitch shift must be a whole number of semitones from -{PITCH_LIMIT} to {PITCH_LIMIT} "
                         "(negative is lower, 0 is the base voice's own pitch)")
    return semitones


def _changed(owner, voice):
    """A changed voice in a merge option: "Teeth (Wes's changed voice)" or "Wes's changed voice (condition: …)"."""
    from ..changed_voices import label as changed_label, names
    derived = voice.get("derived_from") or {}
    if names({"derived_from": derived}):
        return changed_label(owner["name"], {"derived_from": derived})
    return f"{owner['name']}'s changed voice ({derived.get('kind')}: {derived.get('instruction')})"


def _scope_list(value):
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple, set, frozenset)) else [value]


def canonical(row):
    return row.get("canonical_voice_id", row["voice_id"])


def no_voice_words():
    """What a voice nobody has generated says; a list where most say it may leave it to the status."""
    return f"no voice yet; {act('g')} generates one"


def voice_status(row, active=None, errors=None):
    """``(status, note)`` for one casting row; ``active`` maps canonical IDs to job states, ``errors`` to why the
    voice's last generation on this screen failed (``CastController.generation_errors``)."""
    status, note = _voice_status(row, active)
    error = (errors or {}).get(canonical(row))
    if not error or status in ("generating", "queued", "failed"):
        return status, note
    if status == "missing" and not row.get("rejected"):
        return "failed", error
    return status, "; ".join(part for part in (note, "its last generation failed: " + error) if part)


def _voice_status(row, active):
    status, note = _status_of(row, active)
    if row.get("noise") and status in ("accepted", "derived", "inherited"):
        note = "; ".join(part for part in (note, "may have background noise: listen to it") if part)
    if row.get("tries") and status in ("accepted", "derived"):
        # A person compares tries here; nothing they made is put in use or thrown away by itself.
        others = len(listed_takes(row)) + len(row.get("rejected") or []) - 1
        if others > 0:
            note = "; ".join(part for part in (note, takes_word(others, "other ") + " to compare or discard") if part)
    return status, note


def _status_of(row, active):
    state = (active or {}).get(canonical(row))
    if state == RUNNING:
        return "generating", ""
    if state is not None:
        return "queued", ""
    regeneration = row.get("regeneration")
    if regeneration:
        note = " (inherited)" if regeneration.get("inherited") else ""
        if regeneration.get("state") == "failed":
            return "failed", error_headline(regeneration.get("error")) + note
        return "needs regeneration", note.strip()
    selected = row.get("selected")
    if selected is None and unheard_group(row):
        members = len((row.get("ensemble") or {}).get("members", []))
        return "group", f"heard as its {members} voices; its own voice is not heard, so it needs no recording"
    if selected is None:
        if row.get("candidates"):
            if row.get("tries"):
                return "pending", (f"{takes_word(len(listed_takes(row)))}, none kept yet: listen, then {act('a')} "
                                   f"keeps one, or {act('g')} tries again")
            return "pending", f"{len(listed_takes(row))} take(s), none accepted"
        if row.get("rejected"):
            count = len(row["rejected"])
            return "missing", (f"{count} take(s) failed verification; {act('Tab to listen')}, {act('a')} accepts one that "
                               "sounds right")
        return "missing", no_voice_words()
    if row.get("derived_from"):
        base = row["derived_from"].get("voice_id")
        if row.get("clone_pending"):
            return "derived", f"to be cloned from {row.get('derived_label') or base}; {act('g')} clones it (its own recording is used until then)"
        tuned = made_tuning(selected)
        if tuned:
            stale = "; its main voice changed since it was made" if row.get("clone_stale") else ""
            return "derived", f"made from {row.get('derived_label') or base} with {tuned}{stale}"
        stale = "; its main voice changed since cloning" if row.get("clone_stale") else ""
        if row.get("pitch_stale"):
            stale += (f"; cloned at another pitch or with an older pitch transform than the one set now "
                      f"({pitch_words(row.get('pitch') or 0)}): {act('g')} clones it again")
        return "derived", f"cloned from {row.get('derived_label') or base}{stale}"
    if canonical(row) != row["voice_id"]:
        return "shared", f"uses {row.get('canonical_label') or canonical(row)}'s voice"
    if row.get("earlier_book"):
        return "inherited", (f"from {row['earlier_book']}, not in this book; {act('d')}, {act('K')} or {act('C')} on a voice here can use it")
    if selected.get("inherited"):
        return "inherited", f"from {row.get('accent_book') or 'an earlier book'}"
    return "accepted", ""


#: What Drama 3 is told when a change starts: it is always told something, and this changes nothing.
START_DIRECTION = "speaking naturally"


def made_from(take):
    """How a take was made from another recording: another take's (``modified_from``), else its main voice's."""
    creation = (take or {}).get("creation") or {}
    return creation.get("modified_from") or creation.get("derived_from")


def made_tuning(take):
    """The ZONOS3 model and settings a take was made with ("ZONOS3-Mini: 2 older"), or "" for any other take."""
    from .zonos_voice import valid_tuning
    made = made_from(take)
    tuning = made.get("tuning") if isinstance(made, dict) else None
    return tuning_words(tuning) if valid_tuning(tuning) else ""


def made_clone(take):
    """How Drama 3 cloned a changed voice's take ("Drama 3: older, rougher, 2 semitones lower"), or ""."""
    from .pitch_shift import pitch_words
    creation = (take or {}).get("creation") or {}
    made = made_from(take)
    if creation.get("method") != "derived_clone" or not isinstance(made, dict):
        return ""
    pitch = [pitch_words(made["pitch"])] if made.get("pitch") else []
    return "Drama 3: " + ", ".join([_short(made.get("instruction"), 80), *pitch])


def _when(take):
    return str((take.get("creation") or {}).get("created_at") or "")[:16].replace("T", " ")


def _made_words(candidate, by_id):
    """How a take was made from another recording, to tell one try from another; "" for a designed one."""
    words = made_tuning(candidate) or made_clone(candidate)
    modified = (candidate.get("creation") or {}).get("modified_from")
    if not modified:
        return words
    source = by_id.get(modified.get("candidate_id"))
    return f"from {f'the take of {_when(source)}' if source else 'a take since discarded'}, {words}"


def take_words(item):
    """One of ``candidate_rows`` as a sentence names it: when it was made, and how."""
    return f"the take of {item['created'] or item['candidate_id']}" + (f" ({item['designer']})" if item["designer"] else "")


def takes_word(count, before=""):
    return f"{count} {before}{'take' if count == 1 else 'takes'}"


def unheard_group(row):
    """A group heard only as its members (``ensembles.unheard_lead``): its own voice speaks none of its lines."""
    from ..ensembles import unheard_lead
    return unheard_lead(row)


def voice_users(row, rows):
    """The other rows speaking with ``row``'s own recording (they share it: casting ``d``)."""
    if canonical(row) != row["voice_id"]:
        return []
    return [other for other in rows if other["voice_id"] != row["voice_id"] and canonical(other) == row["voice_id"]]


def share_note(row, rows):
    """What the list says about a shared voice: whose recording it uses, or who else uses its own; else ''."""
    if canonical(row) != row["voice_id"]:
        target = next((other for other in rows if other["voice_id"] == canonical(row)), None)
        name = label(target) if target else display(row.get("canonical_label") or canonical(row))
        return f"uses {name}'s voice"
    users = voice_users(row, rows)
    return f"also voices {', '.join(label(other) for other in users)}" if users else ""


SHARED_MARK = " ⇄"  # after a name in the list: this voice's recording is shared

# What H says as it shows (True) or hides (False) the voices without lines here and earlier books' characters.
SHOW_ALL_WORDS = {True: "Listing every voice of the series: this book's voices with no line here, then earlier "
                        "books' characters (to listen to)",
                  False: "Listing the voices this book uses"}


def next_status_filter(current):
    index = STATUS_FILTERS.index(current) if current in STATUS_FILTERS else 0
    return STATUS_FILTERS[(index + 1) % len(STATUS_FILTERS)]


@dataclass
class CastFilter:
    text: str = ""
    status: str | None = None
    by_status: bool = False

    def matches(self, row, status, shared=""):
        if self.status is not None and status != self.status:
            return False
        if not self.text.split():
            return True
        from ..tui_support import matches
        from .character_notes import summary
        # The accent is the cue the details show (``accent_cues``: chosen, assigned, or the description's).
        return matches(self.text, label(row), row["voice_id"], *row.get("characters", []),
                       row.get("description", ""), summary(row.get("notes")), row.get("accent") or "", shared)


def _short(text, limit=60):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def clip_count(voice):
    """How many clip files a saved take has."""
    from .reference_parts import clip_count as files
    return files(voice)


def clip_paths(voice):
    """What to play for a saved take: its one recording, or its clips one after another."""
    from .reference_parts import clips
    paths = [clip["reference_audio"] for clip in clips(voice)]
    return paths[0] if len(paths) == 1 else paths


def listed_takes(row):
    """The voice's saved takes a person sees: one kept again as their choice is listed once, as that choice."""
    from .casting import superseded_takes
    takes = row.get("candidates") or []
    hidden = superseded_takes(takes)
    return [take for take in takes if take["candidate_id"] not in hidden]


def candidate_rows(row):
    """The voice's takes for the comparison table, newest last, with the accepted one marked.

    Saved samples that failed verification follow, newest first, marked "no: <reasons>".
    """
    from .casting import is_persons_choice
    from .recorded_voices import is_recorded
    selected = row.get("selected") or {}
    result, by_id = [], {take["candidate_id"]: take for take in row.get("candidates", [])}
    for candidate in listed_takes(row):
        creation = candidate.get("creation", {})
        designer = creation.get("designer") or candidate.get("created_with") or {}
        result.append({
            "candidate_id": candidate["candidate_id"],
            "accepted": bool(candidate.get("selected")),
            "created": _when(candidate),
            # A changed voice says how it was made, to tell one try from another.
            "designer": ("recorded" if is_recorded(candidate) else _made_words(candidate, by_id)
                         or str(designer.get("engine") or "").replace("_voice_design", "")),
            # The clip files it has, never what it was made from (an older joined take is one file).
            "clips": clip_count(candidate),
            "verified": ("chosen" if is_persons_choice(candidate)
                         else "yes" if (candidate.get("verification") or {}).get("passed") is True else "recheck"),
            "audio": clip_paths(candidate),
        })
    for take in row.get("rejected", []):
        # A sample that failed verification: listen, and accept it if it sounds right (accept_rejected).
        result.append({
            "candidate_id": take["take_id"], "accepted": False, "created": take["created"],
            "designer": take["designer"].replace("_voice_design", ""), "clips": 1,
            "verified": "no: " + ", ".join(reason.split(":")[0] for reason in take["reasons"]),
            "audio": take["audio"], "rejected": take,
        })
    if selected.get("inherited"):
        creation = selected.get("creation", {})
        result.insert(0, {
            "candidate_id": selected.get("candidate_id", "inherited"),
            "accepted": True, "created": str(creation.get("created_at") or "")[:16].replace("T", " "),
            "designer": "inherited", "clips": clip_count(selected),
            "verified": "yes", "audio": clip_paths(selected),
        })
    return result


def detail_sections(row, rows, status, note):
    """``[(title, text, key)]`` describing one voice; ``key`` names the edit key or ''."""
    by_id = {other["voice_id"]: other for other in rows}
    derived = bool(row.get("derived_from"))
    chosen_clone = derived and row["derived_from"].get("basis") == "user"  # a person's clone (K)
    users = [label(other) for other in voice_users(row, rows)]
    if canonical(row) != row["voice_id"]:
        target = by_id.get(canonical(row))
        sharing = ("Uses the voice of " + (label(target) if target else display(row.get("canonical_label") or canonical(row)))
                   + f": its takes are that voice's ({act('D')} gives it its own)")
    elif users:
        sharing = "Also the voice of " + "; ".join(users) + ": a new accepted take changes theirs too"
    elif row.get("own_choice"):
        sharing = f"Its own recording: your choice, though the book ties it to another voice ({act('d')} shares one again)"
    else:
        sharing = "Not shared"
    shared = sharing != "Not shared"
    source = row.get("sample_source") or {}
    if source.get("kind") == "book_excerpt":
        script_source = "From " + str(source.get("chapter_title") or "the book")
    elif source.get("kind") == "user":
        script_source = "Your own script"
    elif source.get("kind") == "fallback":
        script_source = "Fallback script: no suitable book passage"
    elif source.get("kind") == "unprepared":
        script_source = "Not prepared yet: " + str(source.get("reason") or "")
    else:
        script_source = str(source.get("kind") or "")
    clips = row.get("reference_clips") or {}
    accepted = row.get("selected")
    clip_text = (f"accepted take: {clip_count(accepted)} clip file{'s' if clip_count(accepted) != 1 else ''}; "
                 if accepted else "")
    clip_text += (f"next generation: {clips.get('count', 1)} "
                  f"({'this voice' if clips.get('source') == 'voice' else 'default'})")
    if not clips.get("designer_records_several", False):
        clip_text += "; the current designer records one clip"
    from .character_notes import description_conflict, summary
    notes = row.get("notes") or {}
    notes_text = summary(notes) or (f"(none: {act('n')} adds what you know about this changed voice, e.g. other names "
                                    "the book calls it by)" if derived and not chosen_clone else
                                    f"(none: {act('n')} adds what you know, e.g. a later name, gender or origin)")
    if notes:
        notes_text += {"earlier book": " (from an earlier book)", "main voice": " (the main voice's)"}.get(
            row.get("notes_source"), "")
    conflict = "" if derived else description_conflict(row.get("prompt", ""), notes)
    sections = [
        ("Status", status + (f" — {note}" if note else ""), ""),
        *([("Shared", sharing, "d")] if shared else []),
        ("Voice ID", row["voice_id"], ""),
        # The book whose recording this voice uses (or, listed by H, the only books with the character).
        *([("Recording from", row["accent_book"] + (": the character is not in this book" if row.get("earlier_book")
                                                    else ""), "")] if row.get("accent_book") else []),
        ("Characters", ", ".join(row.get("characters", [])) or "—", ""),
        *([("Passages", str(row["passages"]) + f" ({act('L')} lists its lines and how each is heard)", "L")]
          if "passages" in row else []),
        # The passage that made the voice, to find it in the book (voice_origins.describe).
        *([("Created from", row["origin"], "")] if row.get("origin") else []),
        ("Your notes", "(the group's notes: add them to the group)" if row.get("member_of") else notes_text,
         "" if row.get("member_of") else "n"),
        ("Pronunciations", "; ".join(f"{word}: {reading}" for word, reading in (row.get("pronunciations") or {}).items())
         or f"(no names to pronounce: {act('w')} types a word)", "w"),
        *([("Check", conflict, "")] if conflict else []),
        *([("Recording", row["noise"][:1].upper() + row["noise"][1:], "a")] if row.get("noise") else []),
        ("Clone direction" if derived else FIELDS["prompt"], row.get("prompt", ""), "e"),
        # Drama 3 takes pitch from the recording, so a changed voice is cloned from a shifted one (pitch_shift).
        *([(FIELDS["pitch"], f"not decided: {act('g')} asks first, and an analyze BOOK rerun decides it" if row.get("pitch") is None
            else pitch_words(row["pitch"]) + f" (the base recording is shifted before cloning; {act('P')} changes it, "
                                             f"{act('g')} clones again)", "P")]
          if derived and not row.get("tuning") else []),
        *([("Next clips", f"{tuning_words(row['tuning'])} ({act('g')} changes this or makes them another way)", "g")] if row.get("tuning") else []),
        *([("Recording pitch", pitch_words(row["recording_pitch"]) + f" (its recording was shifted; {act('E')} changes it)",
            "E")] if row.get("recording_pitch") else []),
        ("Effects", _sound_text(row), "E"),
        ("Analysis description", row.get("description", ""), ""),
        (FIELDS["reference_text"], row.get("reference_text", ""), "s"),
        ("Script source", script_source, ""),
        (FIELDS["speech_traits"], row.get("speech_traits") or "(none)", "t"),
        (FIELDS["accent"] + " (said before every line)", (row.get("accent") or "(none)")
         + {"assigned": " (the book's accent for this character's origin)",
                  "description": " (from the voice description)",
                  "traits": " (from the vocal traits you set)",
                  "follows": " (the accent chosen for the voice it follows)"}.get(row.get("accent_source"), "")
         + ("; your notes changed since it was assigned, so accents BOOK (or the next render) reassigns it"
            if row.get("accent_notes_changed") else "")
         + (f"; suggested: {row['accent_suggestion']}" if row.get("accent_suggestion")
            and row.get("accent_suggestion") != row.get("accent") else "")
         + (f"; this voice is from {row['accent_book']}, so {act('A')} changes it there" if row.get("accent_book") else ""),
         "A"),
        *([] if shared else [("Sharing", sharing, "d")]),
        ("Reference clips", clip_text, "c"),
        *([("Several voices", ensemble_text(row, by_id), "C")] if ensemble_text(row, by_id) else []),
        *([("Crowd murmur", murmur_text(row["murmurs"]), "C")] if row.get("murmurs") else []),
    ]
    if derived:
        base_id = row["derived_from"].get("voice_id")
        base = (label(by_id[base_id]) if base_id in by_id else display(row.get("derived_label") or str(base_id))) + f" ({base_id})"
        sections.insert(3, ("Derived from", base + (f"; your choice ({act('K')} changes or stops it)" if chosen_clone else ""),
                            "K" if chosen_clone else ""))
    return sections


MURMUR_STATUS = {
    "ok": "made",
    "missing": "not made yet: {C} makes it (render leaves it out until then)",
    "failed": "could not be made",
    "refused": "still understood after the harder filter, so it is left out",
    "needs_voices": "waits for the group's voices",
}


def murmur_choices(murmurs):
    """The group menu's crowd murmur choices (``cast_tui.CastApp._murmur_choice``) for ``murmurs``."""
    if not murmurs:
        return []
    statuses = {bed["status"] for bed in murmurs}
    if statuses == {"needs_voices"}:
        return [("bed-why", "Its crowd murmur: waits for the group's voices")]
    choices = []
    if "ok" in statuses:
        choices.append(("bed-hear", "Listen to its crowd murmur (as chapters use it)"))
    if statuses & {"missing"}:
        choices.append(("bed-make", "Make its crowd murmur (render leaves it out until then)"))
    if statuses & {"failed", "refused"}:
        choices.append(("bed-why", "Why its crowd murmur failed"))
    if any(line["rounds"] for bed in murmurs for line in bed["lines"]):
        choices.append(("bed-takes", "Its murmur lines' takes: listen, mark, choose one"))
    if statuses & {"ok", "failed", "refused"}:
        choices.append(("bed-remake", "Remake its crowd murmur with new takes"))
    return choices


def murmur_text(murmurs):
    """What the details say about a group's crowd murmur beds (``CastingSession.murmurs``)."""
    parts = []
    for bed in murmurs:
        what = ("repeating a book line" if bed.get("line") else "general talk") + f", {bed['voices']} voices"
        uses = f"{bed['passages']} murmur{'s' if bed['passages'] != 1 else ''}"
        text = f"{what} ({uses}): {MURMUR_STATUS.get(bed['status'], bed['status']).replace('{C}', act('C'))}"
        if bed.get("error") and bed["status"] in {"failed", "refused", "needs_voices"}:
            text += f" — {bed['error']}"
        if bed["status"] in {"failed", "refused"}:
            text += f" ({act('C')}: listen to its line takes, choose one, or remake it with new takes)"
        parts.append(text)
    return "; ".join(parts)


def _sound_text(row):
    """How the voice sounds once recorded (``voice_sound``), and whose choice it is."""
    from .voice_sound import words
    if not row.get("sound"):
        return ("none (an earlier book's effect is cleared here)" if row.get("sound_source") == "this book"
                else f"none: {act('E')} adds an effect or a space")
    return (words(row["sound"]) + (" (from an earlier book)" if row.get("sound_source") == "earlier book" else "")
            + "; added when chapters are put together, so its takes, recording and clones stay without it "
            f"({act('p')} plays them so, {act('E')} listens with it)")


def _count(row, chosen):
    """How many voices a set-up group is heard as."""
    from ..ensembles import voice_count
    return voice_count({"id": row.get("voice_id") or row.get("id"), "ensemble": chosen})


def group_note(row, rows_by_id):
    """The list's short note for a group: its voices once set up, else that it is proposed (C sets it up)."""
    chosen, group = row.get("ensemble"), row.get("group")
    if row.get("member_of"):
        lead = rows_by_id.get(row["member_of"])
        return f"one of {label(lead) if lead else 'a group'}'s voices"
    if chosen:
        if chosen.get("mode") == "single":
            return ""
        return f"group of {_count(row, chosen)} voices, {chosen.get('mode')}"
    if group:
        count = group.get("proposed_voices")
        return f"proposed group{f' of {count}' if count else ''}: {act('C')} sets up its voices"
    return ""


def ensemble_text(row, rows_by_id):
    """What the details panel says about a group: its ensemble (analysis's or a person's), else the proposal."""
    chosen, group = row.get("ensemble"), row.get("group")
    if row.get("member_of"):
        lead = rows_by_id.get(row["member_of"])
        return (f"One of the voices of {label(lead) if lead else row['member_of']}. A member the book later "
                f"names can keep this voice: choose that character and press {act('d (Share)')}")
    if chosen:
        if chosen["mode"] == "single":
            return f"Kept as one voice (you chose; {act('C')} changes it)"
        names = [label(rows_by_id[member]) if member in rows_by_id else member for member in chosen["members"]]
        mix = f", mixed {chosen['mix']}" if chosen.get("mix") else ""
        by = f" (set up by the analysis; {act('C')} changes it or keeps it as one voice)" if chosen.get("basis") == "analysis" else ""
        own = "" if chosen.get("lead") is False else "this voice, "
        return (f"{_count(row, chosen)} voices, {MODE_WORDS[chosen['mode']]}{mix}: {own}"
                + ", ".join(names) + by)
    if group:
        quote = next((item["quote"] for item in group.get("evidence", [])), "")
        count = group.get("proposed_voices")
        return (f"Proposed as a group{f' of {count} voices' if count else ''}"
                + (f" ({MODE_WORDS.get(group.get('proposed_mode'), '')})" if group.get("proposed_mode") else "")
                + (f" from “{quote}”" if quote else "") + f"; speaks in one voice until you press {act('C')}")
    return ""


# Shared with the line menu (``audition.run_casting``) -----------------------------

BULK_SCOPES = ("missing", "untaken", "chosen")


def bulk_rows(rows, scope, voice_ids=()):
    """The rows a bulk generation covers: ``missing`` (no voice and no takes), ``untaken`` (no
    accepted take), or ``chosen`` (``voice_ids``, in cast order)."""
    # A group heard only as its members needs no recording of its own.
    if scope == "missing":
        return [row for row in rows if row.get("selected") is None and not row.get("candidates")
                and not row.get("regeneration") and not unheard_group(row)]
    if scope == "untaken":
        return [row for row in rows if row.get("selected") is None and not row.get("regeneration")
                and not unheard_group(row)]
    if scope == "chosen":
        wanted = set(voice_ids)
        return [row for row in rows if row["voice_id"] in wanted]
    raise ValueError("Unknown bulk generation scope")


def undecided_accents(session, rows):
    """The labels of ``rows`` whose accent nobody has decided, which cannot be designed yet."""
    bundle = getattr(session, "bundle", None)
    if not isinstance(bundle, dict):
        return []
    from . import accent_readiness
    missing = set(accent_readiness.undecided(bundle, session.config,
                                             [row["voice_id"] for row in rows if not row.get("derived_from")]))
    return [label(row) for row in rows if row["voice_id"] in missing]


def require_accents(session, rows, *, how):
    """Refuse (``ValueError``) when any of ``rows`` has no accent decided; ``how`` says how to decide them."""
    names = undecided_accents(session, rows)
    if names:
        shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
        raise ValueError(f"Decide accents first: {shown} {'has' if len(names) == 1 else 'have'} no accent yet, "
                         f"and each voice is designed with its accent. {how}")


def pronounce_command(session, row, word, config_path=None, *, plain=False):
    """The ``pronounce`` command (``argv``) for ``word``, with the test sentence in ``row``'s voice when it has one."""
    import sys
    from ..name_pronunciations import name_key
    word = " ".join(str(word or "").split())
    if not word:
        raise ValueError("Type the word to pronounce")
    name_key(word)  # One word as written, e.g. Zandramas or Ce'Nedra.
    bundle = getattr(session, "bundle", None) or {}
    if "directory" not in bundle:
        raise ValueError("This cast has no book directory to save pronunciations in")
    argv = [sys.executable, "-m", "epub_tts_narrator.renderer", "pronounce", str(bundle["directory"]), word]
    if row.get("selected") is not None:
        argv += ["--voice-id", row["voice_id"]]  # The test sentence in this character's voice.
    if config_path:
        argv += ["--config", str(config_path)]
    return argv + (["--plain"] if plain else [])


def tuning_words(tuning):
    """A ZONOS3 model and its settings: "ZONOS3-Mini: 2 older"."""
    from .zonos_voice import maker_name, words
    return f"{maker_name(tuning)}: {words(tuning)}"


def tuned_pitch(row):
    """Why a changed voice made with ZONOS3 has no pitch shift before cloning, or None."""
    from .zonos_voice import maker_name
    return (f"{maker_name(row['tuning'])} makes this voice, so no recording is shifted before cloning: {act('g')} "
            f"changes how it is made, and {act('E')} shifts the recording it made"
            if row.get("tuning") else None)


def shifts_recording(row):
    """Whether ``row``'s pitch is moved in its finished recording (``CastingSession.shift_pitch``): every voice but a
    Drama 3 clone, which is cloned again from its shifted base (unless it uses a take a person modified, which
    cloning again would lose)."""
    return bool(not row.get("derived_from") or row.get("tuning") or row.get("recording_pitch")
                or made_tuning(row.get("selected"))
                or ((row.get("selected") or {}).get("creation") or {}).get("modified_from"))


class SampleTextDraft:
    """The words one voice's accepted sample is sent to Drama 3 with, clip by clip, as cast ``T`` edits them.

    ``view`` is ``CastingSession.sample_clips``. A clip's text ``""`` leaves
    that clip out of the sample (the rest joined again on save).
    """

    def __init__(self, view):
        self.view = view
        self.clips = view["clips"]
        self.original = [clip["text"] for clip in self.clips]
        self.texts = list(self.original)
        self.publishing = False  # opened by Publish: the words are saved with it, not by the editor
        self._kept = {}

    @property
    def changed(self):
        return self.texts != self.original

    @property
    def unrecorded(self):
        """Whether a clip's words are only what the recognizer heard: saving confirms them, changed or not."""
        return not all(clip.get("recorded", True) for clip in self.clips)

    @property
    def savable(self):
        return self.changed or (self.unrecorded and bool(self.view.get("editable", True)))

    def left_out(self, position):
        return not self.texts[position]

    def set_text(self, position, text):
        self.texts[position] = " ".join(text.split())

    def toggle_left_out(self, position):
        """Leave a clip out, or put it back with the words it had."""
        if self.texts[position]:
            self._kept[position] = self.texts[position]
            self.texts[position] = ""
        else:
            self.texts[position] = self._kept.pop(position, self.original[position])

    def summary(self):
        lines = []
        for position, (old, new) in enumerate(zip(self.original, self.texts)):
            name = f"Clip {position + 1}" if len(self.texts) > 1 else "The sample"
            if not new:
                lines.append(f"{name} is left out.")
            elif new != old:
                lines.append(f"{name}'s words are changed.")
            elif not self.clips[position].get("recorded", True):
                lines.append(f"{name}'s words are confirmed as the recognizer heard them.")
        return lines or ["Nothing changed."]


class EffectsDraft:
    """One voice's pitch and sound as the effects dialog (cast ``E``) edits them, before anything is saved.

    ``pitch`` is semitones: a Drama 3 clone's pitch (``derived_from.pitch``,
    cloned again on save), else how far its finished recording is shifted
    (``CastingSession.shift_pitch``); both need new takes of every line. The
    sound (``voice_sound``: effect, strength, space) only puts chapters together
    again. ``pitch_reason`` says why pitch cannot be changed here, else None.
    """

    FIELDS = ("pitch", "effect", "strength", "space")
    LABELS = {"pitch": "Pitch", "effect": "Effect", "strength": "Strength", "space": "Space"}

    def __init__(self, row):
        from .voice_sound import DEFAULT_STRENGTH, normalized
        self.row = row
        sound = normalized(row.get("sound") or {})
        self.recloned = not shifts_recording(row)
        self.original_pitch = (row.get("pitch") or 0) if self.recloned else (row.get("recording_pitch") or 0)
        self.original_sound = sound
        self.pitch = self.original_pitch
        self.effect = sound.get("effect")
        self.strength = sound.get("strength", DEFAULT_STRENGTH)
        self.space = sound.get("space")
        self.pitch_reason = self._pitch_reason(row)

    @staticmethod
    def _pitch_reason(row):
        if not shifts_recording(row):
            return None
        if row.get("canonical_voice_id") not in (None, row["voice_id"]):
            return (f"it uses {row.get('canonical_label') or 'another voice'}'s recording: give it its own "
                    "recording first (D)")
        if row.get("selected") is None:
            return "it has no accepted take yet: its recording is shifted, so accept one first"
        if (row.get("selected") or {}).get("inherited") and row.get("recording_pitch"):
            return "its recording is an earlier book's, shifted in that book: change its pitch there"
        return None

    def options(self, field):
        """``[(value, label)]`` the field can take, in order."""
        from .pitch_shift import PITCH_LIMIT, pitch_words
        from .voice_sound import EFFECTS, SPACES, STRENGTHS
        if field == "pitch":
            return [(value, pitch_words(value)) for value in range(-PITCH_LIMIT, PITCH_LIMIT + 1)]
        if field == "effect":
            return [(None, "None")] + [(name, entry[0]) for name, entry in EFFECTS.items()]
        if field == "strength":
            return [(name, name.capitalize()) for name in STRENGTHS]
        if field == "space":
            return [(None, "None")] + [(name, entry[0]) for name, entry in SPACES.items()]
        raise ValueError("Unknown effects field")

    def editable(self, field):
        if field == "pitch":
            return self.pitch_reason is None
        if field == "strength":
            return self.effect is not None
        return field in self.FIELDS

    def value(self, field):
        return getattr(self, field)

    def step(self, field, delta):
        """Move ``field`` ``delta`` options along (no wrap for pitch, wrapping for the lists); False if it cannot."""
        if not self.editable(field):
            return False
        values = [value for value, _ in self.options(field)]
        index = values.index(self.value(field)) if self.value(field) in values else 0
        if field == "pitch":
            index = max(0, min(len(values) - 1, index + delta))
        else:
            index = (index + delta) % len(values)
        if values[index] == self.value(field):
            return False
        setattr(self, field, values[index])
        return True

    def value_text(self, field):
        if field == "pitch" and self.pitch_reason is not None:
            from .pitch_shift import pitch_words
            return f"{pitch_words(self.pitch)} (cannot change: {self.pitch_reason})"
        if field == "strength" and self.effect is None:
            return "—"
        return dict(self.options(field)).get(self.value(field), str(self.value(field)))

    def help_text(self, field):
        """What the highlighted value does."""
        from .voice_sound import EFFECTS, SPACES
        if field == "pitch":
            return ("Drama 3 copies pitch from the recording, so "
                    + ("this changed voice is cloned again from its base recording shifted this far"
                       if self.recloned else "this voice's recording is shifted this far and becomes its "
                       "accepted take") + "; the formants move a third as far and a lowered voice's intonation "
                    "flattens. Every line of the voice is rendered again (new takes).")
        if field == "effect":
            return EFFECTS[self.effect][1] if self.effect else "No effect: the voice as recorded."
        if field == "strength":
            return "How much of the effect is heard over the voice itself."
        return SPACES[self.space][1] if self.space else "No space: no reverb is added."

    def sound(self):
        from .voice_sound import normalized
        value = {}
        if self.effect:
            value.update(effect=self.effect, strength=self.strength)
        if self.space:
            value["space"] = self.space
        return normalized(value)

    @property
    def pitch_changed(self):
        return self.pitch != self.original_pitch

    @property
    def sound_changed(self):
        return self.sound() != self.original_sound

    @property
    def changed(self):
        return self.pitch_changed or self.sound_changed

    def reset(self):
        """No effect and no space, strength back to its default (pitch is left as it is)."""
        from .voice_sound import DEFAULT_STRENGTH
        self.effect, self.strength, self.space = None, DEFAULT_STRENGTH, None

    def summary(self):
        """What saving does, one line per change, or a line saying nothing changed."""
        from .pitch_shift import pitch_words
        from .voice_sound import words
        lines = []
        if self.sound_changed:
            lines.append(f"Sound: {words(self.original_sound)} → {words(self.sound())}. The chapters this voice "
                         "speaks in are put together again from their takes at the next render; nothing is "
                         "rendered again. Later books of the series inherit it.")
        if self.pitch_changed:
            lines.append(f"Pitch: {pitch_words(self.original_pitch)} → {pitch_words(self.pitch)}. "
                         + ("The changed voice is cloned again (a job, as g does)" if self.recloned else
                            "Its recording is shifted, checked and accepted (a job)")
                         + ": every line of this voice gets new takes at the next render.")
        return lines or ["Nothing changed."]


class CastController(LoggedJobs):
    """Casting state for a screen: rows, statuses, filtering, and job-backed actions."""

    _trial_book = None  # the book as last read for a trial (``_saved_book``)
    in_book = True     # the shared voices' cast (``shared_casting``) has no book: no lines, no accent plan
    open_next = None   # the cast to open once this one closes ("shared", or "book" from there)

    def __init__(self, session, player, *, config_path=None, jobs=None, on_change=None,
                 clock=time.monotonic, describe_error=None):
        self.session = session
        self.player = player
        self.config_path = config_path
        if describe_error is None:
            from .diagnostics import configured_secrets, safe_error_text
            secrets = configured_secrets(getattr(session, "config", {}) or {})
            describe_error = lambda error: display(safe_error_text(error, secrets=secrets))  # noqa: E731
        self._describe_error = describe_error
        self._start_log(jobs=jobs, on_change=on_change, clock=clock, describe_error=describe_error)
        # Saving a field never waits for another voice's generation.
        self.jobs.add_independent_lane(SAVE_LANE)
        self.jobs.add_independent_lane(RECORDING_LANE, RECORDINGS_AT_ONCE)
        one_thread = getattr(session, "verify_on_one_thread", None)
        if callable(one_thread):
            one_thread()  # a take is checked again beside a voice being made and checked
        # Asking the text model to revise descriptions changes nothing, so it waits for nothing either.
        self.jobs.add_independent_lane(ASK_LANE)
        self.jobs.add_independent_lane(PLAYBACK_LANE)
        self._warming_stopped = threading.Event()
        self.requests_factory = None  # tests supply the model; otherwise the book's analysis provider
        self.accent_factory = None  # tests supply the accent review; otherwise this book's (open_accents)
        # Each hosted designer's generations run up to its own limit (at most GENERATIONS) at once,
        # beside the other designer's, all sharing one store lease and verifier thread.
        self._pools = {}
        self.generation_errors = {}  # canonical voice ID -> why its last generation here failed, until one succeeds
        config = getattr(session, "config", {}) or {}
        self.generation_limits = {designer: generation_limit(config, designer) for designer in GENERATE_LANES}
        for designer, limit in self.generation_limits.items():
            if limit > 1:
                self.jobs.add_lane(GENERATE_LANES[designer], limit, group="generate",
                                   opening=lambda designer=designer: self._open_pool(designer),
                                   closing=lambda designer=designer: self._close_pool(designer))
        self.filter = CastFilter()
        self._rows = []
        # The show-all view (H): voices the list leaves out (``CastingSession.unused_rows``), kept apart
        # from ``rows`` so counts, bulk generation and choosers see only the voices this book uses.
        self.show_all = False
        self._unused = []
        self._earlier_voices = None
        self.compare = None  # (voice_id, candidate_id) marked for A/B
        self.reopen = False  # a character merge changed the cast: the screen reopens on the saved book
        self.accents_unsaved = lambda: False  # whether the accent plan shown beside this cast has unsaved changes
        self.voice_changes = 0  # finished jobs that changed a voice: an unedited accent plan is read again
        session.notify = lambda message: self.log(str(message))
        self._model_watch = None

    # The local speech server's model ------------------------------------------

    def watch_speech_model(self):
        """Keep ``speech_model`` current while a screen is open; a cast that uses no speech server has none."""
        from .served_designers import ModelWatch, uses_speech_server
        config = getattr(self.session, "config", None)
        if self._model_watch is None and uses_speech_server(config):
            self._model_watch = ModelWatch(config, self._on_change)

    def stop_watching(self):
        if self._model_watch is not None:
            self._model_watch.stop()

    def unload_speech_model(self):
        """Free the speech server's model memory now; refused, with the reason, while something uses it."""
        from .auto_serve import unload_models
        from .served_designers import uses_speech_server
        config = getattr(self.session, "config", None)
        if not uses_speech_server(config):
            raise ValueError("This cast does not use the shared speech server, so there is no model of it to unload")

        def unload():
            unloaded = unload_models(config)
            self.log(f"Unloaded: {', '.join(unloaded)}" if unloaded else "No speech model was loaded")
        return self.jobs.submit("Unload the speech model", unload, lane=SAVE_LANE)

    @property
    def speech_model(self):
        """What the local speech server has loaded, in plain words, or None."""
        return self._model_watch.words if self._model_watch is not None else None

    # Reading -----------------------------------------------------------------

    def refresh(self):
        self._rows = self.session.rows()
        self._unused = (self.session.unused_rows() if self.show_all and hasattr(self.session, "unused_rows")
                        else [])
        return self._rows

    @property
    def rows(self):
        return self._rows

    @property
    def unused(self):
        """The voices only the show-all view lists."""
        return self._unused

    def toggle_all(self):
        """Show or hide the voices this book has no line for, and earlier books' characters; True when shown."""
        self.show_all = not self.show_all
        self.refresh()
        return self.show_all

    def cycle_status_filter(self):
        """The list's next status filter (f): every voice, then each status in turn; the new one."""
        self.filter.status = next_status_filter(self.filter.status)
        return self.filter.status

    def toggle_sort(self):
        """Sort the list by status (what needs attention first) or back to cast order (o); True when by status."""
        self.filter.by_status = not self.filter.by_status
        return self.filter.by_status

    def row(self, voice_id):
        return next((row for row in [*self._rows, *self._unused] if row["voice_id"] == voice_id), None)

    def lines_text(self, row):
        """What the voice says in this book, and how each line is heard (``voice_lines``): cast L."""
        from .voice_lines import describe
        bundle = getattr(self.session, "bundle", None)
        if not bundle or row.get("earlier_book"):
            return "This voice says no line of this book."
        names = {other["voice_id"]: label(other) for other in [*self._rows, *self._unused]}
        return describe(bundle, row["voice_id"], names)

    def status(self, row):
        return voice_status(row, self.jobs.active_scopes("voice"), self.generation_errors)

    def hidden(self):
        """How many voices the filter leaves out of the list."""
        return len(self._rows) + len(self._unused) - len(self.visible())

    def empty_words(self):
        """Why the list shows no voice (``visible()`` is empty): the filter hides them, or there are none."""
        hidden = self.hidden()
        if not hidden:
            return "This book has no voices."
        chosen = [f"status {self.filter.status}"] if self.filter.status is not None else []
        chosen += [f"“{self.filter.text.strip()}”"] if self.filter.text.strip() else []
        return f"No voice matches the filter ({', '.join(chosen)}). It hides {hidden} voice{'s' if hidden != 1 else ''}."

    def visible(self):
        """``[(row, status, note)]`` as the list shows them: a group's voices right after the group."""
        active = self.jobs.active_scopes("voice")
        listed = [*self._rows, *self._unused]
        by_id = {row["voice_id"]: row for row in listed}
        result = []
        for row in listed:
            status, note = voice_status(row, active, self.generation_errors)
            shared = share_note(row, self._rows)
            if status == "shared":
                note = ""   # the share note says whose voice, by name
            unused = "no line in this book" if row.get("unused") and not row.get("earlier_book") else ""
            note = "; ".join(part for part in (group_note(row, by_id), shared, unused, note) if part)
            # The text filter also finds a voice by whom it shares with.
            if self.filter.matches(row, status, shared):
                result.append((row, status, note))
        if self.filter.by_status:
            result.sort(key=lambda item: (STATUSES.index(item[1]), label(item[0]).casefold()))
            return result
        # The voices with the most passages first; a group's voices follow it, the busiest first too.
        result.sort(key=lambda item: -(item[0].get("passages") or 0))
        shown = {item[0]["voice_id"] for item in result}
        members = {}
        for item in result:
            if item[0].get("member_of") in shown:
                members.setdefault(item[0]["member_of"], []).append(item)
        ordered = []
        for item in result:
            if item[0].get("member_of") not in shown:
                ordered += [item, *members.get(item[0]["voice_id"], [])]
        return ordered

    def counts(self):
        active = self.jobs.active_scopes("voice")
        counts = {}
        for row in self._rows:
            status = voice_status(row, active, self.generation_errors)[0]
            counts[status] = counts.get(status, 0) + 1
        return counts

    def status_counts(self):
        """``[(status, voices)]`` a status filter can choose from, in the filter's order."""
        listed = [self.status(row)[0] for row in [*self._rows, *self._unused]]
        return [(status, listed.count(status)) for status in STATUS_FILTERS if status is not None and status in listed]

    def ready(self):
        return sum(row.get("selected") is not None for row in self._rows)

    def details(self, row):
        return detail_sections(row, self._rows, *self.status(row))


    # Playback ----------------------------------------------------------------

    def sample(self, row, candidate_id=None):
        """The audio path to play: one take, or the accepted take."""
        if candidate_id is not None:
            item = next((item for item in candidate_rows(row) if item["candidate_id"] == candidate_id), None)
            if item is None or not item["audio"]:
                raise ValueError("That take has no saved audio")
            return item["audio"]
        if row.get("selected") is None:
            if not row.get("candidates") and not row.get("rejected"):
                raise ValueError(f"{label(row)} has no voice yet: press {act('g')} to generate it")
            raise ValueError(f"{label(row)} has no accepted take yet: {act('Tab to its takes')} to play or accept one")
        return clip_paths(row["selected"])

    def take_key(self, row, audio):
        """``(voice_id, candidate_id)`` of the take whose audio is ``audio``; ``candidate_id`` None for the accepted
        take played without a take chosen (what the screen's playback is keyed by)."""
        if row.get("selected") is not None and str(clip_paths(row["selected"])) == str(audio):
            return row["voice_id"], None
        item = next((item for item in candidate_rows(row) if item["audio"] and str(item["audio"]) == str(audio)), None)
        return row["voice_id"], item["candidate_id"] if item else None

    def mark_compare(self, row, candidate_id):
        self.compare = (row["voice_id"], candidate_id)
        self.log(f"Marked take {candidate_id} of {label(row)} for comparison; press {act('x')} on another take")

    def compare_partner(self, row, candidate_id):
        """The other take to play when comparing, or None when nothing is marked for this voice."""
        if self.compare is None or self.compare[0] != row["voice_id"]:
            return None
        return self.compare[1] if candidate_id != self.compare[1] else None

    # Confirmation text for actions with wide effects --------------------------

    #: A new take is only a try here: it joins the takes, and a person keeps the one they want.
    tries = False

    def regenerate_warning(self, row):
        if self.tries:
            return ""
        others = [label(other) for other in self._rows
                  if other["voice_id"] != row["voice_id"] and canonical(other) == canonical(row)]
        warnings = []
        if others:
            warnings.append("This voice is shared; the new voice also replaces it for " + "; ".join(others) + ".")
        if (row.get("selected") or {}).get("inherited"):
            warnings.append("It is inherited from an earlier book; this book gets its own new voice.")
        if row.get("selected") is not None:
            warnings.append("The accepted take is replaced by the new one (old takes stay available).")
        return " ".join(warnings)

    # Actions (background jobs) -----------------------------------------------

    def _submit(self, title, run, row=None, voices=None, designer=None, reads_settings=False, keeps_voice=None):
        """Work that makes sound: in line with the rest. ``reads_settings``: a generation that saves no settings
        of its own, only reads the voice's as it starts (``_follows_settings``)."""
        scope = {"voice": voices if voices is not None else ([canonical(row)] if row else [])}
        if designer is not None:
            scope["designer"] = designer
        if reads_settings:
            scope["reads_settings"] = True
        if keeps_voice:
            scope["keeps_voice"] = keeps_voice
        if row is not None:
            scope["voice_id"] = row["voice_id"]
        return self.jobs.submit(title, run, scope=scope)

    def _submit_save(self, title, run, row, *, waits=True):
        """Save a voice's settings at once, also while it or any other voice is made: a generation reads them as it
        starts, so one still queued uses the new ones. It follows only this voice's work that saves settings
        itself (``waits``: False for what no other work touches)."""
        voice = canonical(row)
        making = any(job.state == RUNNING and job.scope.get("reads_settings")
                     and voice in _scope_list(job.scope.get("voice")) for job in self.jobs.jobs())
        job = self._beside(title, run, row, SAVE_LANE, (lambda other: not other.scope.get("reads_settings"))
                           if waits else None)
        if making and waits:
            self.log(f"{label(row)} is being made now with the settings it had; this one is for the next time")
        return job

    def _submit_choice(self, title, run, row, *, lane=SAVE_LANE, puts_in_use=False):
        """Choose, copy or change a voice's recording: at once, unless that voice itself is queued or being made,
        whose new take would otherwise replace the choice. No other voice's work holds it up.

        ``puts_in_use``: it only puts a take in use, so work that leaves that take in use does not hold it up."""
        def keeps(other):
            keeping = other.scope.get("keeps_voice")
            return keeping == ALWAYS or keeping == UNTIL_STARTED and other.state == QUEUED
        return self._beside(title, run, row, lane, lambda other: not (puts_in_use and keeps(other)))

    def _beside(self, title, run, row, lane, follows):
        """A job of ``row``'s voice beside everything else, after the voice's earlier jobs ``follows`` says."""
        voice = canonical(row)
        job = self.jobs.submit(title, run, scope={"voice": [voice], "voice_id": row["voice_id"]}, lane=lane,
                               after=None if follows is None else lambda other: (
                                   voice in _scope_list(other.scope.get("voice")) and follows(other)))
        ahead = self.jobs.followed(job)
        if ahead:
            self.log(f"{title}: once this voice's own work is done ({ahead[-1].label})")
        return job

    def generation_refused(self, row):
        """Why ``row``'s voice cannot be generated (a group heard only as its characters), else None."""
        return self.session.unheard_reason(row["voice_id"])

    def tuning_draft(self, row):
        """ZONOS3-Mini's editor for a changed voice (``zonos_voice.TuningDraft``), from its last settings."""
        from .zonos_voice import MINI, TuningDraft
        if not row.get("derived_from"):
            raise ValueError("Only a changed voice (made from another voice) can be tuned")
        return TuningDraft((row.get("last_tunings") or {}).get(MINI), base=self.base_label(row),
                           direction="" if row.get("modifies") else row.get("prompt") or "")

    def base_label(self, row):
        """The voice a changed voice is made from, as the list names it."""
        if row.get("modifies"):
            return "this take"
        base = row["derived_from"].get("voice_id")
        return label(self.row(base)) if self.row(base) else display(row.get("derived_label") or str(base))

    def tuning_refused(self, row):
        """Why no ZONOS3 model can make ``row``'s clips now, or None: they start from its main voice's."""
        return f"{self.base_label(row)} has no voice yet" if row.get("base_clips") == 0 else None

    def regenerate(self, row, designer="local", *, pitch=None, tuning=None, direction=None):
        """Generate ``row``'s voice; ``pitch`` (a changed voice's shift, typed text) is saved first in the same job.

        ``tuning``: a changed voice's ZONOS3 settings, saved first too; ``""`` clones it with Drama 3 again.
        ``direction``: the clone direction, saved first when it changed.
        """
        if designer not in DESIGNERS:
            raise ValueError("Unknown voice designer")
        reason = self.generation_refused(row)
        if reason:
            raise ValueError(reason)
        voice_id = row["voice_id"]
        title = f"Generate {label(row)} {DESIGNERS[designer]}"
        if tuning is not None and not row.get("derived_from"):
            raise ValueError("Only a changed voice (made from another voice) can be tuned")
        if tuning:
            def tuned():
                self.session.update_prompt(voice_id, tuning=tuning)
                return self.session.regenerate(voice_id, voice_designer="local")
            return self._submit(f"Make {label(row)} with {tuning_words(tuning)}",
                                self._generating(row, tuned), row)
        if row.get("derived_from"):
            # Made again without being asked how (in bulk): the way it was last made.
            again = tuning is None and row.get("tuning")
            title = f"Make {label(row)} with {tuning_words(again)}" if again else f"Clone {label(row)} with Drama 3"
        saved = {"tuning": ""} if tuning == "" else {}
        keeps = ALWAYS if self.tries and not row.get("regeneration") else None
        if direction is not None:
            self.validate_field(row, "prompt", direction)
            saved["prompt"] = direction
        # A changed voice is cloned locally, whichever designer was chosen.
        hosted = designer if not row.get("derived_from") else None
        if pitch is not None:
            self.validate_field(row, "pitch", pitch)
            semitones = parse_pitch(pitch)

            def pitched():
                self.session.update_prompt(voice_id, pitch=semitones, **saved)
                return self.session.regenerate(voice_id, voice_designer=designer)
            return self._submit(f"{title} ({pitch_words(semitones)})", self._generating(row, pitched), row,
                                designer=hosted)
        if self.generation_limits.get(designer, 1) > 1 and not row.get("derived_from"):
            # A changed voice is cloned from its main voice by the local model, so it stays serial.
            return self.jobs.submit(title, self._generating(row, lambda: self._pools[designer].regenerate(voice_id)),
                                    scope={"voice": [canonical(row)], "voice_id": voice_id, "designer": hosted,
                                           "reads_settings": True, "keeps_voice": keeps},
                                    lane=GENERATE_LANES[designer])

        def generated():
            if saved:
                self.session.update_prompt(voice_id, **saved)
            return self.session.regenerate(voice_id, voice_designer=designer)
        return self._submit(title, self._generating(row, generated), row, designer=hosted, reads_settings=not saved,
                            keeps_voice=keeps)

    def _generating(self, row, run, *, a_try=False):
        """``run`` keeping why it failed with the voice (the list and details say it) until a generation succeeds.

        ``a_try``: the take only joins the others here too (``modify``), and reads the words of the take it is from."""
        voice = canonical(row)

        def generate():
            try:
                if not a_try:
                    self._write_missing_script(row["voice_id"])
                result = run()
            except JobCancelled:
                raise
            except Exception as error:
                self._generation_failed(voice, error)
                raise
            self.generation_errors.pop(voice, None)
            if self.tries or a_try:
                self.log(f"{label(row)} has a new take, not in use yet. Listen to it: {act('a')} uses it, "
                         f"{act('Y')} changes it further, {act('z')} discards it.")
            return result
        return generate

    def _write_missing_script(self, voice_id):
        write = getattr(self.session, "write_missing_script", None)
        if callable(write):
            write(voice_id, config_path=self.config_path)

    def _generation_failed(self, voice, error):
        self.generation_errors[voice] = error_headline(self._describe_error(error)) or type(error).__name__

    def _job_failed(self, job):
        """A designer that refused the account, or a local one that cannot be loaded, makes no other voice either:
        its queued ones wait for the person instead."""
        why = {"ProviderAccountRefused": "the service refused the account",
               "DesignerUnavailable": "it cannot be used now"}.get(job.error_type)
        if why is None:
            return
        designer = job.scope.get("designer")
        waiting = self.jobs.cancel_queued(
            lambda queued: designer is not None and queued.scope.get("designer") == designer)
        if waiting:
            self.log(f"Stopped: {len(waiting)} queued voice(s) {DESIGNERS[designer]} were not started, because "
                     f"{why}: {error_headline(job.error).rstrip('. ')}. Once that is put right, B queues "
                     "every voice still missing.", "error")

    def _open_pool(self, designer):
        from .casting_batch import GenerationPool
        pool = GenerationPool(self.session, self.generation_limits[designer], designer=designer)
        pool.open()
        self._pools[designer] = pool

    def _close_pool(self, designer):
        pool = self._pools.pop(designer, None)
        if pool is not None:
            pool.close()

    def rejected_take(self, row, candidate_id):
        """The failed sample behind a takes-table row, or None for an ordinary take."""
        item = next((item for item in candidate_rows(row) if item["candidate_id"] == candidate_id), None)
        return (item or {}).get("rejected")

    def accept(self, row, candidate_id):
        voice_id = row["voice_id"]
        rejected = self.rejected_take(row, candidate_id)
        if rejected is not None:
            # A person listened and chose it: checked again under today's rules, else saved as their choice.
            return self._submit_choice(f"Accept failed take {candidate_id} for {label(row)}",
                                       lambda: self.session.accept_rejected(voice_id, rejected["attempt_file"]), row,
                                       lane=RECORDING_LANE, puts_in_use=True)
        return self._submit_choice(f"Accept take {candidate_id} for {label(row)}",
                                   lambda: self.session.accept(voice_id, candidate_id), row, lane=RECORDING_LANE,
                                   puts_in_use=True)

    def original(self, row):
        """The recording a changed voice starts from: its main voice's accepted take, to listen to beside a try."""
        base = self.row((row.get("derived_from") or {}).get("voice_id") or "")
        if base is None or base.get("selected") is None:
            raise ValueError(f"{self.base_label(row)} has no recording to listen to here")
        return self.sample(base)

    def take(self, row, take_id):
        """One of ``row``'s takes as the list shows it (``candidate_rows``), or None."""
        return next((item for item in candidate_rows(row) if item["candidate_id"] == take_id), None)

    def other_takes(self, row, kept=None):
        """The takes that can go when only ``kept`` (default: the one in use) stays, as the list shows them."""
        items = candidate_rows(row)
        kept = kept or next((item["candidate_id"] for item in items if item["accepted"]), None)
        stays = next((item for item in row.get("candidates", []) if item["candidate_id"] == kept), {})
        shifted_from = (((stays.get("creation") or {}).get("pitch_shift") or {}).get("source") or {}).get("candidate_id")
        return [item for item in items if item["candidate_id"] not in (kept, shifted_from)
                and item["designer"] != "inherited"]

    def modify_refused(self, row, take_id=None):
        """Why ``row``'s take cannot be modified (``modifying``), or None. Any voice's own saved takes can."""
        if row.get("earlier_book"):
            return f"{label(row)} is not in this book"
        if canonical(row) != row["voice_id"]:
            return f"{label(row)} uses another voice's recording: modify that voice's takes, or {act('D')} first"
        if take_id is None or any(take["candidate_id"] == take_id for take in row.get("candidates", [])):
            return None
        if self.rejected_take(row, take_id) is not None:
            return f"This take failed verification, so its words are not certain: {act('a')} on it first if it sounds right"
        return "This take is an earlier book's: modify it in that book"

    def modifying(self, row, take_id, made=None):
        """``row`` as ``cast_flows.change_settings`` reads one to be made from its own take ``take_id``.

        ``made``: the settings to start from (another modified take's); else nothing changes yet.
        """
        refused = self.modify_refused(row, take_id)
        if refused:
            raise ValueError(refused)
        source = next(take for take in row["candidates"] if take["candidate_id"] == take_id)
        return self._as_made(row, made or {"instruction": START_DIRECTION}, modifies=take_id, last_tunings={},
                             derived_from={"voice_id": row["voice_id"], "instruction": START_DIRECTION},
                             base_clips=clip_count(source))

    def settings_of(self, row, take_id):
        """``row`` as if it had last been made like one of its takes, for ``cast_flows.change_settings``; ValueError
        when that take was not made from another recording."""
        candidate = next((item for item in row.get("candidates", []) if item["candidate_id"] == take_id), {})
        made = made_from(candidate)
        modified = (candidate.get("creation") or {}).get("modified_from")
        if modified:
            if all(take["candidate_id"] != modified["candidate_id"] for take in row["candidates"]):
                raise ValueError(f"The take this one was made from is gone: {act('Y')} starts from this one instead")
            return self.modifying(row, modified["candidate_id"], modified)
        if not row.get("derived_from") or not isinstance(made, dict) or not made.get("instruction"):
            raise ValueError("This take has no settings to start from: it was not made from another recording. "
                             f"{act('Y')} makes a new take from it")
        return self._as_made(row, made)

    @staticmethod
    def _as_made(row, made, **changes):
        from .zonos_voice import valid_tuning
        row = {**row, **changes}
        tuning = made["tuning"] if valid_tuning(made.get("tuning")) else None
        return {**row, "prompt": made["instruction"], "pitch": made.get("pitch") or 0, "tuning": tuning,
                "last_tunings": {**(row.get("last_tunings") or {}), **({tuning["engine"]: tuning} if tuning else {})}}

    def modify(self, row, *, direction=None, pitch=None, tuning=None):
        """Make a new take from one of ``row``'s own takes; ``row`` and the settings come from ``modifying``."""
        reason = self.generation_refused(row)
        if reason:
            raise ValueError(reason)
        self.validate_field(row, "prompt", direction or row["prompt"])
        semitones = parse_pitch(pitch) if pitch is not None else None
        way = tuning_words(tuning) if tuning else "Drama 3" + (f" ({pitch_words(semitones)})" if semitones else "")
        voice_id, take_id = row["voice_id"], row["modifies"]
        return self._submit(f"Modify a take of {label(row)} with {way}", self._generating(row, lambda: (
            self.session.modify_take(voice_id, take_id, instruction=direction or row["prompt"], pitch=semitones,
                                     tuning=tuning or None)), a_try=True), row, reads_settings=True,
            keeps_voice=ALWAYS)

    def discard(self, row, take_ids):
        """Delete takes for good (never the one in use)."""
        take_ids = list(take_ids)
        return self._submit_choice(f"Discard {takes_word(len(take_ids))} of {label(row)}",
                                 lambda: self.session.discard_takes(row["voice_id"], take_ids), row)

    def keep(self, row, take_id, discard=()):
        """Put a take in use and then discard ``discard``; nothing is discarded when it cannot be used."""
        discard = list(discard)
        if not discard:
            return self.accept(row, take_id)
        voice_id, rejected = row["voice_id"], self.rejected_take(row, take_id)

        def run():
            if rejected is not None:
                self.session.accept_rejected(voice_id, rejected["attempt_file"])
            else:
                self.session.accept(voice_id, take_id)
            self.session.discard_takes(voice_id, discard)
        return self._submit_choice(f"Keep a take of {label(row)} and discard {takes_word(len(discard), 'other ')}",
                                   run, row, lane=RECORDING_LANE)

    def validate_field(self, row, field, value):
        """Raise ``ValueError`` with the session's own message before anything is queued."""
        from ..speech_traits import validate_speech_traits
        from .casting import MAX_PROMPT_CHARACTERS, MAX_REFERENCE_CHARACTERS, _validate_text
        if field == "prompt":
            _validate_text(value, "Voice prompt", MAX_PROMPT_CHARACTERS)
        elif field == "reference_text":
            _validate_text(value, "Sample text", MAX_REFERENCE_CHARACTERS)
        elif field == "speech_traits":
            if value != "":
                validate_speech_traits(value)
        elif field == "accent":
            if value != "":
                from .speech_traits import validate_accent
                validate_accent(value)
        elif field == "pitch":
            parse_pitch(value)
            if not row.get("derived_from"):
                raise ValueError("Only a changed voice (cloned from another voice) has a pitch shift")
        else:
            raise ValueError("Unknown voice field")

    def field_value(self, row, field):
        if field not in FIELDS:
            raise ValueError("Unknown voice field")
        if field == "pitch":
            return str(row.get("pitch") or 0)
        if field == "accent" and not row.get("accent"):
            # Offer the cue the voice description suggests; saving it is still the person's choice.
            return row.get("accent_suggestion") or ""
        return row.get(field) or ""

    def save_field(self, row, field, value):
        self.validate_field(row, field, value)
        voice_id = row["voice_id"]
        if field == "accent" and row.get("accent_book"):
            # A voice from an earlier book: its accent is changed in that book (the dialog says so).
            return self._submit_save(f"Save the accent cue for {label(row)} in {row['accent_book']}",
                                     lambda: self.session.update_prompt(voice_id, accent=value,
                                                                        accent_in_earlier_book=True), row)
        if field == "pitch":
            value = parse_pitch(value)
        return self._submit_save(f"Save {FIELDS[field].lower()} for {label(row)}",
                                 lambda: self.session.update_prompt(voice_id, **{field: value}), row)

    # A voice's pitch and sound (the effects dialog, E) -------------------------

    def sample_text(self, row):
        """The sample text dialog's draft for ``row`` (``SampleTextDraft``); raises when it cannot be shown."""
        if row.get("earlier_book"):
            raise ValueError(f"{label(row)} is not in this book")
        return SampleTextDraft(self.session.sample_clips(row["voice_id"]))

    def next_scripts(self, row):
        """The scripts dialog's draft for ``row``: every clip the next generation reads (``SampleTextDraft``)."""
        if row.get("earlier_book"):
            raise ValueError(f"{label(row)} is not in this book")
        return SampleTextDraft(self.session.next_scripts(row["voice_id"]))

    def several_clips(self, row):
        """Whether ``row``'s next generation reads more than one script."""
        return bool(self.session.next_scripts(row["voice_id"]).get("several"))

    def save_next_scripts(self, row, draft):
        """Save the next generation's scripts at once (nothing is recorded); ``draft``: the edited
        ``SampleTextDraft``, or its list of texts."""
        texts, voice_id = list(getattr(draft, "texts", draft)), row["voice_id"]
        return self._submit_save(f"Save {label(row)}'s sample scripts",
                                 lambda: self.session.set_next_scripts(voice_id, texts), row)

    def check_sample_words(self, text, *, next_generation=False):
        """Why ``text`` may not be a clip's words (it says a word whose reading a person chose), else None.

        ``next_generation``: a script still to be spoken, where a say-as word is read as its spelling
        (``samples.as_spoken``); a recording already made said every such word its own way.
        """
        from .samples import ruled_word_in, ruled_words
        word = ruled_word_in(text, ruled_words(getattr(self.session, "bundle", None), said_as=not next_generation))
        if word:
            return (f"It says {word!r}, a word whose reading you chose: the voice would learn its own way of "
                    "saying it. Leave this clip out (x), or make the voice again (g)")
        return None

    def clip_audio(self, row, position):
        """The path to play for one clip of the accepted sample (on a playback worker)."""
        return self.session.sample_clip_audio(row["voice_id"], position)

    def save_sample_text(self, row, draft):
        """Save the corrected words as a job (it writes a new accepted take of the same recording)."""
        texts = list(draft.texts)
        voice_id, expected = draft.view["voice_id"], draft.view["candidate_id"]
        return self._submit_choice(f"Correct the words of {label(row)}'s sample",
                                   lambda: self.session.correct_sample_text(voice_id, texts,
                                                                            expected_candidate_id=expected), row,
                                   lane=RECORDING_LANE)

    def effects_draft(self, row):
        """The effects dialog's draft for ``row`` (``EffectsDraft``)."""
        if row.get("earlier_book"):
            raise ValueError(f"{label(row)} is not in this book")
        return EffectsDraft(row)

    def effect_preview(self, row, draft, *, dry=False):
        """The path to play for Listen: one of the voice's takes (else its recording) as the draft would sound.

        ``dry`` leaves the sound out: the voice as it is recorded and cloned
        (its pitch is part of that, since a recording is shifted before cloning;
        the sound is added only when chapters are put together). Called on a
        playback worker (``Playback.play`` with a function)."""
        from .voice_sound import words
        sound = {} if dry else draft.sound()
        path, what = self.session.effect_preview(row["voice_id"], sound or None,
                                                 pitch=draft.pitch - draft.original_pitch)
        pitch = (f", shifted {pitch_words(draft.pitch - draft.original_pitch)} as a rough preview (a render "
                 "clones new takes from the shifted recording)" if draft.pitch_changed else "")
        heard = "without its effects (as it is recorded and cloned)" if dry else words(sound).lower()
        self.log(f"Listening to {label(row)}: {what}{pitch}, {heard}")
        return path

    def save_effects(self, row, draft):
        """Save what the draft changed: the sound at once, the pitch as a job (it makes a recording)."""
        jobs = []
        voice_id = row["voice_id"]
        if draft.sound_changed:
            sound = draft.sound()
            jobs.append(self._submit_save(f"Save the sound of {label(row)}",
                                          lambda: self.session.set_voice_sound(voice_id, sound), row, waits=False))
        if draft.pitch_changed:
            if draft.pitch_reason is not None:
                raise ValueError(f"Its pitch cannot be changed: {draft.pitch_reason}")
            if draft.recloned:
                jobs.append(self.regenerate(row, "local", pitch=str(draft.pitch)))
            else:
                semitones = draft.pitch
                jobs.append(self._submit_choice(f"Shift {label(row)}'s recording {pitch_words(semitones)}",
                                                lambda: self.session.shift_pitch(voice_id, semitones), row,
                                                lane=RECORDING_LANE))
        return jobs

    # The book's accent plan, reviewed over the cast screen ---------------------

    def open_accents(self, on_ready, on_failed=lambda: None):
        """Prepare this book's accent review (``accent_review``) off the screen's thread.

        ``on_ready(controller)`` gets an ``AccentController`` on the saved plan
        (the model is asked only when the person asks, or for a first plan);
        the caller closes it when the review closes. ``on_failed()`` runs when
        it could not be prepared (the job then shows the error).
        """
        def run():
            factory = self.accent_factory or self._accent_controller
            try:
                controller = factory()
            except BaseException:
                on_failed()
                raise
            on_ready(controller)
            return controller
        return self.jobs.submit("Open the book's accent plan", run, lane=ASK_LANE)

    def _accent_controller(self):
        from .accent_review import AccentController, AccentPlanner
        planner = AccentPlanner(self.session.bundle, self.session.config, self.config_path, progress=self.log)
        if planner.load_saved():
            self.log(f"Opened the saved accent plan ({len(planner.groups)} group(s)).")
        return AccentController(planner)

    # A person's notes about the character ------------------------------------

    def notes_text(self, row):
        """The notes as the lines a person edits (``character_notes.to_text``)."""
        from .character_notes import to_text
        return to_text(row.get("notes"))

    def parse_notes(self, row, text):
        """The notes record the edited text gives; ``ValueError`` saying why it cannot be saved."""
        from .character_notes import from_text, validate_notes
        return validate_notes(from_text(text))

    def save_notes(self, row, text):
        """Save the edited notes for this book; empty notes clear any inherited from an earlier book."""
        record = self.parse_notes(row, text)
        voice_id = row["voice_id"]
        return self._submit_save(f"Save your notes for {label(row)}",
                                 lambda: self.session.save_notes(voice_id, record), row, waits=False)

    def follow_notes(self, row, record, on_ready):
        """Ask the text model to make this voice's description agree with ``record`` (its notes), for review."""
        from .description_revision_prompts import FOLLOW_NOTES
        if not record:
            raise ValueError(f"{label(row)} has no notes for the description to follow")
        return self.revise_descriptions([{**row, "notes": record}], FOLLOW_NOTES, on_ready)

    # Every voice of the series (earlier_cast.py) -----------------------------------

    def series_voices(self, row, *, own_recording=False):
        """``[{"voice_id", "label", "note", "text", "earlier"}]``: every voice a person may choose for ``row``.

        This book's voices in the cast list, then this book's characters with no line in it, then the
        characters only earlier books of the series have (``note`` "from Book 1" beside the name,
        ``earlier``: taken into this book when chosen). ``own_recording``: only voices made on their own (not cloned, not sharing).
        """
        session = self.session
        found, seen = [], {row["voice_id"]}

        def add(voice_id, name, earlier=False, note=""):
            if voice_id not in seen:
                seen.add(voice_id)
                found.append({"voice_id": voice_id, "label": name, "note": note,
                              "text": f"{name}  ({voice_id})" + (f"   {note}" if note else ""), "earlier": earlier})
        for other in self.rows:
            if not own_recording or (not other.get("derived_from") and canonical(other) == other["voice_id"]):
                add(other["voice_id"], label(other))
        bundle = getattr(session, "bundle", None) or {}
        profiles = getattr(session, "_profiles", {}) or {}
        store = getattr(session, "store", None)
        for character in (bundle.get("cast") or {}).get("characters", []):
            voice_id = character.get("voice_id")
            profile = profiles.get(voice_id) or {}
            if (voice_id and profile and "member_of" not in profile
                    and (not own_recording or (not profile.get("derived_from")
                                               and (store is None or store.canonical_id(voice_id) == voice_id)))):
                add(voice_id, display(session.voice_label(voice_id)))
        for records in self._earlier_records().values():
            voice = records["voice"]
            if own_recording and (voice.get("derived_from") or (
                    store is not None and store.canonical_id(voice["id"]) != voice["id"])):
                continue
            from ..earlier_cast import note
            add(voice["id"], display(records["character"]["name"]), earlier=True, note=display(note(records)))
        return found

    def _earlier_records(self):
        directory = (getattr(self.session, "bundle", None) or {}).get("directory")
        if not directory:
            return {}
        from ..analysis_directory import _completed_directory
        from ..earlier_cast import by_voice
        try:
            document, registry, _ = _completed_directory(Path(directory).resolve())
        except (OSError, ValueError, KeyError):
            return {}
        return by_voice(document, registry)

    def _take_in(self, voice_id):
        """Take the earlier book's character whose voice is ``voice_id`` into this book; the book's path."""
        from ..analysis_revision import publish, read_for_revision
        from ..earlier_cast import by_voice, note, take_in
        path = Path(self.session.bundle["directory"]).resolve()
        document, registry, receipt = read_for_revision(path)
        records = by_voice(document, registry).get(voice_id)
        if records is None:
            raise ValueError(f"{voice_id} is no character of an earlier book that this book lacks")
        publish({path: take_in(document, [records])}, "earlier-characters", receipt, progress=self.log)
        self.log(f"Took {records['character']['name']} ({note(records)}) into this book")
        return path

    def _with_earlier(self, row, target, title, act):
        """Take ``target`` (an earlier book's character) in, then ``act(session)`` on the saved book; reopens.

        Two saves, not one candidate (as review-ui, speaker decisions and a group's setup do through
        ``earlier_cast.take_in``): ``act`` (sharing or cloning a voice) writes the casting session's own
        voice files, which name a voice of the saved cast, so the character is in the book first. When
        ``act`` fails the character stays taken in (without lines), and trying again needs no second take-in."""
        reason = self.blocked("take-in")
        if reason:
            raise ValueError(reason)

        def run():
            fresh = self.session_for(self._take_in(target["voice_id"]))
            try:
                act(fresh)
            finally:
                fresh.close()
            self.reopen = True
            self.log(f"{title}; reopening the cast")
        return self.jobs.submit(title, run, scope={"voice": []})

    def share(self, row, target):
        """``target``: a row, or a ``series_voices`` choice."""
        if row["voice_id"] == target["voice_id"]:
            raise ValueError("Choose a different voice to share")
        voice_id, target_id = row["voice_id"], target["voice_id"]
        title = f"Share {label(target)}'s voice with {label(row)}"
        if target.get("earlier"):
            return self._with_earlier(row, target, title, lambda session: session.share_voice(voice_id, target_id))
        return self._submit_choice(title, lambda: self.session.share_voice(voice_id, target_id), row)

    def unshare_question(self, row):
        """What ``D`` asks before giving ``row`` its own recording; ``ValueError`` when it has one."""
        if canonical(row) == row["voice_id"]:
            raise ValueError(f"{label(row)} already has its own recording; {act('d')} makes it share another voice's")
        target = next((other for other in self._rows if other["voice_id"] == canonical(row)), None)
        other = label(target) if target else display(row.get("canonical_label") or canonical(row))
        why = ("You chose this link" if row.get("own_link")
               else "The book ties it to that voice (a character's narration uses the character's own voice)"
               if row.get("cast_link") else "An earlier book of the series linked it")
        return (f"{label(row)} uses {other}'s voice. {why}.\n\nGive {label(row)} its own recording? It keeps its "
                f"accent cue, then needs a voice of its own ({act('g')}); {other}'s voice is unchanged, and {act('d')} shares it again.")

    def stop_sharing(self, row):
        voice_id = row["voice_id"]
        return self._submit_choice(f"Give {label(row)} its own recording",
                                   lambda: self.session.stop_sharing(voice_id), row)

    # Cloning one voice from another (voice_clones.py) ---------------------------

    def clone_options(self, row):
        """``series_voices`` ``row`` may be cloned from: voices made on their own, earlier books' too."""
        if row.get("derived_from") and row["derived_from"].get("basis") != "user":
            raise ValueError(f"{label(row)} is already cloned from its main voice by the analysis; "
                             "e edits its clone direction")
        if canonical(row) != row["voice_id"]:
            raise ValueError(f"{label(row)} uses another voice's recording; stop sharing it (D) before cloning it")
        return self.series_voices(row, own_recording=True)

    def clone(self, row, base, instruction):
        """``base``: a row, or a ``series_voices`` choice."""
        voice_id, base_id = row["voice_id"], base["voice_id"]
        title = f"Clone {label(row)} from {label(base)}'s voice"
        if base.get("earlier"):
            return self._with_earlier(row, base, title,
                                      lambda session: session.clone_voice(voice_id, base_id, instruction))
        return self._submit_choice(title, lambda: self.session.clone_voice(voice_id, base_id, instruction), row)

    def stop_cloning(self, row):
        voice_id = row["voice_id"]
        return self._submit_choice(f"Stop cloning {label(row)}", lambda: self.session.stop_cloning(voice_id), row)

    # A voice another book of the series chose (book_voice_copy.py) ---------------

    def book_voice_options(self, row, on_ready):
        """Find the recordings the series' other books chose, as a job (reading every book takes a while).

        ``on_ready([(index, text)], options)`` is called from the job's thread;
        ``options[index]`` is what ``copy_book_voice`` takes.
        """
        if row.get("derived_from"):
            raise ValueError(f"{label(row)} is cloned from another voice; "
                             + ("stop cloning it (K) first" if row["derived_from"].get("basis") == "user"
                                else "a changed voice follows its main voice"))
        if canonical(row) != row["voice_id"]:
            raise ValueError(f"{label(row)} uses another voice's recording; stop sharing it (D) first")
        voice_id = row["voice_id"]

        def run():
            self.log("Looking for voices in the series' other books")
            options = self.session.book_voice_options(voice_id)
            on_ready([(index, f"{option['label']} — {option['book']}"
                              + ("  (same name)" if option["same_name"] else "") + f"  ({option['voice_id']})")
                      for index, option in enumerate(options)], options)
        # It only reads, so it waits for nothing.
        return self.jobs.submit(f"Find voices for {label(row)} in other books", run,
                                scope={"voice_id": voice_id}, lane=RECORDING_LANE)

    def join_plan(self, row, option):
        """What choosing ``option`` does: its ``text`` is shown before ``join`` saves it."""
        return self.session.join_plan(row["voice_id"], option)

    def join(self, row, plan):
        """Save a ``join_plan``: one character in the other book's voice, else only its recording copied in.

        Joining characters rewrites books, so it waits for no other work and no render of them;
        the screen then reopens on the saved cast."""
        if plan.merge is None:
            return self._submit_choice(f"Give {label(row)} {plan.option['label']}'s voice from {plan.option['book']}",
                                       lambda: self.session.join(plan, progress=self.log), row, lane=RECORDING_LANE,
                                       puts_in_use=True)
        reason = self.blocked("merge", plan.paths)
        if reason:
            raise ValueError(reason)

        def run():
            if self.session.join(plan, progress=self.log):
                self.reopen = True
                self.log(f"{label(row)} is now {plan.option['label']} from {plan.option['book']}; reopening the cast")
        return self.jobs.submit(f"Make {label(row)} {plan.option['label']} from {plan.option['book']}", run,
                                scope={"voice": [row["voice_id"], plan.option["voice_id"]]})

    # Shared voices (``shared_voices``): kept outside every book -------------------

    def shared_voices(self, *, check_audio=True):
        """Every shared voice, for a flow's ``Wait``: ``(voices, None)``, or ``([], why)`` when they cannot be read."""
        try:
            return self.session.shared_voices().voices(check_audio=check_audio), None
        except (ValueError, RuntimeError, OSError) as error:
            return [], described(error)

    def shareable(self, row, words=None):
        """What publishing ``row``'s voice copies (``CastingSession.shareable_voice``); ``words``: a confirmed draft."""
        return self.session.shareable_voice(row["voice_id"], words=None if words is None else words.texts)

    def words_to_confirm(self, row):
        """The sample text draft of a voice whose recording has no record of its words, else None."""
        if row.get("selected") is None:
            return None  # ``shareable`` says so
        draft = self.sample_text(row)
        if not draft.unrecorded:
            return None
        if not draft.view["editable"]:
            raise ValueError(f"{label(row)}'s recording has no record of the words it read, and a shared voice needs "
                             f"them. {draft.view['reason']}")
        draft.publishing = True
        return draft

    def publish_shared(self, row, found, name, description, replace=None, words=None):
        """Copy the voice to the shared voices; the book is only read, so this waits for no other work.

        ``words``: the confirmed draft of ``words_to_confirm``, saved in this book in the same job
        (which then follows this voice's other work, as saving a sample's words does).
        """
        voice_id = row["voice_id"]
        if words is not None:
            texts, expected = list(words.texts), words.view["candidate_id"]
            return self._submit_choice(
                f"Record {label(row)}'s words and publish it to the shared voices as {display(name)}",
                lambda: self.session.publish_shared_voice(voice_id, name=name, description=description, replace=replace,
                                                          words=texts, expected_candidate_id=expected), row,
                lane=RECORDING_LANE)
        return self.jobs.submit(
            f"Publish {label(row)} to the shared voices as {display(name)}",
            lambda: self.session.publish_shared_voice(voice_id, name=name, description=description, replace=replace,
                                                      expected_recording=found["recording_sha256"]),
            scope={"shared": True, "voice_id": voice_id}, lane=SAVE_LANE)

    def import_refused(self, row):
        """Why ``row`` cannot be given a shared voice now, else None."""
        return self.session.import_refused(row["voice_id"])

    def import_text(self, row, voice):
        """What giving ``row`` the shared ``voice`` does, asked before it is done; ``ValueError`` when it cannot."""
        from .reference_parts import alike, clip_count
        from .shared_voices import clips_words
        name = display(voice["name"])
        if row.get("selected") and alike(row["selected"], voice):
            raise ValueError(f"{label(row)} already uses the shared voice “{name}”")
        positions, left_out = self.session.usable_shared_clips(voice)
        if not positions:
            raise ValueError(f"Every clip of “{name}” says a word whose reading you chose in this book, "
                             "so this book cannot use it")
        accent = (f"its accent ({display(voice['accent'])})" if voice["accent"]
                  else "no accent cue, as it was published")
        copied = f"its {clips_words(len(positions))} {'is' if len(positions) == 1 else 'are'}"
        lines = [f"{label(row)} will use the shared voice “{name}”: {copied} copied into this book, each with the "
                 f"words it reads, with {accent} and its description. {label(row)} keeps its "
                 "name and its lines, which are rendered again in this voice (also in later books that use it)."]
        if left_out:
            words = "; ".join(f"clip {number} says “{display(word)}”" for number, word in left_out)
            lines.append(f"{len(left_out)} of its {clip_count(voice)} clips {'is' if len(left_out) == 1 else 'are'} "
                         f"left out, because you chose how a word is read in this book: {words}.")
        warning = self.regenerate_warning(row)
        if warning:
            lines.append(warning)
        lines.append("The shared voice stays as it is, and later changes to it do not change this book.")
        return "\n\n".join(lines)

    def import_shared(self, row, voice):
        """Give ``row`` the shared ``voice``, as a job; a render of this book refuses it."""
        reason = self.import_refused(row)
        if reason:
            raise ValueError(reason)
        voice_id = row["voice_id"]
        return self._submit_choice(f"Give {label(row)} the shared voice {display(voice['name'])}",
                                   lambda: self.session.import_shared_voice(voice_id, voice["id"],
                                                                            expected=voice["sha256"]),
                                   row, lane=RECORDING_LANE, puts_in_use=True)

    def edit_shared(self, voice, *, name=None, description=None):
        return self.jobs.submit(
            f"Change the shared voice {display(voice['name'])}",
            lambda: self.session.shared_voices().edit(voice["id"], name=name, description=description,
                                                      expected=voice["sha256"]),
            scope={"shared": True}, lane=SAVE_LANE)

    def remove_shared(self, voice):
        return self.jobs.submit(f"Remove the shared voice {display(voice['name'])}",
                                lambda: self.session.shared_voices().remove(voice["id"]),
                                scope={"shared": True}, lane=SAVE_LANE)

    # Merging two characters ---------------------------------------------------

    def character(self, row):
        """The cast character whose own voice this row is; merging needs one."""
        found = next((character for character in self.session.bundle["cast"]["characters"]
                      if character["voice_id"] == row["voice_id"]), None)
        if found is None and row.get("member_of"):
            lead = self.row(row["member_of"])
            raise ValueError(f"{label(row)} is one of {label(lead) if lead else 'a group'}'s voices, not a character: "
                             "choose the group to merge or rename it, or C to change its voices")
        if found is None:
            raise ValueError(f"{label(row)} is not a character's own voice (narration or a changed-voice state), "
                             "so it cannot be merged or renamed")
        return found

    def _changed_owner(self, row):
        return self.changed_owner(row)

    def changed_owner(self, row):
        """The character whose changed voice (``derived_from`` its main voice, from the analysis) ``row`` is, else None."""
        derived = row.get("derived_from") if isinstance(row, dict) else None
        if not isinstance(derived, dict) or derived.get("basis") == "user":
            return None
        from ..character_merge import changed_voices
        document = self.session.bundle
        for character in document["cast"]["characters"]:
            if row["voice_id"] in changed_voices(document, character["id"]):
                return character
        return None

    def merge_options(self, row):
        """``[(voice_id, label)]``: the other characters this one could be the same person as.

        Another character's changed voice (Wesley's dragon-man voice) is offered too: choosing
        it merges this character into that one, its lines going to the changed voice. On a
        changed voice's own row, the characters that could be merged into it are offered.
        """
        owner = self._changed_owner(row)
        if owner is not None:
            row = self.row(owner["voice_id"]) or {"voice_id": owner["voice_id"]}
            return [(value, text) for value, text in self._merge_options(row)
                    if not (self.row(value) or {}).get("derived_from")]
        return self._merge_options(row)

    def _merge_options(self, row):
        self.character(row)
        characters = {character["voice_id"]: character for character in self.session.bundle["cast"]["characters"]}
        lines = {}
        for chapter in self.session.bundle.get("chapters", []):
            for segment in chapter.get("rows", []):
                speakers = segment.get("simultaneous_speakers") or [{"voice_id": segment.get("voice_id")}]
                for speaker in speakers:
                    lines[speaker["voice_id"]] = lines.get(speaker["voice_id"], 0) + 1
        options = []
        for other in self._rows:
            if other["voice_id"] == row["voice_id"] or other["voice_id"] not in characters:
                continue
            # Entries often share a name, so each option says what tells it apart.
            status, _ = self.status(other)
            description = " ".join(characters[other["voice_id"]].get("description", "").split())
            text = f"{label(other)} — {status}, {lines.get(other['voice_id'], 0)} line(s)"
            if description:
                text += " · " + (description if len(description) <= 60 else description[:59].rstrip() + "…")
            options.append((other["voice_id"], f"{text}  ({other['voice_id']})"))
        own = self.character(row)
        for other in self._rows:
            owner = self._changed_owner(other)
            if owner is None or owner["id"] == own["id"]:
                continue
            text = (f"{_changed(owner, other)} — "
                    f"{label(row)} becomes {owner['name']}, its lines in that voice, "
                    f"{lines.get(other['voice_id'], 0)} line(s) there now")
            options.append((other["voice_id"], f"{text}  ({other['voice_id']})"))
        # Changed voices only earlier books have (book 2's dragon-man Wesley): the merge brings one in.
        for voice, owner, title in self._earlier_changed_voices():
            if owner["id"] == own["id"]:
                continue
            text = (f"{_changed(owner, voice)} — "
                    f"from {title}; {label(row)} becomes {owner['name']}, its lines in that voice")
            options.append((voice["id"], f"{text}  ({voice['id']})"))
        # Characters only earlier books have: this entry may be one of them under another name.
        for character, title in self._earlier_characters():
            description = " ".join(character.get("description", "").split())
            text = f"{character['name']} — from {title}, not in this book"
            if description:
                text += " · " + (description if len(description) <= 60 else description[:59].rstrip() + "…")
            options.append((character["id"], f"{text}  ({character['voice_id']})"))
        return options

    def _saved(self):
        from pathlib import Path
        from ..analysis_directory import _completed_directory
        if not self.session.bundle.get("directory"):
            return None  # a cast not loaded from a saved book has no earlier books
        document, registry, _ = _completed_directory(Path(self.session.bundle["directory"]))
        return document, registry

    def _earlier_characters(self):
        from .character_merge_command import earlier_characters
        saved = self._saved()
        return earlier_characters(saved[1], saved[0]) if saved else []

    def _earlier_changed_voices(self):
        from .character_merge_command import earlier_changed_voices
        saved = self._saved()
        return earlier_changed_voices(saved[1], saved[0]) if saved else []

    def merge_plan(self, row, other, keep=None):
        """The planned merge of two rows' characters (``keep``: a row, else the default survivor).

        ``other`` may instead be the ID of a character only an earlier book has, or of a changed voice only an
        earlier book has (``merge_options``).
        """
        from .character_merge_command import plan_merge
        into = None
        if isinstance(other, str):
            carried = next((owner for voice, owner, _ in self._earlier_changed_voices() if voice["id"] == other), None)
            if carried is not None:
                into, other = other, carried["id"]
        for side in (row, other):
            owner = self._changed_owner(side)
            if owner is not None:
                # A changed voice stands for its character; the other entry's lines go to that voice.
                into = side["voice_id"]
                if side is row:
                    row = self.row(owner["voice_id"]) or {"voice_id": owner["voice_id"]}
                else:
                    other = owner["id"]
        return plan_merge(self.session.bundle, self.session.config, self.character(row)["id"],
                          other if isinstance(other, str) else self.character(other)["id"], keep=None if keep is None else self.character(keep)["id"],
                          store=self.session.store, into_voice=into)

    # What a save would be refused for, asked before a person goes through its dialogs.
    _BLOCKING = {"merge": ("character-merge", "merging characters"),
                 "rename": ("character-rename", "renaming a character"),
                 "ensemble": ("ensembles", "changing a group's voices"),
                 "remove": ("voice-removal", "deleting voices"),
                 "take-in": ("earlier-characters", "taking in a character from an earlier book")}

    def blocked(self, action, directories=None):
        """Why saving ``action`` ("merge", "rename", "ensemble", "remove", "revise") would be refused now, else None.

        Running or queued jobs, an accent plan with unsaved changes (the cast opens again after these, and the
        plan with it), a render of a book the change rewrites (``directories``: default this book), or no text model to revise with. The save checks again."""
        if action == "revise":
            return self._no_model()
        scope, words = self._BLOCKING[action]
        if any(job.active and job.lane != PLAYBACK_LANE for job in self.jobs.jobs()):
            return f"Wait for the running and queued jobs to finish before {words}"
        if self.accents_unsaved():
            return f"The accent plan has changes that are not saved: save or discard them ({act('v')}) before {words}"
        from ..analysis_revision import save_blocked
        directory = (getattr(self.session, "bundle", None) or {}).get("directory")
        directories = directories if directories is not None else ([directory] if directory else [])
        return save_blocked(directories, scope, action=words)

    def merge_blocked(self, plan):
        """``blocked("merge")`` for every book the planned merge rewrites."""
        return self.blocked("merge", [book.path for book in plan.books])

    def _no_model(self):
        if self.requests_factory is not None or not self.config_path:
            return None
        try:
            from epub_tts_narrator.config import load_config
            model = load_config(self.config_path)["provider"]["model"]
        except (OSError, ValueError):
            return None  # the revision itself reports an unreadable configuration
        return None if model else "Set provider.model in the TOML configuration to revise descriptions with a model"

    def merge(self, plan):
        """Publish a planned merge; the screen reopens on the merged cast once it is saved."""
        reason = self.merge_blocked(plan)
        if reason:
            raise ValueError(reason)

        def run():
            from .character_merge_command import apply_merge
            apply_merge(plan, progress=self.log)
            self.reopen = True
            self.log(f"Merged {plan.absorbed['name']} into {plan.name}; reopening the cast")
        return self.jobs.submit(f"Merge {plan.absorbed['name']} into {plan.name}", run,
                                scope={"voice": [plan.kept["voice_id"], plan.absorbed["voice_id"]]})

    # Renaming a character -----------------------------------------------------

    def rename_plan(self, row, name):
        """The planned rename of a row's character, or of a changed voice's own name (raises ``ValueError``
        for a name it cannot take)."""
        from .character_rename_command import plan_rename
        if self._changed_owner(row) is not None:
            return plan_rename(self.session.bundle, row["voice_id"], name)
        return plan_rename(self.session.bundle, self.character(row)["id"], name)

    def rename_value(self, row):
        """The name the rename dialog starts from: the character's, or the changed voice's own (may be "")."""
        if self._changed_owner(row) is not None:
            return (row.get("derived_from") or {}).get("name") or ""
        return self.character(row)["name"]

    def rename(self, plan):
        """Publish a planned rename; the screen reopens on the saved book."""
        reason = self.blocked("rename")
        if reason:
            raise ValueError(reason)

        def run():
            from .character_rename_command import apply_rename
            apply_rename(plan, progress=self.log)
            self.reopen = True
            self.log(f"Renamed {plan.character['name']} to {plan.name}; reopening the cast")
        return self.jobs.submit(f"Rename {plan.character['name']} to {plan.name}", run,
                                scope={"voice": [plan.character["voice_id"]]})

    # Deleting voices with no line in the book ------------------------------------

    def removals(self):
        """The book's unused voices and their deletion (``voice_removal_command.Removals``; reads later books)."""
        from .voice_removal_command import Removals
        return Removals(self.session.bundle, self.session.config, store=self.session.store)

    def from_earlier_book(self, voice_id):
        """The earlier book of the series this voice comes from, else None."""
        if self._earlier_voices is None:
            from .voice_removal_command import earlier_voices
            self._earlier_voices = earlier_voices(self.session.bundle["directory"])
        return self._earlier_voices.get(voice_id)

    def remove_voices(self, plan):
        """Publish a planned deletion; the screen reopens on the saved cast."""
        reason = self.blocked("remove")
        if reason:
            raise ValueError(reason)

        def run():
            from .voice_removal_command import apply_removal
            apply_removal(plan, progress=self.log)
            self.reopen = True
            self.log(f"Deleted {plan.summary} from this book's cast; reopening the cast")
        return self.jobs.submit(f"Delete {plan.summary}", run, scope={"voice": []})

    def level_samples(self, voice_ids):
        """Bring these voices' samples to one loudness (no model); their lines render again."""
        def run():
            changed = self.session.level_samples(voice_ids)
            self.log(f"Brought {len(changed)} voice sample(s) to one loudness; their earlier recordings stay among "
                     "their takes")
        return self.jobs.submit(f"Level {len(voice_ids)} voice sample(s)", run, scope={"voice": list(voice_ids)})

    # Collective voices ---------------------------------------------------------

    def ensemble_view(self, row):
        """The group's proposal, current ensemble and choosable characters (``ensemble_command.view``)."""
        from .ensemble_command import view
        return view(self.session.bundle, row["voice_id"])

    def ensemble_plan(self, row, *, voices, mode, mix=None, named=()):
        from .ensemble_command import plan_ensemble
        return plan_ensemble(self.session.bundle, row["voice_id"], voices=voices, mode=mode, mix=mix, named=named)

    def ensemble_earlier(self, row):
        """Plan the group's setup as a person made it in an earlier book (``ensemble_command.plan_earlier_setup``)."""
        from .ensemble_command import plan_earlier_setup
        return plan_earlier_setup(self.session.bundle, row["voice_id"])

    def ensemble_decline(self, row):
        from .ensemble_command import plan_decline
        return plan_decline(self.session.bundle, row["voice_id"])

    def make_murmur(self, row, *, fresh=False):
        """Make (``fresh``: remake with new takes) the group's crowd murmur beds, as a job."""
        what = ("Remake" if fresh else "Make") + f" {label(row)}'s crowd murmur"

        def run():
            beds = self.session.make_murmur(row["voice_id"], fresh=fresh)
            for bed in beds:
                level = "error" if bed["status"] in {"failed", "refused"} else "info"
                self.log(f"{label(row)}'s murmur: {murmur_text([bed])}", level)
            return beds
        return self._submit(what, run, voices=[canonical(row)], reads_settings=True)

    def murmur_takes(self, row):
        """Every take of the group's murmur lines (``CastingSession.murmur_takes``)."""
        return self.session.murmur_takes(row["voice_id"])

    def bed_audio(self, row):
        """The group's made murmur bed, the loop its chapters use (a path); ``ValueError`` when none is made."""
        made = [bed for bed in row.get("murmurs") or [] if bed["status"] == "ok"]
        if not made:
            raise ValueError("Its murmur is not made yet")
        return str(made[0]["audio_file"])

    def hear_bed(self, row, *, play):
        """Play the group's made murmur bed, the loop its chapters use."""
        play(self.bed_audio(row), f"{label(row)}'s murmur", (row["voice_id"], "murmur-bed"))

    def hear_ensemble(self, row, *, play, murmur=False):
        """Make a preview of the group's voices together (or its murmur) as a job; then ``play(path, label, key)``
        (the screen's ``tui_widgets.Playback``)."""
        def run():
            path = self.session.hear_ensemble(row["voice_id"], murmur=murmur)
            play(path, f"{label(row)}'s " + ("murmur" if murmur else "voices together"),
                 (row["voice_id"], "murmur" if murmur else "ensemble"))
        return self.jobs.submit(f"Hear {label(row)}'s " + ("murmur" if murmur else "voices"), run,
                                scope={"voice": [row["voice_id"]], "reads_settings": True, "keeps_voice": ALWAYS})

    # Trying a voice on lines of the book (``voice_trial``) ------------------------

    def trial_lines(self, *, voice_id=None, chapter=None):
        """The book's lines a trial may speak (``voice_trial.book_lines``)."""
        from .voice_trial import book_lines
        return book_lines(self._saved_book(), voice_id=voice_id, chapter=chapter)

    def _saved_book(self):
        """The book as saved now, kept until it is saved again (``voice_trial.saved_book``)."""
        from .voice_trial import saved_book
        self._trial_book = saved_book(self._trial_book or self.session.bundle)
        return self._trial_book

    def voice_trial(self, row, source, segments):
        """A trial of ``source`` (``voice_trial.tried_voice``) on ``segments``, its lines already queued to be made."""
        from .voice_trial import Trial, tried_voice
        trial = Trial(self.session, row["voice_id"], tried_voice(self.session, row["voice_id"], source), segments,
                      bundle=self._saved_book())
        self.make_trial(trial)
        return trial

    def make_trial(self, trial):
        """Make the trial's missing lines as a job; one that makes them already takes in whatever is missing."""
        if trial.begin():
            trial.job = self.jobs.submit(f"Try {trial.tried['name']} on {len(trial.unmade)} line(s) of the book",
                                         lambda: trial.make(self.session), scope={"voice": [], "voice_id": trial.voice_id})
            trial.changed()
        return trial.job

    def redo_trial(self, trial, position):
        trial.redo(position)
        return self.make_trial(trial)

    def stop_trial(self, trial):
        """No more lines after the one being spoken; a trial still waiting its turn is taken out of the queue."""
        trial.stop()
        if trial.job is not None and trial.job.active:
            try:
                self.cancel(job_id=trial.job.job_id)
            except ValueError:
                pass  # it is speaking a line, which is finished first
        trial.changed()

    def session_for(self, directory):
        """A casting session on the saved book at ``directory`` (after a change this screen published)."""
        from .bundle import load_bundle
        from .casting import CastingSession
        return CastingSession(load_bundle(directory), self.session.config, notify=self.log)

    def save_ensemble(self, plan):
        """Publish a person's ensemble choice; the cast reopens with its voices to cast."""
        reason = self.blocked("ensemble")
        if reason:
            raise ValueError(reason)

        def run():
            from .ensemble_command import apply, describe_new_voices
            apply(plan, progress=self.log)
            if plan.added:
                # New voices start as the group's voice with one small variation; the model tells them apart.
                fresh = self.session_for(plan.path)
                try:
                    describe_new_voices(plan, fresh, config_path=self.config_path, progress=self.log)
                finally:
                    fresh.close()
            self.reopen = True
            self.log(f"Saved {plan.summary}; reopening the cast")
        return self.jobs.submit(f"Several voices for {plan.name}", run, scope={"voice": []})

    def set_clips(self, row, count):
        voice_id = row["voice_id"]
        text = "the default" if count is None else str(count)
        return self._submit_save(f"Use {text} reference clip(s) for {label(row)}",
                                 lambda: self.session.set_reference_clips(voice_id, count), row)

    def refresh_prompt(self, row):
        if row.get("derived_from"):
            raise ValueError("A cloned voice keeps its clone direction; edit it with e")
        voice_id = row["voice_id"]
        # A request to the text model: beside the generations, which it has nothing to do with.
        return self._submit_choice(f"Refresh description and script for {label(row)}",
                                   lambda: self.session.refresh_prompts(voice_ids=[voice_id],
                                                                        config_path=self.config_path), row,
                                   lane=RECORDING_LANE)

    def revisable(self, rows):
        """The rows ``i`` can revise: a designed voice's description or a clone's change (its prompt).

        A voice sharing another's recording is revised through that voice.
        """
        return [row for row in rows if canonical(row) == row["voice_id"] and not row.get("earlier_book")]

    def revise_descriptions(self, rows, instructions, on_ready):
        """Ask the text model to revise ``rows``' descriptions as ``instructions`` say; nothing is saved.

        ``on_ready({voice_id: (current, proposed)})`` is called from the job's
        thread with the voices the model changed, for the person to review.
        """
        from .description_revision import book_requests, revise
        rows = self.revisable(rows)
        if not rows:
            raise ValueError("Choose a voice of its own (a shared voice is revised through the voice it uses)")
        if not " ".join(str(instructions or "").split()):
            raise ValueError("Type what should change in the descriptions")
        names = {row["voice_id"]: label(row) for row in self._rows}

        def voice(row):
            entry = {"voice_id": row["voice_id"], "name": label(row),
                     "description": row.get("prompt") or row.get("description") or "", "accent": row.get("accent") or ""}
            if row.get("derived_from"):
                base = row["derived_from"].get("voice_id")
                entry["clone_of"] = names.get(base, base)
            return entry
        voices = [{**voice(row), "known": row.get("notes") or {}} for row in rows]
        # The rest of the cast, for reference: designed voices (a clone's change says little on its own).
        cast = [voice(row) for row in self.revisable(self._rows) if not row.get("derived_from")]

        def run():
            factory = self.requests_factory or (lambda: book_requests(
                self.session.bundle, self.config_path, progress=self.log))
            requests = factory()
            if requests is None:
                raise ValueError("Set provider.model in the TOML configuration to revise descriptions with a model")
            proposals = revise(requests, voices, instructions, cast=cast, progress=self.log)
            current = {voice["voice_id"]: voice["description"] for voice in voices}
            changes = {voice_id: (current[voice_id], text) for voice_id, text in proposals.items()}
            self.log(f"The model proposes {len(changes)} changed description(s) of {len(voices)}.")
            on_ready(changes)
            return len(changes)
        return self.jobs.submit(f"Revise {len(voices)} description(s): {display(instructions)[:60]}", run,
                                scope={"revise": [canonical(row) for row in rows]}, lane=ASK_LANE)

    def save_descriptions(self, changes):
        """Save reviewed descriptions as each voice's draft (``{voice_id: description}``); recordings are unchanged."""
        jobs = []
        for voice_id, text in changes.items():
            row = self.row(voice_id)
            if row is not None:
                jobs.append(self.save_field(row, "prompt", text))
        return jobs

    # Generating many voices at once (only when the person asks) ------------------

    def bulk_rows(self, scope, voice_ids=()):
        """The rows a bulk generation covers (``bulk_rows``)."""
        return bulk_rows(self._rows, scope, voice_ids)

    def undecided_accents(self, rows):
        """The labels of ``rows`` whose accent nobody has decided, which cannot be designed yet."""
        return undecided_accents(self.session, rows)

    def _require_accents(self, rows):
        require_accents(self.session, rows, how=f"Press {act('v')} to review the accent plan.")

    def bulk_generate(self, scope, voice_ids=(), designer="local"):
        """Generate the scope's voices: one queued job per voice (``untaken`` reuses saved takes first)."""
        rows = self.bulk_rows(scope, voice_ids)
        # A group's crowd murmur not made yet is made after the voices (render makes none).
        beds = [row for row in self._rows if scope != "chosen" and any(
            bed["status"] in {"missing", "needs_voices"} for bed in row.get("murmurs") or [])]
        if not rows and not beds:
            raise ValueError({"missing": "Every voice already has a voice or takes, and every murmur is made",
                              "untaken": "Every voice already has an accepted take, and every murmur is made",
                              "chosen": "Choose at least one voice"}[scope])
        self._require_accents(rows)
        jobs = []
        if rows and scope == "untaken":
            jobs = self.prepare_pending()
            self.log(f"Queued {len(jobs)} voice(s) without an accepted take; saved takes are used first.")
        elif rows:
            jobs = [self.regenerate(row, designer) for row in rows]
            self.log(f"Queued {len(jobs)} voice generation(s) {DESIGNERS[designer]}.")
        if beds:
            jobs += [self.make_murmur(row) for row in beds]
            self.log(f"Queued {len(beds)} crowd murmur(s), made once their voices are.")
        return jobs

    def prepare_pending(self):
        """Prepare every voice without an accepted take, reusing saved takes first: one job per voice, so nothing
        else waits for all of them. Changed voices go last, since they are made from their main voices'."""
        pending = {}
        for row in self._rows:
            if row.get("selected") is None and not row.get("regeneration") and not self.generation_refused(row):
                pending.setdefault(canonical(row), row)
        designer = ((getattr(self.session, "config", None) or {}).get("voice_design") or {}).get("type")
        hosted = self.generation_limits.get(designer, 1) > 1
        jobs = []
        for row in sorted(pending.values(), key=lambda row: bool(row.get("derived_from"))):
            voice_id, beside = row["voice_id"], hosted and not row.get("derived_from")

            def ready(voice_id=voice_id, beside=beside):
                return (self._pools[designer] if beside else self.session).ensure_ready(voice_id)
            scope = {"voice": [canonical(row)], "voice_id": voice_id, "reads_settings": True, "keeps_voice": UNTIL_STARTED}
            if designer in DESIGNERS and not row.get("derived_from"):
                scope["designer"] = designer
            jobs.append(self.jobs.submit(f"Prepare {label(row)}", self._generating(row, ready), scope=scope,
                                         lane=GENERATE_LANES[designer] if beside else None))
        return jobs

    def prepare_playback(self):
        """Warm normalized playback copies of accepted takes, as the line menu does."""
        from .audition import _prepare_playback_samples
        rows = self.session.rows()
        return self.jobs.submit("Prepare playback copies",
                                lambda: _prepare_playback_samples(self.player, rows, self.log,
                                                                  stopped=self._warming_stopped.is_set),
                                lane=PLAYBACK_LANE)

    def startup(self, *, playback_copies=True):
        """Opening work: the cast is read, then drafts and playback copies as visible jobs. No voice is
        generated until asked. Every front end calls this as it opens; the list is empty before it.

        Voices are designed with their accents, so a person settles accents
        (v) before generating (g for one voice, B for many).
        """
        prepare = getattr(self.session, "prepare_samples", None)
        if callable(prepare):
            self.jobs.submit("Save default voice drafts", prepare)
        self.refresh()
        missing = sum(row.get("selected") is None for row in self._rows)
        if missing:
            self.log(f"{missing} voice(s) have no accepted take. Nothing is generated until you ask: review accents "
                     f"first ({act('v')}), then {act('g')} generates one voice and {act('B')} generates many.")
        if playback_copies:
            self.prepare_playback()

    # Pronunciations of the cast's names -------------------------------------------

    def pronounce_command(self, row, word):
        """The ``pronounce`` command for ``word`` in this voice (``argv``), run with the cast screen suspended."""
        return pronounce_command(self.session, row, word, self.config_path)

    def retry(self, job_id):
        return self.jobs.retry(job_id)

    def failure_to_retry(self, job_id=None, voice_id=None):
        """The failed job R retries: ``job_id``'s when given (None when it is not a failure), else ``voice_id``'s
        latest failure, else the latest one; None when nothing failed."""
        failures = self.failures()
        if job_id is not None:
            return next((job for job in failures if str(job.job_id) == str(job_id)), None)
        found = next((job for job in reversed(failures)
                      if voice_id is not None and job.scope.get("voice_id") == voice_id), None)
        return found or (failures[-1] if failures else None)

    def ask_answer(self, start):
        """Start a request that answers through a callback (``revise_descriptions``, ``follow_notes``,
        ``book_voice_options``, ``hear_ensemble``) as ``start(on_ready)``, now: errors before it is queued are
        raised here. Returns a function that waits for the answer (``on_ready``'s argument, or its arguments as a
        tuple), or None once the job failed or was cancelled without one (the log and Jobs say why); for a
        flow's ``Wait``."""
        ready, answer = threading.Event(), []

        def on_ready(*values):
            answer.append(values[0] if len(values) == 1 else values)
            ready.set()
        job = start(on_ready)

        def wait():
            while not ready.wait(0.1):
                if job is None or not job.active:
                    break
            return answer[0] if answer else None
        return wait

    def cancel(self, *, job_id=None, row=None):
        """Cancel a queued job (``job_id``), or every queued job for ``row``'s voice; a running job finishes,
        unless it only waits for the speech model.

        Returns the cancelled jobs; raises ``ValueError`` saying why when there is nothing queued to cancel.
        """
        jobs = {job.job_id: job for job in self.jobs.jobs()}
        if job_id is not None:
            job = jobs.get(job_id)
            if job is None or job.state not in ("queued", RUNNING):
                raise ValueError("That job is not waiting to run, so there is nothing to cancel")
            if job.state == RUNNING:
                waiting = self.jobs.cancel_waiting(lambda running: running.job_id == job_id)
                if waiting:
                    return waiting
                raise ValueError("That job is already running; it finishes on its own")
            cancelled = self.jobs.cancel_queued(lambda queued: queued.job_id == job_id)
        elif row is not None:
            voice = canonical(row)
            cancelled = self.jobs.cancel_queued(lambda queued: voice in _scope_list(queued.scope.get("voice")))
            waiting = self.jobs.cancel_waiting(lambda job: voice in _scope_list(job.scope.get("voice")))
            if waiting and not cancelled:
                return waiting
            if not cancelled:
                running = any(job.state == RUNNING and voice in _scope_list(job.scope.get("voice"))
                              for job in jobs.values())
                raise ValueError(f"{label(row)} has a running job, which finishes on its own" if running
                                 else f"{label(row)} has no queued job to cancel")
        else:
            raise ValueError("Highlight a queued job or a voice first")
        for job in cancelled:
            self.log(f"Cancelled: {job.label}", "warning")
        return cancelled

    def failures(self):
        return self.jobs.failures()

    @property
    def flows(self):
        """The registry of this cast's actions (``cast_flows.FLOWS``)."""
        from .cast_flows import FLOWS
        return FLOWS

    def open_cast(self, which):
        """Close this cast for another (``"shared"``: the shared voices, ``"book"``: back from there), or say why not."""
        if any(job.active and job.lane != PLAYBACK_LANE for job in self.jobs.jobs()):
            raise ValueError("Wait for the running and queued jobs to finish before opening another cast")
        if self.accents_unsaved():
            raise ValueError(f"The accent plan has changes that are not saved: save or discard them ({act('v')}) first")
        if which == "shared":
            from .shared_casting import Workspace
            in_use = Workspace(self.session.config).in_use()
            if in_use:
                raise ValueError(in_use)
        self.open_next, self.reopen = which, True

    def ready_to_reopen(self):
        """A saved change altered the cast itself (``reopen``) and no job still needs this session."""
        return self.reopen and not any(job.active for job in self.jobs.jobs())

    def close(self):
        self.stop_watching()
        self._warming_stopped.set()
        self.jobs.close()

    def _job_finished(self, job):
        if job.scope.get("voice"):
            self.voice_changes += 1
