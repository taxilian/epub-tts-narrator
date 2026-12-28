"""Book-wide accent assignment: group the cast by where they come from, one real accent per group.

Voice descriptions the analysis writes never name an accent (older books'
descriptions may), and one written a voice at a time would make a poor
source anyway: a whole cast can come out "General American". This asks the text
model once for the whole cast: which characters come from the same place
(from the story, their names, how they speak and who they are with), and a
distinct real-world English accent for each group. A person's guidance
("the northern clans sound Scandinavian") goes with the request.

The result is saved beside the book in ``voice-accent-assignments.json``
(per voice, nearest book first, so a continued book keeps its inherited
characters' accents and only new characters are assigned around them). Each
voice's designed description and speech traits go with it as evidence, and
so do the quotes the analysis kept about how the character sounds, where an
accent the book gives them is found. A cue a person
chose (``voice-accents.json``), or an accent named in vocal traits they
set (``voice-traits.json``), always wins and is sent as fixed; ``accent_cues``
falls back to a description's accent only for voices with no assignment.

Renders assign voices that have no accent yet before planning
(``prepare_accents``), through the book's request cache; ``audiobook-render
accents BOOK`` reassigns the book, with guidance, as a fresh run.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import uuid

from .accent_catalog import canonical, listed, relation, split as split_accent
from .accent_prompts import MORE, ASSIGN, KNOWN, NOTES, REVISE
from ..contracts import SPOKEN_KINDS


ASSIGNMENTS_FILENAME = "voice-accent-assignments.json"
GUIDANCE_FILENAME = "voice-accent-guidance.json"
GUIDANCE_FORMAT = "audiobook-book-accent-guidance"
GROUPS_FILENAME = "voice-accent-groups.json"
GROUPS_FORMAT = "audiobook-book-accent-groups"
MAX_ORIGIN = 80
MAX_WHY = 200
MAX_EXAMPLES = 6
MAX_NOTES = 2000
MAX_INTRO = 2
MAX_SOUND = 4  # recorded quotes about how a character sounds
# What the model may ask for, once, about characters it cannot place.
MAX_MORE = 12
MORE_PASSAGES = 6
MORE_LINES = 3
INTRO_BEFORE = 80
INTRO_AFTER = 240
MAX_ALIASES = 8
MAX_NAMES = 240
MAX_QUOTE = 160
MAX_ABOUT = 500


def _validate_assigned(value):
    # An empty assignment records that the model gave this voice no accent.
    if value != "":
        from .speech_traits import validate_accent
        validate_accent(value)


def _setting():
    from .book_voice_settings import VoiceSetting
    return VoiceSetting(
        filename=ASSIGNMENTS_FILENAME, record_format="audiobook-book-voice-accent-assignments",
        field="assigned_accents", validate=_validate_assigned,
        invalid_message="Invalid book voice accent assignments, or they belong to another book/series",
        unknown_voice_message="Book voice accent assignments must use voice IDs from this book",
        busy_message="Book voice accent assignments are being saved; retry after the current save")


def assigned_accents(bundle, config, *, own=False, current=True):
    """Each voice's assigned accent cue ("" = the model gave none), nearest book first, or this book's own.

    With ``current`` (the default) an assignment made with other character
    notes than the voice has now (``character_notes.stale_assignments``) is
    left out: the character's accent is due to be decided again (readiness,
    ``prepare_accents``, the accent review). ``current=False`` keeps it: the
    accent a voice is cued with until it is reassigned (``accent_cues``).
    """
    from .book_voice_settings import nearest_book_settings, read_book_setting
    from .book_context import resolve_book_config
    from .speech_traits import plain_accent
    config = resolve_book_config(bundle, config)
    if own:
        values = read_book_setting(_setting(), bundle, config["voices"]["series_id"])
    else:
        values = nearest_book_settings(_setting(), bundle, config)
    if current and values:
        from .character_notes import stale_assignments
        stale = stale_assignments(bundle, config)
        values = {voice_id: value for voice_id, value in values.items() if voice_id not in stale}
    # Accents saved before plain wording was required read plainly ("Received Pronunciation").
    return {voice_id: plain_accent(value) for voice_id, value in values.items()}


def save_assignments(bundle, config, accents, *, replace=False):
    """Save assigned accents, recording the character notes each was made with (``character_notes``)."""
    from .book_context import resolve_book_config
    from .book_voice_settings import save_book_settings
    from .character_notes import character_notes, save_assignment_notes
    config = resolve_book_config(bundle, config)
    save_book_settings(_setting(), bundle, config, accents, replace=replace)
    save_assignment_notes(bundle, config, list(accents), character_notes(bundle, config), replace=replace)


def read_guidance_file(directory):
    """The accent guidance saved with the book at ``directory``, or None when it has none."""
    from .common import read_json, regular_file
    path = Path(directory) / GUIDANCE_FILENAME
    if not (path.exists() or path.is_symlink()):
        return None
    record = read_json(regular_file(path))
    notes = record.get("notes") if isinstance(record, dict) else None
    if (not isinstance(record, dict) or set(record) != {"format", "version", "notes"}
            or record.get("format") != GUIDANCE_FORMAT or record.get("version") != 1
            or not isinstance(notes, str) or len(notes) > MAX_NOTES):
        raise ValueError(f"Invalid accent guidance file: {path}")
    return notes


def guidance_parts(bundle, config):
    """``(guidance, series notes, legacy)`` for this book's accent plans.

    ``guidance`` is the nearest book's ``voice-accent-guidance.json`` while it has not been moved into
    series notes (``legacy``; plans then save typed instructions there, as before); once moved, or when no
    book of the series has one, it is "" and the book's ``voices`` series notes guide the plans alone.
    The series notes in effect with the ``voices`` topic are used either way.
    """
    from epub_tts_narrator import series_notes
    from .book_context import resolve_book_config
    config = resolve_book_config(bundle, config)
    text, legacy = "", False
    for directory in [bundle["directory"], *config.get("_voice_parents", [])]:
        saved = read_guidance_file(directory)
        if saved is not None:
            legacy = series_notes.old_answer(directory, "accents", saved) != "moved"
            text = saved if legacy else ""
            break
    # A bundle without the analysis's manifest (a copied render bundle) has no series notes.
    saved_book = (Path(bundle["directory"]) / "manifest.json").is_file()
    return text, series_notes.text_for(bundle["directory"], ("voices",)) if saved_book else "", legacy


def guidance(bundle, config):
    """What guides this book's accent plans: its ``voices`` series notes, then the nearest book's saved
    accent guidance while that has not been moved into notes; "" when there is neither."""
    text, notes, _ = guidance_parts(bundle, config)
    return "\n".join(part for part in (notes, text) if part)


def save_guidance(bundle, notes):
    from .common import write_json
    write_json(Path(bundle["directory"]) / GUIDANCE_FILENAME,
               {"format": GUIDANCE_FORMAT, "version": 1, "notes": notes})


# Words that never tell two origins apart, and the endings that turn a place into its people
# ("Drasnia", "Drasnians"; "Tolnedra", "Tolnedrans"; "the harbor", "harbors").
_ORIGIN_FILLER = frozenset({"the", "a", "an", "of", "and", "from"})
_PEOPLE_ENDING = re.compile(r"(?:ians|ian|ans|an|ese|ia|s|a)$")


def _origin_word(word):
    stem = _PEOPLE_ENDING.sub("", word)
    return stem if len(stem) >= 3 else word


def _origin_key(origin):
    """One key for an origin however it is worded: "the Harbor" = "harbor:", "Drasnians" = "Drasnia",
    "Tol'Nedra" = "Tolnedrans". Origins are compared by their words, never by their exact text, so a
    later book naming an earlier book's origin in other words joins it."""
    text = re.sub(r"['’]", "", str(origin).casefold())
    words = {_origin_word(word) for word in re.findall(r"\w+", text) if word not in _ORIGIN_FILLER}
    return " ".join(sorted(words)) if words else " ".join(text.split())


def read_groups(directory, book_id):
    """A book's saved accent groups: [{"origin", "accent", "why", "voice_ids", "names"}], or []."""
    from .common import read_json, regular_file
    path = Path(directory) / GROUPS_FILENAME
    if not (path.exists() or path.is_symlink()):
        return []
    record = read_json(regular_file(path))
    groups = record.get("groups") if isinstance(record, dict) else None
    if (not isinstance(record, dict) or set(record) != {"format", "version", "book_id", "groups"}
            or record.get("format") != GROUPS_FORMAT or record.get("version") != 1
            or record.get("book_id") != book_id or not isinstance(groups, list)
            or not all(isinstance(group, dict) and set(group) == {"origin", "accent", "why", "voice_ids", "names"}
                       and all(isinstance(group[key], str) for key in ("origin", "accent", "why"))
                       and all(isinstance(group[key], list) and all(isinstance(item, str) for item in group[key])
                               for key in ("voice_ids", "names"))
                       for group in groups)):
        raise ValueError(f"Invalid accent groups file: {path}")
    from .speech_traits import plain_accent
    return [dict(group, accent=plain_accent(group["accent"])) for group in groups]


def save_groups(bundle, groups, *, replace=False):
    """Save this book's accent groups, merging new members into a saved origin unless ``replace``."""
    from .common import write_json
    book_id = bundle["source"]["book"]["id"]
    saved = [] if replace else read_groups(bundle["directory"], book_id)

    def key(group):
        return _origin_key(group["origin"]), group["accent"].casefold()
    by_origin = {key(group): group for group in saved}
    for group in groups:
        current = by_origin.get(key(group))
        if current is None:
            current = {"origin": group["origin"], "accent": group["accent"], "why": group.get("why", ""),
                       "voice_ids": [], "names": []}
            saved.append(current)
            by_origin[key(group)] = current
        for voice_id, name in zip(group["voice_ids"], group["names"]):
            if voice_id not in current["voice_ids"]:
                current["voice_ids"].append(voice_id)
                current["names"].append(name)
    write_json(Path(bundle["directory"]) / GROUPS_FILENAME,
               {"format": GROUPS_FORMAT, "version": 1, "book_id": book_id, "groups": saved})


def series_origins(bundle, config, *, own=True):
    """Origins the series already decided, nearest book first: [{"origin", "accent", "why", "names"}].

    ``own=False`` leaves out this book's own groups (when it is being redone).
    """
    from .book_context import resolve_book_config
    config = resolve_book_config(bundle, config)
    books = [(bundle["directory"], bundle["source"]["book"]["id"])] if own else []
    books += [(earlier["directory"], earlier["source"]["book"]["id"]) for earlier in parent_bundles(config)]
    origins, seen = [], set()
    for directory, book_id in books:
        for group in read_groups(directory, book_id):
            key = _origin_key(group["origin"])
            if key in seen or not group["accent"]:
                continue
            seen.add(key)
            origins.append({"origin": group["origin"], "accent": group["accent"], "why": group["why"],
                            "names": group["names"][:MAX_EXAMPLES]})
    return origins


def accent_cue(accent, terms=frozenset()):
    """A model's accent name as a cue ("Welsh" -> "Welsh accent"), or ValueError saying why it is unusable."""
    from .speech_traits import MAX_ACCENT_CHARACTERS, suggest_accent, validate_accent
    text = " ".join(re.sub(r"[\[\]<>{}\"]", " ", accent).split()) if isinstance(accent, str) else ""
    if not text:
        raise ValueError("every group needs an accent name")
    from .speech_traits import accent_jargon
    jargon = accent_jargon(text)
    if jargon:
        raise ValueError(f"accent {text!r}: say it in the plain words a voice actor would use (e.g. "
                         f"\"upper-class English\"), never the phonetics term {jargon!r}")
    cue = text if text.casefold().endswith("accent") else f"{text} accent"
    if len(cue.split()) > 6 or len(cue) > MAX_ACCENT_CHARACTERS:
        raise ValueError(f"accent {text!r} is too long: give a real-world accent name of at most 5 words")
    # The same rule as a description's accent: a real place or people, not the book's own.
    if suggest_accent("a " + cue, terms).casefold() != cue.casefold():
        raise ValueError(f"accent {text!r} must be a real-world accent from Earth, never a name from the book")
    validate_accent(cue)
    return cue


_STRENGTH = {"light", "soft", "broad", "thick", "heavy", "strong", "mild", "slight", "faint", "plummy", "gentle"}


def terse_accent(cue):
    """A model's accent cue in the short house style: "Heavy Russian accent" -> "heavy Russian accent",
    "German-accented English accent" -> "German accent", "Utah Accent" -> "Utah accent".

    Applied to new model replies only; an accent decided earlier keeps its exact words.
    """
    words = re.sub(r"(?i)\b([A-Za-z]+)-accented English\b", r"\1", cue).split()
    if words and words[-1].casefold() == "accent":
        words = words[:-1]
    if words and words[0].casefold() in _STRENGTH:
        words[0] = words[0].casefold()
    return " ".join([*words, "accent"]) if words else cue


def _same_accent(first, second):
    return terse_accent(first).casefold() == terse_accent(second).casefold()


def _clip(text):
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_QUOTE else text[:MAX_QUOTE - 1].rsplit(" ", 1)[0] + "…"


def _introductions(book, names, limit):
    """The first paragraphs of ``book`` naming the character, each clipped around the mention."""
    names = sorted({name for name in names if len(name) >= 3 and any(letter.isupper() for letter in name)},
                   key=len, reverse=True)
    if not names:
        return []
    pattern = re.compile(r"(?<![\w'’-])(?:" + "|".join(map(re.escape, names)) + r")(?![\w'’-])")
    found = []
    for block in (book.get("source") or {}).get("blocks", []):
        match = pattern.search(block.get("text", ""))
        if match is None:
            continue
        text = block["text"]
        left = max(0, match.start() - INTRO_BEFORE)
        if left:
            space = text.find(" ", left, match.start())
            left = space + 1 if space != -1 else left
        right = min(len(text), match.end() + INTRO_AFTER)
        if right < len(text):
            space = text.rfind(" ", match.end(), right)
            right = space if space != -1 else right
        found.append(("…" if left else "") + " ".join(text[left:right].split()) + ("…" if right < len(text) else ""))
        if len(found) == limit:
            break
    return found


def voice_entries(bundle, parents=(), known=None):
    """What the story says about each voice that speaks.

    ``{voice_id: {"label", "names", "about", "intro", "line", "sound"}}``: the
    character's names and aliases, the analysis's description (and the one
    from the earliest book they appear in, when it differs), the narration
    where the series first mentions them (where a story usually says who
    they are and where they come from; ``parents`` are earlier books' bundles,
    nearest first), one of their own lines as a dialect clue, and the quotes
    the analysis kept about them (``characters[].evidence``: in a narrator
    read, what the book says about how they sound, an accent it names
    included, which never goes into a voice description); ``more``
    holds further passages naming them and more of their lines, sent only
    if the model asks about them. Derived
    voices (a character's later state) are left out; they take their main
    voice's accent. ``known`` ({voice_id: character notes}) adds the other
    names a person gave a character to the names its passages are found by.
    """
    known = known or {}
    cast = bundle["cast"]
    from .voice_bindings import linked_voices
    from .book_aliases import own_voices
    from .accent_readiness import accent_owner, heard_owners
    # A linked voice takes its character's accent, unless a person gave it its own recording (cast D).
    own = own_voices([path for path in [bundle.get("directory"), *(parent.get("directory") for parent in parents)] if path])
    linked = linked_voices(cast, own)
    profiles = {voice["id"]: voice for voice in cast["voices"]}
    # The voices whose accent is decided: every voice heard, or the voice it follows (accent_readiness).
    owners = heard_owners(bundle, profiles, linked)
    spoken = {}
    for chapter in bundle.get("chapters", []):
        for row in chapter.get("rows", []):
            voice_id = row.get("voice_id")
            if not voice_id:
                continue
            lines = spoken.setdefault(accent_owner(voice_id, profiles, linked), [])
            if (len(lines) <= MORE_LINES and row.get("kind") in SPOKEN_KINDS and len(row.get("text", "").split()) >= 4
                    and _clip(row["text"]) not in lines):
                lines.append(_clip(row["text"]))
    earliest_first = [*reversed(list(parents)), bundle]
    entries = {}
    for profile in cast["voices"]:
        voice_id = profile["id"]
        if voice_id not in owners:
            continue
        characters = [character for character in cast["characters"] if character.get("voice_id") == voice_id]
        # Its roles and those of the voices heard with its accent (a point-of-view narrator's voice).
        roles = [role for role in cast["roles"] if accent_owner(role.get("voice_id"), profiles, linked) == voice_id]
        names = [character["name"] + (f" (also {', '.join(character['aliases'][:MAX_ALIASES])})"
                                      if character.get("aliases") else "") for character in characters]
        narrates = any(role.get("kind") == "narration" for role in roles)
        label = ", ".join(character["name"] for character in characters)
        if not names:
            # A voice with no character: the author reading front/back matter, or a storyteller narrator.
            from epub_tts_narrator.narration_identity import author_narrator_name
            authors = list(dict.fromkeys(name for role in roles if role.get("kind") == "narration"
                                         and (name := author_narrator_name(role, bundle["source"]["book"]))))
            if authors:
                label = ", ".join(authors) + " (author)"
            elif narrates:
                label = "Narrator (the story's storyteller, not a character)"
            else:
                label = roles[0]["id"] if roles else voice_id
            names = [label]
        about = "; ".join(character.get("description", "") for character in characters if character.get("description"))
        if not about:
            about = "; ".join(role.get("description", "") for role in roles if role.get("description"))
        intro, first_about, sound = [], "", []
        for book in earliest_first:
            here = [character for character in book["cast"]["characters"] if character.get("voice_id") == voice_id]
            if not here:
                continue
            # The quotes the analysis kept about the character (a narrator read keeps how they sound).
            sound += [quote for character in here for evidence in character.get("evidence", [])
                      if isinstance(evidence, dict) and isinstance(evidence.get("quote"), str)
                      and (quote := _clip(evidence["quote"])) not in sound]
            if not first_about:
                first_about = "; ".join(character.get("description", "") for character in here
                                        if character.get("description"))
            words = [name for character in here for name in [character["name"], *character.get("aliases", [])]]
            words += (known.get(voice_id) or {}).get("names", [])
            intro += _introductions(book, words, MAX_INTRO + MORE_PASSAGES - len(intro))
            if len(intro) >= MAX_INTRO + MORE_PASSAGES:
                break
        intro, more = intro[:MAX_INTRO], intro[MAX_INTRO:]
        if first_about and first_about != about:
            about = f"{first_about} (when first met); now: {about}" if about else first_about
        if narrates and characters:
            about += "; also narrates the book"
        lines = spoken.get(voice_id, [])
        entries[voice_id] = {"label": label[:120], "names": ", ".join(names)[:MAX_NAMES], "about": about[:MAX_ABOUT],
                             "intro": intro, "line": lines[0] if lines else "", "sound": list(dict.fromkeys(sound))[:MAX_SOUND],
                             # Sent only when the model asks about this character (request_assignment).
                             "more": {"passages": more, "lines": lines[1:]}}
    return entries


def parent_bundles(config):
    """Earlier books' bundles, nearest first (for where a returning character was introduced)."""
    from .bundle import load_earlier_bundle
    return [load_earlier_bundle(path) for path in config.get("_voice_parents", [])]


MAX_VOICE = 300
MAX_TRAITS = 200


def voice_clues(bundle, config=None, *, store=None):
    """Each voice's designed sound: {voice_id: (description, traits)}.

    The description that designed its saved recording (else its profile
    description), and the vocal traits a person set, else the analysis's
    speech traits. Either often already names the accent.
    """
    from .speech_traits import designed_description, effective_speech_traits
    # A person's cleared traits stay cleared: the analysis's are not sent instead.
    traits = effective_speech_traits(bundle, config)
    clues = {}
    for profile in bundle["cast"]["voices"]:
        clues[profile["id"]] = (" ".join(designed_description(store, profile).split())[:MAX_VOICE],
                                " ".join(traits[profile["id"]].split())[:MAX_TRAITS])
    return clues


def request_assignment(bundle, requests, voice_ids, fixed, *, notes="", terms=frozenset(), clues=None,
                       entries=None, origins=(), keep=None, revise=None, known=None):
    """One request assigning ``voice_ids`` around ``fixed`` ({voice_id: cue}).

    ``clues`` ({voice_id: (voice description, traits)}, ``voice_clues``) go
    with each voice. ``origins`` (``series_origins``) are the series' earlier
    decisions. A group naming one of them, in any wording (``_origin_key``),
    joins it: it takes that origin's words and accent, whatever accent the
    reply gave, unless the person's words name the reply's accent (then the
    model is asked to keep the series' accent or name a different origin). A
    group from a new origin may not take an accent an earlier origin has
    (the prompt's rule), unless the person's words name it. ``keep``
    ({voice_id: cue}, voices among ``voice_ids``) must come back with exactly
    that accent, so only their grouping and reasons are asked for.
    ``known`` ({voice_id: record}, ``character_notes``) is what a person
    knows about some of ``voice_ids``, sent as ``known`` (with ``KNOWN``)
    only when there is some, so requests without notes are unchanged.
    ``revise`` = (groups, instructions) asks for that plan changed as the
    person's instructions say. Returns
    {"groups": [{"origin", "accent", "why", "voice_ids", "names"}],
    "accents": {voice_id: cue}}. A voice the reply leaves out gets no accent.

    When the clues for some voices are too thin, the model may first reply
    ``{"more": [id, ...]}`` (at most ``MAX_MORE``); a second request then
    sends those voices' further passages and lines (``entries[...]["more"]``)
    and must return the plan. The result's ``asked_more`` names them.
    """
    keep = keep or {}
    entries = entries if entries is not None else voice_entries(bundle)
    clues = clues if clues is not None else voice_clues(bundle)
    short, rows, fixed_rows = {}, [], []
    for voice_id in voice_ids:
        short[f"v{len(short) + 1}"] = voice_id
        entry = entries[voice_id]
        description, traits = clues.get(voice_id, ("", ""))
        rows.append([f"v{len(short)}", entry["names"], entry["about"], entry["intro"], entry["line"],
                     description, traits, entry.get("sound", [])])
    for voice_id, cue in fixed.items():
        if voice_id in entries:
            fixed_rows.append([f"f{len(fixed_rows) + 1}", entries[voice_id]["names"], cue])
    payload = {"mode": "accent_assignment", "v": 5, "book": bundle["source"]["book"]["title"], "voices": rows}
    if fixed_rows:
        payload["fixed"] = fixed_rows
    decided = {}
    for item in origins:
        decided.setdefault(_origin_key(item["origin"]), item)
    if origins:
        payload["origins"] = [[item["origin"], item["accent"], item["why"], item["names"]] for item in origins]
    ids = {voice_id: short_id for short_id, voice_id in short.items()}
    if keep:
        payload["keep"] = [[ids[voice_id], cue] for voice_id, cue in keep.items() if voice_id in ids]
    system = ASSIGN
    from .character_notes import model_row
    known_rows = [[ids[voice_id], *model_row(known[voice_id])] for voice_id in voice_ids if (known or {}).get(voice_id)]
    if known_rows:
        system, payload = system + KNOWN, {**payload, "known": known_rows}
    if notes:
        system, payload = system + NOTES, {**payload, "notes": notes}
    if revise is not None:
        plan, instructions = revise
        system = system + REVISE
        payload = {**payload, "revise": instructions,
                   "plan": [[group["origin"], group["accent"], group.get("why", ""),
                             [ids[voice_id] for voice_id in group["voice_ids"] if voice_id in ids]]
                            for group in plan]}

    # Accents allowed off the list: ones already decided, and ones the person's own words name.
    decided_accents = [*fixed.values(), *(item["accent"] for item in origins), *keep.values()]
    person = " ".join([notes or "", revise[1] if revise is not None else "",
                       *(" ".join(str(item) for item in row[1:]) for row in known_rows)])

    def named(cue):
        name = split_accent(cue)[1]
        return bool(name) and re.search(rf"(?i)(?<!\w){re.escape(name)}(?!\w)", person) is not None

    def allowed(cue):
        return listed(cue) is not None or any(_same_accent(cue, other) for other in decided_accents) or named(cue)

    def validate(response):
        groups = response.get("g") if isinstance(response, dict) else None
        if not isinstance(groups, list):
            raise ValueError('response must be {"g":[[origin,accent,why,[id,...]]]}')
        accents, found, problems = {}, [], []
        for group in groups:
            if not (isinstance(group, list) and len(group) >= 3 and isinstance(group[0], str)
                    and isinstance(group[-1], list)):
                continue
            why = group[2] if len(group) >= 4 and isinstance(group[2], str) else ""
            origin = " ".join(group[0].split())[:MAX_ORIGIN]
            series = decided.get(_origin_key(origin))
            try:
                cue = canonical(terse_accent(accent_cue(canonical(group[1]) if isinstance(group[1], str) else group[1],
                                                           terms)))
            except ValueError as exc:
                if series is None:
                    problems.append(str(exc))
                    continue
                cue = series["accent"]  # An earlier origin's accent replaces it anyway.
            if series is not None:
                # An origin the series decided, however this reply words it: its members join it.
                origin = series["origin"]
                if _same_accent(series["accent"], cue) or not named(cue):
                    cue = series["accent"]  # The series' own words, exactly.
                else:
                    problems.append(f"origin {origin!r} already has the accent {series['accent']!r} in this series; "
                                    "keep it, or name a different origin")
                    continue
            if not allowed(cue):
                problems.append(f"accent {group[1]!r} is not on the ACCENTS list: choose the closest listed accent")
                continue
            taken = None if series is not None or named(cue) else next(
                (item for item in origins if relation(item["accent"], cue) == "same"), None)
            if taken is not None:
                problems.append(f"origin {origin!r} has the accent {cue!r}, which this series already gave "
                                f"{taken['origin']!r} ({', '.join(taken['names'])}): if these characters come from "
                                f"there, use the origin {taken['origin']!r}; otherwise choose an accent no other "
                                "origin has")
                continue
            members = [short[item] for item in group[-1] if isinstance(item, str) and item in short
                       and short[item] not in accents]
            kept = next((keep[voice_id] for voice_id in members if voice_id in keep
                         and _same_accent(keep[voice_id], cue)), None)
            if kept is not None:
                cue = kept  # A kept accent keeps its exact words.
            for voice_id in members:
                if voice_id in keep and keep[voice_id].casefold() != cue.casefold():
                    problems.append(f"voice {ids[voice_id]} must keep the accent {keep[voice_id]!r}")
            for voice_id in members:
                accents[voice_id] = cue
            if not members:
                continue
            names = [entries[voice_id]["label"] for voice_id in members]
            joined = next((other for other in found if _origin_key(other["origin"]) == _origin_key(origin)
                           and other["accent"].casefold() == cue.casefold()), None)
            if joined is not None:
                joined["voice_ids"] += members
                joined["names"] += names
            else:
                found.append({"origin": origin, "accent": cue, "why": " ".join(why.split())[:MAX_WHY],
                              "voice_ids": members, "names": names})
        if problems:
            raise ValueError("; ".join(dict.fromkeys(problems)))
        return {"groups": found, "accents": accents}

    def plan_or_more(response):
        if not (isinstance(response, dict) and "more" in response and "g" not in response):
            return validate(response)
        wanted = response["more"]
        if not isinstance(wanted, list) or not all(isinstance(item, str) for item in wanted):
            raise ValueError('"more" must be a list of voice ids from "voices"')
        chosen = list(dict.fromkeys(short[item] for item in wanted if item in short))[:MAX_MORE]
        if not chosen:
            raise ValueError('"more" must name voice ids from "voices"')
        return {"more": chosen}

    result = requests.run(system, payload, plan_or_more)
    if "more" not in result:
        return result
    asked = result["more"]
    extra = [[ids[voice_id], entries[voice_id].get("more", {}).get("passages", []),
              entries[voice_id].get("more", {}).get("lines", [])] for voice_id in asked]
    result = requests.run(system + MORE, {**payload, "more": extra}, validate)
    return {**result, "asked_more": [entries[voice_id]["label"] for voice_id in asked]}


def _requests(bundle, config_path, cache, *, progress):
    from epub_tts_narrator.config import load_config
    from epub_tts_narrator.pipeline import CachedRequests
    from epub_tts_narrator.provider import OpenAICompatibleClient
    analysis = load_config(config_path)
    if not analysis["provider"]["model"]:
        return None
    client = OpenAICompatibleClient(**analysis["provider"])
    progress(f"Assigning accents with {client.model} at {client.base_url}; character names, descriptions and a "
             "few of their lines are sent to this endpoint.")
    settings = analysis["analysis"]
    return CachedRequests(client, cache, repair_attempts=settings["repair_attempts"],
                          max_request_chars=settings["max_request_chars"], progress=progress)


def _book_cache(bundle, config_path):
    from epub_tts_narrator.analysis_progress import analysis_cache_directory
    from epub_tts_narrator.config import load_config
    return analysis_cache_directory(Path(bundle["directory"]), load_config(config_path)["analysis"]["cache_dir"])


def _fixed(bundle, config, entries, *, own_only=False):
    """Decided accents the request must keep (``speech_traits.accent_decisions``): {voice_id: cue}.

    A person's cues (or an accent in traits they set) first, then existing
    assignments; ``own_only`` (reassigning this book) keeps only what earlier
    books assigned.
    """
    from .speech_traits import accent_decisions
    decisions = accent_decisions(bundle, config, earlier_only=own_only)
    fixed = {voice_id: decisions[voice_id]["accent"] for voice_id in entries
             if decisions.get(voice_id, {}).get("source") in ("chosen", "traits")}
    fixed.update({voice_id: decision["accent"] for voice_id, decision in decisions.items()
                  if voice_id in entries and voice_id not in fixed})
    return fixed


def prepare_accents(bundle, config, config_path, *, notify=print):
    """Before a render plans: assign an accent to every voice that has none yet (cached, resumable)."""
    from .book_context import resolve_book_config
    from .speech_traits import _book_terms
    config = resolve_book_config(bundle, config)
    if not config.get("casting", {}).get("assign_accents", True):
        return None
    from .character_notes import character_notes
    known = character_notes(bundle, config)
    from .voice_clones import with_clones
    entries = voice_entries(with_clones(bundle, config), parent_bundles(config), known)
    fixed = _fixed(bundle, config, entries)
    pending = [voice_id for voice_id in entries if voice_id not in fixed]
    if not pending:
        return None
    # Only the configuration this render actually loaded decides whether a model is
    # available; a configuration built in code (no provider section) never reaches
    # for a TOML file of its own.
    requests = (_requests(bundle, config_path, _book_cache(bundle, config_path), progress=notify)
                if (config.get("provider") or {}).get("model") else None)
    if requests is None:
        notify("Accent assignment skipped: set provider.model in the TOML configuration so voices get accents "
               "(set casting.assign_accents = false to stop asking).")
        return None
    notify(f"Assigning accents to {len(pending)} voice(s) without one, around {sum(1 for v in fixed.values() if v)} "
           "decided accent(s).")
    from .book_context import voice_store
    result = request_assignment(bundle, requests, pending, {k: v for k, v in fixed.items() if v},
                                notes=guidance(bundle, config), terms=_book_terms(bundle),
                                clues=voice_clues(bundle, config, store=voice_store(bundle, config)),
                                entries=entries, origins=series_origins(bundle, config), known=known)
    save_groups(bundle, result["groups"])
    save_assignments(bundle, config, {voice_id: result["accents"].get(voice_id, "") for voice_id in pending})
    _report(result, entries, notify, series_origins(bundle, config, own=False))
    return result


def asked_more_line(result):
    """The line saying which characters the model asked to read more about, else None."""
    asked = result.get("asked_more") if isinstance(result, dict) else None
    return f"The model read more of the book about: {', '.join(asked)}." if asked else None


def _report(result, entries, notify, origins=()):
    if asked_more_line(result):
        notify(asked_more_line(result))
    inherited = {_origin_key(item["origin"]) for item in origins}
    for group in result["groups"]:
        names = ", ".join(entries[voice_id]["label"] for voice_id in group["voice_ids"])
        series = " [as earlier in the series]" if _origin_key(group["origin"]) in inherited else ""
        notify(f"  {group['accent']} ({group['origin']}){series}: {names}")
        if group.get("why"):
            notify(f"      why: {group['why']}")


def _settle_instructions(bundle, config, args, config_path):
    """The instructions this run's plan uses, after a person moved old guidance and kept notes.

    On a terminal, guidance saved before series notes is offered to move first
    (``old_notes.offer``). Once a book's plans read series notes, the parts of
    ``--instructions`` a person keeps become notes (``notes_from_instructions``)
    and the rest guide this run only; until then they join the saved guidance.
    """
    import sys
    from epub_tts_narrator.config import load_config
    from epub_tts_narrator.provider import OpenAICompatibleClient
    directory = Path(bundle["directory"])
    interactive = not args.apply and sys.stdin.isatty() and sys.stdout.isatty()
    analysis = None

    def settings():
        nonlocal analysis
        analysis = analysis or load_config(config_path)
        return analysis
    progress = lambda message: print(message, file=sys.stderr)  # noqa: E731
    if args.instructions is not None and not args.instructions.strip():
        args.instructions = None   # blank: the instructions already saved guide the plan
    if interactive:
        from epub_tts_narrator.old_notes import offer
        offer(directory, settings(), lambda provider: OpenAICompatibleClient(**provider), progress,
              kinds={"accents"})
    if args.instructions is None or guidance_parts(bundle, config)[2]:
        return args.instructions
    from epub_tts_narrator.notes_from_instructions import settle
    run = settle(directory, args.instructions, settings(), lambda provider: OpenAICompatibleClient(**provider),
                 progress, save=getattr(args, "save_notes", None), interactive=interactive)
    # Every piece kept for this run was typed for this command: all of them guide this plan.
    return "\n".join(text for text, _ in run) or None


def run_accents_command(bundle, config, args, config_path):
    """``audiobook-render accents BOOK``: review this book's accent plan, change it, then save.

    A book with a saved plan opens it for editing and asks the model nothing
    until a person asks (a revision, a new plan, or ``--instructions``); a
    book without one gets a proposal first. On a terminal the plan opens in
    the full-screen accent screen (``accent_tui.py``); elsewhere it is
    printed, and a terminal can save it, type instructions for the model to
    revise it, ask for a new plan, or leave it.
    """
    from .accent_review import AccentPlanner
    instructions = _settle_instructions(bundle, config, args, config_path)
    planner = AccentPlanner(bundle, config, config_path, instructions=instructions,
                            keep=getattr(args, "keep", False), resume=args.resume,
                            progress=lambda message: print(message, file=sys.stderr))
    print(f"Accent assignment: {len(planner.pending)} voice(s) to assign; {len(planner.fixed)} kept (cues or trait "
          f"accents a person chose, and accents inherited from earlier books); {len(planner.origins)} origin(s) "
          f"decided earlier in the series; guidance={'yes' if planner.request_notes() else 'no'}"
          + (f"; keeping this book's {len(planner.keep)} current accent(s)" if planner.keep else "") + ".")
    from epub_tts_narrator.tui_support import active_surface_host, wants_tui
    host = None if args.apply else active_surface_host()
    screen = not args.apply and (host is not None or wants_tui(args))
    if not planner.pending and not screen:
        # The screen still opens, listing every character, so a kept accent can be changed by hand.
        print("Every voice's accent is already decided; nothing to assign.")
        return 0
    # --keep records reasons for accents saved before reasons were, so it asks the model.
    saved = not planner.keep and planner.load_saved()
    if saved:
        print(f"Opening this book's saved plan ({len(planner.groups)} group(s)); the model is asked only when "
              "you ask for a revision or a new plan" + (", starting with --instructions." if args.instructions
                                                        else ".") +
              (f" {len(planner.unassigned())} character(s) added since have no accent yet."
               if planner.unassigned() else "") +
              (f" Your notes about {', '.join(planner.label(voice_id) for voice_id in planner.notes_changed[:6])}"
               f"{' and others' if len(planner.notes_changed) > 6 else ''} changed since their accents were "
               "assigned: ask for a revision to place them with your notes, or save to keep their accents."
               if planner.notes_changed else ""))
    if screen and host is not None:
        # The running front end's own accent screen (the web page); saving is its flows'.
        from .accent_review import AccentController
        controller = AccentController(planner)
        try:
            host("accents", controller, title=bundle["source"]["book"]["title"],
                 instructions=args.instructions if saved else None)
        finally:
            controller.close()
        print(f"Saved accents for {len(planner.pending)} voice(s)." if planner.saved else "Nothing saved.")
        return 0
    if screen:
        from .accent_tui import AccentApp
        from .accent_review import AccentController
        controller = AccentController(planner)
        app = AccentApp(controller, title=bundle["source"]["book"]["title"],
                        instructions=args.instructions if saved else None)
        try:
            app.run()
        finally:
            controller.close()
        from epub_tts_narrator.tui_support import end_forced_quit
        end_forced_quit(app)  # quit while a model request ran: end here, never waiting for its reply
        print(f"Saved accents for {len(planner.pending)} voice(s)." if planner.saved else "Nothing saved.")
        return 0
    review_accent_lines(planner, saved=saved, instructions=args.instructions, apply=args.apply,
                        interactive=sys.stdin.isatty() and sys.stdout.isatty())
    return 0


def review_accent_lines(planner, *, saved, instructions=None, apply=False, interactive=True, write=print, ask=None):
    """The accent review as lines (``accents BOOK --plain``, and the cast line menu's ``A``).

    A book without a saved plan gets a proposal; ``instructions`` revise a
    saved one. A terminal then saves, revises with typed instructions, asks
    for a new plan, or leaves (``accent_review.ask_line``; ``ask(prompt)``
    reads one answer, ``EOFError`` ending input). Returns the number of
    voices saved, or None when nothing was saved.
    """
    from .accent_review import ask_line, report
    if not saved:
        planner.propose()
    elif instructions:
        planner.revise(instructions)
    elif apply:
        report(planner, write)
        write("The saved plan is unchanged; nothing to save. Pass --instructions to revise it.")
        return None
    report(planner, write)
    while not apply:
        if not interactive:
            write("Report only: nothing saved. Run it in a terminal to review it, or pass --apply.")
            return None
        choice, typed = ask_line(write=write, ask=ask)
        if choice == "leave":
            write("Nothing saved.")
            return None
        if choice == "save":
            break
        if choice == "new":
            planner.propose()
        else:
            planner.revise(typed)
        report(planner, write)
    count = planner.save()
    write(f"Saved accents for {count} voice(s) in {ASSIGNMENTS_FILENAME}, with each group's origin and reason in "
          f"{GROUPS_FILENAME}" + (f" and the guidance in {GUIDANCE_FILENAME}"
                                  if planner.legacy and (planner.explicit_guidance is not None or planner.revisions)
                                  else "") + ".")
    if not planner.legacy and (planner.explicit_guidance is not None or planner.revisions):
        write("Instructions typed for this plan shaped it only; to keep one for later plans and books, add it as "
              f"a voices note: epub-tts-narrator notes {Path(planner.bundle['directory']).name}.")
    return count
