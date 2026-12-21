"""Propose groups and their line cues from speaker tags (``COLLECTIVE_VOICES.md`` §5.2).

Code reads the tags, as ``speech_cues`` does for sounds: a model asked to mark
groups across a long request misses many, and the tags say it plainly ("the
cultists intoned in unison", "one of the others observed", "the two dozen
shaven-headed men ... intoned", "half of the kneeling eunuchs murmured").

A character is proposed as a group (``cast.characters[i].group``, basis
``analysis``, the tags quoted as evidence) when its own lines' tags say
several people or one unnamed member speak more often than they name it as one
person. A tag naming the group's own word ("the Dryad offered" for "Dryad
girls") is one of its members. Tags decide, never a name: a character with a
personal name (every word capitalized, none plural, e.g. "Beltira") is never
proposed, so a plural tag on one twin stays a ``group_cues`` flag for a person;
a name that itself names several ("Dryad girls", "eunuch chorus") needs its
group tags to outnumber the others, and any other name ("stout farmer", whose
"the farmer said" is that one man) needs repeated plural tags, or unnamed
members' tags on at least two occasions ("one of the waiters asked", "another
added" on an entry the read called "Waiter") outnumbering the tags naming one
person: then it is a ``pool`` of individuals each speaking alone.

From the same tags come the proposal's size ("the seven", "two dozen"), scale
("the throng" → crowd), voice count and mode (``_group_mode``: each member tag
votes pool, whatever its verb; each plural tag votes the mode it states, in
unison → unison, "repeating" → staggered, "muttered" → split; a plain plural
tag, "the voices said", says nothing of how, and with no votes the members take
turns, alternate), and per-line overrides with the tag as evidence: ``lanes``
for "half of them" / "several of them", ``mode`` on every line whose tag states
one (kept when a person changes the group's mode), and pool ``slot``s ("one of
the others" opens a new individual; "the Dryad" or "she" right after, or a
further quotation under the same tag in the same paragraph, keeps the same one).
A rerun works out again how analysis's own proposals are heard (``_revisit``).

A chorus of the scene's own characters is no group: a plural tag ("the
companions said together") on a line whose scene has two or more other cast
characters speaking (``scene_speakers``) is ``open``: those characters may be
the ones saying it, so the character is not proposed while such a line is open.
The joint-line check (``joint_lines``) asks the model which of them say it and
gives the line to them (``simultaneous_speakers``); a line it answers is said by
none of them, or a person keeps with its one speaker, is ``settled`` and counts
as group evidence again. A line left unsure stays a ``group_cues`` flag.

``group_setup`` then sets the proposal up as the group's ensemble (cast ``C``
changes it); characters that already have a group, and lines that already have an
override, are never touched. Deterministic and idempotent. Stdlib only.

A character an earlier book of the series cast in one voice (``solo``,
``ensembles.solo_in_earlier_books``) is never proposed: a returning
character's voice is never turned into several voices. A rerun withdraws such
a group analysis proposed and set up before this rule (``withdraw_groups``).
A tag naming someone by a bare capitalized name ("Weylin added") is that
person, never one of a group's members.
"""

from __future__ import annotations

from copy import deepcopy
import re

from .ensembles import MAX_VOICES, ensemble, proposed_voices
from .person_choices import chosen as person_chose
from .names import DETERMINERS, names_in, personal_name
from .source_context import scene_window
from .group_cues import COLLECTIVE_NOUNS, _WORD, _plural_noun, subject_kind, tag_subject
from .speech_cues import SPOKEN, _clauses

VERSION = 2  # 2: a group's mode from every tag (members vote pool; a plain plural tag never unison)
NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "dozen": 12, "both": 2, "pair": 2, "twins": 2}
_CROWD = re.compile(r"\b(?:crowd|throng|multitude|legions?|hundreds|thousands|host|army|everyone|everybody|"
                    r"dozens|mob|assembl(?:y|ed)|gathered|masses|mass of|armies|horde|sea of)\b", re.IGNORECASE)
_SEVERAL = re.compile(r"\b(?:several|some of|a few|many)\b", re.IGNORECASE)
_HALF = re.compile(r"\bhalf of\b", re.IGNORECASE)
# The same words again and again, one voice after another ("all repeating", "echoed back"). "The masses
# repeated" (saying back what someone said) is no such cue: they say it together.
_STAGGER = re.compile(r"\b(?:repeating|echo(?:ed|ing) (?:back|again)|swell(?:ed|ing)|one after another)\b",
                      re.IGNORECASE)
# A crowd talking, each saying part of it over the others (ensemble mode ``split``).
_TALK = re.compile(r"\b(?:mutter(?:ed|ing)|grumbl(?:ed|ing)|babbl(?:e|ed|ing)|chatter(?:ed|ing)|"
                   r"clamou?r(?:ed|ing)?|jeer(?:ed|ing)|heckl(?:ed|ing)|overlapping|over (?:one another|each other)|"
                   r"all talking|talking at once)\b", re.IGNORECASE)
# Several saying the same words at once: said so outright, or a chorus or a mass of voices, or saying back
# what was said ("the masses repeated").
_UNISON = re.compile(r"\b(?:in unison|as one|in chorus|chorus|together|chorused|intoned|chanted|all at once|"
                     r"mass of voices|repeated)\b", re.IGNORECASE)
_PRONOUN = re.compile(r"^(?:he|she|it)$", re.IGNORECASE)


def _head_noun(name):
    """The noun a name is about: its last word, or the word before "of" ("Chorus of ancestors")."""
    before = re.split(r"\bof\b", name, maxsplit=1)[0]
    words = _WORD.findall(before) or _WORD.findall(name)
    return words[-1].split("-")[-1] if words else ""


def book_text(document):
    return "\n".join(block["text"] for block in document["source"]["blocks"])


def _label(name, text):
    """A name the analysis gave that is no name in the book: the book never writes it, or writes it only in
    lowercase ("Onlookers" for "over a dozen people"; "Army" where the book says "the army")."""
    if text is None or not name.strip():
        return False
    if not names_in(text, [name]):
        return True
    return name.lower() != name and names_in(text, [name.lower()])


def _plural_name(name, text=None):
    """A name that itself names several ("Dryad girls", "eunuch chorus", "Bear-cultists", "the seven").

    With the book's ``text``, a capitalized label the book does not use as a name counts as common words."""
    words = _WORD.findall(name)
    head = _head_noun(name)
    common = head.islower() or any(word.islower() for word in words) or _label(name, text)
    return bool(head) and (head.casefold() in COLLECTIVE_NOUNS or (common and _plural_noun(head.casefold()))
                           or any(NUMBERS.get(word.casefold(), 0) > 1 for word in words))


def _personal(name, text=None):
    """A person's name ("Beltira", "Taur Urgas"; ``names.personal_name``: never "My Lord" or "The Seven") with
    no plural head noun.

    With the book's ``text``, a label the book does not write as a name ("Onlookers", "Army") is none."""
    return (personal_name(name) and not _plural_name(name, text) and not _head_noun(name).islower()
            and not _label(name, text))


def _size(heads):
    """A number the tags give for the group ("the seven", "two dozen"), else None."""
    for head in heads:
        words = [word.casefold() for word in _WORD.findall(head)]
        for index, word in enumerate(words):
            if word == "dozen":
                before = NUMBERS.get(words[index - 1]) if index else None
                return (before or 1) * 12
            if word in NUMBERS and word not in {"both", "pair", "twins"}:
                return NUMBERS[word]
            if word.isdigit() and int(word) >= 2:
                return int(word)
    return None


def _scale(heads, size):
    text = " ".join(heads)
    if size is not None:
        return "pair" if size == 2 else "few" if size == 3 else "several" if size <= 5 else "many" if size <= 12 else "crowd"
    if re.search(r"\b(?:both|the two|the pair|the twins)\b", text, re.IGNORECASE):
        return "pair"
    if _CROWD.search(text):
        return "crowd"
    if _SEVERAL.search(text):
        return "several"
    return None


def _tags(document):
    """``{segment_id: [(kind, head, clause)]}``: each spoken line's own speech tags."""
    by_block = {}
    for row in document["segments"]:
        by_block.setdefault(row["block_id"], []).append(row)
    texts = {block["id"]: block["text"] for block in document["source"]["blocks"]}
    found = {}
    for block_id, rows in by_block.items():
        clauses = _clauses(texts[block_id], rows)
        for row in rows:
            if row.get("kind") not in SPOKEN or row.get("simultaneous_speakers") or not row.get("role_id"):
                continue
            for clause, _ in clauses.get(id(row), []):
                kind = subject_kind(clause)
                if kind is not None:
                    found.setdefault(row["id"], []).append((kind, tag_subject(clause)[0], clause))
    return found


def _tag_mode(text):
    """The mode a tag states outright: unison, staggered or split; else None."""
    for pattern, mode in ((_STAGGER, "staggered"), (_UNISON, "unison"), (_TALK, "split")):
        if pattern.search(text):
            return mode
    return None


def _quote(text, clause):
    """The clause as it stands in the block (evidence must be an exact substring)."""
    piece = " ".join(clause.split()).strip(" ,;:—–-")
    piece = piece[:160]
    return piece if piece and piece in text else None


def scene_speakers(document):
    """A function ``(row, heads) -> ([role ids], [blocks])`` or None: who may say ``row`` with others.

    The characters the line's tag ``heads`` name ("Garion and Silk said together") come first, then the
    characters who speak in its scene (its paragraph and the ``SCENE`` before it, in its chapter), nearest
    first, at most ``MAX_SPEAKERS``. The line's own character is among them unless its name names several
    people ("Companions", or other characters' names joined, "Mara and Lena": a label for the speakers,
    never one of them); groups are never. None when fewer
    than two different voices remain, so nobody in the scene could say it together."""
    cast = document["cast"]
    characters = {character["id"]: character for character in cast["characters"]}
    voices = {voice["id"]: voice for voice in cast["voices"]}
    text = book_text(document)
    known = {name.casefold() for character in characters.values()
             for name in [character["name"], *character.get("aliases", [])] if name.strip()}
    several = {cid for cid, character in characters.items()
               if "group" in character or "ensemble" in voices.get(character["voice_id"], {})
               or _plural_name(character["name"], text) or _joined_names(character["name"], known)}
    roles = {role["id"]: role for role in cast["roles"]}
    talking = {}
    for role in cast["roles"]:
        if role.get("kind") == "dialogue" and role.get("character_id") in characters:
            talking.setdefault(role["character_id"], role["id"])
    names = [(cid, name) for cid, character in characters.items() if cid not in several and cid in talking
             for name in [character["name"], *character.get("aliases", [])] if name.strip()]
    blocks = document["source"]["blocks"]
    position = {block["id"]: index for index, block in enumerate(blocks)}
    by_block = {}
    for row in document["segments"]:
        by_block.setdefault(row["block_id"], []).append(row)

    def speakers(row, heads=()):
        index = position[row["block_id"]]
        scene = scene_window(blocks, index, before=SCENE)
        found = []

        def add(role_id):
            if role_id not in found and len(found) < MAX_SPEAKERS:
                found.append(role_id)
        for head in heads:
            for cid, name in names:
                if names_in(head, [name]):
                    add(talking[cid])
        for block in reversed(scene):
            for other in by_block.get(block["id"], []):
                role = roles.get(other.get("role_id") or "")
                if role is not None and role.get("kind") == "dialogue" and role.get("character_id") not in several \
                        and role.get("character_id") in characters:
                    add(role["id"])
        own = roles.get(row.get("role_id") or "")
        if own is not None and own.get("character_id") not in several and own["id"] not in found:
            found.insert(0, own["id"])
        if len({roles[role_id]["voice_id"] for role_id in found}) < 2:
            return None
        return found, scene
    return speakers


def _joined_names(name, known):
    """A name joining other characters' names ("Mara and Lena", "Mara & Lena"): a label for them together."""
    parts = [part.strip() for part in re.split(r"\s+(?:and|&)\s+|\s*&\s*", name) if part.strip()]
    return len(parts) >= 2 and all(re.sub(r"^(?:the|both)\s+", "", part, flags=re.IGNORECASE).casefold() in known
                                   for part in parts)


SCENE = 12  # paragraphs before a line whose speakers may say it with its speaker
MAX_SPEAKERS = 8


def open_lines(document, tags=None):
    """Segment IDs of lines whose plural tag may mean the scene's own speakers together (``scene_speakers``)."""
    tags = _tags(document) if tags is None else tags
    speakers = scene_speakers(document)
    rows = {row["id"]: row for row in document["segments"]}
    found = set()
    for segment_id, found_tags in tags.items():
        heads = [head for kind, head, _ in found_tags if kind == "plural"]
        if heads and speakers(rows[segment_id], heads) is not None:
            found.add(segment_id)
    return found


def propose_groups(document, settled=(), solo=()):
    """``(candidate, changes)``: ``document`` with analysis's group proposals and line cues added.

    ``settled``: IDs of open lines (``open_lines``) the joint-line check found said by none of their scene's
    speakers, or a person kept with their one speaker. A character with any other open line waits for it.
    ``solo``: character IDs earlier books cast in one voice; they are never proposed."""
    candidate = deepcopy(document)
    cast = candidate["cast"]
    roles = {role["id"]: role for role in cast["roles"]}
    voices = {voice["id"]: voice for voice in cast["voices"]}
    texts = {block["id"]: block["text"] for block in candidate["source"]["blocks"]}
    tags = _tags(candidate)
    text = book_text(candidate)
    waiting = open_lines(candidate, tags) - set(settled)
    lines = {}
    for row in candidate["segments"]:
        role = roles.get(row.get("role_id") or "")
        if role and role.get("character_id") and row["id"] in tags:
            lines.setdefault(role["character_id"], []).append(row)
    changes = []
    for character in cast["characters"]:
        if character["id"] in solo:
            continue
        if isinstance(character.get("group"), dict):
            _revisit(character, voices.get(character["voice_id"], {}), lines.get(character["id"], []), tags, texts,
                     changes)
            continue
        if "group" in character or "ensemble" in voices.get(character["voice_id"], {}):
            continue
        rows = lines.get(character["id"], [])
        if not rows or _personal(character["name"], text) or any(row["id"] in waiting for row in rows):
            continue
        plural_name = _plural_name(character["name"], text)
        own = _own_words(character) if plural_name else set()
        counted = {"plural": 0, "member": 0, "singular": 0}
        evidence, heads, members = [], [], set()
        for row in rows:
            for kind, head, clause in tags[row["id"]]:
                kind = _effective(kind, head, own)
                counted[kind] += 1
                if kind == "singular":
                    continue
                if kind == "member":
                    # Two quotations under one tag ("another added") are one occasion, one individual.
                    members.add((row["block_id"], clause))
                heads.append(head)
                quote = _quote(texts[row["block_id"]], clause)
                # Plural tags are the strongest evidence; a member tag is kept only when no other is found.
                if quote and len(evidence) < 3 and (kind == "plural" or not evidence):
                    evidence.append({"block_id": row["block_id"], "quote": quote})
        grouped = counted["plural"] + counted["member"]
        anonymous = False
        if plural_name:
            # Its own word in a tag ("the Dryad") is one of its members; the tags must still say so.
            qualifies = grouped > counted["singular"] and (counted["plural"] >= 1 or counted["member"] >= 2)
        else:
            # A one-person name needs repeated plural tags: one is more likely a misattribution (a flag).
            qualifies = counted["plural"] >= 2 and counted["plural"] > counted["singular"]
            # Or several unnamed members, each speaking alone ("one of the waiters asked", "another added"):
            # an entry the read named for their role ("Waiter") holds different people's lines.
            anonymous = not qualifies and len(members) >= 2 and grouped > counted["singular"]
            qualifies = qualifies or anonymous
        if not evidence or not qualifies:
            continue
        size = _size(heads)
        scale = _scale(heads, size)
        mode = "pool" if anonymous else _group_mode(rows, tags, own) or "alternate"
        group = {"size": size, "scale": scale, "members": [], "proposed_voices": proposed_voices(size, scale),
                 "proposed_mode": mode, "basis": "analysis", "evidence": evidence[:3]}
        character["group"] = group
        changes.append({"character_id": character["id"], "name": character["name"], "group": deepcopy(group)})
        # Once its members' tags made it a pool, "the waiter said" is one of them, as "the Dryad offered" is.
        _line_cues(rows, tags, texts, group, _own_words(character) if anonymous else own, changes)
    propose_murmurs(candidate, changes)
    return candidate, changes


# A tag naming one member speaking alone: "one of the guards", "another", "a third", "a voice".
_ONE_MEMBER = re.compile(r"^(?:one\b|another\b|someone\b|somebody\b|a (?:voice|second|third|fourth|fifth|sixth)\b)",
                         re.IGNORECASE)
# How a group's lines are heard when tags say it, most likely first on a tie: one member at a time, then
# the modes a plural tag states outright.
_MODE_ORDER = ("pool", "unison", "staggered", "split")


def _line_mode(kind, head, clause):
    """How one tag says its line is heard: ``pool`` for one member speaking alone (whatever its verb: "one of
    the generals muttered" is one person), the mode a plural tag states ("in unison", "repeating",
    "muttered"), else None (a plain plural tag, "the voices said", says nothing of how)."""
    if kind == "member":
        return "pool"
    if kind == "plural":
        return _tag_mode(f"{head} {clause}")
    return None


def _group_mode(rows, tags, own):
    """The mode most of a group's tags say its lines are heard in (``_line_mode``, one vote per tag; a tie
    goes to ``_MODE_ORDER``), else None. Tags that never say how ("the voices said", "they shouted") are no
    evidence the group speaks as one: callers then have its members take turns (``alternate``)."""
    votes = [mode for row in rows for kind, head, clause in tags.get(row["id"], [])
             if (mode := _line_mode(_effective(kind, head, own), head, clause))]
    if not votes:
        return None
    return max(_MODE_ORDER, key=lambda name: (votes.count(name), -_MODE_ORDER.index(name)))


def _revisit(character, voice, rows, tags, texts, changes):
    """A group proposed before (a rerun, ``VERSION``): analysis's own mode worked out again, its lines' cues added.

    A unison proposal's mode follows ``_group_mode`` while the analysis's setup (or none) is what is heard; a
    unison its tags and evidence never state becomes ``alternate`` (its members taking turns). Other modes stand. A person's group (``basis:
    "user"``, or a person's ensemble on its voice) keeps its mode. Every line whose tag says how it is said
    gets that as its own cue (``_line_cues``) unless it has one, a person's line choice included."""
    group = character["group"]
    own = _own_words(character)
    chosen = ensemble(voice) or {}
    # Only a unison is worked out again: the earlier rules and the group check leaned to it. Another mode an
    # earlier proposal stated (a muttering crowd, a staggered greeting) stands.
    if (group.get("basis") == "analysis" and chosen.get("basis", "analysis") == "analysis"
            and group.get("proposed_mode") == "unison"):
        mode = _group_mode(rows, tags, own)
        if mode is None and not any(_tag_mode(item.get("quote", "")) for item in group.get("evidence", [])):
            mode = "alternate"
        if mode is not None and mode != group.get("proposed_mode"):
            changes.append({"character_id": character["id"], "name": character["name"],
                            "was": group.get("proposed_mode"), "group": deepcopy(dict(group, proposed_mode=mode))})
            group["proposed_mode"] = mode
    heard = chosen.get("mode") or group.get("proposed_mode")
    if heard and heard != "single":
        _line_cues(rows, tags, texts, dict(group, proposed_mode=heard), own, changes)


def add_line_cues(document, character_ids):
    """Give ``document``'s lines of these proposed groups (``character_ids``) their tag cues, in place."""
    roles = {role["id"]: role.get("character_id") for role in document["cast"]["roles"]}
    texts = {block["id"]: block["text"] for block in document["source"]["blocks"]}
    tags = _tags(document)
    for character in document["cast"]["characters"]:
        if character["id"] not in character_ids or not isinstance(character.get("group"), dict):
            continue
        rows = [row for row in document["segments"]
                if roles.get(row.get("role_id") or "") == character["id"] and row["id"] in tags]
        # Confirmed a group, its own word in a tag ("the noble said") is one of its members.
        _line_cues(rows, tags, texts, character["group"], _own_words(character), [])


def _own_words(character):
    return {word.casefold().removesuffix("s") for name in [character["name"], *character.get("aliases", [])]
            for word in _WORD.findall(name)}


_DETERMINERS = DETERMINERS


def _effective(kind, head, own):
    """A tag naming the group's own word ("the Dryad" for "Dryad girls") is one of its members.

    A bare capitalized name ("Weylin added", "said Weylin") names a person, never a member: a surname that
    looks plural ("Weylin Fellas") does not make that person a group."""
    found = _WORD.findall(head)
    if kind == "singular" and found and found[0][:1].isupper() and found[0].casefold() not in _DETERMINERS:
        return kind
    words = {word.casefold().removesuffix("s") for word in found}
    return "member" if kind == "singular" and words & own else kind


def _line_cues(rows, tags, texts, group, own, changes):
    """Per-line overrides for one proposed group's lines, each with its tag as evidence."""
    slot, previous, previous_tag, previous_slot = 0, None, None, None
    voices = group.get("proposed_voices")
    for row in rows:
        if "ensemble" in row:
            previous = None
            continue
        kind, head, clause = tags[row["id"]][0]
        kind = _effective(kind, head, own)
        quote = _quote(texts[row["block_id"]], clause)
        if quote is None:
            continue
        override = {}
        text = f"{head} {clause}"
        # A quotation under the same tag as the line before, in the same paragraph ("“…,” another added.
        # “…”"), is that individual still speaking.
        same_tag = previous is not None and previous_tag == (row["block_id"], clause)
        if _HALF.search(head) and voices:
            override["lanes"] = max(1, voices // 2)
        elif _SEVERAL.search(head) and voices and voices > 3:
            override["lanes"] = 3
        if same_tag and previous_slot is not None:
            if group["proposed_mode"] != "pool":
                override["mode"] = "pool"
            override["slot"] = previous_slot
        elif kind == "member" and _ONE_MEMBER.match(head):
            # One individual speaking alone ("another added"), whatever the group's mode.
            if group["proposed_mode"] != "pool":
                override["mode"] = "pool"
            slot += 1
            override["slot"] = slot
        elif group["proposed_mode"] == "pool" and slot and previous is not None and (
                kind == "member" or _PRONOUN.match(head)):
            # "the Dryad offered", "she said" right after: the same individual.
            override["slot"] = slot
        elif kind == "plural" and (line := _tag_mode(text)):
            # This line's own tag says how it is said ("in unison", "muttered"): kept even when it is the
            # group's mode, so a person changing the group's mode (cast C) does not lose it.
            override["mode"] = line
        previous, previous_tag, previous_slot = row["id"], (row["block_id"], clause), override.get("slot")
        if override and not person_chose(row, "ensemble"):
            row["ensemble"] = dict(override, basis="explicit",
                                   evidence=[{"block_id": row["block_id"], "quote": quote}])
            changes.append({"segment_id": row["id"], "ensemble": deepcopy(row["ensemble"])})


_MURMUR_CUE = re.compile(r"\b(?:murmur(?:ed|ing|s)?|hubbub|babble|babbling|buzz(?:ed|ing)?|chatter(?:ed|ing)?|"
                         r"mutter(?:ed|ing)|swell(?:ed|ing)|chant(?:ed|ing)|clamou?r(?:ed|ing)?|"
                         r"voices (?:rose|grew|swelled)|din)\b", re.IGNORECASE)
_MURMUR_END = re.compile(r"\b(?:fell silent|died (?:away|down)|subsided|quieted|went quiet|silence fell|"
                         r"stopped|ceased|faded)\b", re.IGNORECASE)
_MURMUR_PAST = re.compile(r"\b(?:had (?:murmured|chanted|muttered)|no longer|not a (?:murmur|sound)|without a)\b",
                          re.IGNORECASE)
_SENTENCE = re.compile(r"[^.!?…]+[.!?…]?")
_GENERIC = frozenset({"other", "others", "rest", "them", "they", "people", "voice", "voices", "group"})


def _murmur_subject(sentence, groups, words):
    """The group whose plural or collective word comes just before the cue ("the eunuchs murmured")."""
    cue = _MURMUR_CUE.search(sentence)
    before = _WORD.findall(sentence[:cue.start()])[-7:]
    after = _WORD.findall(sentence[cue.end():])[:4]   # "a murmur of voices from the crowd"
    for window in (before, after):
        for index, word in enumerate(window):
            folded = word.casefold()
            several = folded in COLLECTIVE_NOUNS or (_plural_noun(folded) and folded.removesuffix("s") != folded)
            if not several:
                continue
            if index >= 2 and window[index - 2].casefold() == "of" and window is before:
                continue  # "the leader of the Grolims": one person
            stem = folded.removesuffix("s")
            for character in groups:
                if stem in words[character["id"]] or folded in words[character["id"]]:
                    return character
    return None
MURMUR_REACH = 8      # paragraphs a murmur may run before an end cue
MURMUR_DEFAULT = 2    # paragraphs after its cue when the text never says it stops


def propose_murmurs(document, changes):
    """Add murmur spans under passages where the narration says a group's voices keep sounding."""
    cast = document["cast"]
    groups = [character for character in cast["characters"] if isinstance(character.get("group"), dict)]
    if not groups:
        return
    roles = {role["id"]: role.get("character_id") for role in cast["roles"]}
    segments = document["segments"]
    blocks = document["source"]["blocks"]
    chapter_of = {block["id"]: block["chapter_id"] for block in blocks}
    order = [block["id"] for block in blocks]
    place = {block_id: index for index, block_id in enumerate(order)}
    by_block = {}
    for row in segments:
        by_block.setdefault(row["block_id"], []).append(row)
    covered = set()
    for row in segments:
        if "murmur" in row:
            covered.update(_span_ids(segments, row["id"], row["murmur"]["until"]))
    words = {character["id"]: {word for word in _own_words(character)
                               if len(word) > 3 and word not in _GENERIC} for character in groups}
    for row in segments:
        if row.get("kind") != "narration" or row["id"] in covered or "murmur" in row or person_chose(row, "murmur"):
            continue
        for sentence in _SENTENCE.findall(row["text"]):
            if not _MURMUR_CUE.search(sentence) or _MURMUR_PAST.search(sentence) or _MURMUR_END.search(sentence):
                continue
            group = _murmur_subject(sentence, groups, words)
            if group is None:
                continue
            # A speech tag beside a line ("one of the others muttered.") is that line, not a bed.
            spoken_here = any(other.get("kind") in SPOKEN for other in by_block[row["block_id"]])
            if spoken_here and tag_subject(sentence) is not None:
                continue
            # The group's own speech tag ("the eunuchs murmured." after their line) is a line, not a bed.
            own_lines = [other for other in by_block[row["block_id"]]
                         if other.get("kind") in SPOKEN and roles.get(other.get("role_id")) == group["id"]]
            if own_lines and not re.search(r"\b(?:repeat|repeating|again and again|echo)", sentence, re.IGNORECASE):
                continue
            quote = " ".join(sentence.split()).strip()
            if not quote or quote not in row["text"]:
                continue
            until = _murmur_end(by_block, order, place, chapter_of, row["block_id"])
            shape = ("swell" if re.search(r"\b(?:swell|rose|grew|growing|spread)", sentence, re.IGNORECASE)
                     else "fade" if re.search(r"\b(?:fad|dying|died)", sentence, re.IGNORECASE) else "steady")
            row["murmur"] = {"group": group["id"], "until": until, "shape": shape, "basis": "explicit",
                             "evidence": [{"block_id": row["block_id"], "quote": quote[:200]}]}
            if own_lines:
                row["murmur"]["from_line"] = own_lines[0]["id"]
            covered.update(_span_ids(segments, row["id"], until))
            changes.append({"segment_id": row["id"], "murmur": dict(row["murmur"])})
            break


def _span_ids(segments, start, until):
    ids = [row["id"] for row in segments]
    if start not in ids or until not in ids:
        return set()
    return set(ids[ids.index(start):ids.index(until) + 1])


def _murmur_end(by_block, order, place, chapter_of, block_id):
    """The last segment of the paragraph where the murmur stops, within the chapter."""
    start = place[block_id]
    chapter = chapter_of[block_id]
    last = block_id
    for index in range(start, min(len(order), start + MURMUR_REACH + 1)):
        candidate = order[index]
        if chapter_of[candidate] != chapter or candidate not in by_block:
            break
        last = candidate
        text = " ".join(row["text"] for row in by_block[candidate])
        if index > start and _MURMUR_END.search(text):
            break
        if index - start >= MURMUR_DEFAULT and not any(_MURMUR_CUE.search(row["text"]) for row in by_block[candidate]):
            break
    return by_block[last][-1]["id"]


def withdrawable(document, solo):
    """Characters earlier books cast in one voice that analysis made a group here (its setup, if any, too)."""
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    found = []
    for character in document["cast"]["characters"]:
        chosen = (voices.get(character["voice_id"]) or {}).get("ensemble")
        if (character["id"] in solo and (character.get("group") or {}).get("basis") == "analysis"
                and (chosen is None or chosen.get("basis") == "analysis")):
            found.append(character)
    return found


def withdraw_groups(directory, document, solo, receipt, progress=print):
    """Withdraw analysis's groups for characters earlier books cast in one voice; their names when saved.

    A person's ensemble choice (``basis: "user"``, a decline included) is never touched. Published through
    revision scope ``ensembles`` under ``receipt`` (taken when ``document`` was read): the group, the voice's
    analysis ensemble and its pool voices go.
    """
    from .analysis_revision import publish
    found = withdrawable(document, solo)
    if not found:
        return []
    candidate = deepcopy(document)
    ids = {character["id"] for character in found}
    leads = {character["voice_id"] for character in found}
    for character in candidate["cast"]["characters"]:
        if character["id"] in ids:
            del character["group"]
    # The analysis's line cues for its lines go with the group; a person's line choice stays theirs.
    roles = {role["id"]: role.get("character_id") for role in candidate["cast"]["roles"]}
    for row in candidate["segments"]:
        if (roles.get(row.get("role_id") or "") in ids and isinstance(row.get("ensemble"), dict)
                and row["ensemble"].get("basis") != "user" and not person_chose(row, "ensemble")):
            del row["ensemble"]
    voices = []
    for voice in candidate["cast"]["voices"]:
        if voice.get("member_of") in leads:
            continue
        if voice["id"] in leads:
            voice.pop("ensemble", None)
        voices.append(voice)
    candidate["cast"]["voices"] = voices
    publish({directory: candidate}, "ensembles", receipt, progress=progress, label="groups")
    names = [character["name"] for character in found]
    progress("Back to one voice, as in earlier books of the series (a returning character is never several "
             "voices): " + ", ".join(names) + ".")
    return names


def review_groups(directory, progress=print, settled=()):
    """``analyze BOOK``: propose the groups a saved book's tags show; True when the book changed.

    ``settled``: the joint-line check's open lines said by none of their scene's speakers (``propose_groups``).

    Published through ``analysis_revision`` scope ``group-proposals``, which
    accepts only new analysis groups and new line cues. Proposals change no
    rendering; ``group_setup.set_up_groups`` sets them up next, and the cast screen (``C``) changes or declines them.
    """
    from pathlib import Path
    from .analysis_revision import publish, read_for_revision
    from .ensembles import solo_in_earlier_books
    from .pipeline import fingerprint
    directory = Path(directory).resolve()
    document, registry, receipt = read_for_revision(directory)
    solo = solo_in_earlier_books(registry["books"], fingerprint(document["source"]))
    withdrawn = withdraw_groups(directory, document, solo, receipt, progress)
    if withdrawn:
        document, registry, receipt = read_for_revision(directory)
    candidate, changes = propose_groups(document, settled, solo)
    groups = [change["name"] for change in changes if "character_id" in change and "was" not in change]
    revised = [f"{change['name']} ({change['was']} → {change['group']['proposed_mode']})"
               for change in changes if "was" in change]
    if not changes:
        return bool(withdrawn)
    publish({directory: candidate}, "group-proposals", receipt, progress=progress, label="groups")
    if revised:
        progress(f"How {len(revised)} group(s) the analysis proposed are heard, worked out again from their tags: "
                 + ", ".join(revised) + ". Their setups follow next unless you chose them; the cast screen (C) "
                 "changes that, and L lists each group's lines.")
    shown = ", ".join(groups[:6]) + (f" and {len(groups) - 6} more" if len(groups) > 6 else "")
    if groups:
        progress(f"The book's tags show {len(groups)} group(s) that could be heard as several voices: {shown}. "
                 "They are set up as several voices next; the cast screen (C) changes that.")
    return True
