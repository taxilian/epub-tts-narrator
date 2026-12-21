"""Guards for plural speakers (``COLLECTIVE_VOICES.md`` §6.1): flags only, never fixes.

A line's speaker tag says who speaks: "the twins said in unison", "one of the
others observed", "the voice promised". This module reads only the tag (a
clause with a speech verb touching the line, as ``speech_cues`` finds it) and
its subject, never a character's name alone, and flags three mistakes:

* ``plural_tag``: the tag's subject is several people ("the Murgos replied in
  unison", "they all answered", "several of them") but the line went to one
  ordinary character, not a group or a ``simultaneous_speakers`` row;
* ``singular_tag``: a group's line whose tag names another character ("the
  voice in his mind said" on a group's line);
* ``invented_member``: the tag says only "one of them" / "the other" but the
  line went to a specific named character (twins whose halves the text never
  tells apart).

A flagged line is reported (an issue, ``verify-attribution``'s risk set) for a
person or a jury to look at again; nothing here changes attribution.
"""

from __future__ import annotations

import re

from .names import names_of
from .quote_spans import SPEECH_VERBS
from .speech_cues import SPOKEN, _clauses, _LEAD

# Tag verbs groups are often given beyond the shared list (kept local: that list is analysis behaviour).
_GROUP_VERBS = ("roared|roars|bellowed|bellows|boomed|booms|promised|promises|chorused|choruses|chanted|chants|"
                "intoned|intones|echoed|echoes|squealed|squeals|screamed|screams|completed|completes|chimed in")
_VERB = re.compile(rf"\b(?:{SPEECH_VERBS}|{_GROUP_VERBS})\b", re.IGNORECASE)
_INVERTED = re.compile(rf"^(?:{SPEECH_VERBS}|{_GROUP_VERBS})\s+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_][\w'’-]*")
# A clause with a subject of its own after a comma ("…, so he continues", "…, and the guard said").
_NEW_SUBJECT = re.compile(r"\b(?:[Aa]nd|[Bb]ut|[Ss]o|[Oo]r|[Yy]et|[Tt]hen|[Ww]hile|[Bb]efore|[Aa]fter|[Uu]ntil|"
                          r"[Bb]ecause|[Ww]hen)\s+(?:he|she|it|they|we|I|you|the|a|an|his|her|their|[A-Z][\w'’-]*)\b")
_JOINT = re.compile(r"\b(?:in unison|as one|in chorus|together|all at once|simultaneously)\b", re.IGNORECASE)
_PLURAL_START = re.compile(
    r"^(?:they|we|those|these|both|all|everyone|everybody|several|many|some of|a few|half of|the others|the rest|"
    r"the (?:two|three|four|five|six|seven|eight|nine|ten|dozen|pair|twins?|whole|assembled|gathered))(?=[\s,.;:!?]|$)",
    re.IGNORECASE)
# One unnamed member: "one of them", "another", "a third", "the other", or a bare ordinal of them ("the second
# finished"). An ordinal with its own noun ("the second merchant", "the second ghost") names one particular
# person, the same one each time: never a new member.
_MEMBER_START = re.compile(r"^(?:one of|another|someone|somebody|a voice|one\b|the other\b|"
                           r"a (?:second|third|fourth|fifth|sixth)\b|"
                           r"the (?:first|second|third|fourth|fifth|sixth)(?=\s*(?:[,.;:!?]|$|of\b)))",
                           re.IGNORECASE)
_SINGULAR_PRONOUN = re.compile(r"^(?:he|she|i)\b", re.IGNORECASE)
COLLECTIVE_NOUNS = frozenset("""crowd throng chorus choir council assembly mob congregation company group gathering
audience herd flock pack legion legions men women people children folk crew guards soldiers band troop troupe
horde squad retinue entourage army armies host multitude masses""".split())
# Words for an amount of people or voices: "a mass of voices", "a handful of guards" (only before "of" and a plural).
QUANTITY_NOUNS = frozenset("""mass number handful dozen dozens score scores hundreds thousands sea wave rush
murmur clamor clamour babble roar""".split()) | COLLECTIVE_NOUNS
_ARTICLES = frozenset({"the", "a", "an"})


MAX_SUBJECT_WORDS = 6
_AFTER_VERB_JOINT = re.compile(r"^\s*(?:[\w'’-]+\s+){0,2}?(?:in unison|as one|in chorus|together|all at once|"
                               r"simultaneously|at the same time)\b", re.IGNORECASE)
_NAME_PAIR = re.compile(r"^(?:both\s+)?(?:the\s+)?[\w'’-]+(?:\s+[\w'’-]+)?\s+and\s+(?:the\s+)?[\w'’-]+(?:\s+[\w'’-]+)?$",
                        re.IGNORECASE)
_BARE_MEMBER = re.compile(r"^(?:one of (?:them|the two|the pair)|the other|the second|the first)$", re.IGNORECASE)


_TAG_NEXT = frozenset("""him her them us me you back again together in as at with to then quickly almost finally
once aloud loudly softly quietly below above behind beneath around across from over under near nearby outside
inside ahead down up out through into toward towards along all""".split())
# An inverted tag with a verb of coming ("came the chorus", "rose a voice"): the subject follows, after an article.
_ARRIVING = re.compile(r"^(?:came|comes|rose|rises)\s+(?=(?:the|a|an)\b)", re.IGNORECASE)
_ONGOING = frozenset({"began", "begins", "continued", "continues", "finished", "finishes",
                      "agreed", "agrees", "offered", "offers"})


def _tag_ending(verb, after):
    """What follows a speech verb in a tag: nothing, punctuation, an adverb, a manner or an addressee."""
    rest = after.strip()
    if not rest or rest[0] in ",.;:!?—–-\"“”'’":
        return True
    first = _WORD.findall(rest)[:1]
    if not first:
        return True
    word = first[0].casefold()
    if verb.casefold() in _ONGOING and (word == "to" or word.endswith("ing")):
        return False
    return word.endswith("ly") or word in _TAG_NEXT


def tag_subject(clause):
    """``(subject, after_verb)`` of a speech tag clause, or None when it is not a plain tag.

    The subject is the short noun phrase before the speech verb ("the twins",
    "one of the others", "Mara and Lena") or after it in an inverted tag
    ("said the twins"). A clause whose verb follows other actions ("Kal Torak
    arose and declared") or a long description is no plain tag and gives None.
    """
    text = _LEAD.sub("", clause.strip()).strip(" ,;:—–-\"“”")
    arriving = _ARRIVING.match(text)
    verb = arriving or _VERB.search(text)
    if verb is None:
        return None
    inverted = arriving or _INVERTED.match(text)
    if inverted:
        head = re.split(r"[,.;!?]|\b(?:in|as|with|to|from|and then)\b", text[inverted.end():], maxsplit=1)[0]
        after = text[inverted.end() + len(head):]
    else:
        head, after = text[:verb.start()], text[verb.end():]
        if (_MEMBER_START.match(head) or _PLURAL_START.match(head)) and "," in head:
            # "the others, still kneeling, chanted": the verb is theirs. "The others shake their heads, so he
            # continues": a new clause with its own subject comes between, and the verb is its subject's.
            if _NEW_SUBJECT.search(head.split(",", 1)[1]):
                return None
            head = head.split(",")[0]
        if "," in head:
            return None
    if not inverted and not _tag_ending(text[verb.start():verb.end()], after):
        return None  # "They began pulling him": the verb is an action here, not a speech tag
    head = " ".join(head.split()).strip(" ,")
    words = _WORD.findall(head)
    if not words or len(words) > MAX_SUBJECT_WORDS:
        return None
    if " and " in f" {head} " and not _NAME_PAIR.match(head):
        return None  # "looked at him and laughed": actions, not two speakers
    return head, after


def subject_kind(clause):
    """``plural``, ``member`` (one unnamed member), ``singular``, or None (not a tag / unknown)."""
    found = tag_subject(clause)
    if found is None:
        return None
    head, after = found
    if _MEMBER_START.match(head):
        return "member"
    words = [word.casefold() for word in _WORD.findall(head)]
    if _amount_of_many(head):
        return "plural"
    if not _PLURAL_START.match(head):
        # "the Father of the Gods", "the man with white eyes": the head noun comes first.
        words = [word.casefold() for word in _WORD.findall(
            re.split(r"\b(?:of|with|from|in|on|at|who|that)\b", head, flags=re.IGNORECASE)[0])]
    # "the guards", "a crowd", and a lowercase plural with no article ("mouth-less voices chanted"); a
    # capitalized name ("Weylin Fellas") is never several people by its spelling.
    bare = words and head[:1].islower() and words[0] not in _ARTICLES and _plural_noun(words[-1])
    if (_PLURAL_START.match(head) or _NAME_PAIR.match(head) or _AFTER_VERB_JOINT.match(after) or bare
            or (words and words[0] in _ARTICLES and (words[-1] in COLLECTIVE_NOUNS or _plural_noun(words[-1])))):
        return "plural"
    if _ARRIVING.match(_LEAD.sub("", clause.strip()).strip(" ,;:—–-\"“”")):
        return None  # "came the reply": what arrives may be no speaker at all
    return "singular" if words else None


def _amount_of_many(head):
    """"a mass of voices", "a chorus of small voices", "a handful of the guards": an amount of several."""
    parts = re.split(r"\bof\b", head, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return False
    before = [word.casefold() for word in _WORD.findall(parts[0])]
    after = [word.casefold() for word in _WORD.findall(parts[1])]
    return (len(before) >= 2 and before[0] in _ARTICLES and before[-1] in QUANTITY_NOUNS
            and bool(after) and (after[-1] in COLLECTIVE_NOUNS or _plural_noun(after[-1])))


def _plural_noun(word):
    return (len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "'s", "’s"))
            and word not in {"boss", "princess", "witness", "mistress", "actress"})


def _names(character):
    return names_of(character)


def _content(words):
    return [word for word in words if word not in _ARTICLES]


def several_speak(document, segment):
    """The narration beside ``segment`` (its tag or beat) says several people speak it ("they answered as one")."""
    text = next((block["text"] for block in document["source"]["blocks"] if block["id"] == segment["block_id"]), None)
    rows = sorted((row for row in document["segments"] if row["block_id"] == segment["block_id"]),
                  key=lambda row: row["start"])
    target = next((row for row in rows if row["id"] == segment["id"]), None)
    if text is None or target is None or target.get("kind") not in SPOKEN:
        return False
    return any(subject_kind(clause) == "plural" for clause, _ in _clauses(text, rows).get(id(target), []))


def group_warnings(document):
    """``[{segment_id, block_id, kind, clause, reason}]`` for lines whose tag contradicts their speaker."""
    cast = document["cast"]
    characters = {character["id"]: character for character in cast["characters"]}
    roles = {role["id"]: role for role in cast["roles"]}
    name_words = {cid: [set(_content([word.casefold() for word in _WORD.findall(name)])) for name in _names(row)]
                  for cid, row in characters.items()}
    by_block = {}
    for row in document["segments"]:
        by_block.setdefault(row["block_id"], []).append(row)
    texts = {block["id"]: block["text"] for block in document["source"]["blocks"]}
    found = []
    for block_id, rows in by_block.items():
        spoken = [row for row in rows if row.get("kind") in SPOKEN]
        if not spoken:
            continue
        clauses = _clauses(texts[block_id], rows)
        for row in spoken:
            if row.get("simultaneous_speakers") or not row.get("role_id"):
                continue
            character = characters.get(roles.get(row["role_id"], {}).get("character_id"))
            if character is None:
                continue
            for clause, _ in clauses.get(id(row), []):
                kind = subject_kind(clause)
                if kind is None:
                    continue
                head = tag_subject(clause)[0]
                head_words = set(_content([word.casefold() for word in _WORD.findall(head)]))
                group = isinstance(character.get("group"), dict)
                warning = None
                if kind == "plural" and not group:
                    warning = ("plural_tag", f"The tag says several people speak, but the line went to "
                                             f"{character['name']} alone.")
                elif kind == "singular" and group and head_words:
                    own = set().union(*name_words[character["id"]]) if name_words[character["id"]] else set()
                    members = set((character["group"] or {}).get("members", []))
                    other = next((characters[cid]["name"] for cid, names in name_words.items()
                                  if cid != character["id"] and cid not in members
                                  and any(name_set and head_words <= name_set for name_set in names)
                                  and not head_words <= own), None)
                    if other is not None:
                        warning = ("singular_tag", f"The tag names {other}, but the line went to the group "
                                                   f"{character['name']}.")
                elif kind == "member" and not group and _BARE_MEMBER.match(head):
                    # Only a personal name (every word capitalized) is an individual the text did not name here.
                    personal = all(word[:1].isupper() for word in _WORD.findall(character.get("name", "")))
                    if personal and character.get("name"):
                        warning = ("invented_member", f"The tag says only “{head}”, but the line went to "
                                                      f"{character['name']} by name.")
                if warning is not None:
                    found.append({"segment_id": row["id"], "block_id": block_id, "kind": warning[0],
                                  "clause": clause[:160], "reason": warning[1]})
                    break
    return found
