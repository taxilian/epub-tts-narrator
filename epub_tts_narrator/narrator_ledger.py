"""Running character ledger carried through the narrator read.

The ledger is the compact state a human narrator keeps while reading: who
appears, their names, short notes, how they sound (exact quotes), narration
mode, and open identity questions. It is rendered as short text lines for the
prompt and updated from terse model deltas. Unsupported optional claims (bad
quotes, unknown IDs) are dropped and counted rather than repaired, so a small
model mistake never triggers another request. An inexact quote keeps only its
longest verbatim piece (`exact_quote`).
"""

from copy import deepcopy
import re

from .contracts import VOICE_CHANGE_KINDS as IDENTITY_CHANGES, VOICE_EFFECT_PRESETS as EFFECT_PRESETS
from .names import beyond_names
from .quote_evidence import MAX_QUOTE, exact_quote, paragraph_number  # noqa: F401  (exact_quote: imported from here by callers)

# Lasting changes to a character's own voice (a derived voice) and equipment
# effects heard over the unchanged voice (an audio preset).
# A change must be backed by a quote that is actually about it: a condition by
# the voice or speech, an age change by the voice or an age/time statement, and
# an equipment effect by a word for that kind of equipment.
_VOICE_WORDS = re.compile(r"\b(?:voice|vocal|tone|speak|spoke|speech|sound|rasp|hoarse|husk|deep|pitch|squeak|throat"
                          r"|lisp|stutter|stammer|growl|croak|accent|timbre|baritone|tenor|soprano|alto)\w*", re.I)
_AGE_WORDS = re.compile(r"\b(?:years?|months?|decades?|aged|older|younger|grown|grew|age|teen\w*|adult|childhood"
                        r"|birthday|puberty)\b", re.I)
_EFFECT_WORDS = {
    "helmet": r"helmet|visor|mask|faceplate|suit|armou?r",
    "radio": r"radio|comm|comms|intercom|transmi\w*|earpiece|headset|channel|walkie|static",
    "vocoder": r"vocoder|modulat\w*|synthesi\w*|mechanical|robotic|metallic|filtered|distorted",
    "pa": r"speakers?|loudspeaker|public address|tannoy|PA|intercom|announce\w*|broadcast\w*",
    "phone": r"phone|call\w*|line|receiver|handset|dial\w*|rang",
    "underwater": r"water|underwater|submerged|bubbl\w*|drown\w*",
}


def change_supported(kind, quote):
    """Whether ``quote`` is about a ``kind`` change (see the vocabularies above)."""
    if kind == "condition":
        return bool(_VOICE_WORDS.search(quote))
    if kind == "age":
        return bool(_VOICE_WORDS.search(quote) or _AGE_WORDS.search(quote))
    pattern = _EFFECT_WORDS.get(kind)
    return bool(pattern and re.search(rf"\b(?:{pattern})\b", quote, re.I))


MAX_IDENTITY_CHANGES = 3
MAX_EFFECT_SPANS = 40
MAX_NOTE = 120
MAX_ALIASES = 10
SEXES = {"m", "f", "n", "?"}


def _clean(value, limit):
    if not isinstance(value, str):
        return ""
    return " ".join(value.replace("|", "/").split())[:limit]


_ARTICLES = frozenset({"the", "a", "an"})


_number = paragraph_number


def _unpack_new(row):
    """A "new" row as [name, aliases, sex, note, N], tolerating shapes models
    copy from the cast lines: a leading proposed id ([3, "Jon", ...]), a
    pipe-joined row ("Trag||m|quiet trainer", N), a sex code out of place, and
    a paragraph number given as text or in another position."""
    fields = list(row)
    if len(fields) > 1 and _number(fields[0]) is not None and isinstance(fields[1], str):
        fields = fields[1:]
    if isinstance(fields[0], str) and "|" in fields[0]:
        parts = fields[0].split("|")
        if len(parts) > 1 and _number(parts[0]) is not None:
            parts = parts[1:]
        fields = [*parts, *fields[1:]]
    number = _number(fields[4]) if len(fields) > 4 else None
    if number is None:
        number = next((value for value in map(_number, fields[1:]) if value is not None), None)
    texts = [value if isinstance(value, str) and _number(value) is None else "" for value in fields[1:4]]
    texts += [""] * (3 - len(texts))
    if isinstance(fields[0], str) and ";" in fields[0]:
        # Aliases written into the name ("cargo officer Malaine;Malaine").
        name, *aliases = [part.strip() for part in fields[0].split(";")]
        fields[0], texts[0] = name, ";".join([*aliases, texts[0]])
    if texts[1].strip().casefold() not in SEXES:
        code = next((index for index in (0, 2) if texts[index].strip().casefold() in SEXES - {"?"}), None)
        if code is not None:
            texts[1], texts[code] = texts[code], (texts[1] if code == 2 else "")
    return [fields[0], *texts, number]


def _name_tokens(name):
    return [word for word in re.findall(r"\w+", name.casefold()) if word not in _ARTICLES]


def alias_problem(alias, record, ledger):
    """Why ``alias`` cannot be ``record``'s alias, or None.

    An alias is a short name or title: not a sex code, a description or a
    sentence, and not another entry's name: containing it, being part of it, or
    containing its last name word or a one-word alias ("Lanzecki here" for
    someone other than Guild Master Lanzecki).
    """
    if not alias or alias.casefold() in SEXES or len(alias.split()) > 6 or re.search(r"[,;:.!?]", alias):
        return "alias_not_a_name"
    tokens = set(_name_tokens(alias))
    if not tokens:
        return "alias_not_a_name"
    own = set(_name_tokens(record["name"]))
    for other in ledger["characters"]:
        names = _name_tokens(other["name"])
        other_tokens = set(names)
        if other is record or not other_tokens or other_tokens == own:
            continue
        one_word_aliases = {tokens_[0] for tokens_ in map(_name_tokens, other["aliases"]) if len(tokens_) == 1}
        distinctive = ({names[-1]} | one_word_aliases) - own
        if other_tokens <= tokens or tokens <= other_tokens or tokens & distinctive:
            return "alias_names_other"
    return None


def recheck_aliases(ledger):
    """Drop aliases that, against the finished ledger, are not names or name
    another entry (an alias can arrive before the entry it names)."""
    ledger = deepcopy(ledger)
    for record in ledger["characters"]:
        kept = []
        for alias in record["aliases"]:
            problem = alias_problem(alias, record, ledger)
            if problem:
                _drop(ledger, problem)
            else:
                kept.append(alias)
        record["aliases"] = kept
    return ledger


def _norm(name):
    return " ".join(re.findall(r"\w+", name.casefold()))


def ledger_id(token):
    """Normalize a model-supplied character ID: 12, "12", "c12" and "s12" all mean "12"."""
    if type(token) is int and token > 0:
        return str(token)
    if isinstance(token, str):
        match = re.fullmatch(r"\s*[A-Za-z]?(\d+)\s*", token)
        if match:
            return str(int(match.group(1)))
    return None


MAX_KNOWN = 400


def known_text(record):
    """A person's notes about a character (``renderer/character_notes``) as one prompt phrase, or ""."""
    if not isinstance(record, dict) or not record:
        return ""
    parts = []
    if record.get("names"):
        parts.append("also called " + ", ".join(record["names"]))
    for key in ("gender", "origin"):
        if record.get(key):
            parts.append(f"{key} {record[key]}")
    if record.get("notes"):
        parts.append(record["notes"])
    return _clean("; ".join(parts), MAX_KNOWN)


def _sex_from(gender):
    words = set(re.findall(r"[a-z]+", (gender or "").lower()))
    female, male = bool(words & {"female", "woman", "f", "she"}), bool(words & {"male", "man", "m", "he"})
    return "f" if female and not male else "m" if male and not female else "?"


def new_ledger(prior_characters=(), notes=None):
    """Seed with prior-series characters (from series_context) as unseen entries.

    Every character ID is a plain number in one namespace (prior characters
    first), so a model that drops a prefix can never pick the wrong entry.
    ``notes`` are a person's notes about characters, by voice ID: they are
    shown with the character in every prompt (``known``), so a character
    returning under another name can be recognized, but never become its
    description.
    """
    notes = notes or {}
    ledger = {"characters": [], "narration": {"mode": None, "narrator": None},
              "questions": [], "merges": [], "next": len(prior_characters) + 1, "dropped": {}}
    for index, prior in enumerate(prior_characters, 1):
        record = notes.get(prior.get("voice_id")) or {}
        ledger["characters"].append({
            "id": str(index), "name": _clean(prior["name"], 80),
            "aliases": [_clean(alias, 80) for alias in prior.get("aliases", [])][:MAX_ALIASES],
            "sex": _sex_from(record.get("gender")), "note": _clean(prior.get("description", ""), MAX_NOTE),
            # The earlier book's description, kept for the series check when the
            # prep read rewrites the note from this book's text.
            "prior_note": _clean(prior.get("description", ""), MAX_NOTE), "first": None,
            # A changed voice the character still had when the earlier book ended.
            "carried_voice": prior.get("current_voice_id"),
            "voice": [], "series": prior["id"], "series_evidence": [], "seen": False, "merged": [], "changes": []})
        if known_text(record):
            ledger["characters"][-1]["known"] = known_text(record)
    for prior in prior_characters:
        base = next(row for row in ledger["characters"] if row["series"] == prior["id"])
        for changed in prior.get("changed_voices", []):
            ledger["characters"].append(changed_voice_entry(ledger, base, prior, changed,
                                                            notes.get(changed["voice_id"]) or {}))
            ledger["next"] += 1
    return ledger


def changed_voice_entry(ledger, base, prior, changed, record):
    """An earlier book's named changed voice of a character (``changed_voices``: an inner dragon called
    "Teeth", heard in its dragon-man voice) as an entry of its own, so the read gives the lines the book
    gives that name to it; ``voice_of`` says whose voice it is. A person's notes about the voice add the
    names they list."""
    names = [*changed.get("aliases", []), *(record.get("names") or [])]
    aliases = []
    for alias in names:
        alias = _clean(alias, 80)
        if alias and _norm(alias) != _norm(changed["name"]) and alias not in aliases and len(aliases) < MAX_ALIASES:
            aliases.append(alias)
    row = {"id": str(ledger["next"]), "name": _clean(changed["name"], 80), "aliases": aliases, "sex": base["sex"],
           "note": _clean(f"{base['name']}'s changed voice ({changed.get('kind')}: {changed.get('instruction')})",
                          MAX_NOTE),
           "first": None, "voice": [], "series": None, "series_evidence": [], "seen": True, "merged": [],
           "changes": [], "voice_of": {"row": base["id"], "character": prior["id"], "voice_id": changed["voice_id"]}}
    if known_text(record):
        row["known"] = known_text(record)
    return row


def merge_refused(source, target):
    """Whether merging entry ``source`` into ``target`` would lose a changed voice's entry (``voice_of``):
    one is never absorbed, and never takes in its own character, an earlier book's character or another."""
    link = target.get("voice_of")
    if source.get("voice_of"):
        return True
    return bool(link) and (source["series"] is not None or source["id"] == link["row"])


def character(ledger, identifier):
    identifier = ledger_id(identifier)
    return next((row for row in ledger["characters"] if row["id"] == identifier), None)


def render(ledger, *, include_unseen=True, include_questions=True):
    """Return (cast_text, prior_text) prompt lines."""
    def line(row):
        note = row["note"]
        changes = [f"{item['kind']} {item['id']}{' (' + item['instruction'] + ')' if item['instruction'] else ''} "
                   f"from {item['number']}{'' if item['end'] is None else ', ended'}" for item in row.get("changes", [])]
        if changes:
            note = f"{note}; voice changes: {', '.join(changes)}"
        if row.get("known"):
            note = f"{note}; a listener's notes: {row['known']}"
        return "|".join([row["id"], row["name"], ";".join(row["aliases"]), row["sex"], note])
    seen = [line(row) for row in ledger["characters"] if row["series"] is None or row["seen"]]
    prior = [line(row) for row in ledger["characters"] if row["series"] is not None and not row["seen"]]
    narration = ledger["narration"]
    if narration["mode"]:
        seen.insert(0, f"narration|{narration['mode']}|{narration['narrator'] or ''}")
    for question in ledger["questions"] if include_questions else []:
        if question["answer"] is None:
            seen.append(f"question|{question['id']}|{question['text']}")
    return "\n".join(seen), ("\n".join(prior) if include_unseen else "")


def _drop(ledger, kind):
    ledger["dropped"][kind] = ledger["dropped"].get(kind, 0) + 1


def _rows(value, kind, minimum, ledger):
    """Return well-formed rows; malformed optional entries are dropped, not repaired."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{kind} must be an array of arrays")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) < minimum:
            _drop(ledger, kind)
            continue
        rows.append(row)
    return rows


def _apply_change(ledger, row, resolve, quote_ok):
    record, evidence = resolve(row[0]), quote_ok(_number(row[1]), row[2])
    kind = row[3].strip().casefold() if isinstance(row[3], str) else ""
    instruction = _clean(row[4], MAX_NOTE) if len(row) > 4 else ""
    if record is None or evidence is None or kind not in (*IDENTITY_CHANGES, *EFFECT_PRESETS) or (
            kind in IDENTITY_CHANGES and not instruction):
        _drop(ledger, "change")
        return
    changes = record.setdefault("changes", [])
    # A condition that ended and returns (a disguise taken up again) names the earlier change, or repeats its
    # instruction (the same reply cannot know its ID): one voice.
    wanted = " ".join(instruction.casefold().split())
    again = next((item for item in changes if kind == "condition" and item["kind"] == kind and item["end"] is not None
                  and wanted in {item["id"], " ".join(item["instruction"].casefold().split())}), None)
    if again is None and not change_supported(kind, evidence["quote"]):
        _drop(ledger, "change_unsupported")
        return
    if again is not None:
        # Returns of one state are spans like an effect's; only distinct states are limited to a few.
        if sum(1 for item in changes if item.get("same_as")) >= MAX_EFFECT_SPANS:
            _drop(ledger, "change_limit")
            return
    else:
        limit = MAX_IDENTITY_CHANGES if kind in IDENTITY_CHANGES else MAX_EFFECT_SPANS
        if sum(1 for item in changes if not item.get("same_as")
               and (item["kind"] in IDENTITY_CHANGES) == (kind in IDENTITY_CHANGES)) >= limit:
            _drop(ledger, "change_limit")
            return
    if any(item["kind"] == kind and item["start"] == evidence["block_id"] for item in changes):
        return
    ledger["next_change"] = ledger.get("next_change", 1) + 1
    changes.append({"id": f"x{ledger['next_change'] - 1}",
                    "kind": kind, "instruction": (again["instruction"] if again is not None
                                                  else instruction if kind in IDENTITY_CHANGES else ""),
                    "start": evidence["block_id"], "number": _number(row[1]), "end": None,
                    "evidence": [evidence], "end_evidence": [],
                    **({"same_as": again.get("same_as") or again["id"]} if again is not None else {})})


def _apply_end(ledger, row, resolve, quote_ok):
    record, evidence = resolve(row[0]), quote_ok(_number(row[1]), row[2])
    kind = row[3].strip().casefold() if isinstance(row[3], str) else ""
    number = _number(row[1])
    # The most recent open change of that kind that started before this paragraph.
    open_changes = sorted((item for item in (record or {}).get("changes", [])
                           if item["kind"] == kind and item["end"] is None
                           and item["number"] is not None and number is not None and item["number"] < number),
                          key=lambda item: item["number"])
    if evidence is None or not open_changes:
        _drop(ledger, "end")
        return
    open_changes[-1]["end"], open_changes[-1]["end_evidence"] = evidence["block_id"], [evidence]


def apply_delta(ledger, delta, blocks, window_numbers):
    """Apply one prep-read response; return the updated copy.

    ``blocks`` maps block_id -> text; ``window_numbers`` maps the paragraph
    numbers shown in this window to block IDs. Raises ValueError only for
    structural problems the model must repair.
    """
    if not isinstance(delta, dict):
        raise ValueError("response must be an object")
    allowed = {"new", "seen", "alias", "note", "voice", "same", "nar", "ask", "done", "change", "end"}
    ledger = deepcopy(ledger)
    for key in set(delta) - allowed:
        # Unknown optional keys are ignored and counted, not repaired.
        _drop(ledger, "unknown_key")
    by_name = {}

    def quote_ok(number, quote):
        block_id = window_numbers.get(number) if type(number) is int else None
        quote = exact_quote(quote, blocks[block_id]) if block_id is not None else None
        return {"block_id": block_id, "quote": quote} if quote else None

    def resolve(token):
        row = character(ledger, token)
        if row is None and isinstance(token, str):
            row = by_name.get(_norm(token))
        return row

    new_rows = delta.get("new")
    if isinstance(new_rows, list) and new_rows and not any(isinstance(item, list) for item in new_rows):
        # One row flattened into the list itself.
        new_rows = [new_rows]
    for row in _rows(new_rows, "new", 1, ledger):
        row = _unpack_new(row)
        name = _clean(row[0], 80)
        if not name:
            _drop(ledger, "new")
            continue
        matches = [item for item in ledger["characters"]
                   if _norm(name) in {_norm(item["name"]), *map(_norm, item["aliases"])}]
        # Only a main-name match is the same entry. A match on another entry's alias
        # (which the model may have attached wrongly) creates the entry anyway; the
        # duplicate check decides.
        existing = next((item for item in matches if (item["series"] is None or item["seen"])
                         and _norm(item["name"]) == _norm(name)), None)
        if existing is None and any(item["series"] is None or item["seen"] for item in matches):
            _drop(ledger, "new_alias_overlap")
            matches = []
        if existing is not None:
            by_name[_norm(name)] = existing
            _drop(ledger, "new_duplicate")
            continue
        if len(matches) == 1:
            # The name matches exactly one prior-book character. A name never
            # establishes identity: mark it seen without evidence, so the
            # identity check (or human review) must confirm it.
            matches[0]["seen"] = True
            number = row[4] if len(row) > 4 else None
            if matches[0]["first"] is None and type(number) is int:
                matches[0]["first"] = window_numbers.get(number)
            by_name[_norm(name)] = matches[0]
            _drop(ledger, "new_matched_prior_name")
            continue
        aliases = [_clean(alias, 80) for alias in re.split(r"[;|]", row[1])]
        sex = row[2].strip().casefold() if row[2].strip().casefold() in SEXES else "?"
        number = row[4]
        record = {"id": str(ledger["next"]), "name": name, "aliases": [],
                  "sex": sex, "note": _clean(row[3], MAX_NOTE),
                  "first": window_numbers.get(number) if type(number) is int else None,
                  "voice": [], "series": None, "series_evidence": [], "seen": True, "merged": [], "changes": []}
        for alias in dict.fromkeys(aliases):
            if not alias or alias == name:
                continue
            problem = alias_problem(alias, record, ledger)
            if problem:
                _drop(ledger, problem)
            elif len(record["aliases"]) < MAX_ALIASES:
                record["aliases"].append(alias)
        ledger["next"] += 1
        ledger["characters"].append(record)
        by_name[_norm(name)] = record
    for row in _rows(delta.get("seen"), "seen", 1, ledger):
        record = resolve(row[0])
        if record is None or record["series"] is None:
            _drop(ledger, "seen")
            continue
        record["seen"] = True
        evidence = quote_ok(row[1], row[2]) if len(row) > 2 else None
        if evidence is not None and record["first"] is None:
            record["first"] = evidence["block_id"]
        if evidence is not None and evidence not in record["series_evidence"]:
            record["series_evidence"].append(evidence)
    for row in _rows(delta.get("alias"), "alias", 2, ledger):
        record, alias = resolve(row[0]), _clean(row[1], 80)
        if record is None or not alias:
            _drop(ledger, "alias")
            continue
        problem = alias_problem(alias, record, ledger) if alias != record["name"] else None
        if problem:
            _drop(ledger, problem)
            continue
        if alias != record["name"] and alias not in record["aliases"] and len(record["aliases"]) < MAX_ALIASES:
            record["aliases"].append(alias)
    for row in _rows(delta.get("note"), "note", 2, ledger):
        record = resolve(row[0])
        if record is None:
            _drop(ledger, "note")
            continue
        record["note"] = _clean(row[1], MAX_NOTE)
    for row in _rows(delta.get("voice"), "voice", 3, ledger):
        record, evidence = resolve(row[0]), quote_ok(row[1], row[2])
        if record is None or evidence is None:
            _drop(ledger, "voice")
            continue
        if evidence not in record["voice"] and len(record["voice"]) < 6:
            record["voice"].append(evidence)
    # Changes and ends in paragraph order, so a reply may end a condition and start it again.
    events = [(_number(row[1]), 0, "change", row) for row in _rows(delta.get("change"), "change", 4, ledger)]
    events += [(_number(row[1]), 1, "end", row) for row in _rows(delta.get("end"), "end", 4, ledger)]
    for _, _, event, row in sorted(events, key=lambda item: (item[0] if item[0] is not None else -1, item[1])):
        if event == "change":
            _apply_change(ledger, row, resolve, quote_ok)
        else:
            _apply_end(ledger, row, resolve, quote_ok)
    for row in _rows(delta.get("same"), "same", 4, ledger):
        source, target = resolve(row[0]), resolve(row[1])
        evidence = quote_ok(row[2], row[3])
        if (source is None or target is None or source is target or evidence is None
                or (source["series"] and target["series"] and source["series"] != target["series"])
                or merge_refused(source, target)):
            _drop(ledger, "same")
            continue
        merge(ledger, source["id"], target["id"], evidence)
    nar = delta.get("nar")
    if isinstance(nar, list) and nar and isinstance(nar[0], str):
        nar = [nar]   # one row, flattened (or a read saved before rows had a position)
    if nar is not None and not isinstance(nar, list):
        _drop(ledger, "nar")
        nar = None
    starts = sorted(window_numbers)
    for row in nar or []:
        if (not isinstance(row, list) or not row or not isinstance(row[0], str)
                or row[0] not in {"teller", "other", "narrator", "third", "first", "mixed"}):
            _drop(ledger, "nar")
            continue
        # "teller": a character reads the narration from here (an "I", a "we" group, a "you" guide);
        # "other": an "I" outside the story told (an author's note, a letter); "narrator": the book's
        # narrator (all third person), with the character a limited stretch follows. Kept as the
        # claims' "first"/"third".
        outside = row[0] == "other"
        row = [{"teller": "first", "other": "first", "narrator": "third"}.get(row[0], row[0]), *row[1:]]
        narrator = resolve(row[1]) if len(row) > 1 and row[0] == "first" else None
        follows = resolve(row[1]) if len(row) > 1 and row[0] == "third" and row[1] not in ("", None) else None
        # Each claim keeps where it starts (its paragraph, else the window's first) and what shows it,
        # so another "I" telling one chapter never becomes the whole book's (main_narrator).
        number = row[2] if len(row) > 2 and type(row[2]) is int and row[2] in window_numbers else (starts[0] if starts else None)
        evidence = []
        if narrator is not None and len(row) > 3 and isinstance(row[3], str) and row[3].strip():
            for later in (item for item in starts if number is None or item >= number):
                quote = exact_quote(row[3], blocks[window_numbers[later]])
                if quote:
                    evidence = [{"block_id": window_numbers[later], "quote": quote}]
                    break
        claims = ledger["narration"].get("claims", [])
        # A claim's fifth item: the character a third-person stretch follows, or an "I" outside the story.
        view = ({"outside": True} if outside and narrator is not None
                else {"follows": follows["id"]} if follows is not None else None)
        ledger["narration"] = {"mode": row[0], "narrator": narrator["id"] if narrator else None,
                               "claims": [*claims, [window_numbers.get(number), row[0],
                                                    narrator["id"] if narrator else None, evidence,
                                                    *([view] if view else [])]]}
    for row in _rows(delta.get("ask"), "ask", 2, ledger):
        block_id = window_numbers.get(row[0]) if type(row[0]) is int else None
        text = _clean(row[1], 160)
        if block_id is None or not text:
            _drop(ledger, "ask")
            continue
        ledger["questions"].append({"id": f"k{len(ledger['questions']) + 1}", "block_id": block_id,
                                    "text": text, "answer": None})
    for row in _rows(delta.get("done"), "done", 2, ledger):
        question = next((item for item in ledger["questions"] if item["id"] == row[0]), None)
        answer = resolve(row[1])
        if question is None or question["answer"] is not None:
            _drop(ledger, "done")
            continue
        question["answer"] = answer["id"] if answer else "-"
    return ledger


def merge(ledger, source_id, target_id, evidence):
    source, target = character(ledger, source_id), character(ledger, target_id)
    snapshot = deepcopy(source)
    for alias in [source["name"], *source["aliases"]]:
        if alias != target["name"] and alias not in target["aliases"]:
            target["aliases"].append(alias)
    target["aliases"] = target["aliases"][:MAX_ALIASES * 2]
    target["voice"].extend(item for item in source["voice"] if item not in target["voice"])
    target.setdefault("changes", []).extend(item for item in source.get("changes", []) if item not in target["changes"])
    if target["series"] is None and source["series"] is not None:
        target["series"], target["series_evidence"] = source["series"], source["series_evidence"]
    target["seen"] = target["seen"] or source["seen"]
    target["merged"].append(snapshot)
    ledger["characters"].remove(source)
    if ledger["narration"]["narrator"] == source_id:
        ledger["narration"]["narrator"] = target_id
    for claim in ledger["narration"].get("claims", []):
        if claim[2] == source_id:
            claim[2] = target_id
        if len(claim) > 4 and isinstance(claim[4], dict) and claim[4].get("follows") == source_id:
            claim[4]["follows"] = target_id
    ledger["merges"].append({"from": source_id, "into": target_id, "evidence": evidence, "status": "applied"})


def ruled_claims(ledger, blocks):
    """The read's narration claims with rule 1 of the narration rules applied, in place; the block IDs moved.

    A "first" claim whose stretch nowhere speaks as "I"/"we" or to "you" (``narration_spans.by_the_rules``)
    is third person: it becomes the book's narrator's, following that character, before anything
    (``main_narrator``, the later markup's idea of who "I" is) takes it as the teller.
    """
    from .narration_spans import by_the_rules
    same = lambda ledger_id: ledger_id
    owners, _ = narration_owners(ledger, blocks, same)
    views = narration_views(ledger, blocks, same)
    headings = {block["id"] for block in blocks if block["source"].get("tag") in {"h1", "h2", "h3", "h4", "h5", "h6"}}
    ruled, _, moved = by_the_rules(blocks, owners, views, headings)
    changed = []
    for claim in ledger["narration"].get("claims") or []:
        if claim[1] == "first" and claim[2] is not None and claim[0] in ruled and ruled[claim[0]] is None:
            follows = claim[2]
            claim[1], claim[2] = "third", None
            del claim[4:]
            claim.append({"follows": follows})
            changed.append(claim[0])
    if changed and ledger["narration"].get("mode") == "first" and not any(
            claim[1] == "first" for claim in ledger["narration"].get("claims") or []):
        ledger["narration"].update(mode="third", narrator=None)
    return changed


def main_narrator(ledger, blocks):
    """The character whose claims cover the most text (``blocks`` in book order), else the latest claim.

    A claim covers its window's start up to the next claim's; the model names the reader only
    when it is first known or changes. None when any narration (other than headings) is the
    book's narrator's (``narration_spans.main_teller``: the main narration is then a voice that
    belongs to no character).
    """
    claims = ledger["narration"].get("claims") or []
    place = {block["id"]: index for index, block in enumerate(blocks)}
    ordered = sorted((claim for claim in claims if claim[0] in place), key=lambda claim: place[claim[0]])
    headings = {"h1", "h2", "h3", "h4", "h5", "h6"}
    sizes = {}
    for index, (start, mode, narrator, *_) in enumerate(ordered):
        end = place[ordered[index + 1][0]] if index + 1 < len(ordered) else len(blocks)
        if mode == "first" and narrator is not None:
            teller = narrator
        elif mode == "third":
            teller = None   # the book's narrator
        else:
            continue   # a stretch whose reader is unknown counts for no one
        size = sum(len(block["text"]) for block in blocks[place[start]:end]
                   if block["source"].get("tag") not in headings and re.search(r"\w", block["text"]))
        if size:
            sizes[teller] = sizes.get(teller, 0) + size
    if None in sizes:
        return None
    if not sizes:
        return ledger["narration"]["narrator"]
    best = max(sizes.values())
    return next(claim[2] for claim in ordered if claim[1] == "first" and sizes.get(claim[2]) == best)


def narration_owners(ledger, blocks, character_id=lambda ledger_id: f"char_{ledger_id}"):
    """``(owners, evidence)``: the first-person teller of every paragraph from the read's claims, else None.

    ``character_id`` maps a ledger ID to the cast's character ID. Paragraphs before the first claim
    take the first claim's teller.
    """
    place = {block["id"]: index for index, block in enumerate(blocks)}
    claims = sorted((claim for claim in ledger["narration"].get("claims") or [] if claim[0] in place),
                    key=lambda claim: place[claim[0]])
    if not claims:
        return {}, {}
    starts = {claim[0]: claim for claim in claims}
    teller = lambda claim: character_id(claim[2]) if claim[1] == "first" and claim[2] is not None else None
    current, owners, evidence = teller(claims[0]), {}, {}
    for block in blocks:
        if block["id"] in starts:
            claim = starts[block["id"]]
            current = teller(claim)
            evidence[block["id"]] = list(claim[3]) if len(claim) > 3 else []
        owners[block["id"]] = current
    return owners, evidence


def narration_views(ledger, blocks, character_id=lambda ledger_id: f"char_{ledger_id}"):
    """``{block_id: view}`` from the read's claims, like ``narration_owners``: the character a third-person
    stretch follows (``character_id`` of its ledger ID), ``narration_spans.OUTSIDE`` for an "I" outside the
    story, else None."""
    from .narration_spans import OUTSIDE
    place = {block["id"]: index for index, block in enumerate(blocks)}
    claims = sorted((claim for claim in ledger["narration"].get("claims") or [] if claim[0] in place),
                    key=lambda claim: place[claim[0]])
    if not claims:
        return {}

    def view(claim):
        extra = claim[4] if len(claim) > 4 and isinstance(claim[4], dict) else {}
        if extra.get("outside") and claim[1] == "first":
            return OUTSIDE
        if extra.get("follows") is not None and claim[1] == "third":
            return character_id(extra["follows"])
        return None
    starts = {claim[0]: claim for claim in claims}
    current, views = view(claims[0]), {}
    for block in blocks:
        if block["id"] in starts:
            current = view(starts[block["id"]])
        views[block["id"]] = current
    return views


def undo_merge(ledger, source_id, target_id):
    """Split a rejected merge back into its two original entries."""
    ledger = deepcopy(ledger)
    target = character(ledger, target_id)
    snapshot = next(item for item in target["merged"] if item["id"] == source_id)
    target["merged"].remove(snapshot)
    removed = {snapshot["name"], *snapshot["aliases"]}
    target["aliases"] = [alias for alias in target["aliases"] if alias not in removed]
    target["voice"] = [item for item in target["voice"] if item not in snapshot["voice"]]
    target["changes"] = [item for item in target.get("changes", []) if item not in snapshot.get("changes", [])]
    if snapshot["series"] is not None and target["series"] == snapshot["series"]:
        target["series"], target["series_evidence"] = None, []
    ledger["characters"].append(snapshot)
    for row in ledger["merges"]:
        if row["from"] == source_id and row["into"] == target_id and row["status"] == "applied":
            row["status"] = "rejected"
    return ledger


def contextual_series_evidence(row):
    """Series evidence quotes containing words beyond the character's own names (``names.beyond_names``)."""
    return [item for item in row["series_evidence"] if beyond_names(item["quote"], [row["name"], *row["aliases"]])]


def name_index(ledger, *, include_unseen=False):
    """Normalized name/alias (and unique first or last word) -> character id; ambiguous keys omitted.

    A main name outranks other entries' aliases, so a wrongly attached alias never
    hides the character who actually bears that name.
    """
    primary, owners = {}, {}
    rows = [row for row in ledger["characters"]
            if not (row["series"] is not None and not row["seen"] and not include_unseen)]
    for row in rows:
        key = _norm(row["name"])
        if key:
            primary.setdefault(key, set()).add(row["id"])
    for row in rows:
        for name in [row["name"], *row["aliases"]]:
            key = _norm(name)
            if not key:
                continue
            owners.setdefault(key, set()).add(row["id"])
            words = key.split()
            if len(words) > 1:
                owners.setdefault("first:" + words[0], set()).add(row["id"])
                # Characters are often tagged by surname ("Francu said" for Captain Francu).
                owners.setdefault("last:" + words[-1], set()).add(row["id"])
    for key, ids in primary.items():
        owners[key] = ids
    return {key: next(iter(ids)) for key, ids in owners.items() if len(ids) == 1}


def tag_character(index, name):
    """Map an explicit tag name to one ledger id, if unambiguous."""
    key = _norm(name)
    return index.get(key) or index.get("first:" + key) or index.get("last:" + key)
