"""A changed voice a person's notes ask for, given to the lines it fits: rerunning ``analyze BOOK``.

The narrator read marks a voice change where the text shows one (``narrator_ledger`` ``change``/``end``:
an age change, or a condition such as an injury or a disguise kept up for a stretch). A book read before a
person wrote "when Isabeau is pretending to be a boy she should use a derived voice pitched lower" is never
read again, so its notes reach the saved book here.

``review_voice_changes`` runs when notes on how characters sound (topic ``voices``) are in effect. One
request (``rerun_review_prompts.VOICE_CHANGE_NOMINATE``) names each changed state the notes ask for: the
character, its kind (``condition`` or ``age``), how it sounds, when it is used, and a changed voice the series
already has for it (this book's or an earlier book's, taken in unchanged). Then the character's lines are read
in windows (``narration_spans.windows``, in parallel), each window with the text just before it, and every
line is answered "c" (in the changed voice, with an exact quote showing the state), "n" (own voice) or "?"
(left as it is) (``VOICE_CHANGE_CHECK``). "c" lines move to a dialogue role on a voice ``derived_from`` the
character's own (cloned by the renderer with the instruction); "n" lines on that role move back. Only the
character's own lines on its own voice or that changed voice are asked; joint lines are left as they are.

``provenance.voice_change_checks`` records each state with the notes digest and the lines it answered (by
text hash), so a rerun with the same notes asks only about lines that are new or changed; new notes ask
again. Publication is scope ``voice-changes`` (``validate_voice_changes``).
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import sys
from pathlib import Path

from .digests import text_digest

KINDS = ("condition", "age")
MAX_INSTRUCTION = 120
MAX_WHEN = 160
MAX_EVIDENCE = 4
WORKERS = 5


_digest = text_digest   # stored in provenance.voice_change_checks: values must not change


def _short(value, limit):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def changed_options(document, registry):
    """``[{"id", "character", "voice", "where"}]``: changed voices of the cast's characters, this book's first.

    ``voice`` is the record; an earlier book's (``where`` its title) is carried in unchanged when chosen.
    """
    from .known_speakers import earlier_books
    own = {row["voice_id"]: row for row in document["cast"]["characters"]}
    found, seen = [], set()
    present = {voice["id"] for voice in document["cast"]["voices"]}
    books = [(None, document["cast"]["voices"])] + [
        (book["book"].get("title") or book["source_fingerprint"][:12], book["cast"]["voices"])
        for book in reversed(earlier_books(registry, document))]
    for where, voices in books:
        for voice in voices:
            derived = voice.get("derived_from")
            if (not isinstance(derived, dict) or derived.get("kind") not in KINDS or voice["id"] in seen
                    or derived.get("voice_id") not in own or (where is not None and voice["id"] in present)):
                continue
            seen.add(voice["id"])
            found.append({"id": f"w{len(found) + 1}", "character": own[derived["voice_id"]], "voice": voice,
                          "where": where})
    return found


def nominate(document, registry, notes, run):
    """``[{"character", "kind", "instruction", "when", "option"}]``: the changed states ``notes`` ask for."""
    from .narration_spans import cast_lines
    from .narrator_read import _unwrap
    from .rerun_review_prompts import VOICE_CHANGE_NOMINATE, VOICE_CHANGE_VERSION
    lines, ids = cast_lines(document)
    characters = {row["id"]: row for row in document["cast"]["characters"]}
    short = {value: key for key, value in ids.items()}
    options = changed_options(document, registry)
    by_option = {option["id"]: option for option in options}
    payload = {"mode": "voice_change_nominate", "v": VOICE_CHANGE_VERSION, "notes": notes, "cast": lines,
               "changed_voices": ["|".join([option["id"], short[option["character"]["id"]],
                                            option["voice"]["derived_from"]["kind"],
                                            _short(option["voice"]["derived_from"].get("instruction", ""), 240),
                                            option["where"] or "this book"]) for option in options]}

    def validate(response):
        rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
        if not isinstance(rows, list):
            raise ValueError('response must be {"r":[[cast_id,kind,instruction,when,voice]]}')
        result = []
        for row in rows:
            if not (isinstance(row, list) and len(row) >= 4 and row[0] in ids and row[1] in KINDS
                    and _short(row[2], MAX_INSTRUCTION) and _short(row[3], MAX_WHEN)):
                raise ValueError('each row must be [cast_id,kind,instruction,when,voice] with a cast id, kind '
                                 '"condition" or "age", and an instruction and when')
            character = characters[ids[row[0]]]
            option = by_option.get(row[4]) if len(row) > 4 and isinstance(row[4], str) else None
            if option is not None and option["character"]["id"] != character["id"]:
                option = None
            if any(item["character"]["id"] == character["id"] and item["when"].casefold()
                   == _short(row[3], MAX_WHEN).casefold() for item in result):
                continue
            result.append({"character": character, "kind": row[1], "instruction": _short(row[2], MAX_INSTRUCTION),
                           "when": _short(row[3], MAX_WHEN), "option": option})
        return result
    return run(VOICE_CHANGE_NOMINATE, payload, validate)


def _main_role(document, character):
    return next((role for role in document["cast"]["roles"] if role["kind"] == "dialogue"
                 and role.get("character_id") == character["id"] and role["voice_id"] == character["voice_id"]), None)


def _line_hash(document, segment):
    block = next(block for block in document["source"]["blocks"] if block["id"] == segment["block_id"])
    return _digest(f"{segment['start']}:{segment['end']}:{block['text']}")


def character_lines(document, character, state_voice):
    """The character's own lines on its own voice or ``state_voice``, in book order: ``[(qid, segment)]``."""
    from .character_merge import character_segments
    voices = {role["id"]: role["voice_id"] for role in document["cast"]["roles"]}
    wanted = {character["voice_id"], state_voice}
    lines = [segment for segment in character_segments(document, character["id"], simultaneous=False,
                                                       role_kinds={"dialogue"})
             if voices[segment["role_id"]] in wanted]
    return [(f"q{number}", segment) for number, segment in enumerate(lines, 1)]


def _mark(block, lines):
    text = block["text"]
    for qid, segment in sorted(lines, key=lambda item: item[1]["start"], reverse=True):
        text = (text[:segment["start"]] + f"⟦{qid}⟧" + text[segment["start"]:segment["end"]] + f"⟦/{qid}⟧"
                + text[segment["end"]:])
    return text


def check_lines(document, state, lines, run, *, notes, workers=1):
    """``{segment_id: ("c", evidence) | ("n", None)}`` for ``lines`` (``[(qid, segment)]``); "?" lines left out."""
    from .narration_spans import windows
    from .source_context import before_blocks
    from .quote_evidence import MAX_QUOTE, verify_quote
    from .narrator_read import _item_row, _numbers, _parallel, _unwrap
    from .rerun_review_prompts import VOICE_CHANGE_CHECK, VOICE_CHANGE_VERSION
    if not lines:
        return {}
    blocks = document["source"]["blocks"]
    numbers = _numbers(document["source"])
    position = {block["id"]: index for index, block in enumerate(blocks)}
    by_block = {}
    for qid, segment in lines:
        by_block.setdefault(segment["block_id"], []).append((qid, segment))
    first = min(position[block_id] for block_id in by_block)
    last = max(position[block_id] for block_id in by_block) + 1
    jobs = [window for window in windows(blocks, first, last)
            if any(blocks[index]["id"] in by_block for index in range(*window))]
    character = state["character"]
    label = "|".join([character["name"], ";".join(character.get("aliases", []))])

    def ask(window):
        start, end = window
        shown = blocks[start:end]
        before = before_blocks(blocks, start)
        marked = {qid: segment for block in shown for qid, segment in by_block.get(block["id"], [])}
        # A quote may come from the paragraphs shown, the text before included.
        quoted = {numbers[block["id"]]: block for block in [*shown, *before]}
        payload = {"mode": "voice_change_check", "v": VOICE_CHANGE_VERSION, "notes": notes, "character": label,
                   "state": f"{state['when']} ({state['instruction']})",
                   "before": "\n".join(block["text"] for block in before),
                   "text": "\n".join(f"{numbers[block['id']]}|{_mark(block, by_block.get(block['id'], []))}"
                                     for block in shown)}

        def validate(response):
            rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"r":[[qid,"c",N,quote],[qid,"n"],[qid,"?"]]}')
            result = {}
            for row in rows:
                row = _item_row(row, "q")   # 72 or "72" names q72
                if not (isinstance(row, list) and len(row) >= 2 and isinstance(row[0], str)):
                    raise ValueError('each row must be [qid,"c",N,quote], [qid,"n"] or [qid,"?"]')
                qid = row[0].strip().strip("⟦⟧/")
                if qid not in marked:
                    raise ValueError(f"{qid[:20]!r} is not a marked line in text")
                if row[1] == "c":
                    found = verify_quote(row[3], quoted, prefer=row[2], limit=MAX_QUOTE) if len(row) >= 4 else None
                    evidence = {"block_id": found["block_id"], "quote": found["quote"]} if found else None
                    # A changed voice needs the text showing it: without a quote found there the line stays.
                    result[qid] = ("c", evidence) if evidence is not None else ("?", None)
                elif row[1] in {"n", "?"}:
                    result[qid] = (row[1], None)
                else:
                    raise ValueError(f'{qid}: answer "c", "n" or "?"')
            missing = [qid for qid in marked if qid not in result]
            if missing:
                raise ValueError("missing answers for lines: " + ", ".join(missing[:30]))
            return {marked[qid]["id"]: answer for qid, answer in result.items() if answer[0] != "?"}
        return run(VOICE_CHANGE_CHECK, payload, validate)
    answers = {}
    for result in _parallel(ask, jobs, workers):
        answers.update(result)
    return answers


def _new_voice(document, character, state, evidence):
    base = next(voice for voice in document["cast"]["voices"] if voice["id"] == character["voice_id"])
    key = _digest(f"{character['id']}|{state['kind']}|{state['when'].casefold()}")[:10]
    voice = {"id": f"{base['id']}_{state['kind']}_{key}",
             "description": f"{base['description']} Changed ({state['kind']}): {state['instruction']}.",
             "traits": [{"name": trait["name"], "value": trait["value"], "basis": "casting", "evidence": []}
                        for trait in base.get("traits", [])],
             "derived_from": {"voice_id": base["id"], "kind": state["kind"], "instruction": state["instruction"],
                              "evidence": evidence[:MAX_EVIDENCE], "through_end": False}}
    if "speechTraits" in base:
        voice["speechTraits"] = deepcopy(base["speechTraits"])
    from .voice_origins import make
    voice["origin"] = make("changed_voice", evidence[:1], f"{character['name']}'s voice {state['when']}, "
                                                          "as a listener's notes ask.")
    return voice


def apply_states(document, registry, results):
    """``document`` with each state's answered lines moved.

    ``results`` = ``[(state, answers, voice_id, record, notes digest, asked lines)]``; ``voice_id`` is the state's
    voice ("" before it has one), ``record`` its earlier ``voice_change_checks`` entry or None. Returns
    (candidate, report rows).
    """
    from .series import carried_voice
    result = deepcopy(document)
    cast = result["cast"]
    segments = {segment["id"]: segment for segment in result["segments"]}
    checks = [row for row in result["provenance"].get("voice_change_checks", []) if isinstance(row, dict)]
    report = []
    for state, answers, voice_id, record, digest, lines in results:
        character = state["character"]
        main = _main_role(result, character)
        voices = {voice["id"]: voice for voice in cast["voices"]}
        changed = [segment_id for segment_id, (answer, _) in answers.items() if answer == "c"]
        evidence = []
        for segment_id, (answer, quote) in answers.items():
            if answer == "c" and quote not in evidence:
                evidence.append(quote)
        if voice_id not in voices:
            if not changed:
                voice = None
            elif state["option"] is not None and state["option"]["where"] is not None:
                voice = carried_voice(registry, result["source"], voice_id)
            else:
                voice = _new_voice(result, character, state, evidence)
                voice_id = voice["id"]
            if voice is not None:
                cast["voices"].append(voice)
                voices[voice_id] = voice
        role = next((role for role in cast["roles"] if role["kind"] == "dialogue"
                     and role.get("character_id") == character["id"] and role["voice_id"] == voice_id), None)
        if role is None and changed and voice_id in voices:
            role = {"id": f"role_{character['id']}_changed_{_digest(voice_id)[:10]}", "kind": "dialogue",
                    "character_id": character["id"], "voice_id": voice_id,
                    "description": f"{main['description']} {state['when']}"[:400]}
            cast["roles"].append(role)
        moved = back = 0
        from .person_choices import speaker_chosen
        for segment_id, (answer, _) in answers.items():
            segment = segments[segment_id]
            if speaker_chosen(segment):
                continue  # a person put this line on its voice; the check never moves it
            if answer == "c" and role is not None and segment["role_id"] != role["id"]:
                segment.update(role_id=role["id"], voice_id=role["voice_id"])
                moved += 1
            elif answer == "n" and role is not None and segment["role_id"] == role["id"]:
                segment.update(role_id=main["id"], voice_id=main["voice_id"])
                back += 1
        checked = {} if record is None or record.get("notes") != digest else dict(record.get("checked", {}))
        checked.update({segment["id"]: _line_hash(result, segment) for _, segment in lines})
        entry = {"character_id": character["id"], "voice_id": voice_id, "kind": state["kind"],
                 "instruction": state["instruction"], "when": state["when"], "notes": digest,
                 "checked": dict(sorted(checked.items()))}
        checks = [row for row in checks if row is not record] + [entry]
        report.append({"name": character["name"], "when": state["when"], "moved": moved, "back": back,
                       "lines": sum(1 for answer, _ in answers.values() if answer == "c"),
                       "quote": evidence[0]["quote"] if evidence else ""})
    result["provenance"]["voice_change_checks"] = checks
    return result, report


def validate_voice_changes(document, candidate, registry):
    """Refuse a ``voice-changes`` revision that does more than move a character's lines between its own voice and
    voices changed from it. Returns the voice IDs it adds."""
    from .analysis_revision import appended_cast
    if candidate["source"] != document["source"]:
        raise ValueError("Voice changes may not change the source")
    rest = {key: value for key, value in candidate["provenance"].items() if key != "voice_change_checks"}
    if rest != {key: value for key, value in document["provenance"].items() if key != "voice_change_checks"}:
        raise ValueError("Voice changes may change only provenance.voice_change_checks")
    added = appended_cast(document["cast"], candidate["cast"])
    if added is None or len(candidate["cast"]["characters"]) != len(document["cast"]["characters"]):
        raise ValueError("Voice changes may only add voices and roles after the saved ones")
    own = {row["voice_id"] for row in candidate["cast"]["characters"]}
    for voice in candidate["cast"]["voices"][len(document["cast"]["voices"]):]:
        derived = voice.get("derived_from")
        if not isinstance(derived, dict) or derived.get("voice_id") not in own or derived.get("kind") not in KINDS:
            raise ValueError(f"Voice {voice['id']} must be changed from a character's own voice")
    roles = {role["id"]: role for role in candidate["cast"]["roles"]}
    if [row["id"] for row in candidate["segments"]] != [row["id"] for row in document["segments"]]:
        raise ValueError("Voice changes may not add, remove or reorder lines")
    for row, old in zip(candidate["segments"], document["segments"]):
        if row == old:
            continue
        loose = {key: value for key, value in row.items() if key not in {"role_id", "voice_id"}}
        if loose != {key: value for key, value in old.items() if key not in {"role_id", "voice_id"}}:
            raise ValueError(f"Voice changes may only change the voice of line {row['id']}")
        before, after = roles.get(old.get("role_id")), roles.get(row.get("role_id"))
        if before is None or after is None or before.get("character_id") != after.get("character_id") \
                or after["voice_id"] != row["voice_id"]:
            raise ValueError(f"Voice changes may only move line {row['id']} between its character's own voices")
    if candidate["issues"] != document["issues"]:
        raise ValueError("Voice changes may not change issues")
    return added


def review_voice_changes(directory, config, client_factory, progress, *, notes=None, recheck_cache=None):
    """``analyze BOOK``: give the lines a person's notes describe the changed voice they ask for; True when saved."""
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import publish, read_for_revision
    from .pipeline import CachedRequests
    notes = (notes or "").strip()
    if not notes:
        return False
    directory = Path(directory).resolve()
    document, registry, receipt = read_for_revision(directory)
    if not config["provider"]["model"]:
        print("Voice changes: set provider.model to give the lines your notes describe their changed voice.")
        return False
    settings = config["analysis"]
    client = client_factory(config["provider"])
    requests = CachedRequests(client, recheck_cache or analysis_cache_directory(directory, settings["cache_dir"]),
                              repair_attempts=settings["repair_attempts"],
                              max_request_chars=settings["max_request_chars"], progress=progress)
    states = nominate(document, registry, notes, requests.run)
    if not states:
        return False
    digest = _digest(notes)
    records = [row for row in document["provenance"].get("voice_change_checks", []) if isinstance(row, dict)]
    workers = min(WORKERS, settings["attribution_workers"])
    results = []
    for state in states:
        character = state["character"]
        record = next((row for row in records if row.get("character_id") == character["id"]
                       and row.get("when", "").casefold() == state["when"].casefold()), None)
        if state["option"] is not None:
            voice_id = state["option"]["voice"]["id"]
        elif record is not None:
            voice_id = record["voice_id"]
        else:
            voice_id = None
        lines = character_lines(document, character, voice_id)
        # A recheck (its own request cache) asks about every line again.
        checked = (record.get("checked", {}) if record is not None and record.get("notes") == digest
                   and recheck_cache is None else {})
        due = [(qid, segment) for qid, segment in lines if checked.get(segment["id"]) != _line_hash(document, segment)]
        if not due:
            continue
        print(f"Voice changes: checking {len(due)} of {character['name']}'s line(s) for the changed voice your "
              f"notes describe ({state['when']}), with {client.model} at {client.base_url}; their chapters will "
              "be sent to this endpoint.", file=sys.stderr)
        answers = check_lines(document, state, due, requests.run, notes=notes, workers=workers)
        results.append((state, answers, voice_id or "", record, digest, due))
    if not results:
        return False
    candidate, report = apply_states(document, registry, results)
    if candidate == document:
        return False
    publish({directory: candidate}, "voice-changes", receipt, progress=print, label="voice changes")
    for row in report:
        line = (f"Voice changes: {row['lines']} of {row['name']}'s line(s) use the changed voice {row['when']}"
                + (f" (“{row['quote']}”)" if row["quote"] else ""))
        if row["back"]:
            line += f"; {row['back']} line(s) went back to the character's own voice"
        print(line + ".")
    return True
