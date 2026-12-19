"""Rank a small speaker shortlist for a person's decision, never assign voices.

The text decides who is on the list and in what order, by the speaker rules
(``voice_rules.SPEAKER_RULES``): tags, the read's and reviewers' likely
speakers, the turns of the exchange, who is present. The optional JEV service
is only a backup: it orders choices the text supports equally, and never adds
or removes one. The scores only order suggestions; they are not calibrated
confidence values. Existing source-bound reviewers remain responsible for
automatic assignments.
"""

from __future__ import annotations

import math
import re

from .jev import JevError
from .jev_prompts import _questions
from .character_merge import segment_role_ids
from .names import names_in
from .narration_identity import author_narrator_name


_CONTEXT_RADIUS = 12
_CONTEXT_CHARS = 20000
_MAX_CANDIDATES = 32
_QUOTES = re.compile(r'"[^"\n]*"|“[^”]*”|«[^»]*»|‘[^’]*’')
_AUTHOR_SECTION = re.compile(
    r"\b(?:from\s+the\s+author|author(?:['’]s)?\s+(?:note|notes|afterword|foreword|acknowledg(?:e)?ments)|"
    r"afterword|acknowledg(?:e)?ments)\b", re.IGNORECASE)
_SPEECH_VERBS = r"(?:said|asked|replied|called|shouted|whispered|answered|murmured|cried|yelled)"


def _role_ids(segment):
    return segment_role_ids(segment) or [segment.get("role_id")]


def _overlaps(item, segment):
    return (isinstance(item, dict) and item.get("block_id") == segment["block_id"]
            and type(item.get("start")) is int and type(item.get("end")) is int
            and item["start"] < segment["end"] and item["end"] > segment["start"])


def _latest_votes(document, segment):
    cases = document.get("provenance", {}).get("speaker_completion", {}).get("cases", [])
    for case in reversed(cases):
        if isinstance(case, dict) and case.get("block_id") == segment["block_id"] and case.get("rounds"):
            last = case["rounds"][-1]
            return [vote for vote in last.get("votes", [])
                    if isinstance(vote, dict) and vote.get("status", "valid") == "valid"]
    return []


def _scene(document, segment):
    blocks = document["source"]["blocks"]
    position = next((i for i, block in enumerate(blocks) if block["id"] == segment["block_id"]), None)
    if position is None:
        return [], {}
    selected = []
    remaining = _CONTEXT_CHARS
    # Spend the bounded context budget nearest the requested passage first.
    for i in sorted(range(max(0, position - _CONTEXT_RADIUS), min(len(blocks), position + _CONTEXT_RADIUS + 1)),
                    key=lambda i: (abs(i - position), i)):
        block = blocks[i]
        if block["chapter_id"] != blocks[position]["chapter_id"] or remaining <= 0:
            continue
        limit = min(2400, remaining)
        start = max(0, segment["start"] - limit // 2) if i == position else 0
        text = block["text"][start:start + limit]
        selected.append((i, {"block_id": block["id"], "start": start, "text": text,
                             "truncated": start > 0 or start + len(text) < len(block["text"])}))
        remaining -= len(text)
    return [row for _, row in sorted(selected)], {blocks[i]["id"]: abs(i - position) for i, _ in selected}


def _names(character):
    values = [character.get("name", ""), *character.get("aliases", [])]
    # Single-letter aliases and ubiquitous pronouns make poor presence signals.
    return [value.strip() for value in values if isinstance(value, str) and len(value.strip()) > 1
            and value.strip().casefold() not in {"he", "she", "it", "you", "we", "they", "me", "him", "her"}]


def _mentioned(name, text):
    return names_in(text, [name])


def _chapter(document, segment):
    block = next((row for row in document["source"]["blocks"] if row["id"] == segment["block_id"]), {})
    return next((row for row in document["source"].get("chapters", []) if row["id"] == block.get("chapter_id")), {})


def _author_section(document, segment, distances):
    # Only source structure identifies an author section. A fictional speaker
    # quoting or discussing an afterword cannot turn the scene into one.
    if _AUTHOR_SECTION.search(_chapter(document, segment).get("title", "")):
        return True
    blocks = document["source"]["blocks"]
    position = next((i for i, block in enumerate(blocks) if block["id"] == segment["block_id"]), -1)
    for block in reversed(blocks[:position + 1]):
        if block["id"] in distances and block.get("source", {}).get("tag") in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            return bool(_AUTHOR_SECTION.search(block["text"]))
    return False

def _turn(document, segment, distances, roles):
    """``(last, other)``: the speaker of the spoken line just before ``segment`` in an earlier paragraph, and
    the other speaker of a two-person exchange it belongs to (None when three or more speak in it, or none).

    By the speaker rules untagged lines between two people alternate: the line is ``other``'s turn, and
    ``last`` has just spoken. Lines in the target's own paragraph are its own speaker's habit, not a turn.
    """
    positions = {block["id"]: index for index, block in enumerate(document["source"]["blocks"])}
    here = positions.get(segment["block_id"])
    spoken = sorted((item for item in document["segments"]
                     if item["block_id"] in distances and item.get("kind") == "dialogue"
                     and not item.get("simultaneous_speakers") and item.get("role_id") in roles
                     and roles[item["role_id"]]["kind"] == "dialogue"
                     and (positions[item["block_id"]], item["start"]) < (here, segment["start"])),
                    key=lambda item: (positions[item["block_id"]], item["start"]))
    if not spoken or spoken[-1]["block_id"] == segment["block_id"]:
        return None, None
    last = spoken[-1]["role_id"]
    exchange = []
    for item in reversed(spoken[-6:]):
        if item["role_id"] not in exchange:
            exchange.append(item["role_id"])
    if len(exchange) != 2:
        return last, None
    return last, exchange[1]


def _local_candidates(document, segment, scene, distances):
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    characters = {character["id"]: character for character in document["cast"]["characters"]}
    signals = {}

    def signal(role_id, category, strength):
        if isinstance(role_id, str) and role_id in roles:
            row = signals.setdefault(role_id, {})
            row[category] = max(strength, row.get(category, 0))

    for role_id in segment.get("attribution", {}).get("candidates", []):
        signal(role_id, "earlier", 4)
    reviewer_names = set()
    for index, vote in enumerate(_latest_votes(document, segment)):
        reviewer = vote.get("reviewer_id", f"reviewer_{index}")
        if not isinstance(reviewer, str) or reviewer in reviewer_names:
            continue
        reviewer_names.add(reviewer)
        for proposed in vote.get("proposed_segments", []):
            if not _overlaps(proposed, segment):
                continue
            for role_id in _role_ids(proposed):
                signal(role_id, "vote:" + reviewer, 4)
            for role_id in proposed.get("attribution", {}).get("candidates", []):
                signal(role_id, "vote:" + reviewer, 2)

    # Follow the turns: the one who just spoke is not more likely for being near; the other one of a
    # two-person exchange has the turn.
    just_spoke, turn = _turn(document, segment, distances, roles)
    if turn is not None:
        signal(turn, "turn", 3)
    nearby_narrators = {}
    for item in document["segments"]:
        if item["block_id"] not in distances or _overlaps(item, segment):
            continue
        for role_id in _role_ids(item):
            if role_id == just_spoke:
                continue
            if role_id in roles and roles[role_id]["kind"] == "dialogue":
                signal(role_id, "nearby", 2 / (1 + distances[item["block_id"]] / 3))
            elif (role_id in roles and roles[role_id]["kind"] == "narration"
                  and item.get("kind") in {"narration", "heading"}):
                nearby_narrators[role_id] = min(distances[item["block_id"]], nearby_narrators.get(role_id, _CONTEXT_RADIUS + 1))

    author_ids = {role_id for role_id, role in roles.items()
                  if author_narrator_name(role, document["source"]["book"]) is not None}
    author_section = _author_section(document, segment, distances)
    story_narrators = {role_id for role_id, role in roles.items()
                       if role["kind"] == "narration" and role_id not in author_ids}
    nearby_story_narrators = set(nearby_narrators) & story_narrators
    for role_id, role in roles.items():
        if role["kind"] != "narration":
            continue
        distance = nearby_narrators.get(role_id)
        if role_id in author_ids:
            if author_section:
                signal(role_id, "author_section", 5)
            # An already assigned author paragraph is useful even when the
            # unresolved paragraph's earlier guessed kind was dialogue.
            if distance is not None and distance <= 6:
                signal(role_id, "nearby_narrator", 4 / (1 + distance / 3))
        elif segment.get("kind") in {"narration", "heading", "thought"} and not (author_section and author_ids):
            if role_id in nearby_story_narrators:
                signal(role_id, "nearby_narrator", 4 / (1 + distance / 3))
            elif not nearby_story_narrators and (role_id == "narrator_main" or len(story_narrators) == 1):
                signal(role_id, "narrative", 4 if segment.get("kind") != "thought" else 2)

    # A quoted addressee's name is not evidence that they said the quotation.
    # Mentions outside quotations are weak scene-presence signals, not proof.
    prose = []
    for block in scene:
        text = block["text"]
        if block["block_id"] == segment["block_id"]:
            local_start, local_end = segment["start"] - block["start"], segment["end"] - block["start"]
            text = text[:max(0, local_start)] + " " + text[max(0, local_end):]
        prose.append((block["block_id"], _QUOTES.sub(" ", text)))
    for role_id, role in roles.items():
        if role["kind"] != "dialogue":
            continue
        names = _names(characters.get(role.get("character_id"), {}))
        for block_id, text in prose:
            for name in names:
                if _mentioned(name, text):
                    signal(role_id, "mentioned", .8 / (1 + distances[block_id] / 6))
                    if block_id == segment["block_id"]:
                        name_pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
                        # "Mara said", "said Mara", and each name of a joint subject ("Mara and Lena shouted").
                        joint = r"(?:\s*(?:,|\band\b|&)\s*[A-Z][\w'’-]*)*"
                        if re.search(name_pattern + joint + r"\s+" + _SPEECH_VERBS + r"\b|\b" + _SPEECH_VERBS + r"\s+" + name_pattern,
                                     text, re.IGNORECASE):
                            signal(role_id, "tag", 5)
    result = []
    for role_id, parts in signals.items():
        reviewers = sum(key.startswith("vote:") for key in parts)
        reasons = []
        if "tag" in parts:
            reasons.append("Named in this source block's speech tag")
        if reviewers:
            reasons.append(f"Suggested by {reviewers} reviewer{'s' if reviewers != 1 else ''}")
        if "earlier" in parts and not reviewers:
            reasons.append("Earlier candidate")
        if "turn" in parts:
            reasons.append("their turn in the exchange")
        if "nearby" in parts:
            reasons.append("speaks nearby")
        if "author_section" in parts:
            reasons.append("Author narration for this section")
        if "nearby_narrator" in parts:
            reasons.append("narrates nearby source text")
        if "narrative" in parts:
            reasons.append("possible narrative reading")
        if not reasons:
            reasons.append("Mentioned in nearby narration")
        result.append({"role_id": role_id, "score": sum(parts.values()), "reason": "; ".join(reasons) + ".",
                       **({"tag": True} if "tag" in parts else {})})
    order = {role_id: i for i, role_id in enumerate(roles)}
    return sorted(result, key=lambda row: (-row["score"], order[row["role_id"]]))[:_MAX_CANDIDATES]


def _shortlist(candidates):
    if not candidates:
        return []
    # Strong named/voted candidates should not drag unrelated nearby voices
    # into the menu merely to fill all three slots.
    floor = max(.35, candidates[0]["score"] * .30)
    return [dict(row) for row in candidates if row["score"] >= floor][:3]


def _jev_scores(document, segment, candidates, scene, distances, client):
    """JEV's score for each of ``candidates``, in their order."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    characters = {row["id"]: row for row in document["cast"]["characters"]}
    state = {"task": "Suggest likely voices for a reader to confirm; do not assign or edit the book.",
             "target": {key: segment[key] for key in ("block_id", "start", "end", "text")},
             "chapter": {key: value for key, value in _chapter(document, segment).items() if key in {"id", "title"}},
             "surrounding_source": scene, "nearby_confirmed_choices": [], "candidates": [], "known_speakers": []}
    for index, row in enumerate(candidates):
        role = roles[row["role_id"]]
        character = characters.get(role.get("character_id"), {})
        state["candidates"].append({"index": index, "role_id": role["id"], "kind": role["kind"],
                                    "name": (character.get("name") or author_narrator_name(role, document["source"]["book"]) or "Narrator")[:200],
                                    "character_description": character.get("description", "")[:1000],
                                    "role_description": role.get("description", "")[:1000],
                                    "prior_hint": row["reason"]})
    known = [item for item in document["segments"] if item["block_id"] in distances
             and not _overlaps(item, segment) and any(role_id in roles for role_id in _role_ids(item))]
    known.sort(key=lambda item: (distances[item["block_id"]], item["start"]))
    positions = {block["id"]: i for i, block in enumerate(document["source"]["blocks"])}
    for item in known[:60]:
        assignment = {"block_id": item["block_id"], "start": item["start"], "end": item["end"],
                                         "text": item["text"][:500], "role_ids": _role_ids(item),
                                         "speakers": [(characters.get(roles[role_id].get("character_id"), {}).get("name")
                                                       or author_narrator_name(roles[role_id], document["source"]["book"]) or "Narrator")[:200]
                                                      for role_id in _role_ids(item) if role_id in roles],
                                         "kind": item.get("kind"), "basis": item.get("attribution", {}).get("basis")}
        state["known_speakers"].append(assignment)
        if assignment["basis"] == "user" and distances[item["block_id"]] <= 3:
            state["nearby_confirmed_choices"].append({
                **assignment, "text": item["text"][:2000],
                "relative_block_position": positions[item["block_id"]] - positions[segment["block_id"]],
                "same_words_as_target": item["text"].strip() == segment["text"].strip(),
            })
    questions = _questions(candidates)
    result = client.evaluate(state, questions)
    answers = result.get("answers") if isinstance(result, dict) else None
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("Invalid suggestion answers")
    scores = []
    for index, row in enumerate(candidates):
        answer = answers[f"candidate_{index}"]
        score = answer.get("noul") if isinstance(answer, dict) and answer.get("type") == "noul" else None
        if type(score) not in {float, int} or not 0 <= score <= 1 or not math.isfinite(score):
            raise ValueError("Invalid suggestion score")
        scores.append(float(score))
    return scores


def _tiers(rows):
    """``rows`` (best first) grouped into runs whose text support is about the same."""
    tiers = []
    for row in rows:
        if tiers and tiers[-1][-1]["score"] - row["score"] <= max(.5, tiers[-1][-1]["score"] * .2):
            tiers[-1].append(row)
        else:
            tiers.append([row])
    return tiers


def _jev_order(document, segment, shortlist, scene, distances, client):
    """``shortlist`` with JEV ordering only the choices the text supports about equally."""
    tiers = _tiers(shortlist)
    if all(len(tier) == 1 for tier in tiers):
        return shortlist
    scores = dict(zip((row["role_id"] for row in shortlist),
                      _jev_scores(document, segment, shortlist, scene, distances, client)))
    ordered = []
    for tier in tiers:
        if len(tier) == 1:
            ordered.extend(tier)
            continue
        tier = sorted(tier, key=lambda row: -scores[row["role_id"]])
        close = len(tier) > 1 and scores[tier[0]["role_id"]] - scores[tier[1]["role_id"]] <= .10
        for row in tier:
            reason = "Equal support in the text, ordered by JEV; " + row["reason"]
            if close and scores[tier[0]["role_id"]] - scores[row["role_id"]] <= .10:
                reason = "Similar support to another choice; " + reason
            ordered.append({**row, "reason": reason})
    return ordered


def rank_speakers(document, segment, *, jev_client=None):
    """Return up to three plausible ``role_id``, ``reason``, ``score`` records.

    This is a non-mutating menu aid, not an automatic attribution decision.
    The text chooses and orders the list; JEV only orders choices of equal text
    support. Optional JEV failures or invalid responses keep the text's order.
    An empty list means no supported suggestion; the full cast remains available.
    """
    if segment.get("role_id") is not None or segment.get("simultaneous_speakers"):
        return []
    scene, distances = _scene(document, segment)
    candidates = _local_candidates(document, segment, scene, distances)
    shortlist = _shortlist(candidates)
    if jev_client is None or len(shortlist) < 2 or len(segment["text"]) > _CONTEXT_CHARS:
        return shortlist
    try:
        return _jev_order(document, segment, shortlist, scene, distances, jev_client)
    except (JevError, OSError, ValueError, TypeError, KeyError, OverflowError):
        return shortlist
