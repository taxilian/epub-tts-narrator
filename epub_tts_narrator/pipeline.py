"""Bounded, cached analysis. Models propose annotations; code owns source text."""

from __future__ import annotations

import copy
from collections import Counter
from concurrent.futures import CancelledError
import hashlib
import json
import math
import os
import re
import tempfile
from threading import Lock
from pathlib import Path

from .contracts import readiness, validate_document
from .performance import BRACKET_DIRECTION, apply_bracket_delivery
from .prompts import PROMPT_VERSION
from .provider import MAX_RESPONSE_BYTES, ProviderError, provider_failure_summary


DEFAULT_POLICY = {
    "thoughts": "Use the thinking character's dialogue role when explicit; otherwise flag for review.",
    "letters": "Use the letter author's role if identified; otherwise flag for review.",
    "nested_quotations": "Keep the currently speaking character's performed voice.",
    "headings_and_nonstory_text": "Use the applicable narrator role.",
    "bracketed_text": BRACKET_DIRECTION,
}
def request_cache_key(system, payload):
    """Provider-independent key for one validated analysis request."""
    return fingerprint({"prompt_version": PROMPT_VERSION, "system": system, "payload": payload})


def legacy_request_cache_key(provider_identity, system, payload):
    """Read compatibility key used before provider identity left the namespace."""
    return fingerprint({"provider": provider_identity, "prompt_version": PROMPT_VERSION,
                        "system": system, "payload": payload})


def legacy_request_cache_keys(provider_identity, system, payload):
    """Yield legacy keys for known reasoning-effort variants of this provider."""
    base = {key: value for key, value in provider_identity.items() if key != "reasoning_effort"}
    identities = [provider_identity]
    for effort in (None, "none", "minimal", "low", "medium", "high", "xhigh", "max"):
        identities.append(base if effort is None else {**base, "reasoning_effort": effort})
    seen = set()
    for identity in identities:
        key = legacy_request_cache_key(identity, system, payload)
        if key not in seen:
            seen.add(key)
            yield key


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path, value, *, overwrite=False):
    """Write complete files only; refuse accidental replacement of user edits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        if overwrite:
            os.replace(name, path)
        else:
            os.link(name, path)  # Atomic no-clobber publication on the same filesystem.
    finally:
        if os.path.exists(name):
            os.unlink(name)


def seed_cast():
    return {"characters": [], "roles": [{"id": "narrator_main", "kind": "narration",
             "character_id": None, "voice_id": "voice_narrator_main",
             "description": "Default narrator; refine identity and scope from the book."}],
            "voices": [{"id": "voice_narrator_main",
                        "description": "A clear speaking voice with even and natural resonance, precise but relaxed articulation, "
                                       "and a steady conversational pace.",
                        "speechTraits": "steady conversational pace",
                        "traits": [{"name": "resonance", "value": "even and natural",
                                    "basis": "casting", "evidence": []},
                                   {"name": "articulation", "value": "precise but relaxed",
                                    "basis": "casting", "evidence": []},
                                   {"name": "pace", "value": "steady conversational",
                                    "basis": "casting", "evidence": []}]}]}


def base_document(source, cast, segments, issues=None, provenance=None):
    document = {"format": "epub-audiobook-analysis", "version": 1, "source": source,
                "cast": cast, "segments": segments, "issues": issues or [],
                "provenance": provenance or {}}
    if document["provenance"].get("strategy") == "narrator_read":
        # Narrator-read model notes are already attached here. Add deterministic
        # edits before its existing gate decides whether inline review is needed.
        from .stretch_edits import attach_stretch_proposals
        attach_stretch_proposals(document)
    return document


def segment(source, block_id, start, text, role, kind="narration", *, basis="explicit",
            reason="Internal source-coverage validation.", evidence=None, candidates=None, review_required=False, delivery=None):
    return {"id": f"{block_id}:{start}:{start + len(text)}", "block_id": block_id,
            "start": start, "end": start + len(text), "text": text, "kind": kind,
            "role_id": role["id"] if role else None, "voice_id": role["voice_id"] if role else None,
            "delivery": delivery or {"direction": "", "evidence": []},
            "attribution": {"basis": basis, "reason": reason, "evidence": evidence or [],
                            "candidates": candidates or [], "review_required": review_required}}


def _diagnostic_identifier(value):
    """Identifiers only: never format arbitrary response objects or quotations."""
    if not isinstance(value, str):
        return f"<{type(value).__name__}>"
    encoded = json.dumps(value[:64], ensure_ascii=False)
    return encoded[:144] + ("…" if len(value) > 64 or len(encoded) > 144 else "")


def _bounded_validation_errors(errors, guidance=""):
    """Keep actionable field paths inside the cached-request repair budget."""
    prefix = f"Validation failed at {len(errors)} location(s): "
    shown = []
    for error in errors:
        detail = error[:650] + ("…" if len(error) > 650 else "")
        if len(prefix) + len("; ".join([*shown, detail])) + len(guidance) + 80 > 1800:
            break
        shown.append(detail)
    omitted = len(errors) - len(shown)
    remainder = f"; {omitted} additional invalid location(s) omitted" if omitted else ""
    return prefix + "; ".join(shown) + remainder + guidance


def check_cast(source, cast):
    roles = {r["id"]: r for r in cast["roles"] if isinstance(r, dict) and "id" in r}
    narrator = roles.get("narrator_main")
    if not narrator or narrator.get("kind") != "narration":
        raise ValueError("The default narrator_main narration role must be retained")
    dummy = [segment(source, b["id"], 0, b["text"], narrator) for b in source["blocks"]]
    errors = validate_document(base_document(source, cast, dummy))
    for char in cast["characters"]:
        if not any(r.get("kind") == "dialogue" and r.get("character_id") == char.get("id")
                   for r in cast["roles"]):
            errors.append(f"Character {char.get('id')} needs a dialogue role")
    if errors:
        contextual = []
        for error in errors:
            match = re.match(r"cast\.(characters|voices)\[(\d+)\]((?:\.traits\[(\d+)\])?\.evidence(?:\[(\d+)\])?(?:\.\w+)?): (.*)", error)
            if not match:
                contextual.append(error)
                continue
            collection, index, field, trait_index, entry_index, detail = match.groups()
            record = cast[collection][int(index)]
            context = f"record_id={_diagnostic_identifier(record.get('id'))}"
            container = record["traits"][int(trait_index)] if trait_index is not None else record
            evidence = container.get("evidence") if isinstance(container, dict) else None
            if entry_index is not None and isinstance(evidence, list):
                item = evidence[int(entry_index)]
                block_id = item.get("block_id") if isinstance(item, dict) else None
                context += f"; block_id={_diagnostic_identifier(block_id)}"
                if field.endswith(".block_id") and detail.startswith("unknown reference"):
                    # contracts includes the full invalid reference; retain
                    # only the bounded identifier above in model repair feedback.
                    detail = "unknown source block ID; copy the exact source block_id"
            contextual.append(f"cast.{collection}[{index}]{field} ({context}): {detail}")
        guidance = " Copy evidence quotations verbatim from the referenced source block, preserving spelling, case, punctuation, and whitespace."
        raise ValueError(_bounded_validation_errors(contextual, guidance))


def check_evidence(evidence, source, *, nonempty=False, label="evidence", record_id=None):
    label = label[:160]
    record = f"; record_id={_diagnostic_identifier(record_id)}" if record_id is not None else ""
    if not isinstance(evidence, list) or (nonempty and not evidence):
        detail = "empty array" if isinstance(evidence, list) else type(evidence).__name__
        raise ValueError(f"{label}{record}: Expected {'a nonempty' if nonempty else 'an'} evidence array with exact source quotations; received {detail}")
    blocks = {b["id"]: b["text"] for b in source["blocks"]}
    failures = []
    for index, item in enumerate(evidence):
        block_id = item.get("block_id") if isinstance(item, dict) else None
        location = f"{label}[{index}] (block_id={_diagnostic_identifier(block_id)}{record})"
        if not isinstance(item, dict) or not isinstance(item.get("quote"), str) or not item["quote"]:
            failures.append(location + ".quote: Invalid evidence quotation; expected a nonempty string")
        elif not isinstance(block_id, str) or block_id not in blocks:
            failures.append(location + ".block_id: unknown source block ID; copy the exact block_id, including every leading zero")
        elif item["quote"] not in blocks[block_id]:
            failures.append(location + ".quote: Evidence quotation does not occur in its source block; it must be an exact substring")
    if failures:
        guidance = " Copy quotations verbatim from the matching source block; preserve spelling, case, punctuation, and whitespace. Correct every cited field."
        raise ValueError(_bounded_validation_errors(failures, guidance))


def complete_empty_delivery(value):
    """Complete omitted empty model defaults without changing an asserted cue.

    Only an object containing a subset of the two empty default fields qualifies.
    Malformed values, unknown fields, and any nonempty direction/evidence are
    left untouched for strict validation. Raw model responses are never mutated.
    """
    if (isinstance(value, dict) and set(value) < {"direction", "evidence"}
            and ("direction" not in value or isinstance(value["direction"], str) and value["direction"] == "")
            and ("evidence" not in value or isinstance(value["evidence"], list) and value["evidence"] == [])):
        return {"direction": "", "evidence": []}
    return value


def align_units(source, cast, units, response, *, allow_user=False):
    if not isinstance(response, dict) or not isinstance(response.get("units"), list):
        raise ValueError("Attribution must return a units array")
    returned = response["units"]
    expected_ids = [unit["unit_id"] for unit in units]
    received_ids = [item.get("unit_id") if isinstance(item, dict) and isinstance(item.get("unit_id"), str)
                    else None for item in returned]
    if received_ids != expected_ids:
        counts = Counter(value for value in received_ids if value is not None)
        expected = set(expected_ids)
        missing = [value for value in expected_ids if value not in counts]
        duplicate = [value for value, count in counts.items() if count > 1]
        unexpected = [value for value in counts if value not in expected]
        def listed(values, *, duplicates=False):
            entries = []
            for value in values[:8]:
                label = repr(value[:60]) + ("..." if len(value) > 60 else "")
                if duplicates:
                    label += f" ({counts[value]} occurrences)"
                entries.append(label)
            summary = ", ".join(entries) or "none"
            if len(values) > len(entries):
                summary += f", {len(values) - len(entries)} more"
            return summary[:360]
        first = next((index for index, (left, right) in enumerate(zip(expected_ids, received_ids))
                      if left != right), min(len(expected_ids), len(received_ids)))
        wanted = repr(expected_ids[first][:80])[:120] if first < len(expected_ids) else "<end of target units>"
        got = (repr(received_ids[first][:80])[:120] if received_ids[first] is not None else "<malformed unit or unit_id>") if first < len(received_ids) else "<missing unit>"
        raise ValueError(
            "Attribution must cover every target unit exactly once in source order. "
            f"Expected {len(units)} unit(s), received {len(returned)}. "
            f"Missing IDs ({len(missing)}): {listed(missing)}. "
            f"Duplicate IDs ({len(duplicate)}): {listed(duplicate, duplicates=True)}. "
            f"Unexpected IDs ({len(unexpected)}): {listed(unexpected)}. "
            f"Malformed unit/ID entries: {received_ids.count(None)}. "
            f"First mismatch at units[{first}].unit_id: expected {wanted}, received {got}. "
            "Return all target units exactly once, in their original order, with complete segment arrays."
        )
    roles = {r["id"]: r for r in cast["roles"]}
    output = []
    locations = {}
    missing_delivery_evidence = []
    for unit_index, (unit, annotated) in enumerate(zip(units, returned)):
        context = f"unit {unit['unit_id']!r}; source block {unit['block_id']!r}"
        pieces = annotated.get("segments")
        if not isinstance(pieces, list) or not pieces:
            raise ValueError(f"Each target unit requires nonempty segments at units[{unit_index}].segments ({context}); "
                             "return an array covering this complete source unit.")
        cursor = 0
        for piece_index, piece in enumerate(pieces):
            location = f"units[{unit_index}].segments[{piece_index}]"
            if not isinstance(piece, dict) or not isinstance(piece.get("text"), str) or not piece["text"]:
                problem = ("segment is not an object" if not isinstance(piece, dict) else
                           "text property is missing" if "text" not in piece else
                           "text is an empty string" if piece["text"] == "" else
                           "text is not a string")
                raise ValueError(f"Segments must contain nonempty exact source text at {location}.text ({context}): {problem}. "
                                 "Copy the corresponding source substring verbatim; omit empty segment objects.")
            text = piece["text"]
            if not unit["text"].startswith(text, cursor):
                core = text.strip()
                content_start = cursor
                while content_start < len(unit["text"]) and unit["text"][content_start].isspace():
                    content_start += 1
                if not core or not unit["text"].startswith(core, content_start):
                    # A long unchanged prefix can hide an omitted word well
                    # beyond the old start-of-span excerpt. Diagnose where the
                    # aligned content actually diverges; never repair its text.
                    expected = unit["text"][content_start:]
                    common = next((index for index, (left, right) in enumerate(zip(expected, core))
                                   if left != right), min(len(expected), len(core)))
                    mismatch = content_start + common
                    received_offset = len(text) - len(text.lstrip()) + common
                    source_excerpt = unit["text"][max(0, mismatch - 24):mismatch + 56]
                    received_excerpt = core[max(0, common - 24):common + 56]
                    expected_char = expected[common] if common < len(expected) else None
                    received_char = core[common] if common < len(core) else None
                    def character(value, ending):
                        return f"{value!r} (U+{ord(value):04X})" if value is not None else ending
                    characters = (f"Expected character: {character(expected_char, '<end of unit>')}; "
                                  f"received character: {character(received_char, '<end of received segment>')}.")
                    def run_length(value, letter):
                        anchor = common if common < len(value) and value[common] == letter else common - 1
                        if anchor < 0 or anchor >= len(value) or value[anchor] != letter:
                            return 0
                        left, right = anchor, anchor + 1
                        while left and value[left - 1] == letter:
                            left -= 1
                        while right < len(value) and value[right] == letter:
                            right += 1
                        return right - left
                    runs = []
                    for letter in dict.fromkeys((expected_char, received_char)):
                        if letter is None:
                            continue
                        expected_run, received_run = run_length(expected, letter), run_length(core, letter)
                        if expected_run != received_run and max(expected_run, received_run) >= 2:
                            runs.append(f"Consecutive {character(letter, '')} run near the mismatch: "
                                        f"expected {expected_run}, received {received_run}.")
                    repeated = " " + " ".join(runs) if runs else ""
                    boundary = " Expected text ends at this unit boundary." if mismatch == len(unit["text"]) else ""
                    raise ValueError(
                        f"Text changed or omitted in unit {unit['unit_id']} at offset {mismatch} "
                        f"(source block {unit['block_id']!r} offset {unit['start'] + mismatch}); "
                        f"{location}.text first differs at received segment offset {received_offset}. "
                        f"{characters}{repeated} "
                        f"Expected source around mismatch: {source_excerpt!r}; "
                        f"received around mismatch: {received_excerpt!r}.{boundary} "
                        "Copy the source verbatim, preserving narrative text as well as dialogue."
                    )
                # Boundary whitespace belongs to the source. Never normalize
                # words, punctuation, or whitespace inside a model segment.
                text = unit["text"][cursor:content_start + len(core)]
            else:
                text = unit["text"][cursor:cursor + len(text)]
            role_id = piece.get("role_id")
            if role_id is not None and (not isinstance(role_id, str) or role_id not in roles):
                available = list(roles)[:6]
                allowed = ", ".join(_diagnostic_identifier(value) for value in available) or "<none>"
                remaining = len(roles) - len(available)
                omitted = f"; {remaining} additional role ID(s) not shown" if remaining else ""
                problem = "not present in the supplied cast" if isinstance(role_id, str) else "must be a string or null"
                raise ValueError(
                    f"Segment references an unknown role at {location}.role_id "
                    f"(unit {_diagnostic_identifier(unit['unit_id'])}; "
                    f"source block {_diagnostic_identifier(unit['block_id'])}): "
                    f"received {_diagnostic_identifier(role_id)}; {problem}. "
                    f"Allowed role IDs from the supplied cast.roles[].id ({len(roles)} total): "
                    f"{allowed}{omitted}. Use a role ID, not a character or voice ID; "
                    "null is for unresolved attribution or explicit simultaneous_role_ids."
                )
            required = ("kind", "basis", "reason", "evidence", "candidates", "review_required", "delivery")
            if any(k not in piece for k in required):
                raise ValueError("Segment attribution fields are missing")
            if piece["basis"] not in ({"explicit", "context", "unresolved", "user"} if allow_user else {"explicit", "context", "unresolved"}):
                raise ValueError("Invalid attribution basis; models cannot claim a user correction")
            if not isinstance(piece["evidence"], list) or not isinstance(piece["candidates"], list):
                raise ValueError(f"{location} ({context}): Evidence and candidates must be arrays")
            if type(piece["review_required"]) is not bool:
                raise ValueError("review_required must be a boolean")
            simultaneous = None
            if "simultaneous_role_ids" in piece:
                ids = piece["simultaneous_role_ids"]
                if (not isinstance(ids, list) or len(ids) < 2
                        or any(not isinstance(rid, str) or rid not in roles for rid in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError(f"{location}.simultaneous_role_ids must contain at least two distinct existing dialogue role IDs")
                if any(roles[rid]["kind"] != "dialogue" for rid in ids):
                    raise ValueError(f"{location}.simultaneous_role_ids may contain only dialogue roles, never a narrator role")
                if len({roles[rid]["voice_id"] for rid in ids}) != len(ids):
                    raise ValueError(f"{location}.simultaneous_role_ids must select distinct character voices")
                if (role_id is not None or piece["basis"] == "unresolved"
                        or piece["review_required"] or piece["candidates"]):
                    raise ValueError(f"{location}: simultaneous performers require role_id=null, resolved basis, review_required=false, and candidates=[]")
                simultaneous = [{"role_id": rid, "voice_id": roles[rid]["voice_id"]} for rid in ids]
            delivery = piece["delivery"] if allow_user else complete_empty_delivery(piece["delivery"])
            if not isinstance(delivery, dict) or not isinstance(delivery.get("direction"), str) or not isinstance(delivery.get("evidence"), list):
                raise ValueError(f"{location}.delivery ({context}): Delivery must have direction string and evidence array")
            if delivery["direction"] and not allow_user and not delivery["evidence"]:
                missing_delivery_evidence.append(f"{location}.delivery.evidence ({context})")
            # Every quotation still undergoes exact validation below. Keep only
            # the model-specific nonempty delivery requirement in this pass.
            output.append(segment(source, unit["block_id"], unit["start"] + cursor, text,
                                  roles.get(role_id), kind=piece["kind"], basis=piece["basis"],
                                  reason=piece["reason"], evidence=piece["evidence"],
                                  candidates=piece["candidates"], review_required=piece["review_required"],
                                  delivery=delivery))
            if simultaneous is not None:
                output[-1]["simultaneous_speakers"] = simultaneous
            locations[id(output[-1])] = (location, context, piece)
            cursor += len(text)
        if cursor != len(unit["text"]):
            trailing = unit["text"][cursor:]
            if not trailing.isspace():
                raise ValueError(
                    f"Attribution omitted trailing source text in {unit['unit_id']}: {trailing[:160]!r}. "
                    "Return the complete unit, including this narrative or dialogue text."
                )
            output[-1]["text"] += trailing
            output[-1]["end"] = unit["start"] + len(unit["text"])
            output[-1]["id"] = f"{unit['block_id']}:{output[-1]['start']}:{output[-1]['end']}"
    if missing_delivery_evidence:
        prefix = f"Missing delivery evidence at {len(missing_delivery_evidence)} segment(s): "
        guidance = (
            "Nonempty delivery.direction requires exact source quotations in a nonempty evidence array. "
            "Supply supporting evidence, or leave delivery.direction empty with evidence=[] when unsupported. "
            "Check every nonempty delivery direction in the complete response."
        )
        shown = []
        for location in missing_delivery_evidence:
            # Keep the report within CachedRequests' 2,000-character feedback
            # limit, reserving room to disclose any unlisted locations.
            if len(prefix) + len("; ".join([*shown, location])) + len(guidance) + 100 > 2000:
                break
            shown.append(location)
        omitted = len(missing_delivery_evidence) - len(shown)
        remainder = f"; {omitted} additional location(s) omitted" if omitted else ""
        raise ValueError(f"{prefix}{'; '.join(shown)}{remainder}. {guidance}")
    # Validate returned annotations in a complete source document, filling only
    # out-of-batch ranges with temporary narrator spans for the validator.
    narrator = roles["narrator_main"]
    full = []
    for block in source["blocks"]:
        selected = [s for s in output if s["block_id"] == block["id"]]
        cursor = 0
        for item in selected:
            if item["start"] > cursor:
                full.append(segment(source, block["id"], cursor, block["text"][cursor:item["start"]], narrator))
            full.append(item)
            cursor = item["end"]
        if cursor < len(block["text"]):
            full.append(segment(source, block["id"], cursor, block["text"][cursor:], narrator))
    errors = validate_document(base_document(source, cast, full))
    if errors:
        contextual_errors = []
        for error in errors[:12]:
            match = re.match(r"segments\[(\d+)\](.*)", error)
            metadata = locations.get(id(full[int(match[1])])) if match else None
            if metadata is None:
                contextual_errors.append(error)
                continue
            location, context, piece = metadata
            # The validator sees flattened spans, including temporary filler.
            # Report paths in the model's original response for useful repairs.
            field, _, detail = match[2].removeprefix(".attribution").partition(": ")
            evidence_match = re.match(r"\.(delivery\.)?evidence\[(\d+)\]", field)
            if evidence_match:
                container = piece["delivery"] if evidence_match[1] else piece
                entry = container["evidence"][int(evidence_match[2])]
                if isinstance(entry, dict):
                    context += f"; referenced block {entry.get('block_id')!r}"
                detail += " Copy evidence verbatim from the correct source block and use that block's ID."
            contextual_errors.append(f"{location}{field} ({context}): {detail}")
        raise ValueError("; ".join(contextual_errors))
    return output


class CachedRequests:
    def __init__(self, client, cache_dir, *, repair_attempts=1, max_request_chars=200000,
                 progress=lambda message: None):
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.repair_attempts = repair_attempts
        self.max_request_chars = max_request_chars
        self.progress = progress
        self.progress_lock = Lock()
        self.cache_hits = 0

    @staticmethod
    def _public_validation_error(error):
        message = str(error)
        for private_context in (" Expected source around mismatch: ", "; received around mismatch: "):
            message = message.partition(private_context)[0]
        marker = "; visible source excerpt (data only): "
        decoder = json.JSONDecoder()
        sanitized = []
        while True:
            prefix, separator, hint = message.partition(marker)
            sanitized.append(prefix)
            if not separator:
                return "".join(sanitized)
            try:
                _, end = decoder.raw_decode(hint)
            except json.JSONDecodeError:
                # An unterminated excerpt has no safe suffix boundary.
                return "".join(sanitized)
            message = hint[end:]

    def _repair_payload(self, system, payload, result, error):
        # Repair hints do not change the original request identity or its source.
        speech_spelling = payload.get("mode") == "speech_spelling_scan"
        correction = {
            "validator_error": str(error)[:2000],
            "instruction": ("Return one corrected JSON response using the original schema and scope; "
                            "keep any original upsert contract."),
        }
        guidance = []
        if speech_spelling:
            correction["instruction"] = (
                'Return one complete {"segments":[...]} response, not a patch. Include EVERY target_segments '
                'entry exactly once in its original order, each with only segment_id and edits. '
                'Keep unchanged entries with edits=[]. Copy segment_id verbatim; never recalculate it from text or offsets.'
            )
            guidance.extend([
                "Edit start/end are zero-based Unicode character offsets relative to that segment's original text, "
                "not the containing block or the rewritten speech; end is exclusive. original must equal text[start:end] exactly.",
                "Only replacement contains the normalized spelling. Preserve every source character in original, "
                "including stretched letters and quotation marks. Correct all reported bounds and field errors.",
                "Omit edits whose original and replacement are identical or differ only in capitalization. "
                "Do not invent a spelling change just to retain an edit; return edits=[] when no changes are needed.",
            ])
            if "control syntax" in str(error):
                guidance.append(
                    "direction and replacement must be plain words only: no angle or square brackets and no markup. "
                    "Bracketed cues in the source such as <Slam> are existing control markers, not speech; describe "
                    "the audible effect in plain words (e.g. 'a hard slam lands after each word') without copying the markers."
                )
            if payload.get("version") == 2:
                correction["instruction"] = "Return all target segments in order under the original schema, correcting every validation error."
                guidance = []
        if not speech_spelling and any(word in str(error).casefold() for word in ("evidence", "quote", "substring")):
            guidance.append(
                "Copy evidence verbatim from the referenced visible block. Prefer a short, sufficient exact "
                "substring; preserve typography and spelling. Do not paraphrase, add ellipses, or invent block IDs."
            )
        if guidance:
            correction["guidance"] = guidance

        def fits(candidate):
            return len(system) + len(json.dumps(candidate, ensure_ascii=False)) <= self.max_request_chars

        current = dict(payload, correction=dict(correction, previous_response=result))
        if fits(current):
            return current
        # Drop redundant hints before shortening feedback. Never trim the base
        # source, cast, or task; a smaller request budget is not permission to
        # ask for only the faulty unit or to accept a partial result.
        current = dict(payload, correction=correction)
        if fits(current):
            return current
        correction.pop("guidance", None)
        if fits(current):
            return current
        correction["instruction"] = (
            "Return ALL target_segments once in input order, copying each segment_id verbatim with an edits array; no patches."
            if speech_spelling else "Return a corrected complete response within the original schema and scope."
        )
        if fits(current):
            return current
        error_text = correction["validator_error"]
        minimum = min(32, len(error_text))
        lower, upper, best = minimum, len(error_text), None
        while lower <= upper:
            length = (lower + upper) // 2
            correction["validator_error"] = error_text[:length] + ("…" if length < len(error_text) else "")
            if fits(current):
                best = correction["validator_error"]
                lower = length + 1
            else:
                upper = length - 1
        if best is not None:
            correction["validator_error"] = best
            return current
        # No useful correction fits. Retrying the intact original task is safer
        # than dropping source data or exceeding the configured request limit.
        return payload

    def _latest_failed_response(self, key):
        """Read only this request's latest bounded, regular failure file."""
        candidates = []
        try:
            for path in (self.cache_dir / "failed").glob(f"{key}-attempt*.json"):
                match = re.fullmatch(rf"{key}-attempt([1-9]\d{{0,8}})\.json", path.name)
                if match and not path.is_symlink() and path.is_file():
                    candidates.append((path.stat().st_mtime_ns, int(match[1]), path))
            if not candidates:
                return None
            path = max(candidates)[2]
            with path.open("rb") as stream:
                raw = stream.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                return None
            def reject_constant(value):
                raise ValueError("Non-finite JSON number")
            def finite_float(value):
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError("Non-finite JSON number")
                return number
            result = json.loads(raw.decode("utf-8"), parse_constant=reject_constant, parse_float=finite_float)
            return result if isinstance(result, dict) else None
        except (OSError, ValueError, RecursionError):
            # Failed output is a performance hint, never an accepted cache hit.
            return None

    def _cached_response(self, path, validate):
        if path.exists():
            try:
                accepted = validate(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, TypeError, KeyError):
                # Distinguish a genuine cache rejection from normal replay;
                # never echo private response text or raw validator exceptions.
                with self.progress_lock:
                    self.progress("Cached response failed current validation; requesting a replacement.")
            else:
                with self.progress_lock:
                    self.cache_hits += 1
                    # Whole-book replays may validate hundreds of responses.
                    # Make reuse visible without one extra line per cached vote.
                    if self.cache_hits == 1 or self.cache_hits % 25 == 0:
                        self.progress(f"Cache reuse: {self.cache_hits} validated response(s) restored; "
                                      "no API calls for these responses.")
                return True, accepted
        return False, None

    def _cache_keys(self, system, payload):
        keys = [request_cache_key(system, payload)]
        keys.extend(legacy_request_cache_keys(self.client.identity, system, payload))
        return tuple(dict.fromkeys(keys))

    def cached(self, system, payload, validate, *, cancelled=None):
        """Read and validate an exact prior request without initiating a model call."""
        if cancelled is not None and cancelled.is_set():
            raise CancelledError("Analysis was cancelled")
        for key in self._cache_keys(system, payload):
            found, accepted = self._cached_response(self.cache_dir / f"{key}.json", validate)
            if found:
                return True, accepted
        return False, None

    def run(self, system, payload, validate, *, cancelled=None):
        if cancelled is not None and cancelled.is_set():
            raise CancelledError("Analysis was cancelled")
        keys = self._cache_keys(system, payload)
        key = keys[0]
        path = self.cache_dir / f"{key}.json"
        found, accepted = self.cached(system, payload, validate, cancelled=cancelled)
        if found:
            return accepted
        current = payload
        failed = None
        for candidate in keys:
            failed = self._latest_failed_response(candidate)
            if failed is not None:
                break
        if failed is not None:
            try:
                try:
                    # Validators must not alter the raw failed material subsequently
                    # shown to the model. A newly valid failure is deliberately
                    # ignored, rather than promoted to a successful cache response.
                    validate(copy.deepcopy(failed))
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    repaired = self._repair_payload(system, payload, failed, error)
                    if "correction" in repaired and len(system) + len(json.dumps(repaired, ensure_ascii=False)) <= self.max_request_chars:
                        current = repaired
                        with self.progress_lock:
                            detail = "" if "previous_response" in current["correction"] else " Previous response omitted to fit the request budget."
                            self.progress("Resuming validation repair from a failed response for this exact request, "
                                          "revalidated with current rules." + detail)
            except RecursionError:
                # The optional hint may parse yet be too deeply nested to copy,
                # validate, or serialize safely. Ignore it, never accept it.
                current = payload
        # A single-block completion cannot be subdivided without changing the
        # jury's assignment contract. Allow one fresh generation after explicit
        # truncation, keeping the request, provider settings, and cache key exact.
        # Other stages retain their existing subdivision/failure behavior.
        completion_retry_available = (
            payload.get("mode") == "speaker_completion"
            and isinstance(payload.get("target_units"), list)
            and len(payload["target_units"]) == 1
        )
        for attempt in range(self.repair_attempts + 1):
            if cancelled is not None and cancelled.is_set():
                raise CancelledError("Analysis was cancelled")
            if len(system) + len(json.dumps(current, ensure_ascii=False)) > self.max_request_chars:
                raise ValueError("Analysis request exceeds analysis.max_request_chars; choose a larger budget")
            while True:
                try:
                    result = self.client.complete(system, current)
                    break
                except ProviderError as error:
                    if not completion_retry_available or str(error) != (
                        "The model output was truncated. Increase the output token limit or reduce the input."
                    ):
                        with self.progress_lock:
                            self.progress("Provider request failed immediately: "
                                          + provider_failure_summary(error))
                        raise
                    completion_retry_available = False
                    with self.progress_lock:
                        self.progress("Speaker completion output was truncated; retrying the identical request once. "
                                      "Completed, validated responses remain cached.")
                    if cancelled is not None and cancelled.is_set():
                        raise CancelledError("Analysis was cancelled") from None
            try:
                accepted = validate(result)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                failed_path = self.cache_dir / "failed" / f"{key}-attempt{attempt + 1}.json"
                write_json(failed_path, result, overwrite=True)
                if attempt == self.repair_attempts:
                    raise ValueError(f"Model output failed validation after {attempt + 1} attempt(s): {self._public_validation_error(exc)}\n"
                                     f"Rejected model response: {failed_path.resolve()}") from exc
                current = self._repair_payload(system, payload, result, exc)
                with self.progress_lock:
                    self.progress(f"Repairing validation {attempt + 1}/{self.repair_attempts}: {self._public_validation_error(exc)}")
                continue
            write_json(path, result, overwrite=True)
            return accepted
        raise AssertionError("unreachable")


def apply_edits(document, edits):
    """Explicit, source-bound corrections; originals and cached analysis survive."""
    if not isinstance(edits, dict) or edits.get("source_fingerprint") != fingerprint(document["source"]):
        raise ValueError("Corrections require the exact source_fingerprint of this analysis")
    if edits.get("cast_fingerprint") != fingerprint(document["cast"]):
        raise ValueError("Corrections require the exact cast_fingerprint; review them against this cast before replaying")
    errors = validate_document(document)
    if errors:
        raise ValueError("Invalid input analysis: " + "; ".join(errors[:12]))
    allowed = {"source_fingerprint", "cast_fingerprint", "cast", "assignments", "blocks", "resolved_issues"}
    if set(edits) - allowed:
        raise ValueError("Unknown correction keys: " + ", ".join(sorted(set(edits) - allowed)))
    for key in ("assignments", "blocks", "resolved_issues"):
        if key in edits and not isinstance(edits[key], list):
            raise ValueError(f"Correction {key} must be an array")
    result = copy.deepcopy(document)
    if "cast" in edits:
        result["cast"] = copy.deepcopy(edits["cast"])
        check_cast(result["source"], result["cast"])
    roles = {r["id"]: r for r in result["cast"]["roles"]}
    by_segment = {s["id"]: s for s in result["segments"]}
    for assignment in edits.get("assignments", []):
        if not isinstance(assignment, dict):
            raise ValueError("Each assignment must be an object")
        if assignment.get("segment_id") not in by_segment or assignment.get("role_id") not in roles:
            raise ValueError("Correction references an unknown segment or role")
        item = by_segment[assignment["segment_id"]]
        item.pop("simultaneous_speakers", None)
        item["role_id"] = assignment["role_id"]
        if "kind" in assignment:
            item["kind"] = assignment["kind"]
        item["attribution"] = {"basis": "user", "reason": "User correction", "evidence": [],
                               "candidates": [], "review_required": False}
    for replacement in edits.get("blocks", []):
        if not isinstance(replacement, dict) or not isinstance(replacement.get("segments"), list):
            raise ValueError("Each block correction must be an object with a segments array")
        block = next((b for b in result["source"]["blocks"] if b["id"] == replacement.get("block_id")), None)
        if block is None:
            raise ValueError("Correction references an unknown source block")
        unit = {"unit_id": block["id"], "block_id": block["id"], "start": 0, "text": block["text"]}
        pieces = []
        for piece in replacement.get("segments", []):
            if not isinstance(piece, dict):
                raise ValueError("Each replacement segment must be an object")
            pieces.append({"text": piece["text"], "role_id": piece["role_id"], "kind": piece["kind"],
                           "basis": "user", "reason": "User correction", "evidence": [], "candidates": [],
                           "review_required": False, "delivery": piece.get("delivery", {"direction": "", "evidence": []})})
            if "simultaneous_role_ids" in piece:
                pieces[-1]["simultaneous_role_ids"] = copy.deepcopy(piece["simultaneous_role_ids"])
        replacement_segments = align_units(result["source"], result["cast"], [unit],
                                           {"units": [{"unit_id": block["id"], "segments": pieces}]}, allow_user=True)
        originals = [row for row in result["segments"] if row["block_id"] == block["id"]]
        if any("speech_normalization" in row or "performance_controls" in row for row in originals):
            from .inline_performance import project_segments
            projection_drops = []
            replacement_segments = project_segments(originals, replacement_segments, drops=projection_drops)
            if projection_drops:
                result["provenance"].setdefault("correction_projection_drops", {})[block["id"]] = projection_drops
        first = next(i for i, s in enumerate(result["segments"]) if s["block_id"] == block["id"])
        result["segments"] = [s for s in result["segments"] if s["block_id"] != block["id"]]
        result["segments"][first:first] = replacement_segments
    # Casting changes update all voice references, without touching source text.
    for item in result["segments"]:
        for performer in item.get("simultaneous_speakers", []):
            if performer["role_id"] not in roles:
                raise ValueError("A casting edit removed a simultaneous speaker role still used by the script")
            performer["voice_id"] = roles[performer["role_id"]]["voice_id"]
        if item["role_id"] is not None:
            if item["role_id"] not in roles:
                raise ValueError("A casting edit removed a role still used by the script")
            item["voice_id"] = roles[item["role_id"]]["voice_id"]
    known_issues = {i["id"] for i in result["issues"]}
    resolved = edits.get("resolved_issues", [])
    if not isinstance(resolved, list) or any(i not in known_issues for i in resolved):
        raise ValueError("Unknown issue in resolved_issues")
    for item in result["issues"]:
        if item["id"] in resolved:
            item["resolved"] = True
    result["provenance"].setdefault("corrections", []).append(copy.deepcopy(edits))
    bracket_settings = result["provenance"].get("bracket_delivery")
    if bracket_settings:
        result = apply_bracket_delivery(result, bracket_settings["direction"])
    state = readiness(result)
    if state["errors"]:
        raise ValueError("; ".join(state["errors"][:12]))
    result["readiness"] = state
    return result
