"""Inline performance proposals on a segment: how they are written and checked.

The narrator read attaches a sparse, per-segment set of optional proposals
(stylized-spelling normalizations and local delivery/pause/vocalization
controls). Each locates its words by exact source text, never by offsets the
model computed. Proposals travel on a private row field and are removed before
publication; the separate remove-only review stage owns approval.
"""

import unicodedata

from .performance_plan import DELIVERY_TAGS, VOCAL_SOUNDS, delivery_overlap_error
from .spoken_text import MAX_DELIVERY_CHARACTERS

_MAX_PROPOSAL_EDITS = 16
_MAX_PROPOSAL_CONTROLS = 32
_MAX_LOCATOR_CHARACTERS = 2000
_REQUIRED_EDIT_KEYS = {"original", "replacement", "reason"}
_EDIT_KEYS = {"original", "replacement", "reason", "direction", "left", "right"}
_DELIVERY_KEYS = {"kind", "tag", "original", "reason", "direction", "emotion", "left", "right"}
_PAUSE_KEYS = {"kind", "duration_ms", "position", "original", "reason", "left", "right"}
_VOCALIZATION_KEYS = {"kind", "sound", "position", "original", "reason", "left", "right"}


def _plain_bounded(value, label, *, required, maximum=None, strip=True):
    if (not isinstance(value, str) or any(char in value for char in "[]<>")
            or any(unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in value)):
        raise ValueError(f"{label} must be plain text without bracket control syntax")
    if strip:
        value = value.strip()
    if required and not value.strip():
        raise ValueError(f"{label} must be a nonempty plain string")
    if maximum is not None and len(value) > maximum:
        raise ValueError(f"{label} exceeds {maximum} characters (received {len(value)})")
    return value


def _locator(raw, where):
    parts = {}
    for key in ("original", "left", "right"):
        if key == "original" or raw.get(key) is not None:
            value = raw.get(key)
            if (not isinstance(value, str) or key == "original" and not value
                    or len(value) > _MAX_LOCATOR_CHARACTERS):
                raise ValueError(f"{where}.{key} requires bounded exact source text")
            parts[key] = value
    parts.setdefault("left", "")
    parts.setdefault("right", "")
    return parts


def _resolved_span(locator, piece_text, where):
    left, original, right = locator["left"], locator["original"], locator["right"]
    composed = left + original + right
    first = piece_text.find(composed)
    if first == -1:
        raise ValueError(f"{where}: locator does not occur in the segment; copy original, left, "
                         "and right exactly from the source")
    if piece_text.find(composed, first + 1) != -1:
        raise ValueError(f"{where}: locator occurs more than once in the segment; extend left/right "
                         "context until the match is unique")
    start = first + len(left)
    return start, start + len(original)


def _position(raw, where):
    if raw.get("position") not in ("before", "after"):
        raise ValueError(f"{where}.position must be 'before' or 'after'")
    return raw["position"]


def _parse_edit(raw, piece_text, where):
    if not isinstance(raw, dict) or set(raw) - _EDIT_KEYS or not _REQUIRED_EDIT_KEYS <= set(raw):
        raise ValueError(f"{where}: each edit requires original, replacement, reason, and direction; "
                         "optional left, and right")
    locator = _locator(raw, where)
    start, end = _resolved_span(locator, piece_text, where)
    replacement = _plain_bounded(raw["replacement"], f"{where}.replacement", required=True,
                                 maximum=_MAX_LOCATOR_CHARACTERS, strip=False)
    reason = _plain_bounded(raw["reason"], f"{where}.reason", required=True, maximum=1000)
    direction = _plain_bounded(raw.get("direction", ""), f"{where}.direction", required=True, maximum=240)
    if replacement == locator["original"]:
        raise ValueError(f"{where}: an edit must change its original spelling; "
                         "omit proposals that need no change")
    return {"original": locator["original"], "replacement": replacement, "reason": reason,
            "direction": direction, "left": locator["left"], "right": locator["right"],
            "span": (start, end)}


def _parse_control(raw, piece_text, where):
    if not isinstance(raw, dict) or not isinstance(raw.get("kind"), str):
        raise ValueError(f"{where}: each control requires a kind")
    kind = raw["kind"]
    if kind == "delivery":
        if set(raw) - _DELIVERY_KEYS or not {"kind", "tag", "original", "reason"} <= set(raw):
            raise ValueError(f"{where}: delivery controls require kind, tag, original, and reason")
        tag = raw["tag"]
        if not isinstance(tag, str) or tag not in DELIVERY_TAGS:
            raise ValueError(f"{where}.tag is unsupported; use one of {', '.join(sorted(DELIVERY_TAGS))}")
        direction = _plain_bounded(raw.get("direction", ""), f"{where}.direction",
                                   required=tag == "style" and raw.get("emotion") is None, maximum=240)
        emotion = (_plain_bounded(raw["emotion"], f"{where}.emotion", required=True, maximum=80)
                   if raw.get("emotion") is not None else "")
        if emotion or tag != "style" and direction:
            direction = "; ".join(value for value in (tag if tag != "style" else "", direction, emotion) if value)
            direction = _plain_bounded(direction, f"{where}.direction", required=True, maximum=240)
            tag = "style"
        record = {"kind": "delivery", "tag": tag, "direction": direction,
                  "reason": _plain_bounded(raw["reason"], f"{where}.reason", required=True, maximum=1000)}
    elif kind == "pause":
        if set(raw) - _PAUSE_KEYS or not {"kind", "duration_ms", "position", "original", "reason"} <= set(raw):
            raise ValueError(f"{where}: pause controls require kind, duration_ms, position, original, and reason")
        duration = raw["duration_ms"]
        if type(duration) is not int or not 100 <= duration <= 5000:
            raise ValueError(f"{where}.duration_ms must be an integer from 100 through 5000")
        record = {"kind": "pause", "duration_ms": duration, "position": _position(raw, where),
                  "reason": _plain_bounded(raw["reason"], f"{where}.reason", required=True, maximum=1000)}
    elif kind == "vocalization":
        if set(raw) - _VOCALIZATION_KEYS or not {"kind", "sound", "position", "original", "reason"} <= set(raw):
            raise ValueError(f"{where}: vocalization controls require kind, sound, position, original, and reason")
        if raw["sound"] not in VOCAL_SOUNDS:
            raise ValueError(f"{where}.sound is unsupported; use one of {', '.join(sorted(VOCAL_SOUNDS))}")
        record = {"kind": "vocalization", "sound": raw["sound"], "position": _position(raw, where),
                  "reason": _plain_bounded(raw["reason"], f"{where}.reason", required=True, maximum=1000)}
    else:
        raise ValueError(f"{where}.kind is unsupported; use delivery, pause, or vocalization")
    locator = _locator(raw, where)
    return dict(record, locator=locator, span=_resolved_span(locator, piece_text, where))


def parse_proposals(payload, piece_text, where, base_direction=""):
    """Validate a segment's sparse inline proposals against its exact text.

    Returns cleaned proposals with locally resolved canonical spans, or None
    when the segment proposes nothing. Unknown shapes raise ValueError so the
    ordinary cached-request repair loop corrects them.
    """
    if payload is None:
        return None
    if not isinstance(payload, dict) or set(payload) - {"edits", "controls"}:
        raise ValueError(f"{where}: proposals must contain only edits and controls arrays")
    edits_raw = payload.get("edits", [])
    controls_raw = payload.get("controls", [])
    if not isinstance(edits_raw, list) or not isinstance(controls_raw, list):
        raise ValueError(f"{where}: proposals edits and controls must be arrays")
    if len(edits_raw) > _MAX_PROPOSAL_EDITS:
        raise ValueError(f"{where}: at most {_MAX_PROPOSAL_EDITS} edits per segment; keep proposals sparse")
    if len(controls_raw) > _MAX_PROPOSAL_CONTROLS:
        raise ValueError(f"{where}: at most {_MAX_PROPOSAL_CONTROLS} controls per segment; keep proposals sparse")
    edits = [_parse_edit(raw, piece_text, f"{where}.edits[{index}]") for index, raw in enumerate(edits_raw)]
    composed = len(base_direction.strip()) + sum(len(edit["direction"]) + 2 for edit in edits)
    if composed > MAX_DELIVERY_CHARACTERS:
        raise ValueError(f"{where}: composed delivery directions would exceed {MAX_DELIVERY_CHARACTERS} "
                         "characters; keep directions brief and proposals sparse")
    for left, right in zip(edits, edits[1:]):
        if left["span"][1] > right["span"][0]:
            raise ValueError(f"{where}: edit spans must not overlap")
    controls = [_parse_control(raw, piece_text, f"{where}.controls[{index}]")
                for index, raw in enumerate(controls_raw)]
    deliveries = sorted((control for control in controls if control["kind"] == "delivery"),
                        key=lambda control: control["span"][0])
    if (problem := delivery_overlap_error([(*control["span"], control["tag"]) for control in deliveries])):
        raise ValueError(f"{where}: {problem}")
    for edit in edits:
        covered = [control for control in deliveries
                   if control["span"][0] < edit["span"][1] and edit["span"][0] < control["span"][1]]
        if len([c for c in covered if c["tag"] == "style"]) > 1 or len([c for c in covered if c["tag"] != "style"]) > 1:
            raise ValueError(f"{where}: at most one delivery control may target a single edit span")
    events = [(control["span"][0 if control["position"] == "before" else 1],
               control["kind"], control.get("duration_ms"), control.get("sound"))
              for control in controls if control["kind"] in ("pause", "vocalization")]
    if len(events) != len(set(events)):
        raise ValueError(f"{where}: duplicate identical events at one position are not allowed")
    cleaned = {"edits": [{key: edit[key] for key in
                          ("original", "replacement", "reason", "direction", "left", "right")}
                         for edit in edits],
               "controls": [dict({key: value for key, value in control.items()
                                  if key not in ("locator", "span")}, **control["locator"])
                            for control in controls]}
    if not cleaned["edits"] and not cleaned["controls"]:
        return None
    return cleaned
