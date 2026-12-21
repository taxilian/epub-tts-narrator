"""Pure document and editing logic for the interactive published-book review UI."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .attribution_edits import apply_edits, edit_direction, edit_review, edit_speaker
from .contracts import has_assigned_speakers
from .speaker_decisions import _role_labels
from .spoken_text import build_spoken
from .text_edits import book_words, corrected


# Exact xterm-256 RGB derivation: the standard base palette, the 6x6x6 color
# cube, then the 24-step grayscale. Keeping these inputs explicit makes the
# contrast calculations independently testable without a terminal or curses.
_BASE16_RGB = (
    (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0),
    (0, 0, 128), (128, 0, 128), (0, 128, 128), (192, 192, 192),
    (128, 128, 128), (255, 0, 0), (0, 255, 0), (255, 255, 0),
    (0, 0, 255), (255, 0, 255), (0, 255, 255), (255, 255, 255),
)
_CUBE_LEVELS = (0, 95, 135, 175, 215, 255)
XTERM_RGB = _BASE16_RGB + tuple(
    (_CUBE_LEVELS[red], _CUBE_LEVELS[green], _CUBE_LEVELS[blue])
    for red in range(6) for green in range(6) for blue in range(6)
) + tuple((8 + 10 * step, 8 + 10 * step, 8 + 10 * step) for step in range(24))

# Pleasant mid-luminance choices from the eligible cube. Remaining eligible
# indices follow in numeric order, so large casts stay deterministic too.
_PREFERRED_COLORS = (
    28, 31, 33, 64, 69, 92, 99, 100, 105, 126, 129,
    135, 136, 139, 160, 165, 166, 171, 196, 201, 202,
)
def relative_luminance(rgb):
    """Return WCAG relative luminance for an sRGB 8-bit RGB triple."""
    def linear(channel):
        value = channel / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = rgb
    return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)


def contrast_ratio(foreground, background):
    """Return the WCAG contrast ratio between two sRGB RGB triples."""
    first, second = relative_luminance(foreground), relative_luminance(background)
    lighter, darker = max(first, second), min(first, second)
    return (lighter + 0.05) / (darker + 0.05)


def contrast_ok(index):
    """Return whether an xterm color is readable at 3:1 on black and white."""
    if type(index) is not int or not 0 <= index < len(XTERM_RGB):
        raise ValueError(f"xterm color index must be from 0 through {len(XTERM_RGB) - 1}")
    rgb = XTERM_RGB[index]
    return (contrast_ratio(rgb, (0, 0, 0)) >= 3.0
            and contrast_ratio(rgb, (255, 255, 255)) >= 3.0)


def _lab(rgb):
    """CIELAB (D65) of an sRGB 8-bit triple, for telling colours apart as people see them."""
    def linear(channel):
        value = channel / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
    red, green, blue = (linear(channel) for channel in rgb)
    x = (0.4124 * red + 0.3576 * green + 0.1805 * blue) / 0.95047
    y = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    z = (0.0193 * red + 0.1192 * green + 0.9505 * blue) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def _spread(candidates, chosen):
    """``candidates`` (RGB triples) in farthest-first order from ``chosen``: each next one is the colour least
    like every colour before it (CIE76), ties in the given order, so a large cast's later colours stay distinct."""
    remaining = list(dict.fromkeys(candidates))
    labs = {rgb: _lab(rgb) for rgb in remaining}

    def distance(first, second):
        return sum((a - b) ** 2 for a, b in zip(first, second))
    nearest = {rgb: min((distance(labs[rgb], _lab(other)) for other in chosen), default=float("inf"))
               for rgb in remaining}
    ordered = []
    while remaining:
        best = max(remaining, key=lambda rgb: nearest[rgb])
        ordered.append(best)
        remaining.remove(best)
        for rgb in remaining:
            nearest[rgb] = min(nearest[rgb], distance(labs[rgb], labs[best]))
    return ordered


def _readable(rgb):
    return contrast_ratio(rgb, (0, 0, 0)) >= 3.0 and contrast_ratio(rgb, (255, 255, 255)) >= 3.0


_ELIGIBLE_COLORS = tuple(index for index in range(16, len(XTERM_RGB)) if contrast_ok(index))
_PREFERRED = tuple(index for index in _PREFERRED_COLORS if contrast_ok(index))
_BY_RGB = {XTERM_RGB[index]: index for index in reversed(_ELIGIBLE_COLORS)}
_PALETTE = _PREFERRED + tuple(_BY_RGB[rgb] for rgb in _spread(
    [XTERM_RGB[index] for index in _ELIGIBLE_COLORS if index not in _PREFERRED],
    [XTERM_RGB[index] for index in _PREFERRED]))
# The web page draws the same slots in the same colours, then, past the terminal's, in more colours a
# browser can show (a 16-level grid, readable at 3:1 on black and white, farthest-first).
WEB_SLOTS = 160
_WEB_EXTRA = _spread([rgb for rgb in ((red, green, blue) for red in range(0, 256, 17) for green in range(0, 256, 17)
                                      for blue in range(0, 256, 17)) if _readable(rgb) and rgb not in _BY_RGB],
                     [XTERM_RGB[index] for index in _PALETTE])[:WEB_SLOTS - len(_PALETTE)]


def palette(n):
    """Return n deterministic, dual-background-readable xterm color indices."""
    if type(n) is not int or n < 0:
        raise ValueError("Palette size must be a nonnegative integer")
    return [_PALETTE[index % len(_PALETTE)] for index in range(n)]


def web_palette():
    """The web page's colour per slot (hex): the terminal's colours in the same slots, then more."""
    rgbs = [XTERM_RGB[index] for index in _PALETTE] + list(_WEB_EXTRA)
    return ["#%02x%02x%02x" % rgb for rgb in rgbs]


def role_line_counts(document):
    """``{role_id: passages it speaks or reads}`` over the whole book (each speaker of a joint line counts)."""
    counts = Counter()
    for segment in document["segments"]:
        for role_id in _role_ids(segment):
            counts[role_id] += 1
    return dict(counts)


def main_narrator(document, counts=None):
    """The role that reads the book's narration: ``narrator_main`` when the book has it, else the narration role
    with the most passages; None without one."""
    from .narrator_review import MAIN
    narration = [role["id"] for role in document["cast"]["roles"] if role.get("kind") == "narration"]
    if MAIN in narration:
        return MAIN
    counts = role_line_counts(document) if counts is None else counts
    return max(narration, key=lambda role_id: counts.get(role_id, 0), default=None)


def ranked_roles(roles, counts):
    """``roles`` with the most-heard first (``counts``: ``role_line_counts``), ties and unheard ones in their
    given order, so the speakers heard most get the most distinct colours."""
    roles = list(roles)
    return sorted(roles, key=lambda role: -counts.get(role.get("role_id", role.get("id")), 0))


# How every review screen writes speakers (the passage list, the speaker screen's story and menu,
# verify-attribution's findings, the curses view): one colour per character in the order ``role_colors``
# is given, narrators in italics without a colour (narration reads plainly), several said together joined
# by ``JOINER``, none at all ``UNASSIGNED``.
NARRATION_STYLE = "italic"
UNASSIGNED_STYLE = "bold red"
UNASSIGNED = "Unassigned"
JOINER = " & "


def role_slots(roles, main=None):
    """``{role_id: colour slot, or None}`` for ``roles`` (dicts with ``id`` or ``role_id`` and ``kind``) in the
    order that fixes their colours (``ranked_roles`` in the review). A narrator has no slot, except, when the
    book's narrator ``main`` is named, the other narration readers (a viewpoint narrator, a first-person
    teller), whose slots tint their narration so a change of teller shows."""
    slots, taken = {}, 0
    for role in roles:
        role_id = role.get("role_id", role.get("id"))
        if role.get("kind") == "narration" and (main is None or role_id == main):
            slots[role_id] = None
            continue
        slots[role_id] = taken
        taken += 1
    return slots


def role_colors(roles, main=None):
    """``{role_id: xterm colour index, or None for a narrator}`` (``role_slots``): the cast's, then earlier books'
    characters, then new ones made in this review, in the order given."""
    slots = role_slots(roles, main)
    colors = palette(sum(slot is not None for slot in slots.values()))
    return {role_id: None if slot is None else colors[slot] for role_id, slot in slots.items()}


def role_styles(roles, main=None):
    """Rich style text by role ID (``role_colors``): ``color(N)``, ``NARRATION_STYLE`` for the narrator, and
    ``italic color(N)`` for another narration reader."""
    kinds = {role.get("role_id", role.get("id")): role.get("kind") for role in roles}
    return {role_id: NARRATION_STYLE if color is None
            else (f"{NARRATION_STYLE} color({color})" if kinds.get(role_id) == "narration" else f"color({color})")
            for role_id, color in role_colors(roles, main).items()}


def _role_ids(segment):
    if not has_assigned_speakers(segment):
        return []
    if "simultaneous_speakers" in segment:
        return [speaker["role_id"] for speaker in segment["simultaneous_speakers"]]
    return [segment["role_id"]]


def segment_voices(document, segment):
    """The voice IDs a passage is read in: its speakers' voices (each simultaneous speaker's too)."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    found = [roles[role_id]["voice_id"] for role_id in _role_ids(segment) if role_id in roles]
    found += [speaker["voice_id"] for speaker in segment.get("simultaneous_speakers", []) if speaker.get("voice_id")]
    if segment.get("voice_id"):
        found.append(segment["voice_id"])
    return set(found)


def voice_line_counts(document):
    """``{voice_id: passages read in that voice}`` over the whole book."""
    counts = {}
    for segment in document["segments"]:
        for voice_id in segment_voices(document, segment):
            counts[voice_id] = counts.get(voice_id, 0) + 1
    return counts


def _labels(document):
    return _role_labels(document["cast"]["roles"],
                        {row["id"]: row for row in document["cast"]["characters"]},
                        document["source"]["book"], document["cast"]["voices"])


def _needs_review(segment):
    attribution = segment["attribution"]
    return bool(attribution["review_required"] or attribution["basis"] == "unresolved")


def _chapter_spans(document):
    """Return (partition, sequence_start, segments) per rendered chapter.

    Source chapters are EPUB resources that may hold several story chapters;
    ``script_partitions`` defines the boundaries the exported scripts and the
    rendered M4B actually use, so the review UI navigates those, not the
    raw spine chapters.
    """
    from .chapter_partitions import script_partitions
    segments = document["segments"]
    spans = []
    cursor = 0
    for partition in script_partitions(document):
        block_ids = set(partition["block_ids"])
        start = cursor
        while cursor < len(segments) and segments[cursor]["block_id"] in block_ids:
            cursor += 1
        spans.append((partition, start, segments[start:cursor]))
    return spans


def toc(document):
    """Summarize passages and outstanding review work per rendered chapter.

    Chapters with no passages are hidden from the list; each kept row's ``id``
    stays the original partition index so render chapter numbers, failure
    linkage, and playback keep matching the exported scripts and the M4B.
    """
    rows = []
    for index, (partition, _, chapter_segments) in enumerate(_chapter_spans(document)):
        if not chapter_segments:
            continue
        rows.append({
            "id": index,
            "title": partition["title"],
            "passage_count": len(chapter_segments),
            "review_count": sum(_needs_review(segment) for segment in chapter_segments),
            "unassigned_count": sum(not has_assigned_speakers(segment) for segment in chapter_segments),
        })
    return rows


def ignored_empty_chapters(document, ignored):
    """Return rows for ignored chapters that have no passages.

    ``toc`` hides zero-passage chapters, but an explicit ignore must stay
    visible so it can be restored; the app lists these rows in show-ignored
    mode with the same original partition ids.
    """
    ignored = frozenset(ignored)
    rows = []
    for index, (partition, _, chapter_segments) in enumerate(_chapter_spans(document)):
        if chapter_segments or index not in ignored:
            continue
        rows.append({"id": index, "title": partition["title"], "passage_count": 0,
                     "review_count": 0, "unassigned_count": 0})
    return rows


def passages(document, chapter_index):
    """Return display rows in global script order for one rendered chapter."""
    labels = _labels(document)
    slots = {role["id"]: index for index, role in enumerate(document["cast"]["roles"])}
    _, start, chapter_segments = _chapter_spans(document)[chapter_index]
    rows = []
    for sequence, segment in enumerate(chapter_segments, start):
        role_ids = _role_ids(segment)
        speaker_labels = [labels[role_id] for role_id in role_ids]
        fixed = corrected(segment)
        rows.append({
            "segment_id": segment["id"],
            # A passage a person corrected is listed with the words it now says (``text_edits``).
            "text": build_spoken(segment)[0] if fixed else segment["text"],
            "corrected": fixed,
            "kind": segment["kind"],
            "from_label": JOINER.join(speaker_labels) if speaker_labels else UNASSIGNED,
            "speaker_labels": speaker_labels,
            "role_ids": role_ids,
            "role_index": slots[role_ids[0]] if role_ids else None,
            "role_indices": [slots[role_id] for role_id in role_ids],
            "review_required": _needs_review(segment),
            "basis": segment["attribution"]["basis"],
            "sequence": sequence,
        })
    return rows


def metadata(document, segment_id) -> dict:
    """Return the complete display/edit metadata for one segment."""
    labels = _labels(document)
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    blocks = {block["id"]: block for block in document["source"]["blocks"]}
    for sequence, segment in enumerate(document["segments"]):
        if segment["id"] != segment_id:
            continue
        role_ids = _role_ids(segment)
        voice_ids = [roles[role_id]["voice_id"] for role_id in role_ids]
        controls = segment.get("performance_controls", {}).get("controls", [])
        speakers = [{"role_id": role_id, "voice_id": roles[role_id]["voice_id"],
                     "label": labels[role_id],
                     "voice_description": voices[roles[role_id]["voice_id"]]["description"]}
                    for role_id in role_ids]
        result = {
            "id": segment["id"],
            "block_id": segment["block_id"],
            "chapter_id": blocks[segment["block_id"]]["chapter_id"],
            "offsets": {"start": segment["start"], "end": segment["end"]},
            "sequence": sequence,
            "kind": segment["kind"],
            "text": segment["text"],
            # What is read aloud; a person's correction (``text_edits``) also keeps the book's words.
            "spoken_text": build_spoken(segment)[0],
            "corrected": corrected(segment),
            **({"book_text": book_words(segment)} if corrected(segment) else {}),
            "speaker_labels": [speaker["label"] for speaker in speakers],
            "role_ids": role_ids,
            "voice_ids": voice_ids,
            "voice_descriptions": [speaker["voice_description"] for speaker in speakers],
            "speakers": speakers,
            "attribution": deepcopy(segment["attribution"]),
            "delivery": deepcopy(segment["delivery"]),
            "performance_controls": {
                "total": len(controls),
                "kinds": dict(Counter(control["kind"] for control in controls)),
            },
            "editable": ["speaker", "direction", "review_required", "text", "controls"],
        }
        if "simultaneous_speakers" in segment:
            result["simultaneous_speakers"] = deepcopy(segment["simultaneous_speakers"])
        core = {"id", "block_id", "start", "end", "text", "kind", "role_id", "voice_id",
                "attribution", "delivery", "performance_controls", "simultaneous_speakers"}
        if result["corrected"]:
            core |= {"spoken_text", "speech_normalization"}  # shown as the corrected words beside the book's
        result["additional"] = {key: deepcopy(value) for key, value in segment.items() if key not in core}
        return result
    raise ValueError(f"Unknown segment id: {segment_id}")




