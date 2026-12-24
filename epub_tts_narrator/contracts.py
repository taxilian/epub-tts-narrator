"""Validate the portable, source-preserving handoff to an audio renderer.

Offsets are Python/Unicode character offsets into extracted block text, with an
inclusive ``start`` and exclusive ``end``.  Validation deliberately accepts extra
metadata, while checking all fields that affect source fidelity or voice choice.
"""

from __future__ import annotations

from typing import Any
import re

from .speech_traits import validate_speech_traits


FORMAT = "epub-audiobook-analysis"
VERSION = 1
SEGMENT_KINDS = {"narration", "dialogue", "thought", "letter", "heading", "other"}
# Kinds a character says: speech, thought, and written text read aloud.
SPOKEN_KINDS = frozenset({"dialogue", "thought", "letter"})
ATTRIBUTION_BASES = {"explicit", "context", "unresolved", "user"}
# A lasting change to a character's own voice is a derived voice; equipment heard
# over an unchanged voice is an audio preset applied to accepted speech.
VOICE_CHANGE_KINDS = ("age", "condition")
VOICE_EFFECT_PRESETS = ("helmet", "radio", "vocoder", "pa", "phone", "underwater")
# The space a line is heard in when the narration says its voice rings there (``speech_cues.line_space``).
LINE_SPACES = ("small_room", "hall", "vast")
# How a line meets the spoken line before it when different words are said at once (``line_overlaps``).
LINE_OVERLAPS = ("together", "interrupt")
# A changed voice's optional name and other names (``derived_from.name``/``aliases``).
CHANGED_VOICE_NAME = 80
CHANGED_VOICE_ALIASES = 20


class _Validator:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.blocks: dict[str, dict[str, Any]] = {}

    def error(self, path: str, message: str) -> None:
        self.errors.append(f"{path}: {message}")

    def object(self, value: Any, path: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            self.error(path, "must be an object")
            return {}
        return value

    def array(self, value: Any, path: str, *, nonempty: bool = False) -> list[Any]:
        if not isinstance(value, list):
            self.error(path, "must be an array")
            return []
        if nonempty and not value:
            self.error(path, "must not be empty")
        return value

    def string(self, value: Any, path: str, *, nonempty: bool = True) -> bool:
        if not isinstance(value, str):
            self.error(path, "must be a string")
            return False
        if nonempty and not value.strip():
            self.error(path, "must not be empty")
            return False
        return True

    def nullable_string(self, value: Any, path: str) -> bool:
        return value is None or self.string(value, path)

    def choice(self, value: Any, options: set[str], path: str) -> bool:
        if not isinstance(value, str) or value not in options:
            self.error(path, f"must be one of {', '.join(sorted(options))}")
            return False
        return True

    def boolean(self, value: Any, path: str) -> bool:
        if not isinstance(value, bool):
            self.error(path, "must be a boolean")
            return False
        return True

    def strings(self, value: Any, path: str) -> list[str]:
        items = self.array(value, path)
        return [item for i, item in enumerate(items) if self.string(item, f"{path}[{i}]")]

    def entries(
        self, value: Any, path: str, *, nonempty: bool = False
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        items = self.array(value, path, nonempty=nonempty)
        records = []
        indexed = {}
        for i, item in enumerate(items):
            record = self.object(item, f"{path}[{i}]")
            records.append(record)
            identifier = record.get("id")
            if self.string(identifier, f"{path}[{i}].id"):
                if identifier in indexed:
                    self.error(f"{path}[{i}].id", f"duplicate ID {identifier!r}")
                else:
                    indexed[identifier] = record
        return records, indexed

    def reference(self, value: Any, index: dict[str, Any], path: str) -> bool:
        if not self.string(value, path):
            return False
        if value not in index:
            self.error(path, f"unknown reference {value!r}")
            return False
        return True

    def evidence(self, value: Any, path: str, *, required: bool = False) -> None:
        items = self.array(value, path, nonempty=required)
        for i, item in enumerate(items):
            entry_path = f"{path}[{i}]"
            entry = self.object(item, entry_path)
            valid_block = self.reference(entry.get("block_id"), self.blocks, f"{entry_path}.block_id")
            valid_quote = self.string(entry.get("quote"), f"{entry_path}.quote")
            if valid_block and valid_quote:
                text = self.blocks[entry["block_id"]].get("text")
                if isinstance(text, str) and entry["quote"] not in text:
                    message = "must be an exact substring of the referenced block"
                    candidates = list(re.finditer(re.escape(entry["quote"]), text, re.IGNORECASE))
                    if len(candidates) == 1:
                        message += "; exact source spelling starts with " + repr(candidates[0].group(0)[:240])
                    self.error(f"{entry_path}.quote", message)

    def source(self, value: Any) -> None:
        source = self.object(value, "source")
        book = self.object(source.get("book"), "source.book")
        self.string(book.get("id"), "source.book.id")
        self.string(book.get("title"), "source.book.title")
        self.strings(book.get("authors"), "source.book.authors")
        if "language" not in book:
            self.error("source.book.language", "is required (string or null)")
        self.nullable_string(book.get("language"), "source.book.language")
        chapters, chapter_index = self.entries(source.get("chapters"), "source.chapters", nonempty=True)
        blocks, self.blocks = self.entries(source.get("blocks"), "source.blocks", nonempty=True)
        self.block_records = blocks
        self.array(source.get("exclusions"), "source.exclusions")
        self.strings(source.get("warnings"), "source.warnings")
        self.string(source.get("extraction_policy"), "source.extraction_policy")
        from .chapter_range import validate as validate_chapter_range
        validate_chapter_range(source, self.error)

        chapter_order: list[str] = []
        membership: dict[str, str] = {}
        for i, chapter in enumerate(chapters):
            path = f"source.chapters[{i}]"
            self.string(chapter.get("title"), f"{path}.title")
            self.string(chapter.get("source_href"), f"{path}.source_href")
            ids = self.strings(chapter.get("block_ids"), f"{path}.block_ids")
            chapter_id = chapter.get("id")
            for j, block_id in enumerate(ids):
                self.reference(block_id, self.blocks, f"{path}.block_ids[{j}]")
                if block_id in membership:
                    self.error(f"{path}.block_ids[{j}]", "block belongs to more than one chapter position")
                membership[block_id] = chapter_id
                chapter_order.append(block_id)

        block_order = []
        for i, block in enumerate(blocks):
            path = f"source.blocks[{i}]"
            block_id = block.get("id")
            if isinstance(block_id, str):
                block_order.append(block_id)
            self.reference(block.get("chapter_id"), chapter_index, f"{path}.chapter_id")
            self.string(block.get("text"), f"{path}.text")
            location = self.object(block.get("source"), f"{path}.source")
            self.string(location.get("href"), f"{path}.source.href")
            self.string(location.get("tag"), f"{path}.source.tag")
            if "element_id" not in location:
                self.error(f"{path}.source.element_id", "is required (string or null)")
            self.nullable_string(location.get("element_id"), f"{path}.source.element_id")
            if isinstance(block_id, str):
                if block_id not in membership:
                    self.error(f"{path}.id", "block is missing from chapter block_ids")
                elif membership[block_id] != block.get("chapter_id"):
                    self.error(f"{path}.chapter_id", "does not match the chapter containing this block")
        if chapter_order != block_order:
            self.error("source.chapters", "chapter block_ids must reproduce source.blocks in exactly the same order")

    def cast(self, value: Any) -> dict[str, dict[str, Any]]:
        cast = self.object(value, "cast")
        characters, character_index = self.entries(cast.get("characters"), "cast.characters")
        roles, role_index = self.entries(cast.get("roles"), "cast.roles")
        voices, voice_index = self.entries(cast.get("voices"), "cast.voices")
        character_voices: dict[str, str] = {}
        for i, character in enumerate(characters):
            path = f"cast.characters[{i}]"
            self.string(character.get("name"), f"{path}.name")
            self.strings(character.get("aliases"), f"{path}.aliases")
            self.string(character.get("description"), f"{path}.description")
            self.evidence(character.get("evidence"), f"{path}.evidence")
            voice_id = character.get("voice_id")
            if self.reference(voice_id, voice_index, f"{path}.voice_id"):
                if voice_id in character_voices:
                    self.error(f"{path}.voice_id", "distinct characters must have distinct voice IDs")
                character_voices[voice_id] = character.get("id")
        from .ensembles import validate_group, validate_voices
        for i, character in enumerate(characters):
            if "group" in character:
                validate_group(self, character, f"cast.characters[{i}].group", character_index)
        self.group_voices = {character.get("voice_id") for character in characters
                             if "group" in character and isinstance(character.get("voice_id"), str)}

        for i, role in enumerate(roles):
            path = f"cast.roles[{i}]"
            self.choice(role.get("kind"), {"narration", "dialogue"}, f"{path}.kind")
            self.string(role.get("description"), f"{path}.description")
            self.reference(role.get("voice_id"), voice_index, f"{path}.voice_id")
            if "character_id" not in role:
                self.error(f"{path}.character_id", "is required (string or null)")
            character_id = role.get("character_id")
            if character_id is not None and self.reference(character_id, character_index, f"{path}.character_id"):
                own = character_index[character_id].get("voice_id")
                role_voice = role.get("voice_id")
                derived = voice_index.get(role_voice, {}).get("derived_from") if isinstance(role_voice, str) else None
                if (role.get("kind") == "dialogue" and role.get("voice_id") != own
                        and not (isinstance(derived, dict) and derived.get("voice_id") == own)):
                    self.error(f"{path}.voice_id", "dialogue role voice must match its character voice or a voice derived from it")

        for i, voice in enumerate(voices):
            path = f"cast.voices[{i}]"
            self.string(voice.get("description"), f"{path}.description")
            if "speechTraits" in voice:
                try:
                    validate_speech_traits(voice["speechTraits"])
                except ValueError as error:
                    self.error(f"{path}.speechTraits", str(error).removeprefix("speechTraits "))
            traits = self.array(voice.get("traits"), f"{path}.traits")
            for j, value in enumerate(traits):
                trait_path = f"{path}.traits[{j}]"
                trait = self.object(value, trait_path)
                self.string(trait.get("name"), f"{trait_path}.name")
                self.string(trait.get("value"), f"{trait_path}.value")
                self.choice(trait.get("basis"), {"text", "casting"}, f"{trait_path}.basis")
                self.evidence(trait.get("evidence"), f"{trait_path}.evidence", required=trait.get("basis") == "text")
            if "origin" in voice:
                # Where the voice came from: the passage that made it (voice_origins.py).
                from .voice_origins import validate as validate_origin
                validate_origin(self, voice, f"{path}.origin")
        for i, voice in enumerate(voices):
            if "derived_from" not in voice:
                continue
            path = f"cast.voices[{i}].derived_from"
            derived = self.object(voice["derived_from"], path)
            base = derived.get("voice_id")
            if self.reference(base, voice_index, f"{path}.voice_id"):
                if base == voice.get("id") or "derived_from" in voice_index[base]:
                    self.error(f"{path}.voice_id", "must name a base voice that is not itself derived")
            self.choice(derived.get("kind"), set(VOICE_CHANGE_KINDS), f"{path}.kind")
            if self.string(derived.get("instruction"), f"{path}.instruction") and len(derived["instruction"]) > 240:
                self.error(f"{path}.instruction", "must be at most 240 characters")
            # A changed voice inherited from an earlier book cannot cite this book.
            self.evidence(derived.get("evidence"), f"{path}.evidence", required="series_origin" not in voice)
            if "through_end" in derived and type(derived["through_end"]) is not bool:
                self.error(f"{path}.through_end", "must be a boolean")
            # Semitones the base recording is shifted before cloning (voice_pitch; 0 = decided unshifted).
            if "pitch" in derived and (type(derived["pitch"]) is not int or abs(derived["pitch"]) > 12):
                self.error(f"{path}.pitch", "must be a whole number of semitones from -12 to 12")
            # A changed voice the book names (an inner dragon called "Teeth"): its own name and other names.
            names = []
            if "name" in derived:
                if self.string(derived["name"], f"{path}.name") and (
                        len(derived["name"]) > CHANGED_VOICE_NAME or derived["name"] != derived["name"].strip()):
                    self.error(f"{path}.name", f"must be at most {CHANGED_VOICE_NAME} characters without "
                                               "leading or trailing spaces")
                names.append(derived["name"])
            if "aliases" in derived:
                if "name" not in derived:
                    self.error(f"{path}.aliases", "needs a name")
                aliases = self.strings(derived["aliases"], f"{path}.aliases")
                if len(derived["aliases"]) > CHANGED_VOICE_ALIASES:
                    self.error(f"{path}.aliases", f"must have at most {CHANGED_VOICE_ALIASES} names")
                if any(len(alias) > CHANGED_VOICE_NAME or alias != alias.strip() for alias in aliases):
                    self.error(f"{path}.aliases", f"must be names of at most {CHANGED_VOICE_NAME} characters "
                                                  "without leading or trailing spaces")
                names.extend(aliases)
            if len({name.casefold() for name in names if isinstance(name, str)}) != len(names):
                self.error(path, "name and aliases must be distinct")
        validate_voices(self, voices, voice_index, character_voices,
                        {role.get("voice_id") for role in roles
                         if role.get("kind") == "narration" and isinstance(role.get("voice_id"), str)})
        self.voice_index = voice_index
        return role_index

    def segments(self, value: Any, roles: dict[str, dict[str, Any]]) -> None:
        segments, _ = self.entries(value, "segments", nonempty=True)
        block_positions = {block_id: i for i, block_id in enumerate(self.blocks)}
        coverage = {block_id: 0 for block_id in self.blocks}
        last_position = -1
        for i, segment in enumerate(segments):
            path = f"segments[{i}]"
            block_id = segment.get("block_id")
            valid_block = self.reference(block_id, self.blocks, f"{path}.block_id")
            valid_text = self.string(segment.get("text"), f"{path}.text", nonempty=False)
            self.choice(segment.get("kind"), SEGMENT_KINDS, f"{path}.kind")
            start, end = segment.get("start"), segment.get("end")
            valid_offsets = True
            for label, offset in (("start", start), ("end", end)):
                if type(offset) is not int or offset < 0:
                    self.error(f"{path}.{label}", "must be a nonnegative integer (not boolean)")
                    valid_offsets = False
            if valid_offsets and end <= start:
                self.error(path, "end must be greater than start")
                valid_offsets = False
            if valid_block:
                position = block_positions[block_id]
                if position < last_position:
                    self.error(f"{path}.block_id", "segments must follow source block order")
                last_position = max(last_position, position)
                source_text = self.blocks[block_id].get("text")
                if valid_offsets:
                    if start != coverage[block_id]:
                        self.error(f"{path}.start", f"must be {coverage[block_id]} for contiguous block coverage")
                    coverage[block_id] = end
                    if isinstance(source_text, str):
                        if end > len(source_text):
                            self.error(f"{path}.end", "exceeds source block length")
                        if valid_text and segment["text"] != source_text[start:end]:
                            self.error(f"{path}.text", "must exactly match source block text at [start:end]")

            if "voice_effect" in segment:
                effect = self.object(segment["voice_effect"], f"{path}.voice_effect")
                self.choice(effect.get("preset"), set(VOICE_EFFECT_PRESETS), f"{path}.voice_effect.preset")
                self.evidence(effect.get("evidence"), f"{path}.voice_effect.evidence", required=True)
                if segment.get("kind") != "dialogue":
                    self.error(f"{path}.voice_effect", "applies only to dialogue segments")
            if "voice_space" in segment:
                space = self.object(segment["voice_space"], f"{path}.voice_space")
                # The text's rule records no basis; a person's choice (``basis: "user"``) may say "none".
                person = space.get("basis") == "user"
                if "basis" in space:
                    self.choice(space["basis"], {"analysis", "user"}, f"{path}.voice_space.basis")
                self.choice(space.get("space"), set(LINE_SPACES) | ({"none"} if person else set()),
                            f"{path}.voice_space.space")
                self.evidence(space.get("evidence"), f"{path}.voice_space.evidence", required=not person)
                if segment.get("kind") != "dialogue":
                    self.error(f"{path}.voice_space", "applies only to dialogue segments")
            if "person_choices" in segment:
                # Fields of this line a person chose or removed (``person_choices``).
                from .person_choices import FIELDS as PERSON_FIELDS
                choices = segment["person_choices"]
                if (not isinstance(choices, list) or not choices or len(set(choices)) != len(choices)
                        or any(name not in PERSON_FIELDS for name in choices)):
                    self.error(f"{path}.person_choices",
                               f"must be a non-empty list of distinct names from {', '.join(PERSON_FIELDS)}")
            if "overlap" in segment:
                overlap = self.object(segment["overlap"], f"{path}.overlap")
                self.choice(overlap.get("basis"), {"analysis", "user"}, f"{path}.overlap.basis")
                # A person may keep two lines apart ("none"); the text's rule only ever finds an overlap.
                self.choice(overlap.get("mode"), set(LINE_OVERLAPS) | ({"none"} if overlap.get("basis") == "user" else set()),
                            f"{path}.overlap.mode")
                self.evidence(overlap.get("evidence"), f"{path}.overlap.evidence",
                              required=overlap.get("basis") == "analysis")
                if segment.get("kind") != "dialogue":
                    self.error(f"{path}.overlap", "applies only to dialogue segments")
            delivery = self.object(segment.get("delivery"), f"{path}.delivery")
            self.string(delivery.get("direction"), f"{path}.delivery.direction", nonempty=False)
            self.evidence(delivery.get("evidence"), f"{path}.delivery.evidence")
            bracket_spans = self.bracket_spans.get(block_id, []) if isinstance(block_id, str) else []
            if self.require_bracket_delivery and valid_offsets:
                overlaps_brackets = any(span["start"] < end and span["end"] > start for span in bracket_spans)
                if overlaps_brackets and "performance" not in segment:
                    self.error(f"{path}.performance", "required for source bracket text under bracket delivery policy")
            spoken_form = None
            if "speech_normalization" in segment:
                from .spoken_text import build_spoken, effective_delivery
                self.string(segment.get("spoken_text"), f"{path}.spoken_text", nonempty=False)
                try:
                    spoken_form = build_spoken(segment)[0]
                    effective_delivery(segment)
                except ValueError as exc:
                    self.error(f"{path}.speech_normalization", str(exc))
            if "performance_controls" in segment and valid_text:
                if spoken_form is None and "speech_normalization" in segment:
                    pass  # the underlying normalization errors are already reported above
                else:
                    from .performance_plan import validate_performance
                    from .spoken_text import build_spoken
                    try:
                        validate_performance(segment["performance_controls"],
                                             spoken_form if spoken_form is not None
                                             else build_spoken(segment)[0])
                    except ValueError as exc:
                        self.error(f"{path}.performance_controls", str(exc))
            if ("performance" in segment or ("spoken_text" in segment and "speech_normalization" not in segment
                    and not ("performance_controls" in segment and segment.get("spoken_text") == segment.get("text")))):
                if not self.require_bracket_delivery:
                    self.error(f"{path}.performance", "requires provenance.bracket_delivery")
                performance = self.object(segment.get("performance"), f"{path}.performance")
                self.choice(performance.get("kind"), {"bracketed"}, f"{path}.performance.kind")
                self.choice(performance.get("delimiters"), {"omit"}, f"{path}.performance.delimiters")
                self.string(performance.get("direction"), f"{path}.performance.direction")
                if performance.get("direction") != self.bracket_direction:
                    self.error(f"{path}.performance.direction", "must match provenance bracket delivery direction")
                self.string(performance.get("group_id"), f"{path}.performance.group_id")
                for flag in ("enter", "exit"):
                    self.boolean(performance.get(flag), f"{path}.performance.{flag}")
                self.string(segment.get("spoken_text"), f"{path}.spoken_text", nonempty=False)
                from .performance import delimiters
                if (valid_text and "speech_normalization" not in segment
                        and segment.get("spoken_text") != segment["text"].translate(
                            str.maketrans("", "", delimiters(self.bracket_version)))):
                    self.error(f"{path}.spoken_text", "may only omit bracket delimiters from exact text")
                enclosing = next((span for span in bracket_spans
                                  if valid_offsets and span["start"] <= start < end <= span["end"]), None)
                if enclosing is None:
                    self.error(f"{path}.performance", "must be within a balanced source bracket group")
                else:
                    expected = {"group_id": enclosing["group_id"],
                                "enter": enclosing["first"] and start == enclosing["start"],
                                "exit": enclosing["last"] and end == enclosing["end"]}
                    for key, value in expected.items():
                        if performance.get(key) != value:
                            self.error(f"{path}.performance.{key}", "must match source bracket boundaries")
            attribution = self.object(segment.get("attribution"), f"{path}.attribution")
            self.choice(attribution.get("basis"), ATTRIBUTION_BASES, f"{path}.attribution.basis")
            self.string(attribution.get("reason"), f"{path}.attribution.reason")
            self.evidence(attribution.get("evidence"), f"{path}.attribution.evidence")
            self.boolean(attribution.get("review_required"), f"{path}.attribution.review_required")
            candidates = self.strings(attribution.get("candidates"), f"{path}.attribution.candidates")
            for j, candidate in enumerate(candidates):
                self.reference(candidate, roles, f"{path}.attribution.candidates[{j}]")
            if attribution.get("basis") == "unresolved" and attribution.get("review_required") is not True:
                self.error(f"{path}.attribution.review_required", "must be true for unresolved attribution")
            if "role_id" not in segment:
                self.error(f"{path}.role_id", "is required (string or null)")
            if "voice_id" not in segment:
                self.error(f"{path}.voice_id", "is required (string or null)")
            role_id, voice_id = segment.get("role_id"), segment.get("voice_id")
            if "ensemble" in segment or "simultaneous_mode" in segment:
                from .ensembles import validate_segment
                validate_segment(self, segment, path, self.voice_index, getattr(self, "group_voices", set()))
            if "simultaneous_speakers" in segment:
                performers = segment["simultaneous_speakers"]
                if role_id is not None or voice_id is not None:
                    self.error(path, "simultaneous speakers require null primary role_id and voice_id")
                if segment.get("kind") not in SPOKEN_KINDS:
                    self.error(f"{path}.kind", "simultaneous speakers require dialogue, thought, or letter text")
                if attribution.get("basis") not in {"explicit", "context", "user"}:
                    self.error(f"{path}.attribution.basis", "simultaneous speakers must be resolved, not alternative candidates")
                if attribution.get("review_required") is not False or candidates:
                    self.error(f"{path}.attribution", "simultaneous speakers require review_required=false and no alternative candidates")
                if attribution.get("basis") != "user" and not attribution.get("evidence"):
                    self.error(f"{path}.attribution.evidence", "simultaneous speakers require source evidence of joint delivery")
                if not isinstance(performers, list) or len(performers) < 2:
                    self.error(f"{path}.simultaneous_speakers", "must contain at least two distinct speakers")
                    performers = []
                used_roles, used_voices = set(), set()
                for j, performer in enumerate(performers):
                    at = f"{path}.simultaneous_speakers[{j}]"
                    if not isinstance(performer, dict) or set(performer) != {"role_id", "voice_id"}:
                        self.error(at, "must contain exactly role_id and voice_id")
                        continue
                    rid, vid = performer["role_id"], performer["voice_id"]
                    valid_role = self.reference(rid, roles, f"{at}.role_id")
                    valid_voice = self.reference(vid, self.voice_index, f"{at}.voice_id")
                    if valid_role:
                        if roles[rid].get("kind") != "dialogue":
                            self.error(f"{at}.role_id", "must be an existing dialogue role")
                        if vid != roles[rid].get("voice_id"):
                            self.error(f"{at}.voice_id", "must match the selected role voice")
                        if rid in used_roles:
                            self.error(f"{at}.role_id", "simultaneous speaker roles must be distinct")
                        used_roles.add(rid)
                    if valid_voice:
                        if vid in used_voices:
                            self.error(f"{at}.voice_id", "simultaneous speaker voices must be distinct")
                        used_voices.add(vid)
            elif role_id is None:
                if voice_id is not None:
                    self.error(f"{path}.voice_id", "must be null when role_id is null")
                if attribution.get("basis") != "unresolved":
                    self.error(f"{path}.attribution.basis", "must be unresolved when role_id is null")
                if attribution.get("review_required") is not True:
                    self.error(f"{path}.attribution.review_required", "must be true when role_id is null")
            else:
                valid_role = self.reference(role_id, roles, f"{path}.role_id")
                self.reference(voice_id, self.voice_index, f"{path}.voice_id")
                if valid_role and voice_id != roles[role_id].get("voice_id"):
                    self.error(f"{path}.voice_id", "must match the selected role voice")

        for block_id, block in self.blocks.items():
            text = block.get("text")
            if isinstance(text, str) and coverage[block_id] != len(text):
                self.error("segments", f"block {block_id!r} is not fully covered ({coverage[block_id]}/{len(text)} characters)")

    def validate(self, document: Any) -> list[str]:
        doc = self.object(document, "document")
        if doc.get("format") != FORMAT:
            self.error("format", f"must be {FORMAT!r}")
        if type(doc.get("version")) is not int or doc.get("version") != VERSION:
            self.error("version", f"must be integer {VERSION}")
        self.source(doc.get("source"))
        provenance = doc.get("provenance")
        self.require_bracket_delivery = isinstance(provenance, dict) and "bracket_delivery" in provenance
        self.bracket_spans = {}
        self.bracket_direction = None
        bracket_warnings = None
        self.bracket_version = 1
        if self.require_bracket_delivery:
            saved = provenance["bracket_delivery"]
            if isinstance(saved, dict) and type(saved.get("version")) is int and saved["version"] in (1, 2):
                self.bracket_version = saved["version"]
        if not self.errors:
            from .performance import bracket_ranges
            self.bracket_spans, bracket_warnings = bracket_ranges(doc["source"], version=self.bracket_version)
        if self.require_bracket_delivery:
            marker = self.object(provenance["bracket_delivery"], "provenance.bracket_delivery")
            if type(marker.get("version")) is not int or marker.get("version") not in (1, 2):
                self.error("provenance.bracket_delivery.version", "must be integer 1 or 2")
            self.choice(marker.get("basis"), {"source_delimiters"}, "provenance.bracket_delivery.basis")
            self.string(marker.get("direction"), "provenance.bracket_delivery.direction")
            self.bracket_direction = marker.get("direction")
            group_count = len({span["group_id"] for spans in self.bracket_spans.values() for span in spans})
            if type(marker.get("groups")) is not int or marker.get("groups") != group_count:
                self.error("provenance.bracket_delivery.groups", "must match balanced source bracket group count")
            self.array(marker.get("warnings"), "provenance.bracket_delivery.warnings")
            if bracket_warnings is not None and marker.get("warnings") != bracket_warnings:
                self.error("provenance.bracket_delivery.warnings", "must match unmatched source bracket warnings")
        roles = self.cast(doc.get("cast"))
        self.segments(doc.get("segments"), roles)
        rows = doc.get("segments") if isinstance(doc.get("segments"), list) else []
        if any(isinstance(row, dict) and "murmur" in row for row in rows):
            from .ensembles import validate_murmurs
            validate_murmurs(self, doc)
        issues, _ = self.entries(doc.get("issues"), "issues")
        for i, issue in enumerate(issues):
            path = f"issues[{i}]"
            for field in ("kind", "target", "reason"):
                self.string(issue.get(field), f"{path}.{field}")
            self.boolean(issue.get("resolved"), f"{path}.resolved")
        self.object(doc.get("provenance"), "provenance")
        return self.errors


def validate_document(document: Any) -> list[str]:
    """Return structural/fidelity errors without trusting supplied readiness flags.

    A valid document may still have unassigned speech; use :func:`readiness` before
    generating audio.  Inputs with malformed JSON types return errors, not crashes.
    """
    return _Validator().validate(document)


def has_assigned_speakers(segment: Any) -> bool:
    """Recognize a single assignment or the shape of a resolved simultaneous group.

    Full document validation additionally binds every role and voice to the cast.
    This helper does not turn malformed group metadata into a usable assignment.
    """
    if not isinstance(segment, dict):
        return False
    if "simultaneous_speakers" not in segment:
        return all(isinstance(segment.get(key), str) and segment[key]
                   for key in ("role_id", "voice_id"))
    performers = segment["simultaneous_speakers"]
    if (segment.get("role_id") is not None or segment.get("voice_id") is not None
            or not isinstance(performers, list) or len(performers) < 2):
        return False
    if any(not isinstance(item, dict) or set(item) != {"role_id", "voice_id"}
           or any(not isinstance(item[key], str) or not item[key] for key in ("role_id", "voice_id"))
           for item in performers):
        return False
    return all(len({item[key] for item in performers}) == len(performers)
               for key in ("role_id", "voice_id"))


# Provenance sections that only audit how the analysis decided its cast and voices (every
# identity case and vote, the candidate ledger, every voice pair compared). Nothing reads them
# back, so a bundle manifest leaves them out; the analysis document (``analysis.json``) keeps them.
AUDIT_ONLY_PROVENANCE = ("identity_consensus", "voice_ensemble", "casting")


def manifest_provenance(provenance: Any) -> Any:
    """``provenance`` as a bundle manifest stores it: without the audit-only sections.

    Book update records also drop their ``analysis``, the delta analysis's own complete provenance.
    """
    if not isinstance(provenance, dict):
        return provenance
    kept = {key: value for key, value in provenance.items() if key not in AUDIT_ONLY_PROVENANCE}
    if isinstance(kept.get("book_updates"), list):
        kept["book_updates"] = [{key: value for key, value in update.items() if key != "analysis"}
                                if isinstance(update, dict) else update for update in kept["book_updates"]]
    return kept


def review_items(document: Any) -> list[dict[str, Any]]:
    """Return advisory issues and flagged or unassigned segments for optional edits."""
    if not isinstance(document, dict):
        return []
    result: list[dict[str, Any]] = []
    issues = document.get("issues")
    if isinstance(issues, list):
        for issue in issues:
            if isinstance(issue, dict) and issue.get("resolved") is not True:
                result.append({"type": "issue", **{key: issue.get(key) for key in ("id", "kind", "target", "reason")}})
    segments = document.get("segments")
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            attribution = segment.get("attribution")
            if not isinstance(attribution, dict):
                attribution = {}
            if (
                attribution.get("review_required") is not False
                or attribution.get("basis") == "unresolved"
                or not has_assigned_speakers(segment)
            ):
                result.append({
                    "type": "segment",
                    "id": segment.get("id"),
                    "block_id": segment.get("block_id"),
                    "text": segment.get("text"),
                    "reason": attribution.get("reason") or "Speaker attribution requires review.",
                    "candidates": attribution.get("candidates") if isinstance(attribution.get("candidates"), list) else [],
                })
    return result


def readiness(document: Any) -> dict[str, Any]:
    """Require valid source coverage and assigned speech, keeping notes advisory.

    Review flags describe uncertainty worth retaining for later edits. They are
    not a separate approval workflow once every spoken passage has a performer.
    """
    errors = validate_document(document)
    review_count = len(review_items(document))
    ready = not errors and not any(
        any(char.isalnum() for char in segment.get("spoken_text", segment["text"]))
        and not has_assigned_speakers(segment)
        for segment in document["segments"]
    )
    return {"ready": ready, "errors": errors, "review_count": review_count}
