"""Delete voices no line of a published book is said in.

The analysis casts every named character, so a cast can hold voices the book
never uses: people only mentioned, a narrator the narration no longer goes to,
a changed voice whose lines went elsewhere. A person deletes them from the cast
screen (``renderer/voice_removal_command``).

``remove_voices(document, voice_ids)`` takes the chosen voices out with what
exists only through them: the character whose main voice it is (with its roles
and its other voices), the extra voices of a group, voices changed or cloned
from it. It refuses, with the reason in a person's words, a voice something in
the book still needs (``Uses.reason``): a line heard in it or in one of the
voices that would go with it, the book's narrator (who also says the spoken
opening and ending), crowd murmur, a group heard as it, a passage without a
speaker it is a candidate for, narration the narrator check gave its character.
No passage changes its speaker, so no rendered audio does.

The change is deterministic from the receipt in ``provenance.voice_removals``,
so publication (scope ``voice-removal``) recomputes and compares it
(``validate_voice_removal``). The series ID maps and the ledger stay: a
character that speaks in the book after all comes back through the checks that
add characters with lines (``known_speakers``, a book update), never by itself.
"""

from __future__ import annotations

from copy import deepcopy

from .character_merge import segment_role_ids, segment_speakers
from .contracts import readiness, validate_document
from .ensembles import ensemble, lanes_of, pool_label
from .pipeline import fingerprint


VERSION = 1


def _passages(count):
    return f"{count} passage{'' if count == 1 else 's'}"


class Uses:
    """What a saved book uses each voice and role for, counted once for many questions."""

    def __init__(self, document):
        self.document = document
        cast = document["cast"]
        self.voices = {voice["id"]: voice for voice in cast["voices"]}
        self.characters = {row["id"]: row for row in cast["characters"]}
        self.roles = {role["id"]: role for role in cast["roles"]}
        self.voice_lines, self.role_lines, self.role_candidates, self.murmurs = {}, {}, {}, {}
        for segment in document["segments"]:
            heard = set()
            for _, voice_id in segment_speakers(segment):
                heard.add(voice_id)
                heard.update(lanes_of(self.voices[voice_id]))
            cue = segment.get("ensemble")
            heard.update((cue.get("members") or ()) if isinstance(cue, dict) else ())
            self._count(self.voice_lines, heard)
            self._count(self.role_lines, set(segment_role_ids(segment)))
            if segment["attribution"]["basis"] == "unresolved":
                self._count(self.role_candidates, set(segment["attribution"]["candidates"]))
            if isinstance(segment.get("murmur"), dict) and segment["murmur"].get("group") in self.characters:
                lead = self.characters[segment["murmur"]["group"]]["voice_id"]
                self._count(self.murmurs, {lead, *lanes_of(self.voices[lead])})
        review = document["provenance"].get("narrator_review")
        spans = review.get("spans") if isinstance(review, dict) else None
        self.tellers = {span.get(field) for span in spans or [] if isinstance(span, dict)
                        for field in ("narrator", "view")} & set(self.characters)
        narration = [role for role in cast["roles"] if role["kind"] == "narration"]
        # The role the spoken opening and ending are said in (``renderer/spoken_ending.narrator_role``).
        self.narrator = next((role["id"] for role in narration if role["id"] == "narrator_main"),
                             narration[0]["id"] if narration else None)

    @staticmethod
    def _count(counts, keys):
        for key in keys:
            counts[key] = counts.get(key, 0) + 1

    def name(self, voice_id):
        """Whose voice it is, in a person's words."""
        cast = self.document["cast"]
        owners = [row["name"] for row in cast["characters"] if row["voice_id"] == voice_id]
        if owners:
            return ", ".join(owners)
        if (pool := pool_label(cast, voice_id)) is not None:
            return pool
        voice = self.voices[voice_id]
        roles = [role for role in cast["roles"] if role["voice_id"] == voice_id]
        people = list(dict.fromkeys(self.characters[role["character_id"]]["name"] for role in roles
                                    if role.get("character_id") in self.characters))
        if isinstance(voice.get("derived_from"), dict):
            from .changed_voices import label
            base = voice["derived_from"].get("voice_id")
            return label(people[0] if people else self.name(base) if base in self.voices else voice_id, voice)
        if people:
            return ", ".join(people) + " (narration)"
        if roles:
            from .narrator_review import viewpoint_of
            followed = next((self.characters[found]["name"] for role in roles
                             if (found := viewpoint_of(role)) in self.characters), None)
            return f"{followed} (viewpoint narrator)" if followed else "Narrator (none of the characters)"
        return "Voice without a character"

    def closure(self, voice_ids):
        """``(voices, characters, roles)``: ``voice_ids`` and everything that exists only through them."""
        cast = self.document["cast"]
        voices, characters, roles = set(voice_ids), set(), set()
        while True:
            before = len(voices), len(characters), len(roles)
            characters |= {row["id"] for row in cast["characters"] if row["voice_id"] in voices}
            roles |= {role["id"] for role in cast["roles"]
                      if role["voice_id"] in voices or role.get("character_id") in characters}
            needed = ({row["voice_id"] for row in cast["characters"] if row["id"] not in characters}
                      | {role["voice_id"] for role in cast["roles"] if role["id"] not in roles})
            voices |= {self.roles[role]["voice_id"] for role in roles} - needed
            voices |= {voice["id"] for voice in cast["voices"] if voice.get("member_of") in voices
                       or (isinstance(voice.get("derived_from"), dict)
                           and voice["derived_from"].get("voice_id") in voices)}
            if before == (len(voices), len(characters), len(roles)):
                return voices, characters, roles

    def reason(self, voice_ids):
        """Why the book still needs one of ``voice_ids`` (or a voice that would go with it), else None."""
        chosen = list(voice_ids)
        voices, characters, roles = self.closure(chosen)
        label = self.name(chosen[0]) if len(chosen) == 1 else None

        def about(name):
            return f"{label} stays: {name}" if label is not None and label != name else name
        for role_id in self.roles:
            if role_id in roles and role_id == self.narrator:
                return f"{about(self.name(self.roles[role_id]['voice_id']))} is the book's narrator, who also says " \
                       "its opening and ending"
        for voice_id in self.voices:
            if voice_id not in voices:
                continue
            if self.voice_lines.get(voice_id):
                return f"{about(self.name(voice_id))} is heard in {_passages(self.voice_lines[voice_id])} of this book"
            if self.murmurs.get(voice_id):
                return f"{about(self.name(voice_id))} is heard in the crowd murmur of this book"
        for role_id in self.roles:
            if role_id not in roles:
                continue
            name = self.name(self.roles[role_id]["voice_id"])
            if self.role_lines.get(role_id):
                return f"{about(name)} says {_passages(self.role_lines[role_id])} of this book"
            if self.role_candidates.get(role_id):
                return f"{about(name)} may be the speaker of {_passages(self.role_candidates[role_id])} without a " \
                       "speaker: choose who says them first"
        for voice in self.voices.values():
            members = (ensemble(voice) or {}).get("members", [])
            if voice["id"] not in voices and voices & set(members):
                member = next(item for item in members if item in voices)
                return f"{about(self.name(member))} is one of the voices {self.name(voice['id'])} is heard as: " \
                       "change that group's voices first"
        if told := characters & self.tellers:
            name = next(row["name"] for row in self.document["cast"]["characters"] if row["id"] in told)
            return f"{about(name)} tells part of this book, or is followed by its narration"
        return None

    def removable(self, among=None):
        """The voices (of ``among``, else all) that can be deleted together, in cast order.

        A voice only an unused group is heard as can go once that group does, so the rest are asked about
        again until nothing more can go.
        """
        chosen, rest = [], [voice_id for voice_id in self.voices if (among is None or voice_id in among)
                            and not self.voice_lines.get(voice_id) and not self.murmurs.get(voice_id)]
        while True:
            left = []
            for voice_id in rest:
                (chosen if self.reason([*chosen, voice_id]) is None else left).append(voice_id)
            if len(left) == len(rest) or not left:
                return [voice_id for voice_id in self.voices if voice_id in set(chosen)]
            rest = left


def remove_voices(document, voice_ids):
    """``document`` without ``voice_ids`` and what exists only through them; ``ValueError`` when one is needed."""
    chosen = list(dict.fromkeys(voice_ids))
    uses = Uses(document)
    if not chosen or any(voice_id not in uses.voices for voice_id in chosen):
        raise ValueError("Choose voices of this book's cast to delete")
    if (why := uses.reason(chosen)) is not None:
        raise ValueError(f"Not deleted. {why}")
    voices, characters, roles = uses.closure(chosen)
    result = deepcopy(document)
    cast, provenance = result["cast"], result["provenance"]
    before = fingerprint(document["cast"])
    cast["voices"] = [voice for voice in cast["voices"] if voice["id"] not in voices]
    cast["characters"] = [row for row in cast["characters"] if row["id"] not in characters]
    cast["roles"] = [role for role in cast["roles"] if role["id"] not in roles]
    for row in cast["characters"]:
        members = (row.get("group") or {}).get("members")
        if members and characters & set(members):
            row["group"]["members"] = [member for member in members if member not in characters]
    for segment in result["segments"]:
        candidates = segment["attribution"]["candidates"]
        if roles & set(candidates):
            segment["attribution"]["candidates"] = [role for role in candidates if role not in roles]
    # An open question about a voice that is gone goes with it; a settled one still closes the same question
    # for later books (``series._resolved_review_origins``).
    gone = voices | characters | roles
    result["issues"] = [issue for issue in result["issues"] if issue["resolved"] or issue["target"] not in gone]
    review = provenance.get("narrator_review")
    if isinstance(review, dict) and isinstance(review.get("main_voices"), dict):
        review["main_voices"] = {voice: owner for voice, owner in review["main_voices"].items() if voice not in voices}
    provenance["voice_removals"] = [*deepcopy(provenance.get("voice_removals", [])), {
        "version": VERSION, "voice_ids": chosen, "basis": "user",
        "removed_voices": [{"id": voice["id"], "name": uses.name(voice["id"])}
                           for voice in document["cast"]["voices"] if voice["id"] in voices],
        "removed_characters": [row["id"] for row in document["cast"]["characters"] if row["id"] in characters],
        "removed_roles": [role["id"] for role in document["cast"]["roles"] if role["id"] in roles],
        "cast_fingerprint_before": before, "cast_fingerprint_after": fingerprint(cast)}]
    errors = validate_document(result)
    if errors:
        raise ValueError("Not deleted. The book would be invalid without these voices: " + "; ".join(errors[:6]))
    result["readiness"] = readiness(result)
    return result


def validate_voice_removal(original, candidate):
    """Require ``candidate`` to be exactly ``original`` with its one new recorded removal applied."""
    before = original["provenance"].get("voice_removals", [])
    after = candidate.get("provenance", {}).get("voice_removals")
    if (not isinstance(after, list) or len(after) != len(before) + 1 or after[:-1] != before
            or not isinstance(after[-1], dict) or not isinstance(after[-1].get("voice_ids"), list)):
        raise ValueError("Invalid voice-removal revision: it must add exactly one removal record")
    if candidate != remove_voices(original, after[-1]["voice_ids"]):
        raise ValueError("Invalid voice-removal revision: it changes more than the voices it records")
