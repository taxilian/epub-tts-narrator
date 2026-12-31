"""One deterministic model for tests that analyze a book on the way to what they test.

``FakeClient`` answers the narrator read's requests (and the few made around it)
from the text alone; ``analyze`` runs the read with it. The read itself is tested
in ``test_narrator_read.py`` with its own client.
"""

from copy import deepcopy
import re

from epub_tts_narrator.narrator_read import narrated_analyze
from epub_tts_narrator.provider import ProviderError
from audition_fixtures import script_response


def analyze(source, client, cache_dir, **options):
    return narrated_analyze(source, client, cache_dir, **{"repair_attempts": 1, **options})


def result_of(document):
    """What an analysis decided, to compare two runs: not how many requests and seconds it took."""
    return {key: document[key] for key in ("source", "cast", "segments", "issues", "readiness")}


class FakeClient:
    """Casts every ``NAMES`` name the text holds; a quotation is spoken by a name in its paragraph.

    ``unresolved``: a quotation gets only a likely speaker. ``context``: a name -> words that show a returning
    character is the earlier one (without it, any paragraph naming them does).
    """

    identity = {"base_url": "http://offline.invalid/v1", "model": "fixture-model"}
    NAMES = {"Mara": "f"}
    context = {}

    def __init__(self, *, unresolved=False):
        self.unresolved = unresolved
        self.calls = []

    def complete(self, system, payload):
        self.calls.append((system, deepcopy(payload)))
        answer = getattr(self, "answer_" + str(payload.get("mode")), None)
        if answer is None:
            raise ProviderError(f"unexpected request in fixture: {payload.get('mode')}")
        return answer(payload)

    def modes(self):
        return [payload.get("mode") for _, payload in self.calls]

    @staticmethod
    def cast_ids(text):
        """Name -> ledger ID in a request's rendered cast."""
        ids = {}
        for line in text.splitlines():
            parts = line.split("|")
            if len(parts) >= 3 and parts[0].isdigit():
                for name in (parts[1], *filter(None, parts[2].split(";"))):
                    ids.setdefault(name, parts[0])
        return ids

    def speaker(self, paragraph, ids):
        return next((ids[name] for name in self.NAMES if name in paragraph and name in ids), None)

    def answer_narrator_prep(self, payload):
        known, new = self.cast_ids(payload["cast"]), {}
        for line in payload["text"].splitlines():
            number, _, text = line.partition("|")
            for name, sex in self.NAMES.items():
                if name in text and name not in known:
                    new.setdefault(name, [name, "", sex, f"{name}, who speaks in this story", int(number)])
        return {"new": list(new.values()), "nar": ["third", None]}

    def answer_narrator_markup(self, payload):
        ids, rows = self.cast_ids(payload["cast"]), []
        for line in payload["text"].splitlines():
            for span in re.findall(r"‹(q\d+)›", line):
                speaker = self.speaker(line.partition("|")[2], ids) or ""
                rows.append([span, "?" + speaker if self.unresolved or not speaker else speaker])
        return {"q": rows}

    def answer_narrator_verify(self, payload):
        return {"r": [[item["id"], "?" if self.unresolved or not item["options"] else item["options"][0]]
                      for item in payload["items"]]}

    def answer_narrator_verify_tiebreak(self, payload):
        return {"r": [[item["id"], item["choices"][1]["id"]] for item in payload["items"]]}

    def answer_narrator_series_check(self, payload):
        rows = []
        for item in payload["items"]:
            lines = [line.partition("|") for line in item["text"].splitlines()]
            wanted = next((words for name, words in self.context.items() if name in str(item)), None)
            number, _, text = next((line for line in lines if wanted and wanted in line[2]), lines[0])
            if self.context and (wanted is None or wanted not in text):
                rows.append([item["id"], "?"])
            else:
                rows.append([item["id"], "y", int(number), wanted or text[:200]])
        return {"r": rows}

    def answer_narrator_series_name_check(self, payload):
        rows = []
        for item in payload["items"]:
            number, _, text = item["text"].splitlines()[0].partition("|")
            rows.append([item["id"], "y", int(number), text[:200]])
        return {"r": rows}

    def answer_narrator_voices(self, payload):
        sex = {"m": "male", "f": "female"}
        return {"v": [[row[0], f"A clear {sex.get(row[2], 'androgynous')} voice number {row[0][1:]}.",
                       "even pace, crisp consonants", "pitch=mid;pace=even"] for row in payload["voices"]]}

    def answer_audition_script(self, payload):
        return script_response()

    def answer_pronunciation_discovery(self, payload):
        return {"candidates": []}

    def answer_pronunciation_proposal(self, payload):
        return {"phonemes": "M AA1 R AH0"}

    def answer_name_script(self, payload):
        return {"decisions": [item["names"][0] for item in payload["window"]["candidates"]]}

    def answer_speech_spelling_scan(self, payload):
        return {"segments": [{"segment_id": row["segment_id"], "edits": []} for row in payload["target_segments"]]}

    def answer_speaker_completion(self, payload):
        """The jury leaves every line as uncertain as it was."""
        fields = ("text", "kind", "role_id", "basis", "reason", "evidence", "candidates", "review_required", "delivery")
        unit = payload["target_units"][0]
        evidence = [{"block_id": unit["block_id"], "quote": unit["text"]}]
        # A retry sends a still-unassigned line neutrally (no kind or role); it stays unresolved.
        neutral = {"kind": "dialogue", "role_id": None, "basis": "unresolved", "reason": "Speaker needs review.",
                   "evidence": [], "candidates": [], "review_required": True}
        pieces = [{key: deepcopy(item[key] if item.get("state") != "unassigned" or key in item else neutral[key])
                   for key in fields} for item in payload["original_segments"]]
        for item in pieces:
            if item["basis"] != "unresolved" and not item["evidence"]:
                item["evidence"] = deepcopy(evidence)
            if item["delivery"]["direction"] and not item["delivery"]["evidence"]:
                item["delivery"]["evidence"] = deepcopy(evidence)
        return {"block_id": unit["block_id"], "reason": "Fixture preserves uncertain speaker.",
                "evidence": evidence, "segments": pieces}
