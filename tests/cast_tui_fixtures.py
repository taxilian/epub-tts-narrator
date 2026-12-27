"""A recording stand-in for CastingSession and AudioPlayer, for casting-screen tests."""

from copy import deepcopy
from types import SimpleNamespace


def take(candidate_id, *, selected=False, inherited=False, passed=True, clips=None):
    creation = {"created_at": "2026-11-01T10:20:30+00:00",
                "designer": {"engine": "gemini_voice_design", "model": "fixture"}}
    if clips:
        creation["reference_clips"] = [{} for _ in range(clips)]
    return {"candidate_id": candidate_id, "reference_audio": f"/voices/{candidate_id}.wav",
            "reference_text": "Sample.", "creation": creation, "verification": {"passed": passed},
            "selected": selected, "inherited": inherited, "asset_hash": candidate_id}


def failed_take(take_id, *, reasons=("text_mismatch",)):
    """A saved sample that failed verification (``CastingSession.rejected_takes``)."""
    return {"take_id": take_id, "attempt_file": f"/work/casting-candidates/{take_id}/attempt-001.json",
            "audio": f"/work/casting-candidates/{take_id}/attempt-001.wav", "created": "2026-11-02 09:00",
            "designer": "gemini_voice_design", "reasons": list(reasons),
            "detail": "expected → heard: erutown → there a town"}


def voice_row(voice_id, name, *, candidates=(), selected=None, canonical=None, derived=None,
              regeneration=None, clips=3, clip_source="default", traits="", rejected=()):
    return {
        "voice_id": voice_id, "canonical_voice_id": canonical or voice_id, "label": name,
        "derived_from": derived, "clone_stale": False, "characters": [name], "roles": [f"role-{voice_id}"],
        "description": f"{name}: a calm voice", "speech_traits": traits,
        "reference_clips": {"count": clips, "source": clip_source, "designer_records_several": True},
        "prompt": f"A calm voice for {name}.", "reference_text": f"Hello, I am {name}.",
        "sample_source": {"kind": "book_excerpt", "chapter_title": "Chapter 1"},
        "selected": selected, "regeneration": regeneration, "candidates": list(candidates), "notice": "",
        "rejected": list(rejected),
        # A changed voice: both ZONOS3 models are installed, and none has made it yet.
        **({"tuning": None, "last_tunings": {}, "base_clips": 3,
            "tuning_missing": {"zonos3_mini": "", "zonos3_small": ""}} if derived else {}),
    }


def cast_rows():
    accepted = take("c-ava-2", selected=True, clips=3)
    return [
        voice_row("v-ava", "Ava", candidates=[take("c-ava-1"), accepted], selected=accepted),
        voice_row("v-ben", "Ben"),
        voice_row("v-cole", "Cole", candidates=[take("c-cole-1")]),
        voice_row("v-dee", "Dee", selected=take("c-dee-p", inherited=True) | {"inherited": True}),
        voice_row("v-eli", "Eli", regeneration={"state": "failed", "error": "verification failed", "inherited": False}),
        voice_row("v-fay", "Fay", selected=accepted, canonical="v-ava"),
        voice_row("v-ava-old", "Ava (older)", selected=take("c-old", selected=True),
                  derived={"voice_id": "v-ava", "kind": "aging", "instruction": "older"}),
    ]


class FakeSession:
    """Records every call; ``fail`` maps a method name to an exception to raise once."""

    def __init__(self, rows=None, *, config=None):
        self._rows = cast_rows() if rows is None else rows
        self.calls = []
        self.fail = {}
        self.config = config or {"casting": {"reference_clips": 3}, "voice_design": {"type": "gemini"}}
        self.notify = print

    def _call(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        error = self.fail.pop(name, None)
        if error is not None:
            raise error

    def rows(self):
        return deepcopy(self._rows)

    def prepare_samples(self):
        self._call("prepare_samples")
        return []

    def unheard_reason(self, voice_id):
        from epub_tts_narrator.ensembles import unheard_lead
        row = next((row for row in self._rows if row["voice_id"] == voice_id), {})
        return f"{voice_id} is heard only as its characters" if unheard_lead(row) else None

    def regenerate(self, voice_id, *, voice_designer=None):
        self._call("regenerate", voice_id, voice_designer=voice_designer)
        return {"candidate_id": "new"}

    def accept(self, voice_id, candidate_id):
        self._call("accept", voice_id, candidate_id)

    def accept_rejected(self, voice_id, attempt_file):
        self._call("accept_rejected", voice_id, attempt_file)

    def update_prompt(self, voice_id, **fields):
        self._call("update_prompt", voice_id, **fields)
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        row.update(fields)

    def save_notes(self, voice_id, record):
        self._call("save_notes", voice_id, record)
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        row["notes"] = deepcopy(record)
        return record

    def share_voice(self, voice_id, target_voice_id):
        self._call("share_voice", voice_id, target_voice_id)

    def stop_sharing(self, voice_id):
        self._call("stop_sharing", voice_id)

    def book_voice_options(self, voice_id):
        self._call("book_voice_options", voice_id)
        return [{"directory": "/books/book-3", "book": "Book Three", "position": 2, "voice_id": "v-zan",
                 "label": "Zandramas", "reference_sha256": "zan", "same_name": True},
                {"directory": "/books/book-2", "book": "Book Two", "position": 1, "voice_id": "v-ove",
                 "label": "Overseer", "reference_sha256": "ove", "same_name": False}]

    def join_plan(self, voice_id, option):
        self._call("join_plan", voice_id, option["voice_id"])
        # A character's voice joins the other book's character; another voice is only copied.
        joined = option["voice_id"] == "v-zan"
        return SimpleNamespace(option=option, merge=object() if joined else None, paths=[option["directory"]],
                               text=("Ben becomes Zandramas" if joined else "Ben uses Overseer's recording"))

    def join(self, plan, progress=None):
        self._call("join", plan.option["voice_id"])
        return plan.merge is not None

    def clone_voice(self, voice_id, base_voice_id, instruction):
        self._call("clone_voice", voice_id, base_voice_id, instruction)
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        row.update(derived_from={"voice_id": base_voice_id, "kind": "person", "instruction": instruction,
                                 "basis": "user"}, prompt=instruction)

    def stop_cloning(self, voice_id):
        self._call("stop_cloning", voice_id)
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        row["derived_from"] = None

    def set_voice_sound(self, voice_id, value):
        self._call("set_voice_sound", voice_id, deepcopy(value))
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        row["sound"] = deepcopy(value) or {}
        return value

    def shift_pitch(self, voice_id, semitones):
        self._call("shift_pitch", voice_id, semitones)
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        row["recording_pitch"] = semitones or None
        return {"voice_id": voice_id, "pitch": semitones}

    def effect_preview(self, voice_id, setting, *, pitch=0):
        self._call("effect_preview", voice_id, deepcopy(setting), pitch=pitch)
        return f"/previews/voice-effect-preview-{voice_id}.flac", "one of its takes in the book"

    def sample_clips(self, voice_id):
        self._call("sample_clips", voice_id)
        return {"voice_id": voice_id, "candidate_id": "accepted-take",
                "clips": [{"index": 1, "text": "Lord Theodame gave us the keys.", "heard": None, "source": "book"},
                          {"index": 2, "text": "Is Torlan here?", "heard": None, "source": "book"}],
                "editable": True, "reason": None}

    next_clip_scripts = None  # a test sets several clips' scripts here

    def next_scripts(self, voice_id):
        row = next(row for row in self._rows if row["voice_id"] == voice_id)
        texts = self.next_clip_scripts or [row.get("reference_text", "")]
        return {"voice_id": voice_id, "several": len(texts) > 1,
                "clips": [{"text": text, "yours": False, "source": "book_excerpt"} for text in texts]}

    def set_next_scripts(self, voice_id, texts):
        self._call("set_next_scripts", voice_id, list(texts))
        self.next_clip_scripts = list(texts)
        return self.next_scripts(voice_id)

    def sample_clip_audio(self, voice_id, position):
        self._call("sample_clip_audio", voice_id, position)
        return f"/previews/{voice_id}-sample-clip-{position + 1}.flac"

    def correct_sample_text(self, voice_id, texts, *, expected_candidate_id=None):
        self._call("correct_sample_text", voice_id, list(texts), expected_candidate_id=expected_candidate_id)
        return "corrected-take"

    def set_reference_clips(self, voice_id, count):
        self._call("set_reference_clips", voice_id, count)

    def refresh_prompts(self, *, voice_ids=None, config_path=None):
        self._call("refresh_prompts", voice_ids=voice_ids, config_path=config_path)

    def ensure_ready_many(self, voice_ids):
        self._call("ensure_ready_many", list(voice_ids))
        return [{"voice_id": voice_id, "selected": {}, "error": None} for voice_id in voice_ids]


class FakePlayer:
    def __init__(self):
        self.started, self.stopped, self.running = [], 0, False

    def prepare(self, path):
        return path

    def start(self, path):
        self.started.append(path)
        self.running = True

    def poll(self):
        return self.running

    def stop(self):
        self.stopped += 1
        self.running = False
