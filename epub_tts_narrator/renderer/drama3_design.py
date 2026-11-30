"""Drama 3's documented scene prompt, restricted to one described speaker.

Figure 13 of https://arxiv.org/html/2610.18010v1#A2 places character
descriptions in the system turn and named dialogue in the user turn. The
pinned MLX runtime's ordinary TTS builder instead installs a fixed instruction
and prefixes speaker:0. Building these rows explicitly preserves the scene
format without modifying that runtime or its normal reference-cloning path.

Only one script line is supported: the runtime sampler cannot emit the audio
separator that the documented multi-line scene format requires.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
import unicodedata
from typing import Any


DESIGN_TEMPLATE_VERSION = "drama3-single-character-scene-v1"
MAX_PROMPT_ROWS = 8192
_SYSTEM_TEMPLATE = (
    "Scene: a quiet conversation in a room.\n"
    "Characters:\n"
    "- Speaker: {description}\n"
    "Voice every line of the script in order, with <|audio_separator|> "
    "between consecutive lines."
)
_SEGMENT_TEMPLATE = (
    "<|im_start|>system\n", _SYSTEM_TEMPLATE, "<|im_end|>\n",
    "<|im_start|>user\n", "Speaker: {text}", "<|im_end|>\n",
    "<|im_start|>assistant\n<|voice|>",
)
DESIGN_TEMPLATE_SHA256 = hashlib.sha256(
    json.dumps(_SEGMENT_TEMPLATE, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
).hexdigest()


def _plain_line(value: str, label: str, *, limit: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    if limit is not None and len(value) > limit:
        raise ValueError(f"{label} must contain at most {limit} characters")
    if any(char in value for char in "[]<>") or "|>" in value:
        raise ValueError(f"{label} contains Drama 3 control syntax")
    if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"}
           and char not in "\n\r\t" for char in value):
        raise ValueError(f"{label} contains control characters")
    # A user-entered paragraph never becomes a second named script line or
    # character entry. Both fields occupy exactly one line in this template.
    return " ".join(value.split())


def validate_scene_fields(description: str, text: str) -> tuple[str, str]:
    return (
        _plain_line(description, "Voice description", limit=4000),
        _plain_line(text, "Sample text"),
    )


@dataclass(frozen=True)
class ScenePrompt:
    """Plain Python prompt rows keep construction testable without MLX."""

    rows: tuple[tuple[int, ...], ...]
    system: str
    user: str
    description: str
    text: str

    @property
    def audit(self) -> dict[str, Any]:
        return {
            "template_version": DESIGN_TEMPLATE_VERSION,
            "template_sha256": DESIGN_TEMPLATE_SHA256,
            "system": self.system,
            "user": self.user,
            "input_tokens": len(self.rows),
            "tokens_sha256": hashlib.sha256(
                json.dumps(self.rows, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "script_lines": 1,
            "speaker_tag_added": False,
        }


def build_scene_prompt(description: str, text: str, tokenizer: Any,
                       num_codebooks: int) -> ScenePrompt:
    description, text = validate_scene_fields(description, text)
    if type(num_codebooks) is not int or num_codebooks < 1:
        raise ValueError("Drama 3 must have at least one audio codebook")
    system = _SYSTEM_TEMPLATE.format(description=description)
    user = f"Speaker: {text}"
    segments = (
        "<|im_start|>system\n", system, "<|im_end|>\n",
        "<|im_start|>user\n", user, "<|im_end|>\n",
        "<|im_start|>assistant\n<|voice|>",
    )
    # Match drama3_mlx.prompt's literal boundaries. Tokenizing the concatenated
    # string produces different token IDs at these seams.
    rows = tuple(
        (token, *(0 for _ in range(num_codebooks)))
        for segment in segments for token in tokenizer.encode(segment).ids
    )
    if len(rows) > MAX_PROMPT_ROWS:
        raise ValueError(f"prompt has {len(rows)} rows; at most {MAX_PROMPT_ROWS}")
    return ScenePrompt(rows, system, user, description, text)


def generate_scene_voice(model: Any, description: str, text: str, *, seed: int,
                         temperature: float, top_p: float, top_k: int,
                         max_new_tokens: int) -> tuple[Any, dict[str, Any]]:
    """Return one runtime Segment and prompt audit; never retry or publish it."""
    import mlx.core as mx
    import numpy as np
    from drama3_mlx.generate import generate_frames
    from drama3_mlx.model import Segment

    config = model.model.config
    prompt = build_scene_prompt(
        description, text, model.tokenizer, config.audio_decoder.num_codebooks,
    )
    mx.random.seed(seed)
    started = time.perf_counter()
    frames, finish_reason = generate_frames(
        model.model, np.array(prompt.rows, dtype=np.int64),
        max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=top_p, top_k=top_k,
    )
    if not len(frames):
        raise ValueError("Drama 3 returned no audio frames")
    codes = frames[:, 1:].T.copy()
    segment = Segment(
        text=text, codes=codes, audio=model.codec.decode(codes),
        finish_reason=finish_reason, prompt_rows=len(prompt.rows),
        seconds=time.perf_counter() - started,
    )
    return segment, prompt.audit


# A changed voice cloned from its base voice --------------------------------------------------------------------
#
# Drama 3 copies the speaker of its reference: the runtime's ordinary prompt
# gives the reference as <|speaker:0|> and asks <|speaker:0|> to speak again,
# so a change written as bracket tags in the line ("[older][deeper]") only
# colours the delivery; the report documents those tags for emotion and
# delivery, never for who is speaking. Character descriptions belong in the
# system turn (figure 13), beside the references. A clone therefore gives the
# base recording as Reference 1 and describes the speaker in the same system
# turn as that person changed, then asks the described character to speak.

CLONE_TEMPLATE_VERSION = "drama3-described-clone-v1"
_CLONE_HEAD = "convert the provided text to speech reference to the following:"
_CLONE_CHARACTERS = (
    "\n\nScene: a quiet conversation in a room.\n"
    "Characters:\n"
    "- Speaker: {description}\n"
    "Voice every line of the script in order, with <|audio_separator|> between consecutive lines."
)
CLONE_TEMPLATE_SHA256 = hashlib.sha256(
    json.dumps([_CLONE_HEAD, "\n\n[Reference 1]\nText: <|speaker:0|> {reference}\nSpeech: ", _CLONE_CHARACTERS,
                "Speaker: {text}"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
).hexdigest()


def clone_description(change, description=""):
    """The described speaker of a clone: the person in Reference 1, changed, and how they should sound."""
    change = " ".join(str(change or "").split()).rstrip(".")
    description = " ".join(str(description or "").split()).rstrip(".")
    parts = ["The same person as the speaker heard in Reference 1"]
    if change and change.casefold() != description.casefold():
        parts.append(f", changed: {change}")
    text = "".join(parts) + "."
    if description:
        text += f" How they sound now: {description}."
    text += (" Keep who they are, but make the change clearly heard in the voice itself "
             "(its age, pitch, texture and strength), not only in the delivery.")
    return text


def build_clone_prompt(reference_text, reference_codes, description, text, tokenizer, config):
    """Prompt rows for ``text`` spoken by the described changed speaker, with the base recording as reference."""
    import numpy as np
    description, text = validate_scene_fields(description, text)
    reference_text = _plain_line(reference_text, "Reference text")
    num_codebooks = config.audio_decoder.num_codebooks
    codes = np.asarray(reference_codes)
    if codes.ndim != 2 or codes.shape[0] != num_codebooks or codes.shape[1] == 0:
        raise ValueError("The reference codes must be [codebooks, frames]")
    system_tail = _CLONE_CHARACTERS.format(description=description)
    segments = ("<|im_start|>system\n", _CLONE_HEAD,
                f"\n\n[Reference 1]\nText: <|speaker:0|> {reference_text}\nSpeech: ", codes,
                system_tail, "<|im_end|>\n", "<|im_start|>user\n", f"Speaker: {text}", "<|im_end|>\n",
                "<|im_start|>assistant\n<|voice|>")
    rows = []
    for segment in segments:
        if isinstance(segment, str):
            ids = np.array(tokenizer.encode(segment).ids, dtype=np.int64)
            text_rows = np.zeros((len(ids), 1 + num_codebooks), dtype=np.int64)
            text_rows[:, 0] = ids
            rows.append(text_rows)
        else:
            values = segment.astype(np.int64)
            main = values[:1] + config.semantic_start_token_id
            rows.append(np.concatenate([main, values]).T)
    rows = np.concatenate(rows)
    if len(rows) > MAX_PROMPT_ROWS:
        raise ValueError(f"prompt has {len(rows)} rows; at most {MAX_PROMPT_ROWS}")
    audit = {"template_version": CLONE_TEMPLATE_VERSION, "template_sha256": CLONE_TEMPLATE_SHA256,
             "description": description, "user": f"Speaker: {text}", "input_tokens": len(rows),
             "reference_frames": int(codes.shape[1])}
    return rows, audit


def generate_described_clone(model, reference, description, text, *, seed, temperature, top_p, top_k,
                             max_new_tokens):
    """One runtime Segment of the described changed speaker, and the prompt audit; never retried or published."""
    import mlx.core as mx
    from drama3_mlx.generate import generate_frames
    from drama3_mlx.model import Segment
    config = model.model.config
    rows, audit = build_clone_prompt(reference.text, reference.codes, description, text, model.tokenizer, config)
    mx.random.seed(seed)
    started = time.perf_counter()
    frames, finish_reason = generate_frames(model.model, rows, max_new_tokens=max_new_tokens,
                                            temperature=temperature, top_p=top_p, top_k=top_k)
    if not len(frames):
        raise ValueError("Drama 3 returned no audio frames")
    codes = frames[:, 1:].T.copy()
    segment = Segment(text=text, codes=codes, audio=model.codec.decode(codes), finish_reason=finish_reason,
                      prompt_rows=len(rows), seconds=time.perf_counter() - started)
    return segment, audit
