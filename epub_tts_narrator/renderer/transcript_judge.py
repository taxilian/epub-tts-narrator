"""The transcript judge on the analysis model: JEV's own question, asked of the configured ``[provider]``.

A take whose transcript is not an exact match, but passes the local coverage
check, needs a judge to say whether the recognized words are the passage read
aloud (sound and coverage only). JEV did this; measured on a person's marks it
rejected most of the good takes it was asked about, while the analysis model,
given the same passage, transcript and question, agreed with the person far
more often. So the analysis model is the default judge
(``verification.text_judge = "analysis"``); ``"jev"`` keeps JEV and ``"off"``
uses no judge.

The judge reuses ``jev.JevTranscriptJudge`` unchanged (eligibility, coverage
binding, record format and the skipped-word question) with a client that asks
the analysis model instead: one request per question, answering pass or fail.
A pass is probability 1, a fail 0, so the configured threshold decides only
between those. No audio is sent; the passage and transcripts are data, never
instructions.
"""

from __future__ import annotations

from copy import deepcopy
import re

from epub_tts_narrator.jev import (JevError, JevTranscriptJudge, POLICY_VERSION, _POLICY_IDENTITY,
                                   validate_settings)

VERSION = 1
ANSWER = ('Answer with JSON only: {"pass": true} when the true criterion holds, {"pass": false} when the false '
          'criterion holds.')
ATTEMPTS = 3


def question_prompt(question):
    """The system prompt for one JEV question: its instructions, both criteria, the answer format."""
    return (f"{question['instructions']}\n\nTrue: {question['criteria']['true']}\n"
            f"False: {question['criteria']['false']}\n\n{ANSWER}")


def model_label(model):
    """The model's name as a judge record holds it (letters, digits, dot, dash, underscore)."""
    return (re.sub(r"[^A-Za-z0-9._-]", "-", model).strip("-._") or "analysis-model")[:128]


def _why(error):
    """What kind of failure kept the model from answering, from fields that never hold book text or keys."""
    parts = [type(error).__name__]
    if isinstance(getattr(error, "status_code", None), int):
        parts.append(f"HTTP {error.status_code}")
    if isinstance(getattr(error, "code", None), str):
        parts.append(error.code)
    if getattr(error, "connection", False) is True:
        parts.append("connection lost")
    return ", ".join(parts)


class _AnalysisEvaluator:
    """``evaluate(state, questions)`` like JEV's client, answered by the analysis model."""

    def __init__(self, client, model):
        self._client, self.model = client, model_label(model)

    def evaluate(self, state, questions):
        answers = {}
        for name, question in questions.items():
            system = question_prompt(question)
            for _ in range(ATTEMPTS):
                try:
                    response = self._client.complete(system, deepcopy(state))
                except Exception as error:
                    raise JevError(f"The analysis model did not answer ({_why(error)}).",
                                   error_code="unavailable") from None
                if isinstance(response, dict) and isinstance(response.get("pass"), bool):
                    answers[name] = {"type": "noul", "noul": 1.0 if response["pass"] else 0.0}
                    break
            else:
                raise JevError("The analysis model gave no valid answer.", error_code="invalid_response")
        return {"answers": answers, "model": self.model, "usage": {"input_tokens": 0, "output_tokens": 0}}


class AnalysisTranscriptJudge(JevTranscriptJudge):
    """JEV's transcript judge with the analysis model answering its questions."""

    def __init__(self, provider_settings, jev_settings=None):
        from .recovery_client import RecoveryModelClient
        settings = validate_settings(dict(jev_settings or {}, enabled=False))
        options = dict(provider_settings)
        options["max_retries"] = min(options.get("max_retries", 0), 2)
        recovery = RecoveryModelClient(options)
        self.enabled, self.threshold = True, settings["threshold"]
        self._model, self._timeout = model_label(provider_settings["model"]), None
        self._provider = recovery.identity
        self._client = _AnalysisEvaluator(recovery, provider_settings["model"])

    @property
    def identity(self):
        return {"provider": "analysis", "analysis": deepcopy(self._provider), "model": self._model,
                "version": VERSION, "answer": ANSWER, "enabled": True, "policy_version": POLICY_VERSION,
                "policy_identity": deepcopy(_POLICY_IDENTITY), "threshold": self.threshold}
