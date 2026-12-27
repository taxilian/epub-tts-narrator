"""Prompt-conditioned reference creation, separate from book synthesis."""

from __future__ import annotations

from .engines import EngineError


def create_designer(config, program=None, *, notify=None):
    """Resolve an explicit reference designer without unconditioned fallback.

    ``program`` is the whole configuration, which a local designer needs to see
    whether another speech model is loaded.
    """
    from .local_designers import LocalDesigner, is_local
    if config.get("type") == "elevenlabs":
        from .elevenlabs_voice_design import ElevenLabsVoiceDesigner
        allowed = {"type", "api_key", "model", "timeout_seconds", "guidance_scale", "loudness"}
        if set(config) - allowed:
            raise EngineError("Unknown ElevenLabs voice-design settings")
        return ElevenLabsVoiceDesigner(**{key: value for key, value in config.items() if key != "type"})
    if config.get("type") == "gemini":
        from .gemini_voice_design import GeminiVoiceDesigner
        allowed = {"type", "api_key", "model", "language_code", "timeout_seconds"}
        if set(config) - allowed:
            raise EngineError("Unknown Gemini voice-design settings")
        return GeminiVoiceDesigner(**{key: value for key, value in config.items() if key != "type"})
    if config.get("type") == "qwen3_mlx":  # the older name, with its settings in [voice_design]
        if config.get("options"):
            raise EngineError("Unknown Qwen3 voice-design settings")
        config = {**{key: value for key, value in config.items() if key != "options"}, "type": "qwen3"}
        config = {key: value for key, value in config.items() if value is not None}
    if is_local(config.get("type")):
        return LocalDesigner(config["type"], {key: value for key, value in config.items() if key != "type"},
                             program=program, notify=notify)
    raise EngineError(f"Unknown voice designer: {config.get('type')!r}")
