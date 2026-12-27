"""Prompt-conditioned reference creation, separate from book synthesis."""

from __future__ import annotations

from .engines import EngineError


def create_designer(config, program=None, *, notify=None):
    """Resolve an explicit reference designer without unconditioned fallback.

    ``program`` is the whole configuration, which says whether a local designer
    runs on the shared speech server (``served_designers``) or in this program.
    """
    from .local_designers import is_local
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
        return local_model(config["type"], {key: value for key, value in config.items() if key != "type"},
                           program, notify=notify)
    raise EngineError(f"Unknown voice designer: {config.get('type')!r}")


def local_model(name, settings, program, *, notify=None):
    """One of ``local_designers``' models: on the shared speech server, or in a process this program starts."""
    from .local_designers import LocalDesigner
    from .served_designers import ServedDesigner, uses_speech_server
    if uses_speech_server(program):
        return ServedDesigner(name, settings, program, notify=notify)
    return LocalDesigner(name, settings, program=program, notify=notify)
