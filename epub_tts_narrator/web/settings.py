"""The ``[web]`` settings, resolved against the config file's folder (stdlib)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WebSettings:
    config_path: Path
    roots: tuple[Path, ...]
    state_dir: Path
    port: int
    idle_render_minutes: float
    shared_voices: Path | None = None  # ``[voices] shared_directory``: its clips play here too


def web_settings(config: dict, config_path) -> WebSettings:
    """``[web]`` of a loaded renderer config; relative paths are relative to the config file."""
    values = config.get("web") or {}
    config_path = Path(config_path).resolve()
    base = config_path.parent
    library = values.get("library", ["runs"])
    if (not isinstance(library, list) or not library
            or not all(isinstance(root, str) and root.strip() for root in library)):
        raise ValueError("web.library must be a list of book folders (paths relative to the config file)")
    port = values.get("port", 8765)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("web.port must be a port number from 1 through 65535")
    idle = values.get("idle_render_minutes", 10)
    if type(idle) not in (int, float) or idle < 0:
        raise ValueError("web.idle_render_minutes must be a number of minutes, 0 or more")
    state_dir = values.get("state_dir", ".web-state")
    if not isinstance(state_dir, str) or not state_dir.strip():
        raise ValueError("web.state_dir must be a folder path")
    roots = tuple(dict.fromkeys((base / root).resolve() for root in library))
    shared = (config.get("voices") or {}).get("shared_directory")
    return WebSettings(config_path=config_path, roots=roots, state_dir=(base / state_dir).resolve(),
                       port=port, idle_render_minutes=float(idle),
                       shared_voices=(base / shared).resolve() if shared else None)
