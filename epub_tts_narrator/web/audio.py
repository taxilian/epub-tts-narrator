"""Audio tokens: the browser plays a kept take by a random token, never by its path (stdlib; WEB_DESIGN.md §5).

``mint(path)`` registers one audio file (a regular file with an audio suffix, found through
``stored_audio.locate``, so a take kept as FLAC plays as stored) and returns a token; ``get(token)``
gives it back. Tokens are kept for this server's life, the newest ``LIMIT`` of them.
"""

from __future__ import annotations

import secrets
import stat
import threading
from collections import OrderedDict
from pathlib import Path

# More than the longest books have takes: a render's page keeps the link of every one it showed.
LIMIT = 50_000
MEDIA_TYPES = {".flac": "audio/flac", ".wav": "audio/wav", ".m4a": "audio/mp4", ".m4b": "audio/mp4",
               ".mp3": "audio/mpeg", ".ogg": "audio/ogg"}


def references(audio, url) -> list:
    """What to play, in order, as ``url`` gives each file to the page: one recording, or a voice's clips one after
    another (``cast_tui_model.clip_paths``); nothing to play is an empty list."""
    paths = audio if isinstance(audio, (list, tuple)) else [audio] if audio else []
    return [url(path) for path in paths]


class AudioTokens:
    def __init__(self, limit: int = LIMIT):
        self.limit = limit
        self._lock = threading.Lock()
        self._tokens: OrderedDict[str, Path] = OrderedDict()
        self._by_path: dict[Path, str] = {}

    def mint(self, path) -> str:
        from ..renderer.stored_audio import locate
        found = locate(Path(path))
        try:
            mode = found.lstat().st_mode
        except OSError:
            raise ValueError("This take's audio file is missing") from None
        if not stat.S_ISREG(mode) or found.suffix.lower() not in MEDIA_TYPES:
            raise ValueError("This take's audio file cannot be played")
        found = found.resolve()
        with self._lock:
            token = self._by_path.get(found)
            if token is None:
                token = secrets.token_urlsafe(18)
                self._tokens[token] = found
                self._by_path[found] = token
                while len(self._tokens) > self.limit:
                    _, dropped = self._tokens.popitem(last=False)
                    self._by_path.pop(dropped, None)
            else:
                self._tokens.move_to_end(token)
            return token

    def url(self, path) -> str:
        return "/api/audio/" + self.mint(path)

    def get(self, token: str) -> tuple[Path, str]:
        with self._lock:
            path = self._tokens.get(token)
        if path is None or not path.is_file():
            raise LookupError("This audio is no longer available; play it again")
        return path, MEDIA_TYPES[path.suffix.lower()]
