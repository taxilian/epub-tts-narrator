"""The built front end (``webui/`` → ``web/static/``) and whether it is current (stdlib).

``npm run build`` writes ``web/static/`` and then ``web/static/build.json`` with the digest of
the source it was built from (``source_digest``). The server refuses to start with a missing or
stale build and says how to build, so a page never runs older code than the checkout's.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "webui"
STATIC = Path(__file__).resolve().parent / "static"
SOURCE_FILES = ("package.json", "package-lock.json", "index.html", "vite.config.ts", "tsconfig.json")
BUILD_HINT = "Build the web page first: just web-build (needs Node; runs npm ci and npm run build in webui/)"


def source_digest(source: Path = SOURCE) -> str:
    """A digest of everything the page is built from: ``src/`` and the build's own files."""
    digest = hashlib.sha256()
    paths = [source / name for name in SOURCE_FILES if (source / name).is_file()]
    paths += sorted(path for path in (source / "src").rglob("*") if path.is_file())
    for path in paths:
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build_problem(static: Path = STATIC, source: Path = SOURCE):
    """Why the built page cannot be served (missing or older than its source), else None."""
    record = static / "build.json"
    if not (static / "index.html").is_file() or not record.is_file():
        return "The web page is not built. " + BUILD_HINT
    try:
        built = json.loads(record.read_text(encoding="utf-8")).get("source_digest")
    except (OSError, ValueError):
        built = None
    if built != source_digest(source):
        return "The web page was built from older code than this checkout's. " + BUILD_HINT
    return None


def main(argv=None) -> int:
    """``python -m epub_tts_narrator.web.frontend --record``: write ``build.json`` after a build."""
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if "--record" in argv:
        (STATIC / "build.json").write_text(json.dumps({"source_digest": source_digest()}) + "\n", encoding="utf-8")
        return 0
    problem = build_problem()
    print(problem or "The web page is built and current.")
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
