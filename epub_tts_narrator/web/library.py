"""The books under the web interface's library roots (stdlib, read-only).

A book is a folder with a regular ``manifest.json`` (published) or an ``.analysis-pending``
folder (an analysis not finished yet). Book IDs are ``<root index>:<path within the root>``
and never carry an absolute path. The scan never follows a symbolic link and never descends
into a book. It reads only small records (manifests, status records, lock owner records),
never takes or probes a lock, and never reads a book's text.
"""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path, PurePosixPath

from ..renderer.run_locks import directory_lock_status

MAX_DEPTH = 3
# The page's own first address parts (webui/src/route.ts), and the server's.
#: The shared voices' cast has a book's address and ID without being a book (``renderer/shared_casting``).
SHARED_VOICES = "shared-voices"
RESERVED = frozenset({"api", "assets", "login", "books", "commands", "activity", "index.html", SHARED_VOICES})
PENDING = ".analysis-pending"
# Locks another process holds while it uses the book.
LOCKS = {".analysis-update.lock": "saving", ".audio-render.lock": "rendering",
         "render-work/.render.lock": "rendering"}


def _is_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except OSError:
        return False


def _is_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _read(path: Path):
    if not _is_file(path):
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_book(path: Path) -> bool:
    return _is_file(path / "manifest.json") or _is_dir(path / PENDING)


def book_id(root_index: int, root: Path, path: Path) -> str:
    return f"{root_index}:{Path(path).relative_to(root).as_posix()}"


def resolve_book(roots, identifier: str) -> Path:
    """The book folder a book ID names, checked to be a book inside its root with no link on the way."""
    index, separator, relative = str(identifier).partition(":")
    if not separator or not index.isdigit() or int(index) >= len(roots):
        raise LookupError("Unknown book")
    parts = PurePosixPath(relative).parts
    if not parts or relative.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise LookupError("Unknown book")
    path = Path(roots[int(index)])
    for part in parts:
        path = path / part
        if not _is_dir(path):
            raise LookupError("Unknown book")
    if not is_book(path):
        raise LookupError("Unknown book")
    return path


def _walk(root: Path, depth: int = 0):
    if depth > MAX_DEPTH or not _is_dir(root):
        return
    try:
        children = sorted(root.iterdir(), key=lambda child: child.name.casefold())
    except OSError:
        return
    for child in children:
        if child.name.startswith(".") or not _is_dir(child):
            continue
        if is_book(child):
            yield child
        else:
            yield from _walk(child, depth + 1)


def in_use(path: Path) -> list[str]:
    """What other processes are doing to the book, told by locks a running program holds (a killed one's say nothing)."""
    found = []
    for name, doing in LOCKS.items():
        if doing not in found and _is_dir(path / name) and directory_lock_status(path / name):
            found.append(doing)
    return found


def describe(roots, root_index: int, path: Path) -> dict:
    root = Path(roots[root_index])
    identifier = book_id(root_index, root, path)
    manifest = _read(path / "manifest.json") or {}
    book = manifest.get("book") if isinstance(manifest.get("book"), dict) else {}
    pending = _is_dir(path / PENDING)
    stage = None
    if pending and not manifest:
        state = _read(path / PENDING / "state.json") or {}
        stage = state.get("stage") or state.get("status")
        stage = stage if isinstance(stage, str) else None
    continues = None
    link = manifest.get("continuation")
    if isinstance(link, dict) and isinstance(link.get("path"), str):
        try:
            parent = (path / link["path"]).resolve()
            for index, candidate in enumerate(roots):
                candidate = Path(candidate).resolve()
                if parent.is_relative_to(candidate) and is_book(parent):
                    continues = book_id(index, candidate, parent)
                    break
        except (OSError, ValueError):
            continues = None
    status = _read(path / "render-work" / "status.json") or {}
    readiness = manifest.get("readiness") if isinstance(manifest.get("readiness"), dict) else {}
    return {
        "book_id": identifier,
        "name": path.name,
        "root": root.name,
        "title": str(book.get("title") or path.name),
        "authors": [str(author) for author in book.get("authors") or [] if isinstance(author, str)],
        "chapters": len(manifest.get("chapters") or []),
        "state": "published" if manifest else "pending",
        "stage": stage,
        "ready": bool(readiness.get("ready")),
        "continues": continues,
        "chain": identifier,
        "render": {"status": status.get("status") if isinstance(status.get("status"), str) else None,
                   "published": _is_file(path / "audiobook" / "audio-manifest.json")},
        "in_use": in_use(path),
    }


def add_slugs(books):
    """Each book's name in this interface's addresses (``/<slug>/cast``): its folder's name.

    Folders sharing a name (any case), or named like one of the page's own addresses, take the folders above
    them too (``series-book``), so an address never means another book.
    """
    def spelled(name):
        return "-".join(re.sub(r"[^\w.~-]+", "-", name).strip("-.").split()) or "book"

    def clashing(slugs):
        folded = [slug.casefold() for slug in slugs]
        return [folded.count(slug) > 1 or slug in RESERVED for slug in folded]
    slugs = [spelled(book["name"]) for book in books]
    longer = [spelled(book["book_id"].partition(":")[2].replace("/", "-")) for book in books]
    slugs = [long if clash else slug for slug, long, clash in zip(slugs, longer, clashing(slugs))]
    slugs = [f"{spelled(book['root'])}-{slug}" if clash else slug
             for book, slug, clash in zip(books, slugs, clashing(slugs))]
    taken = set(RESERVED)
    for book, slug in zip(books, slugs):
        name, number = slug, 2
        while name.casefold() in taken:
            name, number = f"{slug}-{number}", number + 1
        taken.add(name.casefold())
        book["slug"] = name


def scan(roots) -> dict:
    """The library: every root and the books under it, each series chain named by its first book."""
    books = []
    for index, root in enumerate(roots):
        for path in _walk(Path(root)):
            books.append(describe(roots, index, path))
    add_slugs(books)
    by_id = {book["book_id"]: book for book in books}
    for book in books:
        seen, first = set(), book
        while first["continues"] in by_id and first["book_id"] not in seen:
            seen.add(first["book_id"])
            first = by_id[first["continues"]]
        book["chain"] = first["book_id"]
    return {"roots": [{"index": index, "name": Path(root).name, "exists": _is_dir(Path(root))}
                      for index, root in enumerate(roots)],
            "books": books}
