"""The web interface's data shapes: the one source for the TypeScript types (``web/typescript.py``).

Every shape the server sends or receives is a ``TypedDict`` here. ``webui/src/api.gen.ts`` is
generated from this module (``python -m epub_tts_narrator.web.typescript``), and a test checks the
generated file is current, so the browser's types never drift from the server's.
"""

from __future__ import annotations

from typing import Literal, TypedDict


class Version(TypedDict):
    epoch: str
    counter: int


class RenderMark(TypedDict):
    state: Literal["none", "rendering", "accepted", "accepted_unfinished", "out_of_date", "rejected", "failed"]
    attempt: int | None
    duration: float | None
    request_hash: str | None
    basis: str | None


class Cue(TypedDict):
    kind: str
    label: str


class PassageRow(TypedDict):
    segment_id: str
    block_id: str
    start: int
    end: int
    text: str
    book_text: str | None
    kind: str
    role_ids: list[str]
    labels: list[str]
    speaker: str
    colour_slots: list[int | None]
    reader: Literal["main", "other"] | None
    direction: str
    cues: list[Cue]
    flags: list[str]
    ignored: bool
    pending: bool
    paragraph_start: bool
    render: RenderMark
    time_range: list[float] | None
    matches: list[list[int]]


class ChapterPage(TypedDict):
    chapter: int
    title: str
    state: str
    version: Version
    rows: list[PassageRow]


class ChapterRow(TypedDict):
    chapter: int
    title: str
    passages: int
    review: int
    unassigned: int
    ignored: bool
    ignored_lines: int
    failed: bool
    failure: str | None


class LegendRole(TypedDict):
    role_id: str
    voice_id: str | None
    label: str
    kind: str
    colour_slot: int | None
    lines: int


class BookView(TypedDict):
    book_id: str
    title: str
    authors: list[str]
    chapters: list[ChapterRow]
    legend: list[LegendRole]
    palette: list[str]
    main_narrator: str | None
    pending: int
    notice: str
    version: Version


class SearchMatch(TypedDict):
    chapter: int
    segment_id: str


class SearchResult(TypedDict):
    query: str
    matches: list[SearchMatch]
    notice: str


class RenderSummary(TypedDict):
    status: str | None
    published: bool


class LibraryBook(TypedDict):
    book_id: str
    name: str
    root: str
    title: str
    authors: list[str]
    chapters: int
    state: Literal["published", "pending"]
    stage: str | None
    ready: bool
    continues: str | None
    chain: str
    render: RenderSummary
    in_use: list[str]


class LibraryRoot(TypedDict):
    index: int
    name: str
    exists: bool


class Library(TypedDict):
    roots: list[LibraryRoot]
    books: list[LibraryBook]


class ErrorBody(TypedDict):
    error: str


# The shapes the TypeScript types are generated for, in the order they are written.
EXPORTED = (Version, RenderMark, Cue, PassageRow, ChapterPage, ChapterRow, LegendRole, BookView, SearchMatch,
            SearchResult, RenderSummary, LibraryBook, LibraryRoot, Library, ErrorBody)
