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


class FlowRow(TypedDict):
    """An action offered here, with its label as it reads now (``ui_flows.FlowSpec``)."""
    id: str
    label: str
    keys: str
    help: str
    available: bool
    menu: bool


class FlowList(TypedDict):
    flows: list[FlowRow]


class ChapterPage(TypedDict):
    chapter: int
    title: str
    state: str
    version: Version
    rows: list[PassageRow]
    flows: list[FlowRow]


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


class BannerAction(TypedDict):
    """``journal:restore``, ``journal:drop``, ``reload`` or ``flow:<id>`` (start that flow on the book)."""
    id: str
    label: str
    primary: bool


class Banner(TypedDict):
    id: str
    severity: Literal["info", "warning"]
    text: str
    actions: list[BannerAction]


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
    stale: bool
    stale_lines: int
    journal: int
    pending_text: str
    banners: list[Banner]
    flows: list[FlowRow]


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


# Flows: one protocol for every action (``web/flows.py``) ------------------------------------------

class FlowOption(TypedDict):
    id: str
    label: str
    detail: str
    disabled: bool


class ChoiceAsk(TypedDict):
    kind: Literal["choice"]
    ask_id: str
    title: str
    help: str
    error: str | None
    options: list[FlowOption]
    filterable: bool


class MultiAsk(TypedDict):
    kind: Literal["multi"]
    ask_id: str
    title: str
    help: str
    error: str | None
    options: list[FlowOption]
    selected: list[str]
    minimum: int | None
    order: str
    too_few: str | None
    none: list[str]


class TextAsk(TypedDict):
    kind: Literal["text"]
    ask_id: str
    title: str
    help: str
    error: str | None
    initial: str
    limit: int | None
    single_line: bool


class ConfirmAsk(TypedDict):
    kind: Literal["confirm"]
    ask_id: str
    title: str
    help: str
    error: str | None
    message: str
    yes: str
    no: str
    danger: bool


class SpeakerRun(TypedDict):
    speakers: list[str]
    text: str
    target: bool


class SpeakerParagraph(TypedDict):
    block_id: str
    runs: list[SpeakerRun]


class SpeakerSuggestion(TypedDict):
    role_id: str
    label: str
    reason: str


class SpeakerRole(TypedDict):
    role_id: str
    label: str
    kind: str
    voice_id: str | None
    since: int | None


class SpeakerGroup(TypedDict):
    roles: list[str]
    since: int | None
    label: str


class SpeakerView(TypedDict):
    """``speaker_decisions.passage_view``/``review_view``: the passage, its context and who may speak it."""
    segment_id: str
    book: str
    chapter: str
    paragraphs: list[SpeakerParagraph]
    target: int
    suggestions: list[SpeakerSuggestion]
    roles: list[SpeakerRole]
    groups: list[SpeakerGroup]
    together_first: bool
    labels: dict[str, str]
    names: dict[str, str]
    error: str | None


class SpeakerMenuRow(TypedDict):
    """One row of the speaker screen's menu (``speaker_decisions.speaker_menu``)."""
    kind: Literal["heading", "role", "group", "action"]
    text: str
    role_id: str | None
    roles: list[str]
    label: str
    number: int | None
    note: str
    best: bool
    action: str | None
    detail: str


class SpeakerWords(TypedDict):
    together_title: str
    too_few: str
    new_title: str
    new_note: str
    name: str
    description: str


class SpeakerAsk(TypedDict):
    kind: Literal["speaker"]
    ask_id: str
    title: str
    help: str
    error: str | None
    view: SpeakerView
    actions: list[str]
    note: str
    menu: list[SpeakerMenuRow]
    words: SpeakerWords
    together: list[str]


class PlayAsk(TypedDict):
    kind: Literal["play"]
    ask_id: str
    title: str
    help: str
    error: str | None
    audio: str


class OpenAsk(TypedDict):
    kind: Literal["open"]
    ask_id: str
    title: str
    help: str
    error: str | None
    what: str
    surface_id: str


class TakeChoice(TypedDict):
    attempt: int
    learn: bool


class FlowResult(TypedDict):
    kind: Literal["run", "done", "refused", "cancelled", "error"]
    ok: bool
    notice: str
    detail: str | None
    detail_title: str
    value: TakeChoice | None


class FlowResponse(TypedDict):
    """A step's answer: a question (``ask``), work on a lane (``waiting``, its end an event) or the ending."""
    flow_id: str
    ask: FlowAsk | None
    waiting: str | None
    busy: str | None
    result: FlowResult | None


class FlowEvent(TypedDict):
    """``flow_ask``/``flow_result`` events: a step that finished on a lane."""
    flow_id: str
    surface_id: str
    ask: FlowAsk | None
    result: FlowResult | None


class SurfaceChanged(TypedDict):
    surface_id: str
    version: Version


class TakeRow(TypedDict):
    """One take as every takes screen words it (``take_flows.take_view``)."""
    attempt: int
    used: bool
    verification: str
    length: str
    why: str
    verdict: str | None
    verdict_label: str
    usable: str
    eligible: bool
    learnable: bool
    heard: str
    differs: list[str]
    audio: str | None


class TakeAction(TypedDict):
    flow: str
    verdict: str | None
    label: str
    key: str


class TakesView(TypedDict):
    surface_id: str
    title: str
    expected: str
    columns: list[str]
    rows: list[TakeRow]
    actions: list[TakeAction]
    help: str
    version: Version


class ListenItem(TypedDict):
    segment_id: str
    audio: str
    label: str


class ListenList(TypedDict):
    chapter: int
    items: list[ListenItem]


class Notice(TypedDict):
    notice: str


# A question of any kind (``kind`` tells them apart).
FlowAsk = ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | PlayAsk | OpenAsk

# The shapes the TypeScript types are generated for, in the order they are written; then the unions.
EXPORTED = (Version, RenderMark, Cue, PassageRow, FlowRow, FlowList, ChapterPage, ChapterRow, LegendRole, BannerAction, Banner, BookView,
            SearchMatch, SearchResult, RenderSummary, LibraryBook, LibraryRoot, Library, ErrorBody, FlowOption,
            ChoiceAsk, MultiAsk, TextAsk, ConfirmAsk, SpeakerRun, SpeakerParagraph, SpeakerSuggestion, SpeakerRole,
            SpeakerGroup, SpeakerView, SpeakerMenuRow, SpeakerWords, SpeakerAsk, PlayAsk, OpenAsk, TakeChoice, FlowResult, FlowResponse, FlowEvent,
            SurfaceChanged, TakeRow, TakeAction, TakesView, ListenItem, ListenList, Notice)
UNIONS = {"FlowAsk": FlowAsk}
