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
    scope: str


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
    colours: dict[str, str]


class NewCharacterAsk(TypedDict):
    kind: Literal["new_character"]
    ask_id: str
    title: str
    help: str
    error: str | None
    words: SpeakerWords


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


# Commands and jobs (P3) ----------------------------------------------------------------------

class FieldSpec(TypedDict):
    """One option of a command's form (``catalog.FieldSpec``)."""
    dest: str
    flags: list[str]
    kind: Literal["flag", "switch", "choice", "text", "integer", "number", "path", "list"]
    help: str
    required: bool
    positional: bool
    multiple: bool
    choices: list[str]
    default: str | int | float | bool | list[str] | None
    path: Literal["book", "book_or_epub", "book_analysis", "upload", "new_book", "output"] | None
    picker: Literal["voice", "character", "chapters", "chapter"] | None
    danger: bool
    group: int | None
    metavar: str


class CommandSpec(TypedDict):
    cli: Literal["analyzer", "renderer"]
    command: str
    key: str
    help: str
    paid: bool
    fields: list[FieldSpec]


class Catalog(TypedDict):
    commands: list[CommandSpec]


class Upload(TypedDict):
    upload_id: str
    name: str
    size: int


class Route(TypedDict):
    page: str
    state: dict[str, str]
    book: str | None


class RouteResponse(TypedDict):
    """A command the web does on a page of its own (review-ui → the book page)."""
    route: Route


class JobSummary(TypedDict):
    job_id: str
    key: str
    command: str
    title: str
    state: Literal["starting", "running", "stopping", "finished", "failed", "stopped", "needs you"]
    status: int | None
    words: str
    started: float
    ended: float | None
    books: list[str]
    questions: int
    counter: int
    can_run_again: bool
    next_job: str | None
    then: str | None


class JobList(TypedDict):
    jobs: list[JobSummary]


class GlanceTile(TypedDict):
    name: str
    value: str
    detail: str
    level: str


class JobFailure(TypedDict):
    id: int | None
    text: str


class JobView(TypedDict):
    """The run shell's task layout for a job (``RunModel``): its health, step, requests and failures."""
    state: str
    running: bool
    summary: str
    glance: list[GlanceTile]
    failures: list[JobFailure]


class LogLine(TypedDict):
    seq: int
    text: str
    severity: Literal["info", "warning", "error"]
    book: str | None
    chapter: int | None


class JobNotice(TypedDict):
    """What the run view said to the person (``RunController.say``)."""
    seq: int
    text: str
    severity: Literal["info", "warning", "error"]


class QuestionBlock(TypedDict):
    """Part of a rerun question (``rerun_questions.question_blocks``); ``parts`` are [text, emphasis] pairs."""
    style: Literal["why", "summary", "note", "box", "plain", "details", "cards"]
    parts: list[list[str]]
    cards: list[list[QuestionBlock]] | None


class LetterChoice(TypedDict):
    letter: str
    label: str
    primary: bool


class PromptView(TypedDict):
    text: str
    question: str
    context: str
    choices: list[list[str]]


class JobQuestion(TypedDict):
    """A question a job's command asks: ``speaker`` (the speaker dialog's shape), a rerun kind (merge, gender,
    narrator, joint, split: ``blocks`` and lettered ``choices``) or ``prompt`` (a typed line)."""
    id: str
    kind: Literal["speaker", "merge", "gender", "narrator", "joint", "split", "prompt"]
    asked: float
    title: str | None
    blocks: list[QuestionBlock] | None
    choices: list[LetterChoice] | None
    later: str | None
    later_words: str | None
    view: SpeakerView | PromptView | None
    actions: list[str] | None
    note: str | None
    menu: list[SpeakerMenuRow] | None
    words: SpeakerWords | None
    together: list[str] | None
    colours: dict[str, str] | None


class JobSurfaceRef(TypedDict):
    surface_id: str
    kind: str


class Job(TypedDict):
    job_id: str
    key: str
    command: str
    title: str
    state: Literal["starting", "running", "stopping", "finished", "failed", "stopped", "needs you"]
    status: int | None
    words: str
    started: float
    ended: float | None
    books: list[str]
    questions: list[JobQuestion]
    counter: int
    can_run_again: bool
    next_job: str | None
    then: str | None
    layout: str
    view: JobView | None
    logs: list[LogLine]
    closing: list[str]
    outputs: list[str]
    surfaces: list[JobSurfaceRef]
    notices: list[JobNotice]


# A render in the browser (P4) -----------------------------------------------------------------

class Cell(TypedDict):
    """One table cell of the run view (``run_views``): words and a tone the page colours."""
    text: str
    tone: str


class RunRow(TypedDict):
    key: str
    cells: list[Cell]


class RunBookRow(TypedDict):
    key: str
    book: str | None
    state: str
    cells: list[Cell]


class RunChapterRow(TypedDict):
    key: str
    book: str | None
    chapter: int | None
    state: str
    summary: bool
    failure: int | None
    cells: list[Cell]


class RunErrorRow(TypedDict):
    key: str
    id: int
    kind: str
    book: str | None
    chapter: int | None
    cells: list[Cell]


class RunRejectedRow(TypedDict):
    key: str
    judged: bool
    openable: bool
    cells: list[Cell]


class RunTable(TypedDict):
    columns: list[str]
    rows: list[RunBookRow]


class RunChapters(TypedDict):
    title: str
    columns: list[str]
    breakdown: list[list[Cell]]
    collapsed: bool
    rows: list[RunChapterRow]


class RunNodes(TypedDict):
    coordinators_title: str
    coordinators: list[RunRow]
    work: list[RunRow]
    slots_title: str
    slots: list[RunRow]
    summary: list[Cell]
    stages: list[RunRow]


class RunErrors(TypedDict):
    title: str
    columns: list[str]
    rows: list[RunErrorRow]


class RunRejected(TypedDict):
    title: str
    columns: list[str]
    rows: list[RunRejectedRow]


class RunHealth(TypedDict):
    level: str
    text: str


class RunSnapshot(TypedDict):
    """A render job's run view (``web/run_surface.RunSurface``): the run shell's views and actions."""
    surface_id: str
    kind: str
    version: Version
    title: str
    state: str
    running: bool
    summary: str
    health: RunHealth
    pause_banner: str | None
    glance: list[GlanceTile]
    books: RunTable
    chapters: RunChapters
    nodes: RunNodes
    errors: RunErrors
    rejected: RunRejected
    idle: bool
    holds: bool
    can_add: bool
    changes_books: bool
    stopping: bool
    flows: list[FlowRow]


class RepairAction(TypedDict):
    id: str
    label: str


class FailureChapter(TypedDict):
    id: int
    chapter: int | None


class RunFailure(TypedDict):
    """One failure in full, with the repairs that apply (``RunController.failure_view``)."""
    id: int
    kind: str
    title: str
    text: str
    book: str | None
    chapter: int | None
    actions: list[RepairAction]
    chapters: list[FailureChapter]


class RunChapterDetail(TypedDict):
    key: str
    title: str
    lines: list[str]
    failure: int | None


class LiveTake(TypedDict):
    chapter: int | None
    audio: str | None


class LiveRender(TypedDict):
    """A web render of a book while it runs or waits: chapter states and the takes it accepted."""
    job_id: str
    title: str
    state: str
    words: str
    run_surface: str | None
    chapters: dict[str, str]
    takes: dict[str, LiveTake]


class BookLive(TypedDict):
    live: LiveRender | None


class FindingRow(TypedDict):
    index: int
    status: str
    mark: str
    text: str
    review_only: bool
    saved: list[str]
    proposed: list[str]


class FindingsSnapshot(TypedDict):
    surface_id: str
    kind: Literal["findings"]
    version: Version
    heading: str
    book: str
    names: dict[str, str]
    statuses: dict[str, str]
    rows: list[FindingRow]
    flows: list[FlowRow]


class NewCharacterDecision(TypedDict):
    name: str
    description: str


class FindingDetail(TypedDict):
    number: int
    total: int
    chapter: str
    segment_id: str
    saved: list[str]
    review_only: bool
    proposed: list[str]
    evidence: list[str]
    status: str
    mark: str
    status_words: str
    will_save: list[str]
    new: NewCharacterDecision | None
    direction: str
    review_flag: bool


class Finding(TypedDict):
    index: int
    detail: FindingDetail
    view: SpeakerView
    colours: dict[str, str]


# A question of any kind (``kind`` tells them apart).
FlowAsk = ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | NewCharacterAsk | PlayAsk | OpenAsk

# The shapes the TypeScript types are generated for, in the order they are written; then the unions.
EXPORTED = (Version, RenderMark, Cue, PassageRow, FlowRow, FlowList, ChapterPage, ChapterRow, LegendRole, BannerAction, Banner, BookView,
            SearchMatch, SearchResult, RenderSummary, LibraryBook, LibraryRoot, Library, ErrorBody, FlowOption,
            ChoiceAsk, MultiAsk, TextAsk, ConfirmAsk, SpeakerRun, SpeakerParagraph, SpeakerSuggestion, SpeakerRole,
            SpeakerGroup, SpeakerView, SpeakerMenuRow, SpeakerWords, SpeakerAsk, NewCharacterAsk, PlayAsk, OpenAsk, TakeChoice, FlowResult, FlowResponse, FlowEvent,
            SurfaceChanged, TakeRow, TakeAction, TakesView, ListenItem, ListenList, Notice,
            FieldSpec, CommandSpec, Catalog, Upload, Route, RouteResponse, JobSummary, JobList, GlanceTile, JobFailure,
            JobView, LogLine, QuestionBlock, LetterChoice, PromptView, JobQuestion, JobSurfaceRef, Job, FindingRow,
            FindingsSnapshot, NewCharacterDecision, FindingDetail, Finding, JobNotice, Cell, RunRow, RunBookRow,
            RunChapterRow, RunErrorRow, RunRejectedRow, RunTable, RunChapters, RunNodes, RunErrors, RunRejected,
            RunHealth, RunSnapshot, RepairAction, FailureChapter, RunFailure, RunChapterDetail, LiveTake, LiveRender,
            BookLive)
UNIONS = {"FlowAsk": FlowAsk}
