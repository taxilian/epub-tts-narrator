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
    slug: str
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


class Blocker(TypedDict):
    """The job that is in the way of what was asked, and the book's view that shows it."""
    job_id: str
    title: str
    book: str | None
    view: Literal["read", "cast", "accents", "pronunciations", "notes", "render"] | None


class ShareLink(TypedDict):
    """What the page puts in a link that also lets its reader in (``/book/cast?login=…``)."""
    origin: str
    login: str
    shared: bool


class ErrorBody(TypedDict):
    error: str
    blocker: Blocker | None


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
    filter: str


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
    send: str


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
    audio: list[str]          # played in order: one recording, or a voice's clips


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
    then: str | None                   # a flow of the same surface to start next (notes: check again after a change)
    page: str | None                   # the name of another cast in the page's addresses, to go to (the shared voices)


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
    view_kind: Literal["read", "cast", "accents", "pronunciations", "notes", "render"] | None
    held: bool                         # a render that ended and waits for its repairs (it uses no model)
    outside: bool                      # a render in a terminal of this machine, followed here (``jobs.follow_renders``)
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
    stopping: bool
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
    narrator, joint, split: ``blocks`` and lettered ``choices``), ``choice`` (``ask``: a list to choose from, drawn
    as a flow's choice), ``prompt`` (a typed line) or ``listen`` (``audio`` the command plays, answered with how it
    ended: finished, stopped or failed; null when it is outside the library)."""
    id: str
    kind: Literal["speaker", "merge", "gender", "narrator", "joint", "split", "choice", "prompt",
                  "listen"]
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
    ask: ChoiceAsk | None
    audio: str | None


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
    view_kind: Literal["read", "cast", "accents", "pronunciations", "notes", "render"] | None
    held: bool
    outside: bool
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


class Audiobook(TypedDict):
    """The published audiobook, to play or download."""
    name: str
    audio: str
    made: float
    megabytes: float
    older: bool                        # made before the newest rendered chapter


class SavedRender(TypedDict):
    """A book's render while none runs (``web/render_surface.RenderSurface``)."""
    audiobook: Audiobook | None
    notes: list[str]
    to_render: int
    elsewhere: bool                    # another program renders the book now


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
    saved: SavedRender | None          # no render runs: what is saved instead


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


class WorkingPassage(TypedDict):
    """A passage being made now: ``stage`` is ``speaking``, ``checking`` or ``next`` (waiting for a node)."""
    chapter: int | None
    segment_ids: list[str]
    stage: str
    node: str | None
    rejected: int


class LiveRender(TypedDict):
    """A followed render of a book while it runs or waits: its chapter states, the passages being made, the takes it
    accepted (those after the number asked for; ``seq`` is the newest) and its failed passages' failures."""
    job_id: str
    title: str
    state: str
    words: str
    run_surface: str | None
    chapters: dict[str, str]
    takes: dict[str, LiveTake]
    seq: int
    working: list[WorkingPassage]
    failed: dict[str, int]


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


class CastRow(TypedDict):
    """One voice in the cast list, as the terminal lists it (``cast_tui_model.CastController.visible``)."""
    voice_id: str
    label: str
    shared: bool
    mark: str
    member: bool
    status: str
    note: str
    earlier_book: str | None
    slug: str                 # its name in the page's address
    audio: list[str]          # its accepted recording(s), to hear it from the list


class CastStatusCount(TypedDict):
    status: str
    count: int


class CastJob(TypedDict):
    """One job of the cast's queue (``tui_jobs.Job``): a generation, a save, a model request."""
    job_id: str
    label: str
    state: str
    lane: str
    error: str
    error_type: str
    voice_id: str | None


class CastLog(TypedDict):
    seq: int
    severity: str
    text: str


class CastFilterState(TypedDict):
    status: str | None
    text: str
    by_status: bool
    show_all: bool


class CastEmpty(TypedDict):
    """Why the voice list shows nothing; ``filtered``: a filter hides every voice, so clearing it shows them."""
    text: str
    filtered: bool


class CastSnapshot(TypedDict):
    """A book's cast on the web (``web/cast_surface.CastSurface``): the list, its jobs and log, its actions."""
    in_book: bool             # false: the shared voices, which have no book (no accent plan, no series)
    undecided: list[str]      # the voices whose accent nobody has decided, by name
    accents_unsaved: bool     # the accent plan beside this cast has unsaved changes
    surface_id: str
    kind: str
    version: Version
    drawn: int
    title: str
    summary: str
    filter: CastFilterState
    rows: list[CastRow]
    slugs: dict[str, str]     # every voice's address name → its ID, also of voices the filter hides
    statuses: list[CastStatusCount]
    empty: CastEmpty | None
    jobs: list[CastJob]
    log: list[CastLog]
    busy: list[str]
    compare: list[str] | None
    flows: list[FlowRow]


class CastDetail(TypedDict):
    title: str
    text: str
    key: str
    main: bool                # shown first; the others under "More about this voice"


class CastTake(TypedDict):
    take: str
    accepted: bool
    created: str
    designer: str
    clips: int
    verified: str
    audio: list[str]          # played in order: one recording, or a voice's clips
    marked: bool
    actions: list[str]        # the flows of scope "take" that can be used on this one


class CastVoice(TypedDict):
    """One voice's details and takes, as the terminal's right-hand side shows them."""
    voice_id: str
    label: str
    earlier_book: str | None
    status: str
    note: str
    ready: bool               # it has an accepted recording
    details: list[CastDetail]
    takes: list[CastTake]
    flows: list[FlowRow]


class PronounceAction(TypedDict):
    key: str
    label: str


class PronounceLine(TypedDict):
    seq: int
    text: str


class PronouncePlaying(TypedDict):
    id: str
    audio: str | None
    title: str


class SentencePiece(TypedDict):
    text: str
    marked: bool


class ReadingForm(TypedDict):
    label: str
    word: str
    value: str


class PronounceDefine(TypedDict):
    """The reading being chosen (``NameTool.report`` "define")."""
    reading: str
    say_as: str
    respelling: str
    applies: str
    forms: list[ReadingForm]
    sentence: list[SentencePiece]


class PronounceTag(TypedDict):
    """One use to decide (``NameTool.report`` "tag")."""
    question: str
    label: str
    before: str
    word: str
    after: str


class QueueEntry(TypedDict):
    number: int
    word: str
    description: str
    queued: bool
    error: bool
    conflict: bool


class PronounceSnapshot(TypedDict):
    """pronounce or the listening queue on the web (``web/pronounce_surface.PronounceSurface``)."""
    surface_id: str
    kind: str
    version: Version
    title: str
    heading: str
    waiting: bool
    status: str
    lines: list[PronounceLine]
    playing: PronouncePlaying | None
    ended: bool
    speed_key: str
    actions: list[PronounceAction]
    help: str
    define: PronounceDefine | None
    tag: PronounceTag | None
    rows: list[QueueEntry]
    highlighted: int | None


class PartOption(TypedDict):
    id: str
    label: str


class PronounceNeeds(TypedDict):
    """What an action asks first: a typed reading, parts of speech, or nothing (``kind`` null)."""
    kind: Literal["typed", "parts"] | None
    title: str
    value: str
    help: str
    too_few: str
    options: list[PartOption]
    selected: list[str]


class ToneLine(TypedDict):
    text: str
    tone: str


class QueueDetail(TypedDict):
    lines: list[ToneLine]


class WordRow(TypedDict):
    """A chosen pronunciation in effect (``renderer/saved_words.rows``)."""
    word: str
    reading: str
    parts: str                         # the parts of speech that get it
    origin: str | None                 # the earlier book it was chosen in
    uses: int
    status: str
    ready: bool
    flows: list[FlowRow]


class WordsSnapshot(TypedDict):
    """A book's Pronunciations page (``web/words_surface.WordsSurface``)."""
    surface_id: str
    kind: str
    version: Version
    words: list[WordRow]
    empty: str
    older: int                         # entries an earlier version of the program found
    flows: list[FlowRow]


class NoteRow(TypedDict):
    note_id: str
    cells: list[str]                   # From, Scope, Topics, Note (``series_notes.row``)
    retired: bool


class NotesSnapshot(TypedDict):
    """A book's series notes on the web (``web/notes_surface.NotesSurface``)."""
    surface_id: str
    kind: str
    version: Version
    title: str
    notes: list[NoteRow]
    empty: str
    notices: list[str]
    busy: list[str]
    flows: list[FlowRow]


class NoteDetail(TypedDict):
    note_id: str | None
    text: str
    flows: list[FlowRow]


class AccentGroupRow(TypedDict):
    """One row of the accent plan's groups (``accent_review.group_rows``): accent, origin, count as pieces."""
    key: str
    cells: list[list[ToneLine]]


class AccentsSnapshot(TypedDict):
    """A book's accent plan on the web (``web/accent_surface.AccentSurface``)."""
    surface_id: str
    kind: str
    version: Version
    drawn: int
    title: str
    status: str
    groups: list[AccentGroupRow]
    places: dict[str, str]             # a character's address name (as the cast's) → its group's key
    beside: str | None                 # the open cast this plan belongs to; null: ``accents BOOK`` by itself
    dirty: bool
    first: str | None                  # the flow the page starts on opening (a first plan), or null
    jobs: list[CastJob]
    log: list[CastLog]
    busy: list[str]
    flows: list[FlowRow]


class AccentVoice(TypedDict):
    """A character's voice beside the plan: its address in the cast, its state and its recording."""
    slug: str
    status: str
    audio: list[str]


class AccentMember(TypedDict):
    voice_id: str
    label: str
    about: str
    tone: str
    voice: AccentVoice | None


class AccentsBeside(TypedDict):
    """The accent plan beside an open cast."""
    surface_id: str


class AccentGroup(TypedDict):
    key: str | None
    lines: list[list[ToneLine]]
    members: list[AccentMember]
    flows: list[FlowRow]


class AccentPickerRow(TypedDict):
    value: str
    family: str
    current: bool
    search: str
    label: list[ToneLine]              # the row in a filtered list
    grouped: list[ToneLine]            # the row under its family's heading


class AccentPickerSnapshot(TypedDict):
    surface_id: str
    kind: str
    version: Version
    title: str
    help: str
    own: str                           # the last row's value: type an accent of one's own
    typed_default: str                 # what typing one's own starts from when nothing was typed
    rows: list[AccentPickerRow]


class EffectsField(TypedDict):
    field: str
    label: str
    editable: bool
    value_text: str
    help: str
    options: list[str]
    index: int


class EffectsSnapshot(TypedDict):
    """A voice's pitch and sound as cast ``E`` edits them (``web/editor_surfaces.EffectsEditor``)."""
    surface_id: str
    kind: str
    version: Version
    title: str
    fields: list[EffectsField]
    summary: list[str]
    changed: bool
    save_question: str                 # asked before saving ("" saves at once)
    save_title: str
    unsaved: str
    keys: str


class TuningField(TypedDict):
    field: str
    label: str
    group: str
    editable: bool
    help: str
    moved: bool
    options: list[str]
    index: int


class TuningSnapshot(TypedDict):
    """A changed voice's ZONOS3-Mini controls (cast ``g``): ``web/editor_surfaces.TuningEditor``."""
    surface_id: str
    kind: str
    version: Version
    title: str
    fields: list[TuningField]
    summary: list[str]
    changed: bool
    unsaved: str
    keys: str
    make: str                          # the button that makes the clips


class SampleClip(TypedDict):
    position: int
    name: str
    text: str
    changed: bool
    left_out: bool
    heard: str
    source: str
    edit_title: str
    edit_start: str


class SampleSnapshot(TypedDict):
    """A sample's words (cast ``T``) or the next generation's scripts (``s``): ``web/editor_surfaces.SampleEditor``."""
    surface_id: str
    kind: str
    version: Version
    title: str
    clips: list[SampleClip]
    note: str
    keys: str
    summary: list[str]
    changed: bool
    savable: bool                      # Save does something: changed, or words to confirm as they are
    save_question: str
    save_title: str
    unsaved: str
    locked: str                        # why the words cannot be changed, or ""
    playable: bool
    edit_help: str


class RecordingClip(TypedDict):
    position: int
    name: str
    text: str                          # the words to read
    recorded: bool
    state: str                         # "18 seconds, 48 kHz, 32-bit uncompressed", or that it is not recorded yet
    warnings: list[str]
    heard: str
    differs: bool                      # the recognizer heard other words
    said: str                          # what its answer says, or ""
    edit_title: str


class RecordingProcessing(TypedDict):
    names: dict[str, str]              # a browser setting (``echoCancellation``) in plain words
    on: str                            # ``{names}`` filled in by the page
    unknown: str


class RecordingSnapshot(TypedDict):
    """A person's recordings for a new shared voice: ``web/editor_surfaces.RecordingEditor``."""
    surface_id: str
    kind: str
    version: Version
    title: str
    recording_id: str
    clips: list[RecordingClip]
    together: list[str]                # said about the clips side by side
    note: str
    kept: str
    tip: str
    begun: bool
    savable: bool
    nothing: str
    save_question: str
    save_title: str
    leaving: str
    keep: str
    checking: str
    file_help: str
    microphone: dict[str, str]         # by the browser's error name (``NotAllowedError``) or the page's own
    processing: RecordingProcessing
    max_seconds: int
    wanted_seconds: list[int]


class TrialLine(TypedDict):
    position: int
    place: str                         # "Chapter 3"
    who: str
    text: str
    direction: str
    state: Literal["waiting", "making", "ready", "failed"]
    said: str                          # its state in words, or why it failed
    ready: bool
    book: bool                         # the book has a take of its own to compare with
    book_note: str


class TrialSnapshot(TypedDict):
    """A voice tried on lines of the book: ``web/editor_surfaces.TrialEditor``."""
    surface_id: str
    kind: str
    version: Version
    title: str
    note: str
    summary: str
    left_out: str
    problem: str
    lines: list[TrialLine]
    making: bool
    missing: int
    usable: bool                       # false: it is the character's voice already
    use: str
    delete_question: str


class RevisionVoice(TypedDict):
    voice_id: str
    name: str
    now: str
    revised: list[ToneLine]            # tones "added", "removed", ""


class RevisionSnapshot(TypedDict):
    surface_id: str
    kind: str
    version: Version
    title: str
    help: str
    voices: list[RevisionVoice]


class EditorResult(TypedDict):
    ok: bool
    error: str
    audio: list[str]          # played in order: one recording, or a voice's clips


# A question of any kind (``kind`` tells them apart).
FlowAsk = ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | NewCharacterAsk | PlayAsk | OpenAsk

# The shapes the TypeScript types are generated for, in the order they are written; then the unions.
EXPORTED = (Version, RenderMark, Cue, PassageRow, FlowRow, FlowList, ChapterPage, ChapterRow, LegendRole, BannerAction, Banner, BookView,
            SearchMatch, SearchResult, RenderSummary, LibraryBook, LibraryRoot, Library, Blocker, ErrorBody, ShareLink, FlowOption,
            ChoiceAsk, MultiAsk, TextAsk, ConfirmAsk, SpeakerRun, SpeakerParagraph, SpeakerSuggestion, SpeakerRole,
            SpeakerGroup, SpeakerView, SpeakerMenuRow, SpeakerWords, SpeakerAsk, NewCharacterAsk, PlayAsk, OpenAsk, TakeChoice, FlowResult, FlowResponse, FlowEvent,
            SurfaceChanged, TakeRow, TakeAction, TakesView, ListenItem, ListenList, Notice,
            FieldSpec, CommandSpec, Catalog, Upload, Route, RouteResponse, JobSummary, JobList, GlanceTile, JobFailure,
            JobView, LogLine, QuestionBlock, LetterChoice, PromptView, JobQuestion, JobSurfaceRef, Job, FindingRow,
            FindingsSnapshot, NewCharacterDecision, FindingDetail, Finding, JobNotice, Cell, RunRow, RunBookRow,
            RunChapterRow, RunErrorRow, RunRejectedRow, RunTable, RunChapters, RunNodes, RunErrors, RunRejected,
            RunHealth, Audiobook, SavedRender, RunSnapshot, RepairAction, FailureChapter, RunFailure, RunChapterDetail, LiveTake, WorkingPassage, LiveRender,
            BookLive, CastRow, CastStatusCount, CastJob, CastLog, CastFilterState, CastEmpty, CastSnapshot, CastDetail, CastTake, CastVoice,
            PronounceAction, PronounceLine, PronouncePlaying, SentencePiece, ReadingForm, PronounceDefine,
            PronounceTag, QueueEntry, PronounceSnapshot, PartOption, PronounceNeeds, ToneLine, QueueDetail,
            WordRow, WordsSnapshot, NoteRow, NotesSnapshot, NoteDetail, AccentGroupRow, AccentsSnapshot, AccentVoice, AccentMember, AccentsBeside, AccentGroup,
            AccentPickerRow, AccentPickerSnapshot, EffectsField, EffectsSnapshot, TuningField, TuningSnapshot, SampleClip, SampleSnapshot,
            RecordingClip, RecordingProcessing, RecordingSnapshot, TrialLine, TrialSnapshot, RevisionVoice, RevisionSnapshot, EditorResult)
UNIONS = {"FlowAsk": FlowAsk}

