// Generated from epub_tts_narrator/web/schema.py by `python -m epub_tts_narrator.web.typescript`.
// Do not edit: change the Python shapes and regenerate.

export interface Version {
  epoch: string;
  counter: number;
}

export interface RenderMark {
  state: "none" | "rendering" | "accepted" | "accepted_unfinished" | "out_of_date" | "rejected" | "failed";
  attempt: number | null;
  duration: number | null;
  request_hash: string | null;
  basis: string | null;
}

export interface Cue {
  kind: string;
  label: string;
}

export interface PassageRow {
  segment_id: string;
  block_id: string;
  start: number;
  end: number;
  text: string;
  book_text: string | null;
  kind: string;
  role_ids: string[];
  labels: string[];
  speaker: string;
  colour_slots: (number | null)[];
  reader: "main" | "other" | null;
  direction: string;
  cues: Cue[];
  flags: string[];
  ignored: boolean;
  pending: boolean;
  paragraph_start: boolean;
  render: RenderMark;
  time_range: number[] | null;
  matches: number[][];
}

export interface FlowRow {
  id: string;
  label: string;
  keys: string;
  help: string;
  available: boolean;
  menu: boolean;
  scope: string;
}

export interface FlowList {
  flows: FlowRow[];
}

export interface ChapterPage {
  chapter: number;
  title: string;
  state: string;
  version: Version;
  rows: PassageRow[];
  flows: FlowRow[];
}

export interface ChapterRow {
  chapter: number;
  title: string;
  passages: number;
  review: number;
  unassigned: number;
  ignored: boolean;
  ignored_lines: number;
  failed: boolean;
  failure: string | null;
}

export interface LegendRole {
  role_id: string;
  voice_id: string | null;
  label: string;
  kind: string;
  colour_slot: number | null;
  lines: number;
}

export interface BannerAction {
  id: string;
  label: string;
  primary: boolean;
}

export interface Banner {
  id: string;
  severity: "info" | "warning";
  text: string;
  actions: BannerAction[];
}

export interface BookView {
  book_id: string;
  title: string;
  authors: string[];
  chapters: ChapterRow[];
  legend: LegendRole[];
  palette: string[];
  main_narrator: string | null;
  pending: number;
  notice: string;
  version: Version;
  stale: boolean;
  stale_lines: number;
  journal: number;
  pending_text: string;
  banners: Banner[];
  flows: FlowRow[];
}

export interface SearchMatch {
  chapter: number;
  segment_id: string;
}

export interface SearchResult {
  query: string;
  matches: SearchMatch[];
  notice: string;
}

export interface RenderSummary {
  status: string | null;
  published: boolean;
}

export interface LibraryBook {
  book_id: string;
  slug: string;
  name: string;
  root: string;
  title: string;
  authors: string[];
  chapters: number;
  state: "published" | "pending";
  stage: string | null;
  ready: boolean;
  continues: string | null;
  chain: string;
  render: RenderSummary;
  in_use: string[];
}

export interface LibraryRoot {
  index: number;
  name: string;
  exists: boolean;
}

export interface Library {
  roots: LibraryRoot[];
  books: LibraryBook[];
}

export interface Blocker {
  job_id: string;
  title: string;
  book: string | null;
  view: "read" | "cast" | "accents" | "pronunciations" | "notes" | "render" | null;
}

export interface ErrorBody {
  error: string;
  blocker: Blocker | null;
}

export interface ShareLink {
  origin: string;
  login: string;
  shared: boolean;
}

export interface FlowOption {
  id: string;
  label: string;
  detail: string;
  disabled: boolean;
}

export interface ChoiceAsk {
  kind: "choice";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  options: FlowOption[];
  filterable: boolean;
  filter: string;
}

export interface MultiAsk {
  kind: "multi";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  options: FlowOption[];
  selected: string[];
  minimum: number | null;
  order: string;
  too_few: string | null;
  none: string[];
}

export interface TextAsk {
  kind: "text";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  initial: string;
  limit: number | null;
  single_line: boolean;
  send: string;
}

export interface ConfirmAsk {
  kind: "confirm";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  message: string;
  yes: string;
  no: string;
  danger: boolean;
}

export interface SpeakerRun {
  speakers: string[];
  text: string;
  target: boolean;
}

export interface SpeakerParagraph {
  block_id: string;
  runs: SpeakerRun[];
}

export interface SpeakerSuggestion {
  role_id: string;
  label: string;
  reason: string;
}

export interface SpeakerRole {
  role_id: string;
  label: string;
  kind: string;
  voice_id: string | null;
  since: number | null;
}

export interface SpeakerGroup {
  roles: string[];
  since: number | null;
  label: string;
}

export interface SpeakerView {
  segment_id: string;
  book: string;
  chapter: string;
  paragraphs: SpeakerParagraph[];
  target: number;
  suggestions: SpeakerSuggestion[];
  roles: SpeakerRole[];
  groups: SpeakerGroup[];
  together_first: boolean;
  labels: Record<string, string>;
  names: Record<string, string>;
  error: string | null;
}

export interface SpeakerMenuRow {
  kind: "heading" | "role" | "group" | "action";
  text: string;
  role_id: string | null;
  roles: string[];
  label: string;
  number: number | null;
  note: string;
  best: boolean;
  action: string | null;
  detail: string;
}

export interface SpeakerWords {
  together_title: string;
  too_few: string;
  new_title: string;
  new_note: string;
  name: string;
  description: string;
}

export interface SpeakerAsk {
  kind: "speaker";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  view: SpeakerView;
  actions: string[];
  note: string;
  menu: SpeakerMenuRow[];
  words: SpeakerWords;
  together: string[];
  colours: Record<string, string>;
}

export interface NewCharacterAsk {
  kind: "new_character";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  words: SpeakerWords;
}

export interface PlayAsk {
  kind: "play";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  audio: string[];
}

export interface OpenAsk {
  kind: "open";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  what: string;
  surface_id: string;
}

export interface TakeChoice {
  attempt: number;
  learn: boolean;
}

export interface FlowResult {
  kind: "run" | "done" | "refused" | "cancelled" | "error";
  ok: boolean;
  notice: string;
  detail: string | null;
  detail_title: string;
  value: TakeChoice | null;
  then: string | null;
  page: string | null;
}

export interface FlowResponse {
  flow_id: string;
  ask: ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | NewCharacterAsk | PlayAsk | OpenAsk | null;
  waiting: string | null;
  busy: string | null;
  result: FlowResult | null;
}

export interface FlowEvent {
  flow_id: string;
  surface_id: string;
  ask: ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | NewCharacterAsk | PlayAsk | OpenAsk | null;
  result: FlowResult | null;
}

export interface SurfaceChanged {
  surface_id: string;
  version: Version;
}

export interface TakeRow {
  attempt: number;
  used: boolean;
  verification: string;
  length: string;
  why: string;
  verdict: string | null;
  verdict_label: string;
  usable: string;
  eligible: boolean;
  learnable: boolean;
  heard: string;
  differs: string[];
  audio: string | null;
}

export interface TakeAction {
  flow: string;
  verdict: string | null;
  label: string;
  key: string;
}

export interface TakesView {
  surface_id: string;
  title: string;
  expected: string;
  columns: string[];
  rows: TakeRow[];
  actions: TakeAction[];
  help: string;
  version: Version;
}

export interface ListenItem {
  segment_id: string;
  audio: string;
  label: string;
}

export interface ListenList {
  chapter: number;
  items: ListenItem[];
}

export interface Notice {
  notice: string;
}

export interface FieldSpec {
  dest: string;
  flags: string[];
  kind: "flag" | "switch" | "choice" | "text" | "integer" | "number" | "path" | "list";
  help: string;
  required: boolean;
  positional: boolean;
  multiple: boolean;
  choices: string[];
  default: string | number | number | boolean | string[] | null;
  path: "book" | "book_or_epub" | "book_analysis" | "upload" | "new_book" | "output" | null;
  picker: "voice" | "character" | "chapters" | "chapter" | null;
  danger: boolean;
  group: number | null;
  metavar: string;
}

export interface CommandSpec {
  cli: "analyzer" | "renderer";
  command: string;
  key: string;
  help: string;
  paid: boolean;
  fields: FieldSpec[];
}

export interface Catalog {
  commands: CommandSpec[];
}

export interface Upload {
  upload_id: string;
  name: string;
  size: number;
}

export interface Route {
  page: string;
  state: Record<string, string>;
  book: string | null;
}

export interface RouteResponse {
  route: Route;
}

export interface JobSummary {
  job_id: string;
  key: string;
  command: string;
  title: string;
  state: "starting" | "running" | "stopping" | "finished" | "failed" | "stopped" | "needs you";
  status: number | null;
  words: string;
  started: number;
  ended: number | null;
  books: string[];
  questions: number;
  view_kind: "read" | "cast" | "accents" | "pronunciations" | "notes" | "render" | null;
  held: boolean;
  outside: boolean;
  counter: number;
  can_run_again: boolean;
  next_job: string | null;
  then: string | null;
}

export interface JobList {
  jobs: JobSummary[];
}

export interface GlanceTile {
  name: string;
  value: string;
  detail: string;
  level: string;
}

export interface JobFailure {
  id: number | null;
  text: string;
}

export interface JobView {
  state: string;
  running: boolean;
  stopping: boolean;
  summary: string;
  glance: GlanceTile[];
  failures: JobFailure[];
}

export interface LogLine {
  seq: number;
  text: string;
  severity: "info" | "warning" | "error";
  book: string | null;
  chapter: number | null;
}

export interface QuestionBlock {
  style: "why" | "summary" | "note" | "box" | "plain" | "details" | "cards";
  parts: string[][];
  cards: QuestionBlock[][] | null;
}

export interface LetterChoice {
  letter: string;
  label: string;
  primary: boolean;
}

export interface PromptView {
  text: string;
  question: string;
  context: string;
  choices: string[][];
}

export interface JobQuestion {
  id: string;
  kind: "speaker" | "merge" | "gender" | "narrator" | "joint" | "split" | "choice" | "prompt" | "listen";
  asked: number;
  title: string | null;
  blocks: QuestionBlock[] | null;
  choices: LetterChoice[] | null;
  later: string | null;
  later_words: string | null;
  view: SpeakerView | PromptView | null;
  actions: string[] | null;
  note: string | null;
  menu: SpeakerMenuRow[] | null;
  words: SpeakerWords | null;
  together: string[] | null;
  colours: Record<string, string> | null;
  ask: ChoiceAsk | null;
  audio: string | null;
}

export interface JobSurfaceRef {
  surface_id: string;
  kind: string;
}

export interface Job {
  job_id: string;
  key: string;
  command: string;
  title: string;
  state: "starting" | "running" | "stopping" | "finished" | "failed" | "stopped" | "needs you";
  status: number | null;
  words: string;
  started: number;
  ended: number | null;
  books: string[];
  questions: JobQuestion[];
  view_kind: "read" | "cast" | "accents" | "pronunciations" | "notes" | "render" | null;
  held: boolean;
  outside: boolean;
  counter: number;
  can_run_again: boolean;
  next_job: string | null;
  then: string | null;
  layout: string;
  view: JobView | null;
  logs: LogLine[];
  closing: string[];
  outputs: string[];
  surfaces: JobSurfaceRef[];
  notices: JobNotice[];
}

export interface FindingRow {
  index: number;
  status: string;
  mark: string;
  text: string;
  review_only: boolean;
  saved: string[];
  proposed: string[];
}

export interface FindingsSnapshot {
  surface_id: string;
  kind: "findings";
  version: Version;
  heading: string;
  book: string;
  names: Record<string, string>;
  statuses: Record<string, string>;
  rows: FindingRow[];
  flows: FlowRow[];
}

export interface NewCharacterDecision {
  name: string;
  description: string;
}

export interface FindingDetail {
  number: number;
  total: number;
  chapter: string;
  segment_id: string;
  saved: string[];
  review_only: boolean;
  proposed: string[];
  evidence: string[];
  status: string;
  mark: string;
  status_words: string;
  will_save: string[];
  new: NewCharacterDecision | null;
  direction: string;
  review_flag: boolean;
}

export interface Finding {
  index: number;
  detail: FindingDetail;
  view: SpeakerView;
  colours: Record<string, string>;
}

export interface JobNotice {
  seq: number;
  text: string;
  severity: "info" | "warning" | "error";
}

export interface Cell {
  text: string;
  tone: string;
}

export interface RunRow {
  key: string;
  cells: Cell[];
}

export interface RunBookRow {
  key: string;
  book: string | null;
  state: string;
  cells: Cell[];
}

export interface RunChapterRow {
  key: string;
  book: string | null;
  chapter: number | null;
  state: string;
  summary: boolean;
  failure: number | null;
  cells: Cell[];
}

export interface RunErrorRow {
  key: string;
  id: number;
  kind: string;
  book: string | null;
  chapter: number | null;
  cells: Cell[];
}

export interface RunRejectedRow {
  key: string;
  judged: boolean;
  openable: boolean;
  cells: Cell[];
}

export interface RunTable {
  columns: string[];
  rows: RunBookRow[];
}

export interface RunChapters {
  title: string;
  columns: string[];
  breakdown: Cell[][];
  collapsed: boolean;
  rows: RunChapterRow[];
}

export interface RunNodes {
  coordinators_title: string;
  coordinators: RunRow[];
  work: RunRow[];
  slots_title: string;
  slots: RunRow[];
  summary: Cell[];
  stages: RunRow[];
}

export interface RunErrors {
  title: string;
  columns: string[];
  rows: RunErrorRow[];
}

export interface RunRejected {
  title: string;
  columns: string[];
  rows: RunRejectedRow[];
}

export interface RunHealth {
  level: string;
  text: string;
}

export interface Audiobook {
  name: string;
  audio: string;
  made: number;
  megabytes: number;
  older: boolean;
}

export interface SavedRender {
  audiobook: Audiobook | null;
  notes: string[];
  to_render: number;
  elsewhere: boolean;
}

export interface RunSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  state: string;
  running: boolean;
  summary: string;
  health: RunHealth;
  pause_banner: string | null;
  glance: GlanceTile[];
  books: RunTable;
  chapters: RunChapters;
  nodes: RunNodes;
  errors: RunErrors;
  rejected: RunRejected;
  idle: boolean;
  holds: boolean;
  can_add: boolean;
  changes_books: boolean;
  stopping: boolean;
  flows: FlowRow[];
  saved: SavedRender | null;
}

export interface RepairAction {
  id: string;
  label: string;
}

export interface FailureChapter {
  id: number;
  chapter: number | null;
}

export interface RunFailure {
  id: number;
  kind: string;
  title: string;
  text: string;
  book: string | null;
  chapter: number | null;
  actions: RepairAction[];
  chapters: FailureChapter[];
}

export interface RunChapterDetail {
  key: string;
  title: string;
  lines: string[];
  failure: number | null;
}

export interface LiveTake {
  chapter: number | null;
  audio: string | null;
}

export interface WorkingPassage {
  chapter: number | null;
  segment_ids: string[];
  stage: string;
  node: string | null;
  rejected: number;
}

export interface LiveRender {
  job_id: string;
  title: string;
  state: string;
  words: string;
  run_surface: string | null;
  chapters: Record<string, string>;
  takes: Record<string, LiveTake>;
  seq: number;
  working: WorkingPassage[];
  failed: Record<string, number>;
}

export interface BookLive {
  live: LiveRender | null;
}

export interface CastRow {
  voice_id: string;
  label: string;
  shared: boolean;
  mark: string;
  member: boolean;
  status: string;
  note: string;
  earlier_book: string | null;
  slug: string;
  audio: string[];
}

export interface CastStatusCount {
  status: string;
  count: number;
}

export interface CastJob {
  job_id: string;
  label: string;
  state: string;
  lane: string;
  error: string;
  error_type: string;
  voice_id: string | null;
}

export interface CastLog {
  seq: number;
  severity: string;
  text: string;
}

export interface CastFilterState {
  status: string | null;
  text: string;
  by_status: boolean;
  show_all: boolean;
}

export interface CastEmpty {
  text: string;
  filtered: boolean;
}

export interface CastSnapshot {
  in_book: boolean;
  undecided: string[];
  accents_unsaved: boolean;
  surface_id: string;
  kind: string;
  version: Version;
  drawn: number;
  title: string;
  summary: string;
  filter: CastFilterState;
  rows: CastRow[];
  slugs: Record<string, string>;
  statuses: CastStatusCount[];
  empty: CastEmpty | null;
  jobs: CastJob[];
  log: CastLog[];
  busy: string[];
  compare: string[] | null;
  flows: FlowRow[];
}

export interface CastDetail {
  title: string;
  text: string;
  key: string;
  main: boolean;
}

export interface CastTake {
  take: string;
  accepted: boolean;
  created: string;
  designer: string;
  clips: number;
  verified: string;
  audio: string[];
  marked: boolean;
  actions: string[];
}

export interface CastVoice {
  voice_id: string;
  label: string;
  earlier_book: string | null;
  status: string;
  note: string;
  ready: boolean;
  details: CastDetail[];
  takes: CastTake[];
  flows: FlowRow[];
}

export interface PronounceAction {
  key: string;
  label: string;
}

export interface PronounceLine {
  seq: number;
  text: string;
}

export interface PronouncePlaying {
  id: string;
  audio: string | null;
  title: string;
}

export interface SentencePiece {
  text: string;
  marked: boolean;
}

export interface ReadingForm {
  label: string;
  word: string;
  value: string;
}

export interface PronounceDefine {
  reading: string;
  say_as: string;
  respelling: string;
  applies: string;
  forms: ReadingForm[];
  sentence: SentencePiece[];
}

export interface PronounceTag {
  question: string;
  label: string;
  before: string;
  word: string;
  after: string;
}

export interface QueueEntry {
  number: number;
  word: string;
  description: string;
  queued: boolean;
  error: boolean;
  conflict: boolean;
}

export interface PronounceSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  heading: string;
  waiting: boolean;
  status: string;
  lines: PronounceLine[];
  playing: PronouncePlaying | null;
  ended: boolean;
  speed_key: string;
  actions: PronounceAction[];
  help: string;
  define: PronounceDefine | null;
  tag: PronounceTag | null;
  rows: QueueEntry[];
  highlighted: number | null;
}

export interface PartOption {
  id: string;
  label: string;
}

export interface PronounceNeeds {
  kind: "typed" | "parts" | null;
  title: string;
  value: string;
  help: string;
  too_few: string;
  options: PartOption[];
  selected: string[];
}

export interface ToneLine {
  text: string;
  tone: string;
}

export interface QueueDetail {
  lines: ToneLine[];
}

export interface WordRow {
  word: string;
  reading: string;
  parts: string;
  origin: string | null;
  uses: number;
  status: string;
  ready: boolean;
  flows: FlowRow[];
}

export interface WordsSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  words: WordRow[];
  empty: string;
  older: number;
  flows: FlowRow[];
}

export interface NoteRow {
  note_id: string;
  cells: string[];
  retired: boolean;
}

export interface NotesSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  notes: NoteRow[];
  empty: string;
  notices: string[];
  busy: string[];
  flows: FlowRow[];
}

export interface NoteDetail {
  note_id: string | null;
  text: string;
  flows: FlowRow[];
}

export interface AccentGroupRow {
  key: string;
  cells: ToneLine[][];
}

export interface AccentsSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  drawn: number;
  title: string;
  status: string;
  groups: AccentGroupRow[];
  places: Record<string, string>;
  beside: string | null;
  dirty: boolean;
  first: string | null;
  jobs: CastJob[];
  log: CastLog[];
  busy: string[];
  flows: FlowRow[];
}

export interface AccentVoice {
  slug: string;
  status: string;
  audio: string[];
}

export interface AccentMember {
  voice_id: string;
  label: string;
  about: string;
  tone: string;
  voice: AccentVoice | null;
}

export interface AccentsBeside {
  surface_id: string;
}

export interface AccentGroup {
  key: string | null;
  lines: ToneLine[][];
  members: AccentMember[];
  flows: FlowRow[];
}

export interface AccentPickerRow {
  value: string;
  family: string;
  current: boolean;
  search: string;
  label: ToneLine[];
  grouped: ToneLine[];
}

export interface AccentPickerSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  help: string;
  own: string;
  typed_default: string;
  rows: AccentPickerRow[];
}

export interface EffectsField {
  field: string;
  label: string;
  editable: boolean;
  value_text: string;
  help: string;
  options: string[];
  index: number;
}

export interface EffectsSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  fields: EffectsField[];
  summary: string[];
  changed: boolean;
  save_question: string;
  save_title: string;
  unsaved: string;
  keys: string;
}

export interface TuningField {
  field: string;
  label: string;
  group: string;
  editable: boolean;
  help: string;
  moved: boolean;
  options: string[];
  index: number;
}

export interface TuningSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  fields: TuningField[];
  summary: string[];
  changed: boolean;
  unsaved: string;
  keys: string;
  make: string;
}

export interface SampleClip {
  position: number;
  name: string;
  text: string;
  changed: boolean;
  left_out: boolean;
  heard: string;
  source: string;
  edit_title: string;
  edit_start: string;
}

export interface SampleSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  clips: SampleClip[];
  note: string;
  keys: string;
  summary: string[];
  changed: boolean;
  savable: boolean;
  save_question: string;
  save_title: string;
  unsaved: string;
  locked: string;
  playable: boolean;
  edit_help: string;
}

export interface RecordingClip {
  position: number;
  name: string;
  text: string;
  recorded: boolean;
  state: string;
  warnings: string[];
  heard: string;
  differs: boolean;
  said: string;
  edit_title: string;
}

export interface RecordingProcessing {
  names: Record<string, string>;
  on: string;
  unknown: string;
}

export interface RecordingSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  recording_id: string;
  clips: RecordingClip[];
  together: string[];
  note: string;
  kept: string;
  tip: string;
  begun: boolean;
  savable: boolean;
  nothing: string;
  save_question: string;
  save_title: string;
  leaving: string;
  keep: string;
  checking: string;
  file_help: string;
  microphone: Record<string, string>;
  processing: RecordingProcessing;
  max_seconds: number;
  wanted_seconds: number[];
}

export interface TrialLine {
  position: number;
  place: string;
  who: string;
  text: string;
  direction: string;
  state: "waiting" | "making" | "ready" | "failed";
  said: string;
  ready: boolean;
  book: boolean;
  book_note: string;
}

export interface TrialSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  note: string;
  summary: string;
  left_out: string;
  problem: string;
  lines: TrialLine[];
  making: boolean;
  missing: number;
  usable: boolean;
  use: string;
  delete_question: string;
}

export interface RevisionVoice {
  voice_id: string;
  name: string;
  now: string;
  revised: ToneLine[];
}

export interface RevisionSnapshot {
  surface_id: string;
  kind: string;
  version: Version;
  title: string;
  help: string;
  voices: RevisionVoice[];
}

export interface EditorResult {
  ok: boolean;
  error: string;
  audio: string[];
}

export type FlowAsk = ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | NewCharacterAsk | PlayAsk | OpenAsk;
