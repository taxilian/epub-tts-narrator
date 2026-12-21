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

export interface ErrorBody {
  error: string;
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
}

export interface PlayAsk {
  kind: "play";
  ask_id: string;
  title: string;
  help: string;
  error: string | null;
  audio: string;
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
}

export interface FlowResponse {
  flow_id: string;
  ask: ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | PlayAsk | OpenAsk | null;
  waiting: string | null;
  busy: string | null;
  result: FlowResult | null;
}

export interface FlowEvent {
  flow_id: string;
  surface_id: string;
  ask: ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | PlayAsk | OpenAsk | null;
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

export type FlowAsk = ChoiceAsk | MultiAsk | TextAsk | ConfirmAsk | SpeakerAsk | PlayAsk | OpenAsk;
