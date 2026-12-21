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

export interface ChapterPage {
  chapter: number;
  title: string;
  state: string;
  version: Version;
  rows: PassageRow[];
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
