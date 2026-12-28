// Requests to the server. Every word a person reads comes from the server; this file only moves data.
import type { Blocker, WordsSnapshot, ShareLink, AccentGroup, AccentPickerSnapshot, AccentsBeside, AccentsSnapshot, EditorResult, EffectsSnapshot, TuningSnapshot, RevisionSnapshot,
  SampleSnapshot, RecordingSnapshot, TrialSnapshot,
  BookLive, BookView, CastSnapshot, CastVoice, Catalog, ChapterPage, NoteDetail, NotesSnapshot, PronounceNeeds, PronounceSnapshot, QueueDetail, ErrorBody, Finding, FindingsSnapshot, FlowList, FlowResponse, Job, JobList,
  JobSummary, Library, ListenList, Notice, RouteResponse, RunChapterDetail, RunFailure, RunSnapshot, SearchResult,
  TakesView, Upload, Version,
} from "./api.gen";

export class ApiError extends Error {
  readonly status: number;
  /** The job in the way (409), so the page can lead to it. */
  readonly blocker: Blocker | null;
  constructor(status: number, message: string, blocker: Blocker | null = null) {
    super(message);
    this.status = status;
    this.blocker = blocker;
  }
}

function isErrorBody(value: unknown): value is ErrorBody {
  return typeof value === "object" && value !== null && typeof (value as { error?: unknown }).error === "string";
}

async function request<T>(method: "GET" | "POST" | "DELETE", path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, credentials: "same-origin", headers: { Accept: "application/json" } };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { Accept: "application/json", "Content-Type": "application/json" };
  }
  const response = await fetch(path, init);
  const text = await response.text();
  let value: unknown;
  try {
    value = text ? JSON.parse(text) : null;
  } catch {
    value = null;
  }
  if (!response.ok) {
    throw new ApiError(response.status, isErrorBody(value) ? value.error : `The server answered ${response.status}`,
                       isErrorBody(value) ? value.blocker ?? null : null);
  }
  return value as T;
}

function query(params: Record<string, string | number | boolean | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === false || value === "") continue;
    search.set(key, value === true ? "true" : String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

export interface OpenedSurface {
  surface_id: string;
  kind: string;
  version: Version;
}

export interface ViewOptions {
  showIgnored: boolean;
  voice: string | null;
}

/** What a flow acts on: a passage, a chapter, a take, a finding, a render's failure, book or rejected take, or
 * (null) the book or the run. */
export type FlowTarget = { segment_id: string } | { chapter: number } | { attempt: number; verdict?: string | null }
  | { index: number } | { failure: number } | { book: string } | { rejection: string } | CastTarget
  | { note: string | null } | { word: string } | AccentTarget | null;
/** The accent plan's highlighted group (a key of its groups) and character. */
export interface AccentTarget { group: string | null; voice_id: string | null }

/** What a cast action acts on: the voice listed, its take highlighted, a job of the queue. */
/** `segments`: the lines chosen on the Read page to hear in another voice (the `try` action). */
export interface CastTarget { voice_id: string | null; take: string | null; job: string | null; segments?: string[] }

/** An answer to a question: an option ID, several, typed text, a yes, how playback ended, a speaker choice. */
export type FlowAnswer = string | string[] | boolean | null | SpeakerAnswer | TakeAnswer | OwnAccent;
/** The accent picker's answer to type an accent of one's own, starting from `own`. */
export interface OwnAccent { own: string }
export type SpeakerAnswer =
  | { action: "assign"; roles: string[] }
  | { action: "new"; name: string; description: string }
  | { action: "unresolved" | "more" | "skip" | "stop" | "back" };
export interface TakeAnswer { attempt: number; learn: boolean }

let requests = 0;
function requestId(): string {
  requests += 1;
  return `${Date.now().toString(36)}-${requests}`;
}

/** A form's values by option (``catalog.FieldSpec.dest``). */
export type FormValue = string | number | boolean | string[] | null;
export type FormFields = Record<string, FormValue>;

/** A job's answer: a speaker choice, a letter, or a typed line (null: the input ended). */
export type JobAnswer = SpeakerAnswer | string | null;

/** The bytes of a file or a recording, as they are; the server keeps them in a file of its own. */
async function sendBytes<T>(path: string, body: Blob): Promise<T> {
  const response = await fetch(path, {
    method: "POST", credentials: "same-origin", body,
    headers: { Accept: "application/json", "Content-Type": "application/octet-stream" },
  });
  const value: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(response.status, isErrorBody(value) ? value.error : `The server answered ${response.status}`);
  }
  return value as T;
}

export const api = {
  catalog: () => request<Catalog>("GET", "/api/catalog"),
  upload: (file: File) => sendBytes<Upload>(`/api/uploads${query({ name: file.name })}`, file),
  startJob: (key: string, fields: FormFields) =>
    request<JobSummary | RouteResponse>("POST", "/api/jobs", { key, fields, request_id: requestId() }),
  jobs: () => request<JobList>("GET", "/api/jobs"),
  /** A book's cast, accents or notes: the open one, else it opens now. */
  openView: (view: string, book: string) => request<JobSummary>("POST", "/api/views", { view, book }),
  link: () => request<ShareLink>("GET", "/api/link"),
  job: (job: string) => request<Job>("GET", `/api/jobs/${encodeURIComponent(job)}`),
  runAgain: (job: string) =>
    request<JobSummary>("POST", `/api/jobs/${encodeURIComponent(job)}/again`, { request_id: requestId() }),
  stopJob: (job: string, now: boolean) =>
    request<JobSummary>("POST", `/api/jobs/${encodeURIComponent(job)}/${now ? "stop_now" : "stop"}`, {}),
  answerJob: (job: string, question: string, answer: JobAnswer) =>
    request<{ ok: boolean }>("POST", `/api/jobs/${encodeURIComponent(job)}/questions/${encodeURIComponent(question)}`,
                             { answer, request_id: requestId() }),
  jobSurface: (surface: string) => request<FindingsSnapshot>("GET", `/api/job-surfaces/${surface}`),
  finding: (surface: string, index: number) =>
    request<Finding>("GET", `/api/job-surfaces/${surface}/findings/${index}`),
  runView: (surface: string) => request<RunSnapshot>("GET", `/api/job-surfaces/${surface}`),
  runFailure: (surface: string, failure: number) =>
    request<RunFailure>("GET", `/api/job-surfaces/${surface}/failures/${failure}`),
  runChapter: (surface: string, key: string) =>
    request<RunChapterDetail>("GET", `/api/job-surfaces/${surface}/chapter${query({ key })}`),
  expandChapters: (surface: string, expanded: boolean) =>
    request<Record<string, never>>("POST", `/api/job-surfaces/${surface}/expand`, { expanded }),
  castView: (surface: string) => request<CastSnapshot>("GET", `/api/job-surfaces/${surface}`),
  castVoice: (surface: string, voice: string) =>
    request<CastVoice>("GET", `/api/job-surfaces/${surface}/voice${query({ voice })}`),
  castList: (surface: string, change: Partial<{ status: string | null; text: string; by_status: boolean;
                                                show_all: boolean }>) =>
    request<Record<string, never>>("POST", `/api/job-surfaces/${surface}/view`, change),
  pronounceView: (surface: string) => request<PronounceSnapshot>("GET", `/api/job-surfaces/${surface}`),
  pronounceNeeds: (surface: string, key: string, number: number | null) =>
    request<PronounceNeeds>("POST", `/api/job-surfaces/${surface}/pronounce`, { action: "needs", values: { key, number } }),
  pronounceAct: (surface: string, key: string, value: string | string[] | null, number: number | null) =>
    request<{ sent: boolean }>("POST", `/api/job-surfaces/${surface}/pronounce`,
                               { action: "act", values: { key, value, number } }),
  queueDetail: (surface: string, number: number) =>
    request<QueueDetail>("POST", `/api/job-surfaces/${surface}/pronounce`, { action: "detail", values: { number } }),
  pronouncePlayed: (surface: string, id: string, how: "finished" | "stopped" | "failed") =>
    request<Record<string, never>>("POST", `/api/job-surfaces/${surface}/pronounce`,
                                   { action: "played", values: { id, how } }),
  pronounceInterrupt: (surface: string) =>
    request<Record<string, never>>("POST", `/api/job-surfaces/${surface}/pronounce`, { action: "interrupt", values: {} }),
  accentsView: (surface: string) => request<AccentsSnapshot>("GET", `/api/job-surfaces/${surface}`),
  /** The accent plan beside the open cast: opened, or the one already open. */
  accentsBeside: (cast: string) => request<AccentsBeside>("POST", `/api/job-surfaces/${cast}/accents`, {}),
  accentGroup: (surface: string, group: string | null) =>
    request<AccentGroup>("GET", `/api/job-surfaces/${surface}/group${query({ group: group ?? "" })}`),
  accentPicker: (surface: string) => request<AccentPickerSnapshot>("GET", `/api/job-surfaces/${surface}`),
  tuningView: (surface: string) => request<TuningSnapshot>("GET", `/api/job-surfaces/${surface}`),
  effectsView: (surface: string) => request<EffectsSnapshot>("GET", `/api/job-surfaces/${surface}`),
  sampleView: (surface: string) => request<SampleSnapshot>("GET", `/api/job-surfaces/${surface}`),
  trialView: (surface: string) => request<TrialSnapshot>("GET", `/api/job-surfaces/${surface}`),
  recordingView: (surface: string) => request<RecordingSnapshot>("GET", `/api/job-surfaces/${surface}`),
  /** One clip of a voice being recorded: the audio itself. */
  sendRecording: (surface: string, position: number, audio: Blob) =>
    sendBytes<EditorResult>(`/api/job-surfaces/${surface}/recording?position=${position}`, audio),
  revisionView: (surface: string) => request<RevisionSnapshot>("GET", `/api/job-surfaces/${surface}`),
  /** A change to an editor a cast flow opened (its draft), or a listen (its audio). */
  editor: (surface: string, action: string, values: Record<string, string | number | boolean | null> = {}) =>
    request<EditorResult>("POST", `/api/job-surfaces/${surface}/editor`, { action, values }),
  notesView: (surface: string) => request<NotesSnapshot>("GET", `/api/job-surfaces/${surface}`),
  note: (surface: string, note: string | null) =>
    request<NoteDetail>("GET", `/api/job-surfaces/${surface}/note${query({ note: note ?? "" })}`),
  closeScreen: (surface: string, now: boolean) =>
    request<{ closed: boolean; running: string[]; unsaved: string[] }>("POST", `/api/job-surfaces/${surface}/close`, { now }),
  /** `known`: the render the page already follows, and the newest take it has of it. */
  bookLive: (book: string, known: { job: string; after: number } | null) =>
    request<BookLive>("GET", `/api/live${query({ book, job: known?.job ?? null, after: known === null ? null : String(known.after) })}`),
  library: () => request<Library>("GET", "/api/library"),
  /** A book's chosen pronunciations. */
  words: (surface: string) => request<WordsSnapshot>("GET", `/api/surfaces/${surface}/words`),
  openSurface: (kind: string, book: string) => request<OpenedSurface>("POST", "/api/surfaces", { kind, book }),
  book: (surface: string, view: ViewOptions) =>
    request<BookView>("GET", `/api/surfaces/${surface}/book${query({ show_ignored: view.showIgnored, voice: view.voice })}`),
  chapter: (surface: string, chapter: number, view: ViewOptions, q: string) =>
    request<ChapterPage>(
      "GET",
      `/api/surfaces/${surface}/chapters/${chapter}${query({ show_ignored: view.showIgnored, voice: view.voice, q })}`,
    ),
  search: (surface: string, q: string, view: ViewOptions) =>
    request<SearchResult>(
      "GET",
      `/api/surfaces/${surface}/search${query({ q, show_ignored: view.showIgnored, voice: view.voice })}`,
    ),
  flows: (surface: string, target: FlowTarget) =>
    request<FlowList>("GET", `/api/surfaces/${surface}/flows${query(target && "segment_id" in target
      ? { segment_id: target.segment_id } : target && "chapter" in target ? { chapter: target.chapter } : {})}`),
  startFlow: (surface: string, flow: string, target: FlowTarget, version: Version | null) =>
    request<FlowResponse>("POST", `/api/surfaces/${surface}/flows`, { flow, target, version, request_id: requestId() }),
  answerFlow: (flowId: string, askId: string, answer: FlowAnswer) =>
    request<FlowResponse>("POST", `/api/flows/${flowId}`, { ask_id: askId, answer, request_id: requestId() }),
  cancelFlow: (flowId: string) => request<FlowResponse>("DELETE", `/api/flows/${flowId}`),
  takes: (surface: string) => request<TakesView>("GET", `/api/surfaces/${surface}/takes`),
  listen: (surface: string, chapter: number, start: string | null) =>
    request<ListenList>("GET", `/api/surfaces/${surface}/chapters/${chapter}/listen${query({ start })}`),
  rerender: (surface: string) =>
    request<JobSummary>("POST", `/api/surfaces/${surface}/rerender`, { request_id: requestId() }),
  reload: (surface: string) => request<{ dropped: number }>("POST", `/api/surfaces/${surface}/reload`, {}),
  journal: (surface: string, action: "restore" | "drop") =>
    request<Notice>("POST", `/api/surfaces/${surface}/journal`, { action }),
};
