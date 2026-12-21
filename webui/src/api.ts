// Requests to the server. Every word a person reads comes from the server; this file only moves data.
import type {
  BookLive, BookView, Catalog, ChapterPage, ErrorBody, Finding, FindingsSnapshot, FlowList, FlowResponse, Job, JobList,
  JobSummary, Library, ListenList, Notice, RouteResponse, RunChapterDetail, RunFailure, RunSnapshot, SearchResult,
  TakesView, Upload, Version,
} from "./api.gen";

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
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
    throw new ApiError(response.status, isErrorBody(value) ? value.error : `The server answered ${response.status}`);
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
  | { index: number } | { failure: number } | { book: string } | { rejection: string } | null;

/** An answer to a question: an option ID, several, typed text, a yes, how playback ended, a speaker choice. */
export type FlowAnswer = string | string[] | boolean | null | SpeakerAnswer | TakeAnswer;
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

async function upload(file: File): Promise<Upload> {
  const response = await fetch(`/api/uploads${query({ name: file.name })}`, {
    method: "POST", credentials: "same-origin", body: file,
    headers: { Accept: "application/json", "Content-Type": "application/octet-stream" },
  });
  const value: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(response.status, isErrorBody(value) ? value.error : `The server answered ${response.status}`);
  }
  return value as Upload;
}

export const api = {
  catalog: () => request<Catalog>("GET", "/api/catalog"),
  upload,
  startJob: (key: string, fields: FormFields) =>
    request<JobSummary | RouteResponse>("POST", "/api/jobs", { key, fields, request_id: requestId() }),
  jobs: () => request<JobList>("GET", "/api/jobs"),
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
  bookLive: (book: string) => request<BookLive>("GET", `/api/live${query({ book })}`),
  library: () => request<Library>("GET", "/api/library"),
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
