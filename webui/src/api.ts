// Requests to the server. Every word a person reads comes from the server; this file only moves data.
import type {
  BookView, ChapterPage, ErrorBody, FlowList, FlowResponse, Library, ListenList, Notice, SearchResult, TakesView,
  Version,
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

/** What a flow acts on: a passage, a chapter, a take, or (null) the book. */
export type FlowTarget = { segment_id: string } | { chapter: number } | { attempt: number; verdict?: string | null } | null;

/** An answer to a question: an option ID, several, typed text, a yes, how playback ended, a speaker choice. */
export type FlowAnswer = string | string[] | boolean | null | SpeakerAnswer | TakeAnswer;
export type SpeakerAnswer =
  | { action: "assign"; roles: string[] }
  | { action: "new"; name: string; description: string }
  | { action: "unresolved" }
  | { action: "more" };
export interface TakeAnswer { attempt: number; learn: boolean }

let requests = 0;
function requestId(): string {
  requests += 1;
  return `${Date.now().toString(36)}-${requests}`;
}

export const api = {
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
  reload: (surface: string) => request<{ dropped: number }>("POST", `/api/surfaces/${surface}/reload`, {}),
  journal: (surface: string, action: "restore" | "drop") =>
    request<Notice>("POST", `/api/surfaces/${surface}/journal`, { action }),
};
