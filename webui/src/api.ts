// Requests to the server. Every word a person reads comes from the server; this file only moves data.
import type { BookView, ChapterPage, ErrorBody, Library, SearchResult, Version } from "./api.gen";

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

function query(params: Record<string, string | boolean | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === false || value === "") continue;
    search.set(key, value === true ? "true" : value);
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
};
