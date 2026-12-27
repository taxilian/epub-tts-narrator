// The page's own addresses. Everything about a book is under its folder's name: /<book>/cast, /<book>/render,
// /<book>/activity/<job>. /books is the library; /commands and /activity hold what belongs to no single book.
// Addresses from before (#/book/<id>, #/jobs/<id>, #/commands?book=<id>) are read once and replaced (oldAddress).
import { useSyncExternalStore } from "react";
import type { JobSummary, LibraryBook } from "./api.gen";

export const VIEWS = ["read", "cast", "accents", "pronunciations", "notes", "render"] as const;
export type View = (typeof VIEWS)[number];

export type Route =
  | { page: "home" }
  | { page: "books" }
  | { page: "view"; book: string; view: View; item: string | null }
  | { page: "commands"; book: string | null; command: string | null }
  | { page: "activity"; book: string | null; job: string | null }
  | { page: "unknown"; path: string };

function isView(value: string): value is View {
  return (VIEWS as readonly string[]).includes(value);
}

function decoded(part: string): string {
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

export function parseRoute(path: string): Route {
  const parts = path.split("/").filter(Boolean).map(decoded);
  const [first, second, third] = parts;
  if (first === undefined) return { page: "home" };
  if (first === "books" && parts.length === 1) return { page: "books" };
  if (first === "commands" && parts.length <= 2) return { page: "commands", book: null, command: second ?? null };
  if (first === "activity" && parts.length <= 2) return { page: "activity", book: null, job: second ?? null };
  if (parts.length > 3) return { page: "unknown", path };
  if (second === undefined) return { page: "view", book: first, view: "read", item: null };
  if (isView(second)) return { page: "view", book: first, view: second, item: third ?? null };
  if (second === "commands") return { page: "commands", book: first, command: third ?? null };
  if (second === "activity") return { page: "activity", book: first, job: third ?? null };
  return { page: "unknown", path };
}

function join(...parts: (string | null | undefined)[]): string {
  // A command's key keeps its colon ("renderer:cast"), which is allowed in a path.
  return `/${parts.filter((part): part is string => Boolean(part))
    .map((part) => encodeURIComponent(part).replace(/%3A/g, ":")).join("/")}`;
}

export const viewHref = (book: string, view: View, item?: string | null) => join(book, view, item);
export const commandHref = (command: string | null, book?: string | null) => join(book, "commands", command);
export const activityHref = (job: string | null, book?: string | null) => join(book, "activity", job);

/** The shared voices' cast: a book's address and ID, without a book (web/library.SHARED_VOICES). */
export const SHARED_VOICES = "shared-voices";
export const SHARED_BOOK: LibraryBook = {
  book_id: SHARED_VOICES, slug: SHARED_VOICES, name: SHARED_VOICES, root: "", title: "Shared voices", authors: [], chapters: 0,
  state: "published", stage: null, ready: true, continues: null, chain: SHARED_VOICES,
  render: { status: null, published: false }, in_use: [],
};

/** Where a job is shown: a book's view when it is that view's screen, else under its book's activity. */
export function jobHref(job: JobSummary, books: readonly LibraryBook[]): string {
  if (job.books[0] === SHARED_VOICES && job.view_kind === "cast") return viewHref(SHARED_VOICES, "cast");
  const book = job.books.length === 1 ? books.find((item) => item.book_id === job.books[0]) : undefined;
  if (book && job.view_kind) return viewHref(book.slug, job.view_kind);
  return activityHref(job.job_id, book?.slug);
}

/** The address an old one (in the hash) means now, or null when it names nothing that exists. */
export function oldAddress(hash: string, books: readonly LibraryBook[], jobs: readonly JobSummary[]): string | null {
  const [path = "", search = ""] = hash.replace(/^#/, "").split("?", 2);
  const slug = (id: string | null) => books.find((book) => book.book_id === id)?.slug ?? null;
  const [first, second] = path.split("/").filter(Boolean).map(decoded);
  if (first === undefined) return "/books";
  if (first === "book") {
    const book = slug(second ?? null);
    return book ? viewHref(book, "read") : null;
  }
  if (first === "commands") return commandHref(second ?? null, slug(new URLSearchParams(search).get("book")));
  if (first === "jobs") {
    if (!second) return activityHref(null);
    const job = jobs.find((item) => item.job_id === second);
    return job ? jobHref(job, books) : null;
  }
  return null;
}

const listeners = new Set<() => void>();
const changed = () => { for (const listener of listeners) listener(); };

/** At the shared address the login stays in the address (web/app.py), so the address bar is always a link that opens
 * this page for whoever gets it. */
export function withLogin(href: string, search: string): string {
  const login = new URLSearchParams(search).get("login");
  return login === null || href.includes("?") || href.includes("#") ? href : `${href}?login=${encodeURIComponent(login)}`;
}

/** Go to one of the page's own addresses, without loading the page again. */
export function navigate(to: string, options: { replace?: boolean } = {}): void {
  const href = withLogin(to, window.location.search);
  if (href !== window.location.pathname + window.location.search + window.location.hash) {
    if (options.replace) window.history.replaceState(null, "", href);
    else window.history.pushState(null, "", href);
  }
  changed();
}

/** Links within the page change the view; anything else (a download, a new tab, another site) is the browser's. */
export function followLinks(event: MouseEvent): void {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link = event.target instanceof Element ? event.target.closest("a") : null;
  if (!link || link.target || link.hasAttribute("download") || link.origin !== window.location.origin
      || link.pathname.startsWith("/api/") || link.pathname === "/login") return;
  event.preventDefault();
  navigate(link.pathname + link.search + link.hash);
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  window.addEventListener("popstate", listener);
  window.addEventListener("hashchange", listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("popstate", listener);
    window.removeEventListener("hashchange", listener);
  };
}

const address = () => window.location.pathname + window.location.hash;

export function useAddress(): { route: Route; oldHash: string | null } {
  const now = useSyncExternalStore(subscribe, address);
  const at = now.indexOf("#");
  const hash = at < 0 ? "" : now.slice(at);
  return { route: parseRoute(at < 0 ? now : now.slice(0, at)), oldHash: hash.startsWith("#/") ? hash : null };
}
