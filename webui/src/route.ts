// The page's own routes, in the address's hash: #/ (library), #/book/<book id>, #/commands[/<key>[?book=…]],
// #/jobs and #/jobs/<job id>.
import { useEffect, useState } from "react";

export type Route =
  | { page: "library" }
  | { page: "book"; book: string }
  | { page: "commands"; command: string | null; book: string | null }
  | { page: "jobs" }
  | { page: "job"; job: string };

export function parseRoute(hash: string): Route {
  const [path = "", search = ""] = hash.replace(/^#/, "").split("?", 2);
  const params = new URLSearchParams(search);
  const book = /^\/book\/(.+)$/.exec(path);
  if (book && book[1]) return { page: "book", book: decodeURIComponent(book[1]) };
  const command = /^\/commands(?:\/(.+))?$/.exec(path);
  if (command) return { page: "commands", command: command[1] ? decodeURIComponent(command[1]) : null,
                        book: params.get("book") };
  const job = /^\/jobs\/(.+)$/.exec(path);
  if (job && job[1]) return { page: "job", job: decodeURIComponent(job[1]) };
  if (path === "/jobs") return { page: "jobs" };
  return { page: "library" };
}

export function commandHref(command: string | null, book?: string | null): string {
  const base = command ? `#/commands/${encodeURIComponent(command)}` : "#/commands";
  return book ? `${base}?book=${encodeURIComponent(book)}` : base;
}

export function jobHref(job: string): string {
  return `#/jobs/${encodeURIComponent(job)}`;
}

export function bookHref(book: string): string {
  return `#/book/${encodeURIComponent(book)}`;
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));
  useEffect(() => {
    const changed = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", changed);
    return () => window.removeEventListener("hashchange", changed);
  }, []);
  return route;
}
