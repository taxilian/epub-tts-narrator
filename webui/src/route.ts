// The page's own routes, in the address's hash: #/ (library) and #/book/<book id>.
import { useEffect, useState } from "react";

export type Route = { page: "library" } | { page: "book"; book: string };

export function parseRoute(hash: string): Route {
  const path = hash.replace(/^#/, "");
  const match = /^\/book\/(.+)$/.exec(path);
  if (match && match[1]) return { page: "book", book: decodeURIComponent(match[1]) };
  return { page: "library" };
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
