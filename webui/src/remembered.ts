// What this browser remembers between visits: the book last worked on, and where each view was left.
// Only a convenience: a browser that keeps nothing (or forgets) works the same.
import { useCallback, useState } from "react";
import { VIEWS, type View } from "./route";

function read(key: string): string | null {
  try {
    return window.localStorage.getItem(`audiobook-studio:${key}`);
  } catch {
    return null;
  }
}

function write(key: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(`audiobook-studio:${key}`);
    else window.localStorage.setItem(`audiobook-studio:${key}`, value);
  } catch {
    // Storage is full or refused: nothing depends on it.
  }
}

export const lastBook = () => read("book");
export const rememberBook = (slug: string) => write("book", slug);

/** The view last looked at, so the site opens where it was left. */
export function lastView(): View {
  const view = read("view");
  return VIEWS.find((item) => item === view) ?? "read";
}
export const rememberView = (view: View) => write("view", view);

/** One text of a book's view (the chapter read, the voice looked at), kept for the next visit. */
export function useRemembered(key: string): [string | null, (value: string | null) => void] {
  const [value, setValue] = useState(() => read(key));
  const set = useCallback((next: string | null) => {
    setValue(next);
    write(key, next);
  }, [key]);
  return [value, set];
}

/** The chapter last on the screen in a book's Read page (counted from 0), on this device. */
export function rememberedChapter(slug: string): number | null {
  const kept = Number(read(`chapter:${slug}`) ?? NaN);
  return Number.isInteger(kept) && kept >= 0 ? kept : null;
}

export const rememberChapter = (slug: string, chapter: number) => write(`chapter:${slug}`, String(chapter));
