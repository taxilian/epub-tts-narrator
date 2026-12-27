// The page: one open book with its views always one tap away (Shell.tsx), or what belongs to no single book:
// the library, the commands and the activity of everything. The address says which (route.ts).
import { useEffect, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { LibraryBook } from "./api.gen";
import { Activity } from "./Activity";
import { Commands } from "./Commands";
import { useServerEvents } from "./events";
import { Library } from "./Library";
import { NoticeProvider, useNotify } from "./notices";
import { OpenView } from "./OpenView";
import { PlayerProvider } from "./player";
import { Problem } from "./Problem";
import { lastBook, lastView, rememberBook } from "./remembered";
import {
  activityHref, commandHref, followLinks, navigate, oldAddress, SHARED_BOOK, SHARED_VOICES, useAddress, viewHref, type Route,
} from "./route";
import { BookShell } from "./Shell";

export function App() {
  useServerEvents();
  useEffect(() => {
    document.addEventListener("click", followLinks);
    return () => document.removeEventListener("click", followLinks);
  }, []);
  return (
    <NoticeProvider>
      <PlayerProvider>
        <Page />
      </PlayerProvider>
    </NoticeProvider>
  );
}

function Page() {
  const { route, oldHash } = useAddress();
  const library = useQuery({ queryKey: ["library"], queryFn: api.library, refetchInterval: 10_000 });
  if (library.isError) return <Outside route={route}><Problem error={library.error} /></Outside>;
  if (!library.data) return <Outside route={route}><p className="quiet pad">Reading the library…</p></Outside>;
  const books = library.data.books;
  if (oldHash !== null) return <Forward hash={oldHash} books={books} />;
  if (route.page === "home") return <Home books={books} />;
  if (route.page === "view" && route.book === SHARED_VOICES) {
    return <Outside route={route}><OpenView view="cast" item={route.view === "cast" ? route.item : null} book={SHARED_BOOK} /></Outside>;
  }
  if ((route.page === "view" || route.page === "commands" || route.page === "activity") && route.book !== null) {
    const slug = route.book;
    const book = books.find((item) => item.slug === slug)
      ?? books.find((item) => item.slug.toLowerCase() === slug.toLowerCase());
    if (!book) return <Outside route={route}><Missing name={slug} /></Outside>;
    return <BookShell key={book.book_id} book={book} books={books} route={route} />;
  }
  return (
    <Outside route={route}>
      {route.page === "commands" ? <Commands command={route.command} library={library.data} book={null} />
        : route.page === "activity" ? <Activity job={route.job} books={books} book={null} />
          : route.page === "books" ? <Library library={library.data} />
            : <Missing name={route.page === "unknown" ? route.path : ""} />}
    </Outside>
  );
}

/** The site's own address: the book last worked on, where it was left; the only book; else the library. */
function Home({ books }: { books: readonly LibraryBook[] }) {
  useEffect(() => {
    const slug = lastBook();
    const book = books.find((item) => item.slug === slug) ?? (books.length === 1 ? books[0] : undefined);
    navigate(book ? viewHref(book.slug, lastView()) : "/books", { replace: true });
  }, [books]);
  return null;
}

/** An address from before (#/book/<id>, #/jobs/<id>, #/commands?book=<id>) replaced by what it means now. */
function Forward({ hash, books }: { hash: string; books: readonly LibraryBook[] }) {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs });
  const notify = useNotify();
  const ready = !jobs.isPending;
  const list = jobs.data?.jobs;
  useEffect(() => {
    if (!ready) return;
    const href = oldAddress(hash, books, list ?? []);
    if (href === null) notify("That link was to something that is no longer open here. Choose a book.", "warning");
    navigate(href ?? "/books", { replace: true });
  }, [ready, list, hash, books, notify]);
  return <p className="quiet pad">Opening…</p>;
}

function Missing({ name }: { name: string }) {
  return (
    <main className="library">
      <h1>Not here</h1>
      <p>There is no book called “{name}” in this library.</p>
      <p><a className="button" href="/books">Choose a book</a></p>
    </main>
  );
}

/** What belongs to no single book, with the way back to the last one. */
function Outside({ route, children }: { route: Route; children: ReactNode }) {
  const slug = lastBook();
  const shared = route.page === "view" && route.book === SHARED_VOICES;
  useEffect(() => { document.title = shared ? "Shared voices" : "Audiobook studio"; }, [shared]);
  return (
    <div className="app">
      <header className="top">
        <a href={slug ? viewHref(slug, lastView()) : "/books"} className="brand" onClick={() => { if (slug) rememberBook(slug); }}>
          {slug ? "← Back to the book" : "Audiobook studio"}
        </a>
        <span className="spacer" />
        <nav className="top-nav" aria-label="Everything">
          <a href="/books" className={route.page === "books" ? "chosen" : undefined}>Books</a>
          <a href={viewHref(SHARED_VOICES, "cast")} className={shared ? "chosen" : undefined}>Shared voices</a>
          <a href={commandHref(null)} className={route.page === "commands" ? "chosen" : undefined}>Commands</a>
          <a href={activityHref(null)} className={route.page === "activity" ? "chosen" : undefined}>Activity</a>
        </nav>
      </header>
      {children}
    </div>
  );
}
