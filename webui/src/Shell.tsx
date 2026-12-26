// The open book: its name, its views always one tap away with what goes on in each, a link to send, and what
// waits for the person anywhere in the book. On a phone the views are at the foot of the screen.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { JobSummary, LibraryBook } from "./api.gen";
import { Activity } from "./Activity";
import { BookCommands } from "./Commands";
import { Frame } from "./FlowDialog";
import { useNotify } from "./notices";
import { isOpen } from "./jobs";
import { OpenView } from "./OpenView";
import { Read } from "./Read";
import { rememberBook, rememberView } from "./remembered";
import { Render } from "./Render";
import { Words } from "./Words";
import { activityHref, commandHref, jobHref, viewHref, type Route, type View } from "./route";

interface Tab { view: View; label: string; short: string }

export const TABS: readonly Tab[] = [
  { view: "read", label: "Read", short: "Read" },
  { view: "cast", label: "Cast", short: "Cast" },
  { view: "accents", label: "Accents", short: "Accents" },
  { view: "pronunciations", label: "Pronunciations", short: "Words" },
  { view: "notes", label: "Notes", short: "Notes" },
  { view: "render", label: "Render", short: "Render" },
];

type BookRoute = Extract<Route, { page: "view" | "commands" | "activity" }>;

export function BookShell({ book, books, route }: { book: LibraryBook; books: readonly LibraryBook[]; route: BookRoute }) {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 10_000 });
  const mine = (jobs.data?.jobs ?? []).filter((job) => job.books.includes(book.book_id));
  const view = route.page === "view" ? route.view : null;
  const tab = TABS.find((item) => item.view === view);
  useEffect(() => rememberBook(book.slug), [book.slug]);
  useEffect(() => { if (view) rememberView(view); }, [view]);
  const place = tab?.label ?? (route.page === "commands" ? "Commands" : "Activity");
  useEffect(() => { document.title = `${place} — ${book.title}`; }, [place, book.title]);
  // Pending: nothing is saved yet, so only its analysis (its activity and commands) can be shown.
  const pending = book.state === "pending" && route.page === "view";
  return (
    <div className="app in-book">
      <header className="top">
        <a href="/books" className="book-switch" title="Choose another book, or add one">
          <span className="book-name">{book.title}</span>
          <span className="book-switch-words" aria-hidden="true">⇅</span>
          <span className="visually-hidden">Choose another book</span>
        </a>
        <nav className="views" aria-label="The book's views">
          {TABS.map((item) => (
            <ViewTab key={item.view} tab={item} book={book} chosen={item.view === view} jobs={mine} />
          ))}
          <More book={book} chosen={route.page !== "view"} jobs={mine} />
        </nav>
        <CopyLink />
      </header>
      <Waiting jobs={mine} books={books} here={route} />
      {pending ? <Pending book={book} jobs={mine} />
        : route.page === "view" ? <BookViewPage view={route.view} item={route.item} book={book} />
          : route.page === "commands" ? <BookCommands command={route.command} book={book} />
            : <Activity job={route.job} books={books} book={book} />}
    </div>
  );
}

function BookViewPage({ view, item, book }: { view: View; item: string | null; book: LibraryBook }) {
  if (view === "read") return <Read book={book} item={item} />;
  if (view === "render") return <Render book={book} />;
  if (view === "pronunciations") return <Words book={book} />;
  return <OpenView key={view} view={view} item={item} book={book} />;
}

/** What goes on in a view, as its tab's mark: words for a screen reader and a pointer, a dot for the eye. */
function tabState(view: View, jobs: readonly JobSummary[]): { words: string; tone: "waiting" | "busy" | "open" } | null {
  const running = jobs.filter((job) => job.view_kind === view && isOpen(job));
  if (running.some((job) => job.questions > 0 || job.held)) return { words: "waiting for you", tone: "waiting" };
  if (running.length === 0) return null;
  return view === "render" ? { words: "rendering now", tone: "busy" } : { words: "open", tone: "open" };
}

function ViewTab({ tab, book, chosen, jobs }: { tab: Tab; book: LibraryBook; chosen: boolean; jobs: readonly JobSummary[] }) {
  const state = tabState(tab.view, jobs);
  return (
    <a href={viewHref(book.slug, tab.view)} className={chosen ? "view-tab chosen" : "view-tab"}
       aria-current={chosen ? "page" : undefined} title={state ? `${tab.label}: ${state.words}` : tab.label}>
      <span className="long">{tab.label}</span>
      <span className="short" aria-hidden="true">{tab.short}</span>
      {state && <span className={`dot ${state.tone}`}><span className="visually-hidden">{state.words}</span></span>}
    </a>
  );
}

/** The book's other places: every command for it, and what ran. */
function More({ book, chosen, jobs }: { book: LibraryBook; chosen: boolean; jobs: readonly JobSummary[] }) {
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  const other = jobs.filter((job) => job.view_kind === null && isOpen(job));
  const waiting = other.some((job) => job.questions > 0);
  useEffect(() => {
    if (!open) return undefined;
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape"
        : !(event.target instanceof Node && menu.current?.contains(event.target))) setOpen(false);
    };
    window.addEventListener("click", close);
    window.addEventListener("keydown", close);
    return () => { window.removeEventListener("click", close); window.removeEventListener("keydown", close); };
  }, [open]);
  return (
    <div className="more" ref={menu}>
      <button type="button" className={chosen ? "view-tab chosen" : "view-tab"} aria-expanded={open} aria-haspopup="menu"
              onClick={() => setOpen(!open)}>
        More{other.length > 0 && <span className={`dot ${waiting ? "waiting" : "busy"}`}>
          <span className="visually-hidden">{waiting ? "waiting for you" : "something is running"}</span></span>}
      </button>
      {open && (
        <div className="more-menu" role="menu" onClick={() => setOpen(false)}>
          <a role="menuitem" href={activityHref(null, book.slug)}>Activity
            <span className="quiet">What ran for this book{other.length > 0 ? `, ${other.length} now` : ""}</span></a>
          <a role="menuitem" href={commandHref(null, book.slug)}>Commands
            <span className="quiet">Everything else that can be done to it</span></a>
          <a role="menuitem" href="/books">Other books<span className="quiet">Switch, or add a book</span></a>
        </div>
      )}
    </div>
  );
}

/** Something of this book elsewhere waits for an answer: one line that leads there. */
function Waiting({ jobs, books, here }: { jobs: readonly JobSummary[]; books: readonly LibraryBook[]; here: BookRoute }) {
  const job = jobs.find((item) => item.questions > 0 && isOpen(item)
    && !(here.page === "view" && here.view === item.view_kind) && !(here.page === "activity" && here.job === item.job_id));
  if (!job) return null;
  const name = TABS.find((item) => item.view === job.view_kind)?.label ?? job.command;
  return (
    <div className="banner strip" role="status">
      <span>{name} is waiting for your answer.</span>
      <a className="button" href={jobHref(job, books)}>Answer it</a>
    </div>
  );
}

function Pending({ book, jobs }: { book: LibraryBook; jobs: readonly JobSummary[] }) {
  const running = jobs.find((job) => job.key === "analyzer:analyze" && isOpen(job));
  return (
    <main className="library">
      <h1>{book.title}</h1>
      <p>This book is still being analysed{book.stage ? ` (${book.stage})` : ""}. It can be read, cast and rendered once
        its analysis is saved.</p>
      <p>{running
        ? <a className="button" href={activityHref(running.job_id, book.slug)}>See how it is going</a>
        : <a className="button" href={commandHref("analyzer:analyze", book.slug)}>Go on with the analysis</a>}</p>
    </main>
  );
}

/** A link to what is on the screen now, which also lets the person it is sent to in. */
function CopyLink() {
  const notify = useNotify();
  const [shown, setShown] = useState<{ text: string; note: string } | null>(null);
  const copy = () => {
    api.link().then(async (link) => {
      const text = `${link.origin}${window.location.pathname}?login=${encodeURIComponent(link.login)}`;
      const note = link.shared
        ? "Whoever has this link can open this page and use everything here, while this address lasts."
        : "This link works on the computer the studio runs on. To send it to someone else, start the studio with --share.";
      try {
        await navigator.clipboard.writeText(text);
        notify(`Link copied. ${note}`);
      } catch {
        setShown({ text, note });
      }
    }, (error: unknown) => notify(error instanceof Error ? error.message : "The link could not be made", "error"));
  };
  let dialog: ReactNode = null;
  if (shown) {
    dialog = (
      <Frame title="A link to this page" error={null} help={shown.note} onCancel={() => setShown(null)}>
        <input className="text" readOnly value={shown.text} onFocus={(event) => event.currentTarget.select()} autoFocus />
        <div className="buttons"><button type="button" onClick={() => setShown(null)}>Close</button></div>
      </Frame>
    );
  }
  return (
    <>
      <button type="button" className="small copy-link" onClick={copy} title="Copy a link to this page, to send to someone">
        Copy link
      </button>
      {dialog}
    </>
  );
}
