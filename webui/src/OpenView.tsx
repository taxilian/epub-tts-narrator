// A book's cast, accents or notes. Going there opens it, or comes back to the one already open
// (web/jobs.open_view): nothing here speaks of starting anything. One closed because nobody was looking, or because
// its book was saved again elsewhere, opens by itself.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ApiError, api } from "./api";
import type { Job, LibraryBook } from "./api.gen";
import { AccentsBesideCast, AccentsView } from "./Accents";
import { CastView } from "./Cast";
import { InTheWay } from "./InTheWay";
import { isOpen } from "./jobs";
import { NotesView } from "./Notes";
import { PronounceView } from "./Pronounce";
import { JobQuestions, useJobNotices } from "./Questions";
import type { View } from "./route";

const NAMES: Partial<Record<View, string>> = { cast: "cast", accents: "accent plan", notes: "notes" };

export function OpenView({ view, item, book }: { view: View; item: string | null; book: LibraryBook }) {
  const opened = useQuery({
    queryKey: ["view", view, book.book_id], queryFn: () => api.openView(view, book.book_id),
    staleTime: Infinity, gcTime: 0, retry: false,
  });
  const name = NAMES[view] ?? view;
  if (opened.isError) {
    return (
      <main className="view-page">
        <InTheWay error={opened.error} />
        <p><button type="button" className="primary" onClick={() => void opened.refetch()}>Try again</button></p>
      </main>
    );
  }
  if (!opened.data || opened.isFetching) return <p className="quiet pad" role="status">Opening the {name}…</p>;
  return <Opened key={opened.data.job_id} view={view} jobId={opened.data.job_id} name={name} item={item} book={book}
                 again={() => void opened.refetch()} />;
}

function Opened({ view, jobId, name, item, book, again }: {
  view: View; jobId: string; name: string; item: string | null; book: LibraryBook; again: () => void;
}) {
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ["job", jobId], queryFn: () => api.job(jobId), refetchInterval: 4_000,
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  });
  const job = query.data;
  const [closed, setClosed] = useState(false);      // closed here, by the person
  const shown = useRef(false);                      // its screen was on this page
  useJobNotices(job);
  // An open cast may show the accent plan beside it: each page takes its own.
  const screens = job?.surfaces.filter((surface) => SCREENS[surface.kind] !== undefined) ?? [];
  const cast = screens.find((surface) => surface.kind === "cast");
  const screen = cast ?? screens[0];
  if (screen) shown.current = true;
  const gone = query.error instanceof ApiError && query.error.status === 404;
  const ended = job !== undefined && !isOpen(job);
  // Closed by the studio (nobody looked for a while, the book was saved elsewhere, the server restarted): open again.
  const reopen = !closed && (gone || (ended && shown.current && (job.state === "finished" || job.state === "stopped")));
  useEffect(() => { if (reopen) again(); }, [reopen, again]);
  if (query.isError && !gone) return <main className="view-page"><InTheWay error={query.error} /></main>;
  if (!job || reopen) return <p className="quiet pad" role="status">Opening the {name}…</p>;
  if (ended) return <Ended job={job} name={name} closed={closed} again={again} />;
  const onClosed = () => {
    setClosed(true);
    void client.invalidateQueries({ queryKey: ["job", jobId] });
  };
  return (
    <main className="view-page">
      {cast && view === "accents" ? <AccentsBesideCast cast={cast.surface_id} item={item} book={book} />
        : screen ? SCREENS[screen.kind]?.({ surface: screen.surface_id, item, book, onClosed })
        : <p className="quiet" role="status">
            Opening the {name}…{job.logs.length > 0 && <><br />{job.logs[job.logs.length - 1]?.text}</>}
          </p>}
      <JobQuestions job={job} />
    </main>
  );
}

interface ScreenProps { surface: string; item: string | null; book: LibraryBook | null; onClosed: () => void }

const pronounce = ({ surface, onClosed }: ScreenProps) => <PronounceView surface={surface} onClosed={onClosed} />;
/** The screens interactive commands have, by the kind their job hosts. */
export const SCREENS: Readonly<Record<string, (props: ScreenProps) => ReactNode>> = {
  cast: (props) => <CastView {...props} />,
  accents: (props) => <AccentsView {...props} />,
  notes: ({ surface, onClosed }) => <NotesView surface={surface} onClosed={onClosed} />,
  pronounce, queue: pronounce,
};

/** It ended: closed by the person, or the command had nothing (more) to show or stopped, in its own words. */
function Ended({ job, name, closed, again }: { job: Job; name: string; closed: boolean; again: () => void }) {
  const lines = job.closing.length > 0 ? job.closing : job.logs.slice(-12).map((line) => line.text);
  return (
    <main className="view-page">
      <p>{closed ? `The ${name} is closed. Everything done in it is saved.`
        : job.state === "failed" ? `The ${name} could not stay open.` : ""}</p>
      {!closed && lines.length > 0 && <pre className="closing">{lines.join("\n")}</pre>}
      <p><button type="button" className="primary" onClick={again}>Open it again</button></p>
    </main>
  );
}
