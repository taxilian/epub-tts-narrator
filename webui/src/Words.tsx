// A book's pronunciations, at any time: the readings chosen for its words (web/words_surface.py), and, while a
// word is being listened to, that tool in their place (`pronounce`, Pronounce.tsx). Every word is the server's.
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import type { JobSummary, LibraryBook, WordsSnapshot } from "./api.gen";
import { FlowButtons, useFlowRunner } from "./flows";
import { InTheWay } from "./InTheWay";
import { isOpen } from "./jobs";
import { SCREENS } from "./OpenView";
import { Problem } from "./Problem";
import { JobQuestions, useJobNotices } from "./Questions";
import { activityHref } from "./route";

export function Words({ book }: { book: LibraryBook }) {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 10_000 });
  const opened = useQuery({ queryKey: ["surface", "words", book.book_id], queryFn: () => api.openSurface("words", book.book_id),
                            retry: false });
  if (jobs.isError) return <main className="view-page"><InTheWay error={jobs.error} /></main>;
  const mine = (jobs.data?.jobs ?? []).filter((job) => job.books.includes(book.book_id) && job.view_kind === "pronunciations");
  const running = mine.find(isOpen);
  if (running) return <Listening key={running.job_id} jobId={running.job_id} book={book} />;
  if (opened.isError) {
    return (
      <main className="view-page">
        <InTheWay error={opened.error} />
        <p><button type="button" onClick={() => void opened.refetch()}>Try again</button></p>
      </main>
    );
  }
  if (!opened.data || !jobs.data) return <p className="quiet pad" role="status">Reading the pronunciations…</p>;
  return <Saved surface={opened.data.surface_id} book={book} last={mine[0] ?? null} />;
}

/** The tool a word is heard and chosen with. */
function Listening({ jobId, book }: { jobId: string; book: LibraryBook }) {
  const client = useQueryClient();
  const query = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId), refetchInterval: 4_000 });
  const job = query.data;
  useJobNotices(job);
  if (query.isError) return <main className="view-page"><InTheWay error={query.error} /></main>;
  const screen = job?.surfaces.find((surface) => SCREENS[surface.kind] !== undefined);
  const last = job?.logs[job.logs.length - 1]?.text;
  return (
    <main className="view-page">
      {screen ? SCREENS[screen.kind]?.({ surface: screen.surface_id, item: null, book,
                                         onClosed: () => void client.invalidateQueries({ queryKey: ["jobs"] }) })
        : <p className="quiet" role="status">Getting ready…{last && <><br />{last}</>}</p>}
      {job && <JobQuestions job={job} />}
    </main>
  );
}

function Saved({ surface, book, last }: { surface: string; book: LibraryBook; last: JobSummary | null }) {
  const view = useQuery({ queryKey: ["words", surface], queryFn: () => api.words(surface) });
  if (view.isError) return <main className="view-page"><Problem error={view.error} /></main>;
  if (!view.data) return <p className="quiet pad" role="status">Reading the pronunciations…</p>;
  return <SavedPage data={view.data} book={book} last={last} />;
}

function SavedPage({ data, book, last }: { data: WordsSnapshot; book: LibraryBook; last: JobSummary | null }) {
  const client = useQueryClient();
  const runner = useFlowRunner(data.surface_id, data.version, {
    onResult: () => void client.invalidateQueries({ queryKey: ["jobs"] }),
  });
  const { start } = runner;
  return (
    <main className="view-page words">
      <header className="page-head">
        <h1>Pronunciations</h1>
        <span className="spacer" />
        <FlowButtons flows={data.flows.filter((flow) => flow.available)} onStart={(flow) => start(flow, null)} />
      </header>
      {last && last.state === "failed" && (
        <p className="tone-fail">The last word could not be finished.{" "}
          <a href={activityHref(last.job_id, book.slug)}>See why</a></p>
      )}
      {data.empty && <p className="quiet lead">{data.empty}</p>}
      <ul className="word-list">
        {data.words.map((row) => (
          <li key={row.word}>
            <div className="word-said">
              <strong>{row.word}</strong> <span>{row.reading}</span>
              <div className="quiet">
                For {row.parts} · {row.uses} use{row.uses === 1 ? "" : "s"} in this book
                {row.origin && ` · from ${row.origin}`}
              </div>
            </div>
            <span className={`badge ${row.ready ? "ok" : "warn"}`}>{row.status}</span>
            <FlowButtons flows={row.flows.filter((flow) => flow.available)} onStart={(flow) => start(flow, { word: row.word })} />
          </li>
        ))}
      </ul>
      {runner.element}
    </main>
  );
}
