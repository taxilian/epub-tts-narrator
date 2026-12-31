// A book's render, at any time: the running one live, or what is saved, with Render.
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import type { Job, JobSummary, LibraryBook } from "./api.gen";
import { InTheWay } from "./InTheWay";
import { isOpen, mayStop, words } from "./jobs";
import { inScope, Log } from "./Log";
import { useNotify } from "./notices";
import { JobQuestions, useJobNotices } from "./Questions";
import { activityHref, commandHref } from "./route";
import { RunView, type LogScope } from "./Run";

export function Render({ book }: { book: LibraryBook }) {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 10_000 });
  if (jobs.isError) return <main className="view-page"><InTheWay error={jobs.error} /></main>;
  if (!jobs.data) return <p className="quiet pad" role="status">Reading the render…</p>;
  const mine = jobs.data.jobs.filter((job) => job.books.includes(book.book_id) && job.view_kind === "render");
  const running = mine.find(isOpen);
  if (running) return <Live key={running.job_id} jobId={running.job_id} book={book} />;
  return <Saved book={book} last={mine[0] ?? null} />;
}

/** No render runs: the saved one, and how the last one here ended when it needs a look. */
function Saved({ book, last }: { book: LibraryBook; last: JobSummary | null }) {
  const opened = useQuery({ queryKey: ["surface", "render", book.book_id], queryFn: () => api.openSurface("render", book.book_id),
                            retry: false });
  if (opened.isError) {
    return (
      <main className="view-page">
        <InTheWay error={opened.error} />
        <p><button type="button" onClick={() => void opened.refetch()}>Try again</button></p>
      </main>
    );
  }
  if (!opened.data) return <p className="quiet pad" role="status">Reading the render…</p>;
  return (
    <main className="view-page">
      <RunView surface={opened.data.surface_id} log={() => null} />
      <p className="quiet more-ways">
        {last && last.state !== "finished" && <><a href={activityHref(last.job_id, book.slug)}>What the last render said</a>{" · "}</>}
        <a href={commandHref("renderer:render", book.slug)}>Render only some chapters, or with other options</a>
      </p>
    </main>
  );
}

function Live({ jobId, book }: { jobId: string; book: LibraryBook }) {
  const client = useQueryClient();
  const notify = useNotify();
  const query = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId), refetchInterval: 4_000 });
  useJobNotices(query.data);
  if (query.isError) return <main className="view-page"><InTheWay error={query.error} /></main>;
  const job = query.data;
  if (!job) return <p className="quiet pad" role="status">Reading the render…</p>;
  const run = job.surfaces.find((surface) => surface.kind === "run");
  const stop = (now: boolean) => {
    if (!mayStop(job, now)) return;
    api.stopJob(jobId, now).then(() => {
      void client.invalidateQueries({ queryKey: ["job", jobId] });
      void client.invalidateQueries({ queryKey: ["jobs"] });
    }, (error: unknown) => notify(words(error, "Not stopped"), "error"));
  };
  return (
    <main className="view-page">
      <LiveHead job={job} book={book} onStop={stop} />
      {run ? <RunView surface={run.surface_id} book={book} log={(scope: LogScope | null) => (
        <Log lines={scope ? job.logs.filter((line) => inScope(line, scope)) : job.logs} failures={[]} />)} />
        : <><p className="quiet" role="status">The render is starting…</p><Log lines={job.logs} failures={[]} /></>}
      <JobQuestions job={job} />
    </main>
  );
}

function LiveHead({ job, book, onStop }: { job: Job; book: LibraryBook; onStop: (now: boolean) => void }) {
  const more = job.books.length - 1;
  return (
    <header className="job-head">
      <span className={`badge ${job.held ? "warn" : "busy"}`}>{job.held ? "ended, waiting for you" : job.state === "stopping" ? "stopping" : "rendering"}</span>
      {job.outside && <span className="quiet">{job.held ? "Its terminal is still open; close it there" : "Runs in a terminal; it goes on without this page"}</span>}
      {more > 0 && <span className="quiet">{book.title} and {more} more book{more === 1 ? "" : "s"}</span>}
      <span className="spacer" />
      {job.held ? !job.outside && <button type="button" onClick={() => onStop(false)}>Close this render</button> : (
        <>
          <button type="button" onClick={() => onStop(false)} disabled={job.state === "stopping"}>Stop</button>
          <button type="button" className="danger" onClick={() => onStop(true)}>Stop now</button>
        </>
      )}
    </header>
  );
}
