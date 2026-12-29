// What ran and runs: a book's own activity, or everything's. A command's page has the terminal's task layout (how
// it goes, its messages and errors). A book's view (cast, a render) is shown as that view, never as a job.
import { useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import type { Job, JobSummary, LibraryBook } from "./api.gen";
import { Findings } from "./Findings";
import { InTheWay } from "./InTheWay";
import { isOpen, mayStop, stateClass, words } from "./jobs";
import { inScope, Log } from "./Log";
import { useNotify } from "./notices";
import { JobQuestions, useJobNotices } from "./Questions";
import { activityHref, commandHref, jobHref, navigate, SHARED_BOOK } from "./route";
import { SCREENS } from "./OpenView";
import { RunView, type LogScope } from "./Run";

export function Activity({ job, books, book }: { job: string | null; books: readonly LibraryBook[]; book: LibraryBook | null }) {
  if (job !== null) return <OneJob key={job} jobId={job} books={books} book={book} />;
  return <JobTable books={books} book={book} />;
}

function JobTable({ books, book }: { books: readonly LibraryBook[]; book: LibraryBook | null }) {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 5_000 });
  if (jobs.isError) return <main className="library"><InTheWay error={jobs.error} /></main>;
  if (!jobs.data) return <p className="quiet pad">Reading…</p>;
  const shown = jobs.data.jobs.filter((item) => book === null || item.books.includes(book.book_id));
  const titles = new Map([SHARED_BOOK, ...books].map((item) => [item.book_id, item.title]));
  return (
    <main className="library">
      <h1>Activity</h1>
      <p className="quiet">{book ? `What ran for ${book.title}` : "What ran for every book"} since the studio started.{" "}
        <a href={commandHref(null, book?.slug)}>Do something else{book ? " with it" : ""}</a></p>
      {shown.length === 0 && <p className="quiet">Nothing yet.</p>}
      <ul className="activity">
        {shown.map((item) => (
          <li key={item.job_id}>
            <a href={isOpen(item) ? jobHref(item, books) : activityHref(item.job_id, book?.slug)}>{item.command}</a>
            {book === null && <span>{item.books.map((id) => titles.get(id) ?? id).join(", ")}</span>}
            <JobState job={item} />
            <span className="quiet">{new Date(item.started * 1000).toLocaleString([], { dateStyle: "short", timeStyle: "short" })}</span>
          </li>
        ))}
      </ul>
    </main>
  );
}

function JobState({ job }: { job: JobSummary | Job }) {
  const waiting = typeof job.questions === "number" ? job.questions > 0 : job.questions.length > 0;
  return (
    <span>
      <span className={`badge ${stateClass(job.state)}`}>{job.state}</span>
      {(waiting || job.held) && <span className="badge warn">waiting for you</span>}
      {job.status !== null && job.status !== 0 && <span className="quiet"> {job.words}</span>}
    </span>
  );
}

function OneJob({ jobId, books, book }: { jobId: string; books: readonly LibraryBook[]; book: LibraryBook | null }) {
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId), refetchInterval: 4_000 });
  useJobNotices(job.data);
  // The cast, the notes, a render that runs: their own page of the book, whatever address led here.
  const data = job.data;
  const summary = data && isOpen(data) && data.view_kind !== null ? { ...data, questions: data.questions.length } : null;
  const elsewhere = summary && data?.books.length === 1 ? jobHref(summary, books) : null;
  const moved = elsewhere !== null && elsewhere !== window.location.pathname;
  useEffect(() => { if (moved && elsewhere) navigate(elsewhere, { replace: true }); }, [moved, elsewhere]);
  if (job.isError) {
    return (
      <main className="library">
        <h1>No longer here</h1>
        <p>What this link led to has ended, and the studio has started again since.</p>
        <p><a className="button" href={activityHref(null, book?.slug)}>What ran since</a></p>
      </main>
    );
  }
  if (!data || moved) return <p className="quiet pad">Reading…</p>;
  return <JobPage job={data} book={book} />;
}

function JobPage({ job, book }: { job: Job; book: LibraryBook | null }) {
  const [tab, setTab] = useState<"log" | "errors">("log");
  const [refused, setRefused] = useState<unknown>(null);
  const notify = useNotify();
  const client = useQueryClient();
  const view = job.view;
  const running = isOpen(job);
  const stoppable = running && !(job.outside && job.held);   // one that ended in a terminal is closed there
  const findings = job.surfaces.find((surface) => surface.kind === "findings");
  const run = job.surfaces.find((surface) => surface.kind === "run");
  // An interactive command's own screen that is no view of the book (pronounce one word).
  const screen = job.surfaces.find((surface) => SCREENS[surface.kind] !== undefined);
  const latest = job.logs[job.logs.length - 1];
  const errors = useMemo(() => job.logs.filter((line) => line.severity === "error"), [job.logs]);
  const failures = view?.failures ?? [];
  const stop = (now: boolean) => {
    if (!mayStop(job, now)) return;
    api.stopJob(job.job_id, now).then(() => void client.invalidateQueries({ queryKey: ["job", job.job_id] }),
                                      (error: unknown) => notify(words(error, "Not stopped"), "error"));
  };
  const again = () => {
    setRefused(null);
    api.runAgain(job.job_id).then((started) => navigate(activityHref(started.job_id, book?.slug)), setRefused);
  };
  return (
    <main className="job">
      <header className="job-head">
        <a href={activityHref(null, book?.slug)} className="back">Activity</a>
        <h1>{book ? job.command : job.title}</h1>
        <JobState job={job} />
        {job.outside && running && <span className="quiet">Runs in a terminal</span>}
        <span className="spacer" />
        {job.can_run_again && (
          <button type="button" className="primary" title="Goes on from where it stopped" onClick={again}>Run again</button>
        )}
        {stoppable && <button type="button" onClick={() => stop(false)} disabled={job.state === "stopping"}>Stop</button>}
        {stoppable && <button type="button" className="danger" onClick={() => stop(true)}>Stop now</button>}
      </header>
      {refused !== null && <InTheWay error={refused} />}
      {view && !run && job.layout !== "surface" && (
        <div className="tiles">
          {view.glance.map((tile) => (
            <div key={tile.name} className={`tile level-${tile.level}`}>
              <div className="tile-name">{tile.name}</div>
              <div className="tile-value">{tile.value}</div>
              {tile.detail && <div className="quiet">{tile.detail}</div>}
            </div>
          ))}
        </div>
      )}
      {findings && <Findings surface={findings.surface_id} />}
      {latest && running && !run && !screen && <div className="latest">{latest.text}</div>}
      {job.then && job.next_job === null && running && (
        <p className="quiet">When this finishes cleanly, {job.then} runs next.</p>
      )}
      {job.next_job && (
        <div className="banner"><span>The next step ({job.then}) started.</span>
          <a className="button" href={activityHref(job.next_job, book?.slug)}>Open it</a></div>
      )}
      {!running && job.closing.length > 0 && <pre className="closing">{job.closing.join("\n")}</pre>}
      {job.outputs.length > 0 && (
        <p>Files: {job.outputs.map((name) => (
          <a key={name} className="button" download
             href={`/api/jobs/${encodeURIComponent(job.job_id)}/outputs/${encodeURIComponent(name)}`}>{name}</a>
        ))}</p>
      )}
      {screen ? SCREENS[screen.kind]?.({
        surface: screen.surface_id, item: null, book,
        onClosed: () => void client.invalidateQueries({ queryKey: ["job", job.job_id] }),
      }) : run ? (
        <RunView surface={run.surface_id}
                 log={(scope: LogScope | null) => <Log lines={scope ? job.logs.filter((line) => inScope(line, scope)) : job.logs}
                                                       failures={[]} />} />
      ) : (
        <>
          <nav className="tabs">
            <button type="button" className={tab === "log" ? "chosen" : undefined} onClick={() => setTab("log")}>Log</button>
            <button type="button" className={tab === "errors" ? "chosen" : undefined} onClick={() => setTab("errors")}>
              Errors{errors.length + failures.length > 0 && ` (${errors.length + failures.length})`}
            </button>
          </nav>
          <Log lines={tab === "log" ? job.logs : errors} failures={tab === "errors" ? failures.map((item) => item.text) : []} />
        </>
      )}
      <JobQuestions job={job} />
    </main>
  );
}
