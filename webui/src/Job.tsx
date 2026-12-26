// A command running as a job: the run shell's task layout (health, step, requests, warnings, errors, elapsed;
// latest output, log, errors) and the command's questions as dialogs. Every word is the command's or the server's.
import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, type JobAnswer } from "./api";
import type { Job as JobData, JobQuestion, JobSummary, PromptView, QuestionBlock } from "./api.gen";
import { Findings } from "./Findings";
import { FlowDialog, Frame, SpeakerPanel, type SpeakerShape } from "./FlowDialog";
import { useNotify } from "./notices";
import { usePlayer } from "./player";
import { Problem } from "./Problem";
import { jobHref } from "./route";
import { AccentsView } from "./Accents";
import { CastView } from "./Cast";
import { NotesView } from "./Notes";
import { PronounceView } from "./Pronounce";
import { RunView, type LogScope } from "./Run";

const ENDED: readonly JobSummary["state"][] = ["finished", "failed", "stopped", "needs you"];

export function Jobs() {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 5_000 });
  if (jobs.isError) return <Problem error={jobs.error} />;
  if (!jobs.data) return <p className="quiet">Reading the jobs…</p>;
  return (
    <main className="library">
      <h1>Jobs</h1>
      {jobs.data.jobs.length === 0 && <p className="quiet">No jobs since the server started. Start one from Commands.</p>}
      <table>
        <thead><tr><th>Command</th><th>State</th><th>Started</th><th /></tr></thead>
        <tbody>
          {jobs.data.jobs.map((job) => (
            <tr key={job.job_id}>
              <td><a href={jobHref(job.job_id)}>{job.title}</a></td>
              <td>
                <span className={`badge ${stateClass(job.state)}`}>{job.state}</span>
                {job.questions > 0 && <span className="badge warn">waiting for you</span>}
              </td>
              <td className="quiet">{new Date(job.started * 1000).toLocaleTimeString()}</td>
              <td>{job.status !== null && <span className="quiet">exit {job.status} · {job.words}</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </main>
  );
}

function stateClass(state: JobSummary["state"]): string {
  return state === "failed" ? "fail" : state === "needs you" || state === "stopping" ? "warn" : "";
}

export function Job({ job: jobId }: { job: string }) {
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId), refetchInterval: 4_000 });
  if (job.isError) return <Problem error={job.error} />;
  if (!job.data) return <p className="quiet">Reading the job…</p>;
  return <JobPage job={job.data} />;
}

/** The interactive commands whose own screen a job shows (cast, accents, pronounce, the listening queue, notes). */
const SCREENS: readonly string[] = ["cast", "accents", "pronounce", "queue", "notes"];

function JobPage({ job }: { job: JobData }) {
  const [tab, setTab] = useState<"log" | "errors">("log");
  const [dismissed, setDismissed] = useState<string | null>(null);
  // The cast opens again as a new surface after a merge or rename: the chosen voice is kept here meanwhile.
  const [castVoice, setCastVoice] = useState<string | null>(null);
  const notify = useNotify();
  const client = useQueryClient();
  const view = job.view;
  const running = !ENDED.includes(job.state);
  const question = job.questions[0];
  const findings = job.surfaces.find((surface) => surface.kind === "findings");
  const run = job.surfaces.find((surface) => surface.kind === "run");
  // An interactive command's own screen (cast BOOK, accents BOOK), hosted by its job.
  const screen = job.surfaces.find((surface) => SCREENS.includes(surface.kind));
  const closed = () => void client.invalidateQueries({ queryKey: ["job", job.job_id] });
  const latest = job.logs.length > 0 ? job.logs[job.logs.length - 1] : undefined;
  const errors = useMemo(() => job.logs.filter((line) => line.severity === "error"), [job.logs]);

  // What the run view says to the person (a retry started, a take used) arrives with the job.
  const said = useRef<number | null>(null);
  useEffect(() => {
    const newest = job.notices.length > 0 ? job.notices[job.notices.length - 1]?.seq ?? 0 : 0;
    if (said.current !== null) {
      for (const item of job.notices) if (item.seq > said.current) notify(item.text, item.severity);
    }
    said.current = newest;
  }, [job.notices, notify]);

  const stop = (now: boolean) => {
    if (now && !window.confirm("Stop now? Work in progress is cut off; the next run resumes from what was saved.")) return;
    api.stopJob(job.job_id, now).then(() => void client.invalidateQueries({ queryKey: ["job", job.job_id] }),
                                      (error: unknown) => notify(error instanceof Error ? error.message : "Not stopped", "error"));
  };
  const answer = (value: JobAnswer) => {
    if (!question) return;
    api.answerJob(job.job_id, question.id, value).then(
      () => void client.invalidateQueries({ queryKey: ["job", job.job_id] }),
      (error: unknown) => notify(error instanceof Error ? error.message : "The answer was not taken", "error"));
  };

  return (
    <main className="job">
      <header className="job-head">
        <h1>{job.title}</h1>
        <span className={`badge ${stateClass(job.state)}`}>{job.state}</span>
        {job.status !== null && <span className="quiet">exit {job.status} · {job.words}</span>}
        <span className="spacer" />
        {job.can_run_again && (
          <button type="button" className="primary" title="Resume from where it stopped, as the terminal's R does"
                  onClick={() => api.runAgain(job.job_id).then((started) => { window.location.hash = jobHref(started.job_id); },
                    (error: unknown) => notify(error instanceof Error ? error.message : "It did not start", "error"))}>
            Run again
          </button>
        )}
        {running && <button type="button" onClick={() => stop(false)} disabled={job.state === "stopping"}>Stop</button>}
        {running && <button type="button" className="danger" onClick={() => stop(true)}>Stop now</button>}
      </header>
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
      {question && dismissed === question.id && (
        <div className="banner">
          <span>The command is waiting for your answer.</span>
          <button type="button" className="primary" onClick={() => setDismissed(null)}>Answer</button>
        </div>
      )}
      {findings && <Findings surface={findings.surface_id} />}
      {latest && running && !run && <div className="latest">{latest.text}</div>}
      {job.then && job.next_job === null && running && (
        <p className="quiet">When this finishes cleanly, {job.then} runs next.</p>
      )}
      {job.next_job && (
        <div className="banner"><span>The next step ({job.then}) started.</span>
          <a className="button" href={jobHref(job.next_job)}>Open it</a></div>
      )}
      {!running && job.closing.length > 0 && (
        <pre className="closing">{job.closing.join("\n")}</pre>
      )}
      {job.outputs.length > 0 && (
        <p>Files: {job.outputs.map((name) => (
          <a key={name} className="button" href={`/api/jobs/${encodeURIComponent(job.job_id)}/outputs/${encodeURIComponent(name)}`}>
            {name}
          </a>
        ))}</p>
      )}
      {screen?.kind === "cast" && (
        <CastView key={screen.surface_id} surface={screen.surface_id} voiceId={castVoice} onVoice={setCastVoice}
                  onClosed={closed} />
      )}
      {screen?.kind === "accents" && <AccentsView surface={screen.surface_id} onClosed={closed} />}
      {screen?.kind === "notes" && <NotesView surface={screen.surface_id} onClosed={closed} />}
      {(screen?.kind === "pronounce" || screen?.kind === "queue") && (
        <PronounceView surface={screen.surface_id} onClosed={closed} />
      )}
      {!screen && job.layout === "surface" && running && <p className="quiet">Opening…</p>}
      {screen ? null : run ? (
        <RunView surface={run.surface_id} job={job}
                 log={(scope: LogScope | null) => <Log lines={scope ? job.logs.filter((line) => inScope(line, scope)) : job.logs}
                                                       failures={[]} />} />
      ) : (<>
      <nav className="tabs">
        <button type="button" className={tab === "log" ? "chosen" : undefined} onClick={() => setTab("log")}>Log</button>
        <button type="button" className={tab === "errors" ? "chosen" : undefined} onClick={() => setTab("errors")}>
          Errors{errors.length + (view?.failures.length ?? 0) > 0 && ` (${errors.length + (view?.failures.length ?? 0)})`}
        </button>
      </nav>
      <Log lines={tab === "log" ? job.logs : errors} failures={tab === "errors" ? view?.failures.map((item) => item.text) ?? [] : []} />
      </>)}
      {question && dismissed !== question.id && (
        <QuestionDialog key={question.id} question={question} onAnswer={answer} onClose={() => setDismissed(question.id)} />
      )}
    </main>
  );
}

function inScope(line: JobData["logs"][number], scope: LogScope): boolean {
  return (scope.book === null || line.book === scope.book) && (scope.chapter === null || line.chapter === scope.chapter);
}

function Log({ lines, failures }: { lines: JobData["logs"]; failures: string[] }) {
  const [follow, setFollow] = useState(true);
  const [box, setBox] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    if (follow && box) box.scrollTop = box.scrollHeight;
  }, [lines, follow, box]);
  return (
    <div className="log" ref={setBox}
         onScroll={(event) => {
           const element = event.currentTarget;
           setFollow(element.scrollHeight - element.scrollTop - element.clientHeight < 40);
         }}>
      {failures.map((text, index) => <div key={`f${index}`} className="line error">{text}</div>)}
      {lines.map((line) => <div key={line.seq} className={`line ${line.severity}`}>{line.text}</div>)}
      {lines.length === 0 && failures.length === 0 && <div className="quiet">Nothing yet.</div>}
    </div>
  );
}

/** One of the command's questions: who speaks, a rerun check's lettered answers, a list to choose from, or a typed line. */
function QuestionDialog({ question, onAnswer, onClose }: {
  question: JobQuestion; onAnswer: (answer: JobAnswer) => void; onClose: () => void;
}) {
  if (question.kind === "speaker" && question.view && "paragraphs" in question.view && question.menu
      && question.words && question.together && question.colours) {
    const shape: SpeakerShape = {
      title: "Who speaks this passage?", help: "Closing this leaves the question waiting.", error: null,
      view: question.view, note: question.note ?? "", menu: question.menu, words: question.words,
      together: question.together, colours: question.colours,
    };
    return <SpeakerPanel shape={shape} onAnswer={onAnswer} onCancel={onClose} />;
  }
  if (question.kind === "choice" && question.ask) {
    return <FlowDialog ask={question.ask} onAnswer={(answer) => { if (typeof answer === "string") onAnswer(answer); }}
                       onCancel={onClose} />;
  }
  if (question.kind === "listen") return <Listening audio={question.audio} onAnswer={onAnswer} />;
  if (question.kind === "prompt" && question.view && "question" in question.view) {
    return <PromptDialog view={question.view} onAnswer={onAnswer} onClose={onClose} />;
  }
  if (question.choices && question.blocks) {
    return <LetterDialog question={question} onAnswer={onAnswer} onClose={onClose} />;
  }
  return null;
}

/** Audio the command plays: it plays here, never on the server, and the command goes on once it ended. */
function Listening({ audio, onAnswer }: { audio: string | null; onAnswer: (answer: JobAnswer) => void }) {
  const player = usePlayer();
  const notify = useNotify();
  const started = useRef(false);
  const [blocked, setBlocked] = useState(false);
  const play = () => {
    if (!audio) return;
    setBlocked(false);
    // Playback the browser refused (a page nobody has clicked yet) can be started here by hand.
    player.play([{ audio, label: "the command's audio" }],
                (how) => { if (how === "interrupted") setBlocked(true); else onAnswer(how === "ended" ? "finished" : "stopped"); });
  };
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    if (audio) play();
    else {
      notify("This audio is outside the library, so it cannot play here", "warning");
      onAnswer("failed");
    }
  });
  if (!blocked) return null;
  return (
    <div className="banner">
      <span>The command has audio to play.</span>
      <button type="button" className="primary" onClick={play}>Play</button>
      <button type="button" onClick={() => onAnswer("stopped")}>Skip</button>
    </div>
  );
}

function Blocks({ blocks, details }: { blocks: readonly QuestionBlock[]; details: boolean }) {
  return (
    <>
      {blocks.map((block, index) => {
        if (block.style === "cards") {
          return (
            <div key={index} className="question-cards">
              {(block.cards ?? []).map((card, position) => (
                <div key={position} className="question-card"><Blocks blocks={card} details={details} /></div>
              ))}
            </div>
          );
        }
        if (block.style === "details" && !details) return null;
        return (
          <div key={index} className={`question-${block.style}`}>
            {block.parts.map(([text = "", emphasis = ""], position) => (
              <span key={position} className={emphasis ? `em-${emphasis}` : undefined}>{text}</span>
            ))}
          </div>
        );
      })}
    </>
  );
}

function LetterDialog({ question, onAnswer, onClose }: {
  question: JobQuestion; onAnswer: (answer: JobAnswer) => void; onClose: () => void;
}) {
  const [details, setDetails] = useState(false);
  const choices = question.choices ?? [];
  const blocks = question.blocks ?? [];
  const hasDetails = blocks.some((block) => block.style === "details");
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
      const key = event.key.toLowerCase();
      const choice = choices.find((item) => item.letter === key);
      if (choice) {
        event.preventDefault();
        onAnswer(choice.letter);
      } else if (key === "d" && hasDetails) {
        setDetails((shown) => !shown);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [choices, hasDetails, onAnswer]);
  return (
    <Frame title={question.title ?? ""} wide error={null}
           help={`Press a letter (or its button) to answer${hasDetails ? " · D shows or hides the details" : ""} · `
                 + "closing this leaves the question waiting"}
           onCancel={onClose}>
      <div className="question-body"><Blocks blocks={blocks} details={details} /></div>
      <div className="buttons">
        {hasDetails && <button type="button" onClick={() => setDetails((shown) => !shown)}>Details</button>}
        {question.later && <button type="button" onClick={() => onAnswer(question.later)}>{question.later_words}</button>}
        {choices.filter((choice) => choice.letter !== question.later).map((choice) => (
          <button key={choice.letter} type="button" className={choice.primary ? "primary" : undefined}
                  onClick={() => onAnswer(choice.letter)}>
            {choice.label}<kbd>{choice.letter.toUpperCase()}</kbd>
          </button>
        ))}
      </div>
    </Frame>
  );
}

function PromptDialog({ view, onAnswer, onClose }: {
  view: PromptView; onAnswer: (answer: JobAnswer) => void; onClose: () => void;
}) {
  const [text, setText] = useState("");
  return (
    <Frame title={view.question || "The command asks"} wide error={null}
           help="Closing this leaves the question waiting" onCancel={onClose}>
      {view.context && <pre className="detail">{view.context}</pre>}
      {view.choices.length > 0 ? (
        <div className="buttons">
          {view.choices.map(([letter = "", label = ""]) => (
            <button key={letter} type="button" onClick={() => onAnswer(letter)}>
              {label || letter}<kbd>{letter}</kbd>
            </button>
          ))}
        </div>
      ) : null}
      <form className="buttons" onSubmit={(event) => { event.preventDefault(); onAnswer(text); }}>
        <input className="text" autoFocus value={text} onChange={(event) => setText(event.target.value)} />
        <button type="submit" className="primary">Answer</button>
        <button type="button" onClick={() => onAnswer(null)} title="As if the input ended (Ctrl-D)">End input</button>
      </form>
    </Frame>
  );
}
