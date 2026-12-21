// A render job: the run shell's views (Summary, Chapters, Nodes, Log, Errors, Rejected) and its actions, each a flow
// run by the job's worker (web/run_surface.py). Every word is the server's; this file only lays them out.
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { Cell, FlowRow, Job as JobData, RunFailure, RunSnapshot } from "./api.gen";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner } from "./flows";
import { Frame } from "./FlowDialog";
import { useNotify } from "./notices";
import { isTyping } from "./player";
import { Problem } from "./Problem";

type Tab = "summary" | "chapters" | "nodes" | "log" | "errors" | "rejected";
const TABS: readonly Tab[] = ["summary", "chapters", "nodes", "log", "errors", "rejected"];
const TAB_KEYS: Record<string, Tab> = { "1": "summary", "2": "chapters", "3": "nodes", "4": "log", "5": "errors", "6": "rejected" };

/** Which run flow a failure's repair is (the repair's words come with it). */
const REPAIR_FLOWS: Record<string, string> = {
  retry: "retry", retry_book: "retry", takes: "takes", edit_direction: "edit_direction",
  resume_book: "resume", resume: "resume",
};

export interface LogScope { book: string | null; chapter: number | null }

export function RunView({ surface, job, log }: {
  surface: string; job: JobData; log: (scope: LogScope | null) => ReactNode;
}) {
  const run = useQuery({ queryKey: ["run", surface], queryFn: () => api.runView(surface) });
  if (run.isError) return <Problem error={run.error} />;
  if (!run.data) return <p className="quiet">Reading the render…</p>;
  return <RunPage data={run.data} job={job} log={log} />;
}

function Cells({ cells }: { cells: readonly Cell[] }) {
  return <>{cells.map((cell, index) => <td key={index} className={cell.tone ? `tone-${cell.tone}` : undefined}>{cell.text}</td>)}</>;
}

function Pieces({ cells }: { cells: readonly Cell[] }) {
  return <>{cells.map((cell, index) => <span key={index} className={cell.tone ? `tone-${cell.tone}` : undefined}>{cell.text}</span>)}</>;
}

function RunPage({ data, job, log }: { data: RunSnapshot; job: JobData; log: (scope: LogScope | null) => ReactNode }) {
  const surface = data.surface_id;
  const [tab, setTab] = useState<Tab>("summary");
  const [logScope, setLogScope] = useState<LogScope | null>(null);
  const [failure, setFailure] = useState<number | null>(null);
  const [chapter, setChapter] = useState<string | null>(null);
  const notify = useNotify();
  const runner = useFlowRunner(surface, data.version);
  const { start } = runner;
  const runFlows = data.flows.filter((flow) => flow.scope === "run");
  const bookFlows = data.flows.filter((flow) => flow.scope === "book");

  // The terminal's tabs by number, and the run's own keys.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target)) return;
      const chosen = TAB_KEYS[event.key];
      if (chosen) {
        event.preventDefault();
        setTab(chosen);
        return;
      }
      const flow = flowForKey(runFlows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [runFlows, start]);

  const repair = useCallback((shown: RunFailure, action: string) => {
    const flow = REPAIR_FLOWS[action];
    if (flow === "resume") {
      setFailure(null);
      start("resume", action === "resume_book" && shown.book ? { book: shown.book } : null);
    } else if (flow) {
      setFailure(null);
      start(flow, { failure: shown.id });
    } else if (action === "log") {
      setFailure(null);
      setLogScope({ book: shown.book, chapter: shown.chapter });
      setTab("log");
    } else if (action === "chapters") {
      setFailure(null);
      setTab("chapters");
    } else if (action.startsWith("chapter:")) {
      const number = Number(action.slice("chapter:".length));
      const linked = shown.chapters.find((item) => item.chapter === number);
      if (linked) setFailure(linked.id);
      else notify("That chapter's failure is no longer listed", "warning");
    }
  }, [notify, start]);

  const errorCount = data.errors.rows.length;
  const tabName: Record<Tab, string> = {
    summary: "Summary", chapters: "Chapters", nodes: "Nodes", log: "Log",
    errors: data.errors.title, rejected: data.rejected.title,
  };
  return (
    <section className="run">
      <div className={`run-health level-${data.health.level}`}>{data.health.text}</div>
      {data.pause_banner && <div className="banner warn">{data.pause_banner}</div>}
      <div className="run-actions"><FlowButtons flows={runFlows} onStart={(flow) => start(flow, null)} /></div>
      <nav className="tabs">
        {TABS.map((name, index) => (
          <button key={name} type="button" className={tab === name ? "chosen" : undefined}
                  onClick={() => { setTab(name); if (name !== "log") setLogScope(null); }}>
            {tabName[name]}<kbd>{index + 1}</kbd>
          </button>
        ))}
      </nav>
      {tab === "summary" && (
        <>
          <div className="tiles">
            {data.glance.map((tile) => (
              <div key={tile.name} className={`tile level-${tile.level}`}>
                <div className="tile-name">{tile.name}</div>
                <div className="tile-value">{tile.value}</div>
                {tile.detail && <div className="quiet">{tile.detail}</div>}
              </div>
            ))}
          </div>
          <table className="run-table">
            <thead><tr>{data.books.columns.map((column) => <th key={column}>{column}</th>)}<th /></tr></thead>
            <tbody>
              {data.books.rows.map((row) => {
                const failed = data.errors.rows.find((item) => item.kind === "book" && item.book === row.book);
                return (
                  <tr key={row.key} className={failed ? "clickable" : undefined}
                      onClick={failed ? () => setFailure(failed.id) : undefined}>
                    <Cells cells={row.cells} />
                    <td onClick={(event) => event.stopPropagation()}>
                      {row.book && <BookButtons flows={bookFlows} onStart={(flow) => start(flow, { book: row.book ?? "" })} />}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </>
      )}
      {tab === "chapters" && (
        <>
          <h3>{data.chapters.title}</h3>
          {data.chapters.breakdown.map((line, index) => <div key={index} className="breakdown"><Pieces cells={line} /></div>)}
          <label className="toggle">
            <input type="checkbox" checked={!data.chapters.collapsed}
                   onChange={(event) => void api.expandChapters(surface, event.target.checked)} />
            Show every completed chapter
          </label>
          <table className="run-table">
            <thead><tr>{data.chapters.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
            <tbody>
              {data.chapters.rows.map((row) => (
                <tr key={row.key} className="clickable"
                    onClick={() => row.summary ? void api.expandChapters(surface, true)
                      : row.failure !== null ? setFailure(row.failure) : setChapter(row.key)}>
                  <Cells cells={row.cells} />
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {tab === "nodes" && <Nodes data={data} />}
      {tab === "log" && (
        <>
          {logScope && (
            <div className="banner">
              <span>Only {logScope.book ? `[${logScope.book}] ` : ""}{logScope.chapter !== null ? `chapter ${logScope.chapter}` : ""}</span>
              <button type="button" onClick={() => setLogScope(null)}>Show every message</button>
            </div>
          )}
          {log(logScope)}
        </>
      )}
      {tab === "errors" && (
        <table className="run-table">
          <thead><tr>{data.errors.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
          <tbody>
            {data.errors.rows.map((row) => (
              <tr key={row.key} className="clickable" onClick={() => setFailure(row.id)}><Cells cells={row.cells} /></tr>
            ))}
            {errorCount === 0 && <tr><td className="quiet" colSpan={data.errors.columns.length}>Nothing failed.</td></tr>}
          </tbody>
        </table>
      )}
      {tab === "rejected" && (
        <table className="run-table">
          <thead><tr>{data.rejected.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
          <tbody>
            {data.rejected.rows.map((row) => (
              <tr key={row.key} className={row.openable ? "clickable" : undefined}
                  onClick={row.openable ? () => start("takes", { rejection: row.key }) : undefined}>
                <Cells cells={row.cells} />
              </tr>
            ))}
            {data.rejected.rows.length === 0 && (
              <tr><td className="quiet" colSpan={data.rejected.columns.length}>No take was rejected.</td></tr>
            )}
          </tbody>
        </table>
      )}
      {failure !== null && <FailureDialog surface={surface} failure={failure} flows={data.flows}
                                          onRepair={repair} onClose={() => setFailure(null)} />}
      {chapter !== null && <ChapterDialog surface={surface} chapterKey={chapter} onClose={() => setChapter(null)}
                                          onFailure={(id) => { setChapter(null); setFailure(id); }} />}
      {job.state === "stopping" && <div className="busy" role="status">Stopping…</div>}
      {runner.element}
    </section>
  );
}

function BookButtons({ flows, onStart }: { flows: readonly FlowRow[]; onStart: (flow: string) => void }) {
  return <FlowButtons flows={flows} onStart={onStart} />;
}

function Nodes({ data }: { data: RunSnapshot }) {
  const { nodes } = data;
  return (
    <div className="nodes">
      <h3>{nodes.coordinators_title}</h3>
      <table className="run-table"><tbody>
        {nodes.coordinators.map((row) => <tr key={row.key}><Cells cells={row.cells} /></tr>)}
        {nodes.work.map((row) => <tr key={row.key}><Cells cells={row.cells} /></tr>)}
      </tbody></table>
      <h3>{nodes.slots_title}</h3>
      <table className="run-table"><tbody>
        {nodes.slots.map((row) => <tr key={row.key}><Cells cells={row.cells} /></tr>)}
      </tbody></table>
      {nodes.summary.length > 0 && <div className="breakdown"><Pieces cells={nodes.summary} /></div>}
      {nodes.stages.length > 0 && (
        <table className="run-table"><tbody>
          {nodes.stages.map((row) => <tr key={row.key}><Cells cells={row.cells} /></tr>)}
        </tbody></table>
      )}
    </div>
  );
}

function FailureDialog({ surface, failure, flows, onRepair, onClose }: {
  surface: string; failure: number; flows: readonly FlowRow[];
  onRepair: (shown: RunFailure, action: string) => void; onClose: () => void;
}) {
  const shown = useQuery({ queryKey: ["run-failure", surface, failure], queryFn: () => api.runFailure(surface, failure) });
  const available = (action: string) => {
    const flow = REPAIR_FLOWS[action];
    return !flow || flows.find((row) => row.id === flow)?.available !== false;
  };
  return (
    <Frame title={shown.data?.title ?? "Failure"} wide error={null} help="Each button is one repair · Escape closes"
           onCancel={onClose}>
      {shown.isError && <Problem error={shown.error} />}
      {shown.data && (
        <>
          <pre className="detail">{shown.data.text}</pre>
          <div className="repairs">
            {shown.data.actions.map((action) => (
              <button key={action.id} type="button" className="option" disabled={!available(action.id)}
                      onClick={() => shown.data && onRepair(shown.data, action.id)}>
                {action.label}
              </button>
            ))}
            <button type="button" className="option" onClick={onClose}>Close</button>
          </div>
        </>
      )}
    </Frame>
  );
}

function ChapterDialog({ surface, chapterKey, onClose, onFailure }: {
  surface: string; chapterKey: string; onClose: () => void; onFailure: (id: number) => void;
}) {
  const shown = useQuery({ queryKey: ["run-chapter", surface, chapterKey], queryFn: () => api.runChapter(surface, chapterKey) });
  return (
    <Frame title={shown.data?.title ?? "Chapter"} wide error={null} help="Escape closes" onCancel={onClose}>
      {shown.isError && <Problem error={shown.error} />}
      {shown.data && <pre className="detail">{shown.data.lines.join("\n")}</pre>}
      <div className="buttons">
        {shown.data?.failure !== null && shown.data?.failure !== undefined && (
          <button type="button" className="primary" onClick={() => shown.data?.failure != null && onFailure(shown.data.failure)}>
            What failed
          </button>
        )}
        <button type="button" onClick={onClose}>Close</button>
      </div>
    </Frame>
  );
}
