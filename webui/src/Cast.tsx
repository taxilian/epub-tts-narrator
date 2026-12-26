// A book's cast (web/cast_surface.py, hosted by its `cast BOOK` job): the terminal's cast screen. The voice
// list with its status filter, sort and every series voice; one voice's details and takes; the queue's jobs
// and the log. Every action is the terminal's cast flow, by its key or its button.
import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type CastTarget } from "./api";
import type { CastSnapshot, CastTake, FlowRow } from "./api.gen";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner } from "./flows";
import { EDITORS } from "./Editors";
import { useNotify } from "./notices";
import { isTyping, tracksOf, usePlayer } from "./player";
import { Problem } from "./Problem";

interface CastProps {
  /** The chosen voice, kept by the job page so it outlives a surface; the first row when it is not listed. */
  voiceId: string | null;
  onVoice: (voiceId: string) => void;
  onClosed: () => void;
}

export function CastView({ surface, ...props }: CastProps & { surface: string }) {
  const cast = useQuery({ queryKey: ["cast", surface], queryFn: () => api.castView(surface) });
  if (cast.isError) return <Problem error={cast.error} />;
  if (!cast.data) return <p className="quiet">Reading the cast…</p>;
  return <CastPage data={cast.data} {...props} />;
}

type Focus = "voices" | "takes" | "jobs";

function CastPage({ data, voiceId, onVoice, onClosed }: CastProps & { data: CastSnapshot }) {
  const surface = data.surface_id;
  const notify = useNotify();
  const player = usePlayer();
  const runner = useFlowRunner(surface, data.version, { opens: EDITORS });
  const { start } = runner;
  const [takeId, setTakeId] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [focus, setFocus] = useState<Focus>("voices");
  const [text, setText] = useState(data.filter.text);

  const rows = data.rows;
  const current = rows.find((row) => row.voice_id === voiceId) ?? rows[0] ?? null;
  const voice = useQuery({
    queryKey: ["cast-voice", surface, current?.voice_id ?? "", data.drawn, data.version.counter],
    queryFn: () => api.castVoice(surface, current?.voice_id ?? ""),
    enabled: current !== null,
    placeholderData: (previous) => previous,
  });
  const shown = voice.data && voice.data.voice_id === current?.voice_id ? voice.data : null;
  const take = shown?.takes.find((item) => item.take === takeId) ?? null;

  const target = (): CastTarget => ({
    voice_id: current?.voice_id ?? null,
    take: focus === "takes" ? take?.take ?? null : null,
    job: focus === "jobs" ? jobId : null,
  });
  const castFlows = data.flows.filter((flow) => flow.scope === "cast");
  const voiceFlows = (shown?.flows ?? data.flows).filter((flow) => flow.scope === "voice" || flow.scope === "take");
  const jobFlows = data.flows.filter((flow) => flow.scope === "job");
  const allFlows: FlowRow[] = useMemo(() => [...castFlows, ...voiceFlows, ...jobFlows],
                                      [castFlows, voiceFlows, jobFlows]);

  const list = (change: Parameters<typeof api.castList>[1]) => {
    api.castList(surface, change).catch((error: unknown) =>
      notify(error instanceof Error ? error.message : "The list did not change", "error"));
  };
  const showEvery = () => { setText(""); list({ status: null, text: "" }); };
  // The typed filter is sent once typing pauses.
  useEffect(() => {
    if (text === data.filter.text) return undefined;
    const timer = window.setTimeout(() => list({ text }), 250);
    return () => window.clearTimeout(timer);
  });

  // The highlighted take, else the accepted one (as the terminal's Enter/p).
  const play = (item: CastTake | null) => {
    const chosen = item ?? shown?.takes.find((row) => row.accepted) ?? null;
    if (chosen?.audio.length) player.play(tracksOf(chosen.audio, `${shown?.label ?? ""} · ${chosen.take}`));
    else notify(chosen ? "That take has no saved audio" : `${shown?.label ?? "This voice"} has no voice yet: press g to generate it`,
                "warning");
  };

  const close = (now: boolean) => {
    api.closeScreen(surface, now).then((answer) => {
      if (answer.closed) {
        onClosed();
        return;
      }
      if (window.confirm(`Still running: ${answer.running.join("; ")}. Close now and stop that work?`)) close(true);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "The cast did not close", "error"));
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target) || runner.running) return;
      const move = event.key === "ArrowDown" || event.key === "j" ? 1 : event.key === "ArrowUp" || event.key === "k" ? -1 : 0;
      if (move !== 0) {
        event.preventDefault();
        if (focus === "takes" && shown) {
          const index = shown.takes.findIndex((item) => item.take === take?.take) + move;
          const next = shown.takes[Math.max(0, Math.min(shown.takes.length - 1, index))];
          if (next) setTakeId(next.take);
        } else if (focus === "jobs") {
          const index = data.jobs.findIndex((item) => item.job_id === jobId) + move;
          const next = data.jobs[Math.max(0, Math.min(data.jobs.length - 1, index))];
          if (next) setJobId(next.job_id);
        } else {
          const index = rows.findIndex((row) => row.voice_id === current?.voice_id) + move;
          const next = rows[Math.max(0, Math.min(rows.length - 1, index))];
          if (next) onVoice(next.voice_id);
        }
        return;
      }
      if (event.key === "Tab") {
        event.preventDefault();
        const order: Focus[] = ["voices", "takes", "jobs"];
        setFocus(order[(order.indexOf(focus) + (event.shiftKey ? 2 : 1)) % 3] ?? "voices");
        return;
      }
      if (event.key === "/") {
        event.preventDefault();
        document.getElementById("cast-filter")?.focus();
        return;
      }
      if (event.key === "f") { event.preventDefault(); list({ status: "next" }); return; }
      if (event.key === "o") { event.preventDefault(); list({ by_status: !data.filter.by_status }); return; }
      if (event.key === "H") { event.preventDefault(); list({ show_all: !data.filter.show_all }); return; }
      if (event.key === "Enter" || event.key === "p") { event.preventDefault(); play(take); return; }
      if (event.key === " ") { event.preventDefault(); player.stop(); return; }
      if (event.key === ">") { event.preventDefault(); player.toggleSpeed(); return; }
      if (event.key === "q") { event.preventDefault(); close(false); return; }
      const flow = flowForKey(allFlows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, target());
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <section className="cast">
      <header className="cast-head">
        <h2>Cast — {data.title}</h2>
        <span className="quiet">{data.summary} · {player.speed}x</span>
        <span className="spacer" />
        <button type="button" onClick={() => close(false)} title="Close the cast (q); the command ends">Close</button>
      </header>
      {data.busy.length > 0 && (
        <div className="banner busy-banner" role="status">
          Asking the model: {data.busy.join("; ")}. Its answer appears here when it arrives; other work goes on meanwhile.
        </div>
      )}
      <div className="run-actions"><FlowButtons flows={castFlows} onStart={(flow) => start(flow, target())} /></div>
      <div className="cast-main">
        <div className={`cast-voices${focus === "voices" ? " focused" : ""}`} onClick={() => setFocus("voices")}>
          <div className="cast-list-tools">
            <input id="cast-filter" type="search" value={text} placeholder="Filter by name, voice ID, description or accent"
                   onChange={(event) => setText(event.target.value)}
                   onKeyDown={(event) => { if (event.key === "Escape" || event.key === "Enter") event.currentTarget.blur(); }} />
            <button type="button" className="small" onClick={() => list({ status: "next" })}
                    title="Cycle the status filter">{data.filter.status ?? "any status"}<kbd>f</kbd></button>
            <label><input type="checkbox" checked={data.filter.by_status}
                          onChange={(event) => list({ by_status: event.target.checked })} /> by status<kbd>o</kbd></label>
            <label title="Also list this book's voices with no line in it and earlier books' characters">
              <input type="checkbox" checked={data.filter.show_all}
                     onChange={(event) => list({ show_all: event.target.checked })} /> all voices<kbd>H</kbd></label>
          </div>
          <table className="cast-table">
            <thead><tr><th>Voice</th><th>Status</th><th>Note</th></tr></thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.voice_id} className={row.voice_id === current?.voice_id ? "chosen" : undefined}
                    onClick={() => { onVoice(row.voice_id); setTakeId(null); }}
                    onDoubleClick={() => play(null)}>
                  <td className={row.member ? "member" : undefined}>{row.member && "└ "}{row.label}
                    {row.shared && <span className="quiet"> {row.mark}</span>}</td>
                  <td className={`status-${row.status}`}>{row.status}</td>
                  <td className="quiet">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {data.empty && (
            <p role="status">{data.empty.text}{" "}
              {data.empty.filtered && <button type="button" className="small" onClick={showEvery}>Clear the filter</button>}
            </p>
          )}
        </div>
        <div className="cast-side">
          {shown ? (
            <>
              <h3>{shown.label}</h3>
              <dl className="cast-details">
                {shown.details.map((item, index) => (
                  <div key={index}><dt>{item.title}{item.key && <kbd>{item.key}</kbd>}</dt><dd>{item.text}</dd></div>
                ))}
              </dl>
              <div className="run-actions">
                <FlowButtons flows={voiceFlows} onStart={(flow) => start(flow, target())} />
              </div>
              <div className={`cast-takes${focus === "takes" ? " focused" : ""}`} onClick={() => setFocus("takes")}>
                <h4>Takes</h4>
                <table className="takes-table">
                  <thead><tr><th /><th>Take</th><th>Created</th><th>Designer</th><th>Clips</th><th>Verified</th></tr></thead>
                  <tbody>
                    {shown.takes.map((item) => (
                      <tr key={item.take} className={item.take === take?.take ? "chosen" : undefined}
                          onClick={() => setTakeId(item.take)} onDoubleClick={() => play(item)}>
                        <td>{item.accepted ? "●" : ""}{item.marked ? "A" : ""}</td>
                        <td>{item.take}</td><td>{item.created}</td><td>{item.designer}</td>
                        <td>{item.clips}</td><td>{item.verified}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {shown.takes.length === 0 && <p className="quiet">No takes yet.</p>}
              </div>
            </>
          ) : current && <p className="quiet">Reading {current.label}…</p>}
        </div>
      </div>
      <div className="cast-bottom">
        <div className="log">
          {data.log.map((line) => <div key={line.seq} className={`line ${line.severity}`}>{line.text}</div>)}
        </div>
        <div className={`cast-jobs${focus === "jobs" ? " focused" : ""}`} onClick={() => setFocus("jobs")}>
          <h4>Jobs</h4>
          <table>
            <tbody>
              {data.jobs.map((job) => (
                <tr key={job.job_id} className={job.job_id === jobId ? "chosen" : undefined}
                    onClick={() => setJobId(job.job_id)} title={job.error ? `${job.error_type}: ${job.error}` : undefined}>
                  <td>{job.job_id}</td><td className={`state-${job.state}`}>{job.state}</td><td>{job.label}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <FlowButtons flows={jobFlows} onStart={(flow) => start(flow, target())} />
        </div>
      </div>
      {runner.element}
    </section>
  );
}
