// A book's accent plan (web/accent_surface.py): `accents BOOK`'s review, or the cast's accent view (v). The
// groups, a group's words and its characters, the model requests and the log; every action is the terminal's
// accent flow, by its key or its button. Leaving asks save/discard/stay (the `leave` flow) when the plan has
// unsaved changes.
import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type AccentTarget, type OwnAccent } from "./api";
import type { AccentPickerRow, AccentsSnapshot } from "./api.gen";
import { matches } from "./FlowDialog";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner, type OpenProps } from "./flows";
import { useNotify } from "./notices";
import { Pieces, toneClass } from "./pieces";
import { isTyping } from "./player";
import { Problem } from "./Problem";

const PICKERS = { accent_picker: (props: OpenProps) => <AccentPicker {...props} /> };

export function AccentsView({ surface, onClosed, nested }: { surface: string; onClosed: () => void; nested?: boolean }) {
  const view = useQuery({ queryKey: ["accents", surface], queryFn: () => api.accentsView(surface) });
  if (view.isError) return <Problem error={view.error} />;
  if (!view.data) return <p className="quiet">Reading the accent plan…</p>;
  return <AccentsPage data={view.data} onClosed={onClosed} nested={nested ?? false} />;
}

function AccentsPage({ data, onClosed, nested }: { data: AccentsSnapshot; onClosed: () => void; nested: boolean }) {
  const surface = data.surface_id;
  const notify = useNotify();
  const [groupKey, setGroupKey] = useState<string | null>(null);
  const [voiceId, setVoiceId] = useState<string | null>(null);
  const [focus, setFocus] = useState<"groups" | "members">("groups");
  const leaving = useRef(false);
  const runner = useFlowRunner(surface, data.version, {
    opens: PICKERS,
    onResult: (flow, result) => {
      if (flow === "leave" && result.ok) {
        if (nested) onClosed();
        else close(true);
      }
      if (flow === "leave") leaving.current = false;
    },
  });
  const { start } = runner;
  const current = data.groups.find((group) => group.key === groupKey) ?? data.groups[0] ?? null;
  const detail = useQuery({
    queryKey: ["accent-group", surface, current?.key ?? "", data.drawn, data.version.counter],
    queryFn: () => api.accentGroup(surface, current?.key ?? null),
    placeholderData: (previous) => previous,
  });
  const members = detail.data?.members ?? [];
  const member = members.find((item) => item.voice_id === voiceId) ?? null;
  const flows = detail.data?.flows ?? data.flows;
  const target = (): AccentTarget => ({ group: current?.key ?? null,
                                        voice_id: focus === "members" ? member?.voice_id ?? null : null });

  // A first plan is asked for on opening (its instructions first), as the terminal does.
  const asked = useRef(false);
  useEffect(() => {
    if (asked.current || !data.first || runner.running) return;
    asked.current = true;
    start(data.first, target());
  });

  const close = (now: boolean) => {
    api.closeScreen(surface, now).then((answer) => {
      if (answer.closed) onClosed();
      else if (window.confirm(`${answer.running.join("; ")}. Quit now? Its answer is not kept.`)) close(true);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "Not closed", "error"));
  };
  const leave = () => {
    if (leaving.current || runner.running) return;
    leaving.current = true;
    start("leave", target());
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target) || runner.running) return;
      if (event.key === "Tab") {
        event.preventDefault();
        setFocus(focus === "groups" ? "members" : "groups");
        return;
      }
      const move = event.key === "ArrowDown" || event.key === "j" ? 1 : event.key === "ArrowUp" || event.key === "k" ? -1 : 0;
      if (move !== 0) {
        event.preventDefault();
        if (focus === "groups") {
          const index = data.groups.findIndex((group) => group.key === current?.key) + move;
          const next = data.groups[Math.max(0, Math.min(data.groups.length - 1, index))];
          if (next) setGroupKey(next.key);
        } else {
          const index = members.findIndex((item) => item.voice_id === member?.voice_id) + move;
          const next = members[Math.max(0, Math.min(members.length - 1, index))];
          if (next) setVoiceId(next.voice_id);
        }
        return;
      }
      if (event.key === "q" || event.key === "Escape" || (nested && event.key === "v")) {
        event.preventDefault();
        leave();
        return;
      }
      const flow = flowForKey(flows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, target());
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <section className={nested ? "accents sheet" : "accents"} role={nested ? "dialog" : undefined}
             aria-label="Accents">
      <header className="cast-head">
        <h2>{data.title}</h2>
        <span className="quiet">{data.status}</span>
        <span className="spacer" />
        <button type="button" onClick={leave} title="Leave the plan; unsaved changes are asked about">
          {nested ? "Back to the cast" : "Close"}
        </button>
      </header>
      {data.busy.length > 0 && <div className="banner busy-banner" role="status">{data.busy.join("; ")}</div>}
      <div className="run-actions"><FlowButtons flows={flows} onStart={(flow) => start(flow, target())} /></div>
      <div className="accents-main">
        <div className="cast-voices">
          <table className="cast-table">
            <thead><tr><th>Accent</th><th>Origin</th><th>Voices</th></tr></thead>
            <tbody>
              {data.groups.map((group) => (
                <tr key={group.key} className={group.key === current?.key ? "chosen" : undefined}
                    onClick={() => { setGroupKey(group.key); setFocus("groups"); }}>
                  {group.cells.map((cell, index) => <td key={index}><Pieces pieces={cell} /></td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="cast-side accent-detail">
          {(detail.data?.lines ?? []).map((line, index) => <p key={index}><Pieces pieces={line} /></p>)}
          {members.length > 0 && (
            <table className="cast-table">
              <thead><tr><th>Character (m moves one)</th><th>About</th></tr></thead>
              <tbody>
                {members.map((item) => (
                  <tr key={item.voice_id} className={[item.voice_id === member?.voice_id && focus === "members" ? "chosen" : "",
                                                      toneClass(item.tone) ?? ""].join(" ").trim() || undefined}
                      onClick={() => { setVoiceId(item.voice_id); setFocus("members"); }}>
                    <td>{item.label}</td><td>{item.about}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
      <div className="cast-main">
        <div className="cast-jobs">
          <table>
            <thead><tr><th>Model request</th><th>State</th></tr></thead>
            <tbody>
              {data.jobs.map((job) => (
                <tr key={job.job_id}><td>{job.label}</td><td className={job.error ? "tone-fail" : undefined}>
                  {job.state}{job.error ? `: ${job.error}` : ""}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="cast-side log">
          {data.log.map((line) => <div key={line.seq} className={line.severity === "error" ? "tone-fail" : undefined}>{line.text}</div>)}
        </div>
      </div>
      {runner.element}
    </section>
  );
}

/** The accent list a flow opens (accent_picker): filter as you type; Enter chooses; a filter matching nothing
 * (or the last row) types an accent of your own starting from what was typed. */
function AccentPicker({ surface, title, onAnswer, onClose }: OpenProps) {
  const view = useQuery({ queryKey: ["accent-picker", surface], queryFn: () => api.accentPicker(surface) });
  const [typed, setTyped] = useState("");
  const [chosen, setChosen] = useState(0);
  const rows = view.data?.rows ?? [];
  const shown: AccentPickerRow[] = useMemo(
    () => rows.filter((row) => !typed || row.search === "" || matches(row.search, typed)), [rows, typed]);
  const own = shown.find((row) => row.value === view.data?.own);
  const choose = (row: AccentPickerRow | undefined) => {
    if (!row) return;
    const answer: string | OwnAccent = row.value === view.data?.own ? { own: typed || view.data.typed_default } : row.value;
    onAnswer(answer);
  };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        setChosen(Math.max(0, Math.min(shown.length - 1, chosen + (event.key === "ArrowDown" ? 1 : -1))));
      } else if (event.key === "Enter") {
        event.preventDefault();
        choose(shown[chosen] ?? own);
      } else if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });
  let family = "";
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
      <div className="dialog wide">
        <h2>{title}</h2>
        {view.isError && <Problem error={view.error} />}
        <input className="filter" autoFocus value={typed} aria-label="Filter"
               onChange={(event) => { setTyped(event.target.value); setChosen(0); }} />
        <ul className="picker-list">
          {shown.map((row, index) => {
            const heading = !typed && row.family && row.family !== family;
            if (row.family) family = row.family;
            return [
              heading ? <li key={`h-${row.family}`} className="family">{row.family}</li> : null,
              <li key={row.value} className={index === chosen ? "chosen" : undefined} onClick={() => choose(row)}
                  onMouseEnter={() => setChosen(index)}>
                <Pieces pieces={typed ? row.label : row.grouped} />
              </li>,
            ];
          })}
        </ul>
        <div className="quiet dialog-help">{view.data?.help ?? ""}</div>
        <div className="buttons"><button type="button" onClick={onClose}>Cancel</button></div>
      </div>
    </div>
  );
}
