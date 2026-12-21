// A book's series notes (web/notes_surface.py, hosted by its `notes BOOK` job): the notes in effect, one in
// full, and every change as the terminal's notes screen makes it (notes_flows). Every word is the server's.
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { NotesSnapshot } from "./api.gen";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner } from "./flows";
import { useNotify } from "./notices";
import { isTyping } from "./player";
import { Problem } from "./Problem";

export function NotesView({ surface, onClosed }: { surface: string; onClosed: () => void }) {
  const view = useQuery({ queryKey: ["notes", surface], queryFn: () => api.notesView(surface) });
  if (view.isError) return <Problem error={view.error} />;
  if (!view.data) return <p className="quiet">Reading the notes…</p>;
  return <NotesPage data={view.data} onClosed={onClosed} />;
}

function NotesPage({ data, onClosed }: { data: NotesSnapshot; onClosed: () => void }) {
  const surface = data.surface_id;
  const notify = useNotify();
  const runner = useFlowRunner(surface, data.version);
  const { start } = runner;
  const [chosen, setChosen] = useState<string | null>(null);
  const current = data.notes.find((note) => note.note_id === chosen) ?? data.notes[0] ?? null;
  const detail = useQuery({
    queryKey: ["note", surface, current?.note_id ?? "", data.version.counter],
    queryFn: () => api.note(surface, current?.note_id ?? null),
    placeholderData: (previous) => previous,
  });
  const flows = detail.data?.flows ?? data.flows.filter((flow) => flow.menu);
  const target = { note: current?.note_id ?? null };

  // What the screen says on opening (old notes waiting, review notes in the configuration), once.
  const said = useRef(false);
  useEffect(() => {
    if (said.current) return;
    said.current = true;
    for (const notice of data.notices) notify(notice, "info");
  }, [data.notices, notify]);

  const close = (now: boolean) => {
    api.closeScreen(surface, now).then((answer) => {
      if (answer.closed) {
        onClosed();
        return;
      }
      if (window.confirm(`${answer.running.join("; ")}. Quit now? Notes not yet sorted stay where they were (m sorts `
                         + "them later); every note already saved stays.")) close(true);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "Not closed", "error"));
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target) || runner.running) return;
      const move = event.key === "ArrowDown" || event.key === "j" ? 1 : event.key === "ArrowUp" || event.key === "k" ? -1 : 0;
      if (move !== 0) {
        event.preventDefault();
        const index = data.notes.findIndex((note) => note.note_id === current?.note_id) + move;
        const next = data.notes[Math.max(0, Math.min(data.notes.length - 1, index))];
        if (next) setChosen(next.note_id);
        return;
      }
      if (event.key === "q") { event.preventDefault(); close(false); return; }
      const flow = flowForKey(flows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, target);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <section className="notes">
      <header className="cast-head">
        <h2>Series notes — {data.title}</h2>
        <span className="spacer" />
        <button type="button" onClick={() => close(false)} title="Quit; every change is already saved">Close</button>
      </header>
      {data.busy.length > 0 && <div className="banner busy-banner" role="status">{data.busy.join("; ")}</div>}
      <div className="run-actions"><FlowButtons flows={flows} onStart={(flow) => start(flow, target)} /></div>
      <div className="cast-main">
        <div className="cast-voices">
          <table className="cast-table">
            <thead><tr><th>From</th><th>Scope</th><th>Topics</th><th>Note</th></tr></thead>
            <tbody>
              {data.notes.map((note) => (
                <tr key={note.note_id} className={[note.note_id === current?.note_id ? "chosen" : "",
                                                   note.retired ? "quiet" : ""].join(" ").trim() || undefined}
                    onClick={() => setChosen(note.note_id)}>
                  {note.cells.map((cell, index) => <td key={index}>{cell}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="cast-side">
          <pre className="detail">{current ? detail.data?.text ?? "" : data.empty}</pre>
        </div>
      </div>
      {runner.element}
    </section>
  );
}
