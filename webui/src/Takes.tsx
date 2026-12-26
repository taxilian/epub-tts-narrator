// A passage's takes (the takes view of web/takes_surface.py): listen, mark, and choose the one used.
import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { TakeAction, TakeRow } from "./api.gen";
import { useFlowRunner } from "./flows";
import { isTyping, usePlayer } from "./player";
import { Problem } from "./Problem";

interface TakesProps {
  surface: string;
  title: string;
  onClose: () => void;
}

export function Takes({ surface, title, onClose }: TakesProps) {
  const view = useQuery({ queryKey: ["takes", surface], queryFn: () => api.takes(surface) });
  const runner = useFlowRunner(surface, view.data?.version ?? null);
  const player = usePlayer();
  const [chosen, setChosen] = useState<number | null>(null);
  const rows = view.data?.rows ?? [];
  const current = rows.find((row) => row.attempt === chosen) ?? rows.find((row) => row.used) ?? rows[0];

  const act = (action: TakeAction, row: TakeRow) => {
    runner.start(action.flow, { attempt: row.attempt, verdict: action.verdict });
  };
  const play = (row: TakeRow) => {
    if (row.audio) player.play([{ audio: row.audio, label: `take ${row.attempt}` }]);
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || runner.running || !current || !view.data) return;
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key === "Enter" || event.key === "p") {
        event.preventDefault();
        play(current);
        return;
      }
      if (event.key === "ArrowDown" || event.key === "ArrowUp" || event.key === "j" || event.key === "k") {
        event.preventDefault();
        const index = rows.indexOf(current) + (event.key === "ArrowDown" || event.key === "j" ? 1 : -1);
        const next = rows[Math.max(0, Math.min(rows.length - 1, index))];
        if (next) setChosen(next.attempt);
        return;
      }
      const action = view.data.actions.find((row) => row.key === event.key);
      if (action) {
        event.preventDefault();
        act(action, current);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="modal takes" role="dialog" aria-label={title}>
      <div className="dialog wide">
        <h2>{title}</h2>
        {view.isError && <Problem error={view.error} />}
        {view.data && (
          <>
            <p className="expected">{view.data.expected}</p>
            <table className="takes-table">
              <thead><tr>{view.data.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.attempt} className={row === current ? "chosen" : undefined}
                      onClick={() => setChosen(row.attempt)} onDoubleClick={() => play(row)}>
                    <td>{row.attempt}</td>
                    <td>{row.used ? "●" : ""}</td>
                    <td>{row.verification}</td>
                    <td>{row.length}</td>
                    <td>{row.why}</td>
                    <td className={row.verdict ? `verdict-${row.verdict}` : undefined}>{row.verdict_label}</td>
                    <td>{row.usable}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {current && (
              <div className="take-detail">
                {current.heard && <div><span className="quiet">Heard:</span> {current.heard}</div>}
                {current.differs.map((line, index) => <div key={index} className="differs">{line}</div>)}
                <div className="buttons left">
                  <button type="button" disabled={!current.audio} onClick={() => play(current)}>
                    Play <kbd>p</kbd>
                  </button>
                  {view.data.actions.map((action) => (
                    <button key={action.key} type="button" className="small" onClick={() => act(action, current)}>
                      {action.label} <kbd>{action.key}</kbd>
                    </button>
                  ))}
                </div>
              </div>
            )}
            <div className="quiet dialog-help keys-help">{view.data.help}</div>
          </>
        )}
        <div className="buttons"><button type="button" onClick={onClose}>Close</button></div>
      </div>
      {runner.element}
    </div>
  );
}
