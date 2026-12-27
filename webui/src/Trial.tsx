// A voice tried on lines of the book (web/editor_surfaces.TrialEditor): the lines appear as they are made, each heard
// in the new voice or as the book has it now. Closing it stops making them. Every word is the server's
// (renderer/cast_editors.py) but the buttons'.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { TrialLine } from "./api.gen";
import { useEdit } from "./editing";
import { Frame } from "./FlowDialog";
import type { OpenProps } from "./flows";
import { Problem } from "./Problem";

export function TrialEditor(props: OpenProps) {
  const view = useQuery({
    queryKey: ["trial", props.surface], queryFn: () => api.trialView(props.surface),
    // What it waits for (another line being spoken, a render) changes without the trial changing.
    refetchInterval: (query) => query.state.data?.making ? 2000 : false,
  });
  const data = view.data;
  const { edit, error, player } = useEdit(props.surface);
  const [deleting, setDeleting] = useState(false);

  const listen = (line: TrialLine | null, book: boolean) =>
    void edit("listen", { position: line?.position ?? null, book },
              `${book ? "The book's own" : props.title}${line ? `, line ${line.position + 1}` : ""}`);
  const close = () => { player.stop(); props.onClose(); };

  if (!data) {
    return <Frame title={props.title} help="" error={null} wide onCancel={props.onClose}>
      {view.isError && <Problem error={view.error} />}
    </Frame>;
  }
  const ready = data.lines.some((line) => line.ready);
  const inBook = data.lines.some((line) => line.book);
  return (
    <Frame title={props.title} help="" error={error} wide onCancel={close}>
      <p className="trial-summary" role="status">{data.summary}</p>
      {data.problem && <p className="dialog-error" role="alert">{data.problem}</p>}
      {data.left_out && <p className="quiet">{data.left_out}</p>}
      <div className="buttons trial-play">
        <button type="button" disabled={!ready} onClick={() => listen(null, false)}>▶ Play all</button>
        {inBook && <button type="button" onClick={() => listen(null, true)}>▶ Play all as the book has them</button>}
        <button type="button" onClick={() => player.stop()}>Stop playing</button>
      </div>
      <ol className="trial-lines">
        {data.lines.map((line) => (
          <li key={line.position} className={line.state}>
            <div className="quiet">{line.place} · {line.who}{line.direction && ` · ${line.direction}`}</div>
            <p>{line.text}</p>
            <div className="buttons">
              <button type="button" className="small" disabled={!line.ready} onClick={() => listen(line, false)}
                      aria-label={`Play line ${line.position + 1}`}>▶ Play</button>
              {line.book && <button type="button" className="small" title={line.book_note}
                                    onClick={() => listen(line, true)}>▶ The book's own</button>}
              <button type="button" className="small" disabled={line.state === "making" || line.state === "waiting"}
                      onClick={() => void edit("redo", { position: line.position })}>Another take</button>
              {line.said && <span className={line.state === "failed" ? "trial-failed" : "quiet"}>{line.said}</span>}
              {line.book_note && <span className="quiet">{line.book_note}</span>}
            </div>
          </li>
        ))}
      </ol>
      <p className="quiet">{data.note}</p>
      {deleting && (
        <div className="trial-delete" role="alertdialog" aria-label="Delete this audio">
          <p>{data.delete_question}</p>
          <div className="buttons">
            <button type="button" className="danger" onClick={() => { setDeleting(false); player.stop(); void edit("delete"); }}>
              Delete</button>
            <button type="button" onClick={() => setDeleting(false)} autoFocus>Keep it</button>
          </div>
        </div>
      )}
      <div className="buttons">
        {data.usable && <button type="button" className="primary" onClick={() => { player.stop(); props.onAnswer("use"); }}>
          {data.use}</button>}
        {data.making && <button type="button" onClick={() => void edit("stop")}>Stop making lines</button>}
        {!data.making && data.missing > 0 && <button type="button" onClick={() => void edit("make")}>Make the missing lines</button>}
        {!data.making && ready && <button type="button" onClick={() => setDeleting(true)}>Delete this audio</button>}
        <span className="spacer" />
        <button type="button" onClick={close}>Close</button>
      </div>
    </Frame>
  );
}
