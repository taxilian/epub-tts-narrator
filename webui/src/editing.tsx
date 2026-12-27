// What every editor of a cast flow shares: asking before it saves or closes, and sending it a change.
import { useState } from "react";
import { api } from "./api";
import { useNotify } from "./notices";
import { tracksOf, usePlayer } from "./player";

/** Leaving an editor with changes: save, discard or stay (as the terminal's unsaved-changes question). */
export function Leaving({ words, save, onSave, onDiscard, onStay }: { words: string; save: string; onSave: () => void;
                                                               onDiscard: () => void; onStay: () => void }) {
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Unsaved changes">
      <div className="dialog">
        <p className="message">{words}</p>
        <div className="buttons">
          <button type="button" onClick={onSave} autoFocus>{save}</button>
          <button type="button" onClick={onDiscard}>Discard</button>
          <button type="button" onClick={onStay}>Stay</button>
        </div>
      </div>
    </div>
  );
}

export function Asking({ title, words, onYes, onNo }: { title: string; words: string; onYes: () => void; onNo: () => void }) {
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
      <div className="dialog">
        <h2>{title}</h2>
        <p className="message">{words}</p>
        <div className="buttons">
          <button type="button" onClick={onYes} autoFocus>Save</button>
          <button type="button" onClick={onNo}>Back</button>
        </div>
      </div>
    </div>
  );
}

/** An editor's change on the server; its refusal is the error shown, its audio played. */
export function useEdit(surface: string) {
  const notify = useNotify();
  const player = usePlayer();
  const [error, setError] = useState<string | null>(null);
  const edit = (action: string, values: Record<string, string | number | boolean | null> = {}, label = "") =>
    api.editor(surface, action, values).then((result) => {
      setError(result.ok ? null : result.error);
      if (result.audio.length) player.play(tracksOf(result.audio, label));
      else if (result.ok && action === "listen") notify("This audio is outside the library, so it cannot play here", "warning");
      return result.ok;
    }, (problem: unknown) => {
      notify(problem instanceof Error ? problem.message : "Not changed", "error");
      return false;
    });
  return { edit, error, setError, player };
}
