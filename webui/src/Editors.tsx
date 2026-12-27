// The editors a cast flow opens (web/editor_surfaces.py; the terminal's dialogs): a voice's effects (E), a changed
// voice's ZONOS3-Mini controls (g), its sample's words (T), the next generation's scripts (s), the model's revised descriptions (i) and a
// name's pronunciation (w). The accent plan (v) is the book's Accents page. Every word is the server's (renderer/cast_editors.py); the
// flow saves once the editor answers it.
import { useEffect, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { EffectsSnapshot, RevisionSnapshot, SampleSnapshot, TuningField, TuningSnapshot } from "./api.gen";
import { Frame, touch } from "./FlowDialog";
import type { OpenProps, Openers } from "./flows";
import { useNotify } from "./notices";
import { Pieces } from "./pieces";
import { tracksOf, usePlayer } from "./player";
import { PronounceView } from "./Pronounce";
import { Problem } from "./Problem";

export const EDITORS: Openers = {
  effects: (props) => <EffectsEditor {...props} />,
  tuning: (props) => <TuningEditor {...props} />,
  sample_text: (props) => <SampleEditor {...props} />,
  scripts: (props) => <SampleEditor {...props} />,
  revision: (props) => <RevisionEditor {...props} />,
  pronounce: (props) => (
    <div className="sheet" role="dialog" aria-label={props.title}>
      <PronounceView surface={props.surface} onClosed={props.onClose} />
    </div>
  ),
};

/** Leaving an editor with changes: save, discard or stay (as the terminal's unsaved-changes question). */
function Leaving({ words, save, onSave, onDiscard, onStay }: { words: string; save: string; onSave: () => void;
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

function Asking({ title, words, onYes, onNo }: { title: string; words: string; onYes: () => void; onNo: () => void }) {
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
function useEdit(surface: string) {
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

interface Ending {
  changed: boolean;
  /** Save does something without a change too (words to confirm as they are). */
  savable?: boolean;
  question: string;
  unsaved: string;
  /** What saving does, when it is not "Save". */
  save?: string;
}

/** Save (asking first when the editor says so) and leave (asking when it has changes), for every editor. */
function useEnding(props: OpenProps, ending: Ending | undefined) {
  const [asking, setAsking] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const save = () => {
    if (!(ending?.savable ?? ending?.changed)) props.onClose();
    else if (ending?.question && !asking) setAsking(true);
    else props.onAnswer("save");
  };
  const cancel = () => {
    if (ending?.changed) setLeaving(true);
    else props.onClose();
  };
  const dialogs: ReactNode = (
    <>
      {asking && ending && <Asking title={props.title} words={ending.question}
                                   onYes={() => props.onAnswer("save")} onNo={() => setAsking(false)} />}
      {leaving && ending && <Leaving words={ending.unsaved} save={ending.save ?? "Save"}
                                     onSave={() => { setLeaving(false); save(); }}
                                     onDiscard={props.onClose} onStay={() => setLeaving(false)} />}
    </>
  );
  return { save, cancel, dialogs, open: asking || leaving };
}

function EffectsEditor(props: OpenProps) {
  const view = useQuery({ queryKey: ["effects", props.surface], queryFn: () => api.effectsView(props.surface) });
  const data: EffectsSnapshot | undefined = view.data;
  const { edit, error, player } = useEdit(props.surface);
  const [field, setField] = useState(0);
  const ending = useEnding(props, data && { changed: data.changed, question: data.save_question, unsaved: data.unsaved });
  const current = data?.fields[field];
  const listen = (dry: boolean) => void edit("listen", { dry }, dry ? "dry" : "with its effects");
  const step = (delta: number) => {
    if (!current) return;
    const index = current.index + delta;
    if (index >= 0 && index < current.options.length) void edit("set", { field: current.field, index });
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (ending.open || event.target instanceof HTMLSelectElement) return;
      const key = event.key;
      if (key === "ArrowDown" || key === "ArrowUp") {
        event.preventDefault();
        setField(Math.max(0, Math.min((data?.fields.length ?? 1) - 1, field + (key === "ArrowDown" ? 1 : -1))));
      } else if (key === "ArrowLeft" || key === "ArrowRight") { event.preventDefault(); step(key === "ArrowRight" ? 1 : -1); }
      else if (key === "p") listen(false);
      else if (key === "d") listen(true);
      else if (key === " ") { event.preventDefault(); player.stop(); }
      else if (key === ">") player.toggleSpeed();
      else if (key === "x") void edit("clear");
      else if (key === "Enter") { event.preventDefault(); ending.save(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <Frame title={props.title} help={touch() ? "" : data?.keys ?? ""} error={error} wide onCancel={ending.cancel}>
      {view.isError && <Problem error={view.error} />}
      <div className="editor-fields">
        {data?.fields.map((item, index) => (
          <label key={item.field} className={index === field ? "chosen" : undefined} onFocus={() => setField(index)}>
            <span>{item.label}</span>{" "}
            <select value={item.index} disabled={!item.editable} title={item.value_text}
                    onChange={(event) => void edit("set", { field: item.field, index: Number(event.target.value) })}>
              {item.options.map((option, position) => <option key={position} value={position}>{option}</option>)}
            </select>
            {!item.editable && <span className="quiet"> {item.value_text}</span>}
          </label>
        ))}
      </div>
      {current && <p className="quiet">{current.help}</p>}
      {data?.summary.map((line, index) => <p key={index} className="message">{line}</p>)}
      <div className="buttons">
        <button type="button" onClick={() => listen(false)}>Listen</button>
        <button type="button" onClick={() => listen(true)}>Dry</button>
        <button type="button" onClick={() => player.stop()}>Stop</button>
        <button type="button" onClick={() => void edit("clear")}>No effect</button>
        <span className="spacer" />
        <button type="button" onClick={ending.save}>Save</button>
        <button type="button" onClick={ending.cancel}>Cancel</button>
      </div>
      {ending.dialogs}
    </Frame>
  );
}

/** A changed voice's controls, by group. "Make the clips" works without a change too: the same settings, another try. */
function TuningEditor(props: OpenProps) {
  const view = useQuery({ queryKey: ["tuning", props.surface], queryFn: () => api.tuningView(props.surface) });
  const data: TuningSnapshot | undefined = view.data;
  const { edit, error } = useEdit(props.surface);
  const [field, setField] = useState(0);
  const ending = useEnding(props, data && { changed: data.changed, savable: true, question: "", unsaved: data.unsaved,
                                           save: data.make });
  const current = data?.fields[field];
  const set = (item: TuningField, index: number) => void edit("set", { field: item.field, index });
  const groups = [...new Set(data?.fields.map((item) => item.group))];

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (ending.open || event.target instanceof HTMLSelectElement || event.target instanceof HTMLButtonElement) return;
      const key = event.key;
      if (key === "ArrowDown" || key === "ArrowUp") {
        event.preventDefault();
        setField(Math.max(0, Math.min((data?.fields.length ?? 1) - 1, field + (key === "ArrowDown" ? 1 : -1))));
      } else if ((key === "ArrowLeft" || key === "ArrowRight") && current) {
        event.preventDefault();
        void edit("step", { field: current.field, up: key === "ArrowRight" });
      } else if (key === "0" && current) void edit("put_back", { field: current.field });
      else if (key === "x") void edit("clear");
      else if (key === "Enter") { event.preventDefault(); ending.save(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <Frame title={props.title} help={touch() ? "" : data?.keys ?? ""} error={error} wide onCancel={ending.cancel}>
      {view.isError && <Problem error={view.error} />}
      {groups.map((group) => (
        <fieldset key={group} className="tuning-group">
          <legend>{group}</legend>
          <div className="editor-fields">
            {data?.fields.map((item, index) => item.group === group && (
              <label key={item.field} className={index === field ? "chosen" : undefined} title={item.help}
                     onFocus={() => setField(index)}>
                <span>{item.moved ? <strong>{item.label}</strong> : item.label}</span>{" "}
                <select value={item.index} disabled={!item.editable}
                        onChange={(event) => set(item, Number(event.target.value))}>
                  {item.options.map((option, position) => <option key={position} value={position}>{option}</option>)}
                </select>
              </label>
            ))}
          </div>
        </fieldset>
      ))}
      <div className="tuning-foot">
        {current && <p className="quiet tuning-help">{current.label}: {current.help}</p>}
        {data?.summary.map((line, index) => <p key={index} className="message">{line}</p>)}
        <div className="buttons">
          <button type="button" onClick={() => void edit("clear")}>Put all back</button>
          <span className="spacer" />
          <button type="button" className="primary" onClick={ending.save}>{data?.make ?? "Make the clips"}</button>
          <button type="button" onClick={ending.cancel}>Cancel</button>
        </div>
      </div>
      {ending.dialogs}
    </Frame>
  );
}

function SampleEditor(props: OpenProps) {
  const view = useQuery({ queryKey: ["sample", props.surface], queryFn: () => api.sampleView(props.surface) });
  const data: SampleSnapshot | undefined = view.data;
  const { edit, error, setError, player } = useEdit(props.surface);
  const [chosen, setChosen] = useState(0);
  const [typing, setTyping] = useState<string | null>(null);
  const ending = useEnding(props, data && { changed: data.changed, savable: data.savable, question: data.save_question,
                                            unsaved: data.unsaved });
  const clip = data?.clips[chosen];
  const playClip = () => { if (clip && data?.playable) void edit("listen", { position: clip.position }, clip.name); };
  const playAll = () => { if (data?.playable) void edit("listen", { position: null }, "the sample"); };
  const startEdit = () => {
    if (!clip || !data) return;
    if (data.locked) setError(data.locked);
    else setTyping(clip.edit_start);
  };
  const keep = () => {
    if (!clip || typing === null) return;
    void edit("set_text", { position: clip.position, text: typing }).then((ok) => { if (ok) setTyping(null); });
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (ending.open) return;
      if (typing !== null) {
        if (event.key === "s" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); keep(); }
        return;
      }
      const key = event.key;
      if (key === "ArrowDown" || key === "ArrowUp") {
        event.preventDefault();
        setChosen(Math.max(0, Math.min((data?.clips.length ?? 1) - 1, chosen + (key === "ArrowDown" ? 1 : -1))));
      } else if (key === "p") playClip();
      else if (key === "a") playAll();
      else if (key === " ") { event.preventDefault(); player.stop(); }
      else if (key === ">") player.toggleSpeed();
      else if (key === "e" || key === "Enter") { event.preventDefault(); startEdit(); }
      else if (key === "x" && clip) void edit("leave_out", { position: clip.position });
      else if (key === "s" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); ending.save(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <Frame title={props.title} help={typing !== null ? data?.edit_help ?? "" : touch() ? "" : data?.keys ?? ""} error={error} wide
           onCancel={typing !== null ? () => { setTyping(null); setError(null); } : ending.cancel}>
      {view.isError && <Problem error={view.error} />}
      <ul className="editor-clips">
        {data?.clips.map((item, index) => (
          <li key={item.position} className={index === chosen ? "chosen" : undefined} onClick={() => setChosen(index)}>
            <strong>{item.name}</strong>
            {item.source && <span className={item.changed ? "tone-warn" : "quiet"}> ({item.source})</span>}
            {!item.source && item.changed && <span className="tone-warn"> (changed)</span>}
            {typing !== null && index === chosen
              ? <textarea className="text" autoFocus rows={4} value={typing} aria-label={item.edit_title}
                          onChange={(event) => setTyping(event.target.value)} />
              : <span className={`clip-text${item.left_out ? " quiet" : ""}`}>{item.left_out ? "left out of the sample" : item.text}</span>}
            {item.heard && !item.left_out && <span className="clip-text quiet">the recognizer heard: {item.heard}</span>}
          </li>
        ))}
      </ul>
      {data?.note && <p className="quiet">{data.note}</p>}
      <div className="buttons">
        {typing !== null ? (
          <>
            <button type="button" onClick={keep}>Keep</button>
            <button type="button" onClick={() => { setTyping(null); setError(null); }}>Cancel</button>
          </>
        ) : (
          <>
            {data?.playable && <button type="button" onClick={playClip}>Play clip</button>}
            {data?.playable && <button type="button" onClick={playAll}>Play sample</button>}
            <button type="button" onClick={startEdit}>Edit</button>
            {data?.playable && clip && <button type="button" onClick={() => void edit("leave_out", { position: clip.position })}>
              {clip.left_out ? "Put back" : "Leave out"}</button>}
            <span className="spacer" />
            <button type="button" onClick={ending.save}>Save</button>
            <button type="button" onClick={ending.cancel}>Cancel</button>
          </>
        )}
      </div>
      {ending.dialogs}
    </Frame>
  );
}

function RevisionEditor(props: OpenProps) {
  const view = useQuery({ queryKey: ["revision", props.surface], queryFn: () => api.revisionView(props.surface) });
  const data: RevisionSnapshot | undefined = view.data;
  const [marked, setMarked] = useState<string[] | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);
  const kept = marked ?? data?.voices.map((voice) => voice.voice_id) ?? [];
  const current = data?.voices.find((voice) => voice.voice_id === chosen) ?? data?.voices[0];
  const toggle = (voiceId: string) =>
    setMarked(kept.includes(voiceId) ? kept.filter((item) => item !== voiceId) : [...kept, voiceId]);
  return (
    <Frame title={props.title} help={data?.help ?? ""} error={null} wide onCancel={props.onClose}>
      {view.isError && <Problem error={view.error} />}
      <div className="revision-main">
        <ul>
          {data?.voices.map((voice) => (
            <li key={voice.voice_id} className={voice.voice_id === current?.voice_id ? "chosen" : undefined}>
              <label>
                <input type="checkbox" checked={kept.includes(voice.voice_id)} onChange={() => toggle(voice.voice_id)} />{" "}
                <button type="button" className="link" onClick={() => setChosen(voice.voice_id)}>{voice.name}</button>
              </label>
            </li>
          ))}
        </ul>
        {current && (
          <div className="revised">
            <h3>Now</h3>
            <p>{current.now}</p>
            <h3>Revised</h3>
            <p><Pieces pieces={current.revised} /></p>
          </div>
        )}
      </div>
      <div className="buttons">
        <button type="button" onClick={() => props.onAnswer(kept)} disabled={kept.length === 0}>Save marked</button>
        <button type="button" onClick={props.onClose}>Discard</button>
      </div>
    </Frame>
  );
}
