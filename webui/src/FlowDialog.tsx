// One question of a flow as a dialog: a choice, several, text, a yes, or who speaks. Every word is the server's.
import { withoutKeys } from "./keyless";
import { useEffect, useMemo, useRef, useState } from "react";
import type { FlowAnswer, SpeakerAnswer } from "./api";
import type {
  ChoiceAsk, ConfirmAsk, FlowAsk, MultiAsk, NewCharacterAsk, SpeakerAsk, SpeakerMenuRow, SpeakerWords, TextAsk,
} from "./api.gen";

interface DialogProps {
  ask: FlowAsk;
  colour?: ((roleId: string) => string | undefined) | undefined;
  onAnswer: (answer: FlowAnswer) => void;
  onCancel: () => void;
}

/** Every typed word matches, any case (``tui_support.matches``). */
export function matches(text: string, typed: string): boolean {
  const words = typed.toLowerCase().split(/\s+/).filter(Boolean);
  const haystack = text.toLowerCase();
  return words.every((word) => haystack.includes(word));
}

/** Whether a finger points here: a field focused by itself would bring up the keyboard over what it asks. */
export const touch = () => window.matchMedia("(pointer: coarse), (max-width: 820px)").matches;

/** A list this short is read, not searched. */
const SHORT_LIST = 7;

/** Up and Down between a list's buttons, where no filter box takes them. */
function moveFocus(event: React.KeyboardEvent<HTMLElement>): void {
  if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
  const buttons = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("button:not(:disabled)")];
  const at = buttons.findIndex((button) => button === document.activeElement);
  if (at < 0) return;
  event.preventDefault();
  buttons[Math.max(0, Math.min(buttons.length - 1, at + (event.key === "ArrowDown" ? 1 : -1)))]?.focus();
}

export function Frame({ title, help, error, wide, onCancel, children }: {
  title: string; help: string; error: string | null; wide?: boolean; onCancel: () => void; children: React.ReactNode;
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onCancel]);
  const said = touch() ? withoutKeys(help) : help;
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={title}
         onMouseDown={(event) => { if (event.target === event.currentTarget) onCancel(); }}>
      <div className={`dialog${wide ? " wide" : ""}`}>
        <h2>{title}</h2>
        {children}
        {error && <div className="dialog-error" role="alert">{error}</div>}
        {said && <div className="quiet dialog-help">{said}</div>}
      </div>
    </div>
  );
}

export function FlowDialog(props: DialogProps) {
  const { ask } = props;
  switch (ask.kind) {
    case "choice": return <ChoiceDialog {...props} ask={ask} />;
    case "multi": return <MultiDialog {...props} ask={ask} />;
    case "text": return <TextDialog {...props} ask={ask} />;
    case "confirm": return <ConfirmDialog {...props} ask={ask} />;
    case "speaker": return <SpeakerDialog {...props} ask={ask} />;
    case "new_character": return <NewCharacterDialog {...props} ask={ask} />;
    default: return null;
  }
}

function ChoiceDialog({ ask, onAnswer, onCancel }: DialogProps & { ask: ChoiceAsk }) {
  const [typed, setTyped] = useState(ask.filterable ? ask.filter : "");
  const shown = useMemo(() => ask.options.filter((option) => matches(option.label, typed)), [ask.options, typed]);
  const [highlight, setHighlight] = useState(0);
  const filtered = ask.filterable && (ask.options.length > SHORT_LIST || ask.filter !== "");
  const enabled = shown.filter((option) => !option.disabled);
  const chosen = enabled[Math.min(highlight, enabled.length - 1)];
  return (
    <Frame title={ask.title} help={ask.help} error={ask.error} onCancel={onCancel}>
      {filtered && (
        <input className="filter" autoFocus={!touch()} placeholder="Type to narrow the list" value={typed}
               onChange={(event) => { setTyped(event.target.value); setHighlight(0); }}
               onKeyDown={(event) => {
                 if (event.key === "ArrowDown") { event.preventDefault(); setHighlight((row) => Math.min(row + 1, enabled.length - 1)); }
                 if (event.key === "ArrowUp") { event.preventDefault(); setHighlight((row) => Math.max(row - 1, 0)); }
                 if (event.key === "Enter" && chosen) { event.preventDefault(); onAnswer(chosen.id); }
               }} />
      )}
      <ul className="options" role="listbox" onKeyDown={moveFocus}>
        {shown.map((option, index) => (
          <li key={option.id}>
            <button type="button" className={filtered && option === chosen ? "option chosen" : "option"} disabled={option.disabled}
                    autoFocus={!filtered && index === 0} onClick={() => onAnswer(option.id)}>
              {option.label}{option.detail && <span className="quiet"> — {option.detail}</span>}
            </button>
          </li>
        ))}
      </ul>
      <div className="buttons"><button type="button" onClick={onCancel}>Cancel</button></div>
    </Frame>
  );
}

function MultiDialog({ ask, onAnswer, onCancel }: DialogProps & { ask: MultiAsk }) {
  const [marked, setMarked] = useState<string[]>(ask.selected);
  const [typed, setTyped] = useState("");
  const shown = ask.options.filter((option) => matches(option.label, typed));
  const toggle = (id: string) => {
    if (ask.none.includes(id)) {
      setMarked([id]);
      return;
    }
    setMarked((current) => current.includes(id) ? current.filter((other) => other !== id)
      : [...current.filter((other) => !ask.none.includes(other)), id]);
  };
  const tooFew = ask.minimum !== null && marked.length < ask.minimum && !marked.some((id) => ask.none.includes(id));
  return (
    <Frame title={ask.title} help={ask.help} error={ask.error} onCancel={onCancel}>
      {ask.options.length > SHORT_LIST && (
        <input className="filter" autoFocus={!touch()} placeholder="Type to narrow the list" value={typed}
               onChange={(event) => setTyped(event.target.value)} />
      )}
      <ul className="options">
        {shown.map((option) => (
          <li key={option.id}>
            <label className={`option${option.disabled ? " disabled" : ""}`}>
              <input type="checkbox" disabled={option.disabled} checked={marked.includes(option.id)}
                     onChange={() => toggle(option.id)} />
              {option.label}{option.detail && <span className="quiet"> — {option.detail}</span>}
            </label>
          </li>
        ))}
      </ul>
      {tooFew && ask.too_few && <div className="quiet">{ask.too_few}</div>}
      <div className="buttons">
        <button type="button" onClick={onCancel}>Cancel</button>
        <button type="button" className="primary" disabled={tooFew} onClick={() => onAnswer(marked)}>Done</button>
      </div>
    </Frame>
  );
}

function TextDialog({ ask, onAnswer, onCancel }: DialogProps & { ask: TextAsk }) {
  const [text, setText] = useState(ask.initial);
  const length = text.trim().length;
  const over = ask.limit !== null && length > ask.limit;
  const send = () => { if (!over) onAnswer(text); };
  const field = useRef<HTMLTextAreaElement & HTMLInputElement>(null);
  useEffect(() => field.current?.select(), []);
  return (
    <Frame title={ask.title} help={ask.help} error={ask.error} wide onCancel={onCancel}>
      {ask.single_line ? (
        <input ref={field} className="text" autoFocus value={text} onChange={(event) => setText(event.target.value)}
               onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); send(); } }} />
      ) : (
        <textarea ref={field} className="text" autoFocus rows={5} value={text}
                  onChange={(event) => setText(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); send(); }
                  }} />
      )}
      <div className="buttons">
        {ask.limit !== null && <span className={over ? "count over" : "count quiet"}>{length}/{ask.limit}</span>}
        <button type="button" onClick={onCancel}>Cancel</button>
        <button type="button" className="primary" disabled={over} onClick={send}>{ask.send}</button>
      </div>
    </Frame>
  );
}

function ConfirmDialog({ ask, onAnswer, onCancel }: DialogProps & { ask: ConfirmAsk }) {
  return (
    <Frame title={ask.title} help={ask.help} error={ask.error} onCancel={onCancel}>
      <p className="message">{ask.message}</p>
      <div className="buttons">
        <button type="button" onClick={onCancel} autoFocus={ask.danger}>{ask.no}</button>
        <button type="button" className={ask.danger ? "danger" : "primary"} autoFocus={!ask.danger}
                onClick={() => onAnswer(true)}>{ask.yes}</button>
      </div>
    </Frame>
  );
}

/** What the speaker dialog draws: a flow's speaker question, or a job's (``flows.speaker_shape``). */
export type SpeakerShape = Pick<SpeakerAsk, "title" | "help" | "error" | "view" | "note" | "menu" | "words"
  | "together" | "colours">;

function NewCharacterFields({ words, onDone, onBack }: {
  words: SpeakerWords; onDone: (name: string, description: string) => void; onBack: () => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  return (
    <div className="new-character">
      <h3>{words.new_title}</h3>
      <div className="quiet">{words.new_note}</div>
      <input placeholder={words.name} value={name} onChange={(event) => setName(event.target.value)} autoFocus />
      <textarea placeholder={words.description} rows={3} value={description}
                onChange={(event) => setDescription(event.target.value)} />
      <div className="buttons">
        <button type="button" onClick={onBack}>Back</button>
        <button type="button" className="primary" disabled={!name.trim() || !description.trim()}
                onClick={() => onDone(name.trim(), description.trim())}>
          Done
        </button>
      </div>
    </div>
  );
}

function NewCharacterDialog({ ask, onAnswer, onCancel }: DialogProps & { ask: NewCharacterAsk }) {
  return (
    <Frame title={ask.title || ask.words.new_title} help={ask.help} error={ask.error} onCancel={onCancel}>
      <NewCharacterFields words={ask.words} onBack={onCancel}
                          onDone={(name, description) => onAnswer({ action: "new", name, description })} />
    </Frame>
  );
}

function SpeakerDialog(props: DialogProps & { ask: SpeakerAsk }) {
  return <SpeakerPanel shape={props.ask} colour={props.colour} onAnswer={props.onAnswer} onCancel={props.onCancel} />;
}

/** Who speaks a passage (the terminal's speaker screen): voices, groups, said together, a new character, and the
 * screen's other actions (skip, stop, back) when the question offers them. */
export function SpeakerPanel({ shape: ask, colour: given, onAnswer, onCancel }: {
  shape: SpeakerShape;
  colour?: ((roleId: string) => string | undefined) | undefined;
  onAnswer: (answer: SpeakerAnswer) => void;
  onCancel: () => void;
}) {
  const { view, words } = ask;
  const colour = given ?? ((roleId: string) => ask.colours[roleId]);
  const [typed, setTyped] = useState("");
  const [mode, setMode] = useState<"menu" | "together" | "new">("menu");
  const [marked, setMarked] = useState<string[]>([]);
  const send = (value: SpeakerAnswer) => onAnswer(value);
  const typing = typed.trim() !== "";
  // While typing, as on the terminal: only voices and groups whose names fit, without headings or other choices.
  const rows = ask.menu.filter((row) => !typing || ((row.kind === "role" || row.kind === "group")
                                                     && matches(row.label, typed)));
  const name_of = (roleId: string) => view.names[roleId] ?? view.labels[roleId] ?? roleId;
  const voiceName = (roleId: string, label: string) => {
    const short = name_of(roleId);
    const rest = label.startsWith(short) ? label.slice(short.length).replace(/^[ —]+/, "") : "";
    return <><strong style={{ color: colour?.(roleId) }}>{short}</strong>{rest && <span className="quiet"> — {rest}</span>}</>;
  };
  const choose = (row: SpeakerMenuRow) => {
    if (row.kind === "role" && row.role_id) send({ action: "assign", roles: [row.role_id] });
    else if (row.kind === "group") send({ action: "assign", roles: row.roles });
    else if (row.action === "together") setMode("together");
    else if (row.action === "new") setMode("new");
    else if (row.action === "more" || row.action === "unresolved" || row.action === "skip" || row.action === "stop")
      send({ action: row.action });
    else if (row.action === "previous") send({ action: "back" });
  };
  const roles = new Map(view.roles.map((role) => [role.role_id, role]));
  const dialogue = ask.together.flatMap((roleId) => roles.get(roleId) ?? []);
  return (
    <Frame title={ask.title} help={ask.help} error={ask.error ?? view.error} wide onCancel={onCancel}>
      <div className="speaker-body">
        <div className="speaker-context">
          {view.paragraphs.map((paragraph, index) => (
            <p key={paragraph.block_id} className={index === view.target ? "target-paragraph" : undefined}>
              {paragraph.runs.map((run, position) => (
                <span key={position} className={run.target ? "target-run" : undefined}
                      style={{ color: run.speakers[0] ? colour?.(run.speakers[0]) : undefined }}>
                  {run.text}
                </span>
              ))}
            </p>
          ))}
        </div>
        <div className="speaker-side">
          {ask.note && <div className="quiet">{ask.note}</div>}
          {mode === "menu" && (
            <>
              <input className="filter" autoFocus={!touch()} placeholder="Type to filter voices" value={typed}
                     onChange={(event) => setTyped(event.target.value)} />
              <ul className="options scroll">
                {rows.map((row, index) => row.kind === "heading" ? <li key={index}><h3>{row.text}</h3></li> : (
                  <li key={index}>
                    <button type="button" className="option" onClick={() => choose(row)}>
                      {row.kind === "role" && row.role_id && <>{row.number !== null && `${row.number}. `}
                        {voiceName(row.role_id, row.label)}</>}
                      {row.kind === "group" && row.roles.map((roleId, position) => (
                        <span key={roleId}>{position > 0 && " & "}{voiceName(roleId, name_of(roleId))}</span>))}
                      {row.kind === "action" && row.label}
                      {row.best && <span className="quiet">  best guess</span>}
                      {row.note && <div className="quiet">{row.note}</div>}
                      {row.detail && <div className="quiet">{row.detail}</div>}
                    </button>
                  </li>
                ))}
              </ul>
            </>
          )}
          {mode === "together" && (
            <>
              <h3>{words.together_title}</h3>
              <ul className="options scroll">
                {dialogue.map((role) => (
                  <li key={role.role_id}>
                    <label className="option">
                      <input type="checkbox" checked={marked.includes(role.role_id)}
                             onChange={() => setMarked((current) => current.includes(role.role_id)
                               ? current.filter((id) => id !== role.role_id) : [...current, role.role_id])} />
                      {voiceName(role.role_id, role.label)}
                    </label>
                  </li>
                ))}
              </ul>
              {marked.length < 2 && <div className="quiet">{words.too_few}</div>}
              <div className="buttons">
                <button type="button" onClick={() => setMode("menu")}>Back</button>
                <button type="button" className="primary" disabled={marked.length < 2}
                        onClick={() => send({ action: "assign", roles: marked })}>Done</button>
              </div>
            </>
          )}
          {mode === "new" && (
            <NewCharacterFields words={words} onBack={() => setMode("menu")}
                                onDone={(name, description) => send({ action: "new", name, description })} />
          )}
        </div>
      </div>
      <div className="buttons"><button type="button" onClick={onCancel}>Cancel</button></div>
    </Frame>
  );
}
