// Every action of the page runs here: a flow is started on the server, its questions are drawn as dialogs and
// answered, and its end is said (web/flows.py; the words are all the server's).
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ApiError, api, type FlowAnswer, type FlowTarget } from "./api";
import type { FlowAsk, FlowResponse, FlowResult, FlowRow, Version } from "./api.gen";
import { FlowDialog } from "./FlowDialog";
import { onFlowEvent } from "./events";
import { useNotify } from "./notices";
import { tracksOf, usePlayer } from "./player";
import { Takes } from "./Takes";

interface Running {
  flowId: string;
  ask: FlowAsk | null;
  busy: string | null;
}

export interface FlowRunner {
  start: (flow: string, target: FlowTarget) => void;
  running: boolean;
  element: ReactNode;
}

/** What an editor a flow opens (`Open(what)`) is drawn with: its sub-surface, and how it answers the flow. */
export interface OpenProps {
  surface: string;
  title: string;
  /** The editor's result (the flow goes on with it); null leaves it unchanged. */
  onAnswer: (value: FlowAnswer) => void;
  onClose: () => void;
}

export type Openers = Readonly<Record<string, (props: OpenProps) => ReactNode>>;

export interface RunnerOptions {
  /** The editors this page's flows open, by `what` (a passage's takes are always known). */
  opens?: Openers;
  /** The colour of a speaker's words in a speaker question. */
  colour?: ((roleId: string) => string | undefined) | undefined;
  /** Called with every ending (after its notice is said). */
  onResult?: (flow: string, result: FlowResult) => void;
}

/** Whether a dialog is open: page-wide keys leave it alone. */
export function modalOpen(): boolean {
  return document.querySelector(".modal") !== null;
}

/** The key as the terminal names it ("e", "I", "f2", "ctrl+s"), to match a flow's keys. */
export function keyName(event: KeyboardEvent): string {
  if (event.ctrlKey || event.metaKey) return `ctrl+${event.key.toLowerCase()}`;
  if (event.key.length !== 1) return event.key.toLowerCase();
  // Some keyboards (and automation) report Shift with the lower-case letter.
  return event.shiftKey ? event.key.toUpperCase() : event.key;
}

export function flowForKey(flows: readonly FlowRow[], event: KeyboardEvent): FlowRow | undefined {
  const name = keyName(event);
  return flows.find((flow) => flow.available && flow.keys.split(",").includes(name));
}

export function useFlowRunner(surface: string, version: Version | null, options: RunnerOptions = {}): FlowRunner {
  const [running, setRunning] = useState<Running | null>(null);
  const current = useRef<{ flow: string; flowId: string } | null>(null);
  const client = useQueryClient();
  const notify = useNotify();
  const player = usePlayer();
  const { onResult, colour, opens } = options;

  const refresh = useCallback(() => {
    void client.invalidateQueries({ predicate: (query) => query.queryKey.includes(surface) });
  }, [client, surface]);

  const failed = useCallback((error: unknown) => {
    setRunning(null);
    current.current = null;
    if (error instanceof ApiError && error.status === 409) refresh();
    notify(error instanceof Error ? error.message : "Something went wrong", "error");
  }, [notify, refresh]);

  const handleRef = useRef<(response: FlowResponse) => void>(() => undefined);
  const listening = useRef<string | null>(null);   // the flow whose audio plays now: the next action ends it
  const targetRef = useRef<FlowTarget>(null);
  const startedRef = useRef(false);
  const startRef = useRef<(flow: string, target: FlowTarget) => void>(() => undefined);
  const [detail, setDetail] = useState<{ title: string; text: string } | null>(null);

  const answer = useCallback((flowId: string, askId: string, value: FlowAnswer) => {
    api.answerFlow(flowId, askId, value).then((response) => handleRef.current(response), failed);
  }, [failed]);

  const handle = useCallback((response: FlowResponse) => {
    const flowId = response.flow_id;
    current.current = { flow: current.current?.flow ?? "", flowId };
    const ask = response.ask;
    if (ask && ask.kind === "play") {
      setRunning({ flowId, ask: null, busy: null });
      if (!ask.audio.length) {
        notify("This audio is outside the library, so it cannot play here", "warning");
        answer(flowId, ask.ask_id, "stopped");
        return;
      }
      listening.current = flowId;
      player.play(tracksOf(ask.audio, ask.title), (how) => {
        if (listening.current !== flowId) return;
        listening.current = null;
        answer(flowId, ask.ask_id, how);
      });
      return;
    }
    if (ask) {
      setRunning({ flowId, ask, busy: null });
      return;
    }
    if (response.waiting !== null) {
      setRunning({ flowId, ask: null, busy: response.busy ?? "Working…" });
      return;
    }
    const result = response.result;
    setRunning(null);
    const name = current.current?.flow ?? "";
    current.current = null;
    if (!result) return;
    if (result.kind === "run" || result.kind === "done") refresh();
    if (result.notice) notify(result.notice, result.kind === "error" || !result.ok && result.kind === "run" ? "error"
      : result.kind === "refused" ? "warning" : "info");
    if (result.detail !== null) setDetail({ title: result.detail_title, text: result.detail });
    onResult?.(name, result);
    // A flow that leads to another (notes: check again after a change) starts it on the same target.
    if (result.then) startRef.current(result.then, targetRef.current);
  }, [answer, notify, onResult, player, refresh]);
  handleRef.current = handle;

  // A step that finishes on a lane (or a takes view's choice) arrives as an event.
  const flowId = running?.flowId;
  useEffect(() => {
    if (!flowId) return undefined;
    return onFlowEvent(flowId, (event) => handleRef.current({ ...event, waiting: null, busy: null }));
  }, [flowId]);

  const start = useCallback((flow: string, target: FlowTarget) => {
    if (listening.current !== null && current.current?.flowId === listening.current) {
      // Someone who has heard enough goes straight on to the next action; the sound itself plays on.
      api.cancelFlow(listening.current).catch(() => undefined);
      listening.current = null;
      current.current = null;
      setRunning(null);
    }
    if (current.current) return;
    current.current = { flow, flowId: "" };
    targetRef.current = target;
    // A follow-up flow starts after the change it follows, so the surface's new version is not known yet.
    api.startFlow(surface, flow, target, startedRef.current ? null : version)
      .then((response) => handleRef.current(response), failed);
  }, [surface, version, failed]);
  startRef.current = (flow, target) => {
    startedRef.current = true;
    try { start(flow, target); } finally { startedRef.current = false; }
  };

  const cancel = useCallback(() => {
    const flow = running?.flowId;
    setRunning(null);
    current.current = null;
    if (flow) api.cancelFlow(flow).catch(() => undefined);
  }, [running]);

  let element: ReactNode = null;
  const ask = running?.ask;
  if (ask && ask.kind === "open") {
    const opener = opens?.[ask.what];
    const close = () => answer(running.flowId, ask.ask_id, null);
    element = opener
      ? opener({ surface: ask.surface_id, title: ask.title, onAnswer: (value) => answer(running.flowId, ask.ask_id, value),
                 onClose: close })
      : <Takes surface={ask.surface_id} title={ask.title} onClose={close} />;
  } else if (ask && running) {
    // Each question starts with its own words; one asked again after a mistake keeps its ID, and what was typed.
    element = <FlowDialog key={ask.ask_id} ask={ask} colour={colour} onAnswer={(value) => answer(running.flowId, ask.ask_id, value)}
                          onCancel={cancel} />;
  } else if (running?.busy) {
    element = <div className="busy-note" role="status">{running.busy}</div>;
  }
  if (detail) {
    element = (
      <>
        {element}
        <div className="modal" role="dialog" aria-label={detail.title}>
          <div className="dialog wide">
            <h2>{detail.title}</h2>
            <pre className="detail">{detail.text}</pre>
            <div className="buttons"><button type="button" onClick={() => setDetail(null)} autoFocus>Close</button></div>
          </div>
        </div>
      </>
    );
  }
  return { start, running: running !== null, element };
}

/** A row of buttons for the actions offered here (a chapter's, the book's). */
export function FlowButtons({ flows, onStart, only }: { flows: readonly FlowRow[]; onStart: (flow: string) => void;
                                                     only?: readonly string[] }) {
  const shown = (only ? flows.filter((flow) => only.includes(flow.id)) : flows).filter((flow) => flow.menu);
  return (
    <span className="flow-buttons">
      {shown.map((flow) => (
        <button key={flow.id} type="button" className="small" disabled={!flow.available} title={flow.help}
                onClick={() => onStart(flow.id)}>
          {flow.label}{flow.keys && <kbd>{flow.keys.split(",")[0]}</kbd>}
        </button>
      ))}
    </span>
  );
}
