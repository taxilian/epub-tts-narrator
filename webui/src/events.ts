// The server's events (one EventSource for the page): a changed surface refetches what shows it; a flow's step
// that finished on a lane reaches the flow that waits for it.
import { useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { FlowEvent, SurfaceChanged } from "./api.gen";

type FlowListener = (event: FlowEvent) => void;
const flowListeners = new Map<string, FlowListener>();
const early = new Map<string, FlowEvent>();

/** Hear the next step of a flow; a step that arrived before anyone listened is given at once. */
export function onFlowEvent(flowId: string, listener: FlowListener): () => void {
  flowListeners.set(flowId, listener);
  const waiting = early.get(flowId);
  if (waiting) {
    early.delete(flowId);
    listener(waiting);
  }
  return () => {
    if (flowListeners.get(flowId) === listener) flowListeners.delete(flowId);
  };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function parse(data: string): unknown {
  try {
    return JSON.parse(data);
  } catch {
    return null;
  }
}

function isFlowEvent(value: unknown): value is FlowEvent {
  return isObject(value) && typeof value.flow_id === "string" && typeof value.surface_id === "string";
}

function isSurfaceChanged(value: unknown): value is SurfaceChanged {
  return isObject(value) && typeof value.surface_id === "string";
}

export function useServerEvents(): void {
  const client = useQueryClient();
  useEffect(() => {
    const source = new EventSource("/api/events");
    const flow = (message: MessageEvent<string>) => {
      const value = parse(message.data);
      if (!isFlowEvent(value)) return;
      const listener = flowListeners.get(value.flow_id);
      if (listener) listener(value);
      else {
        early.set(value.flow_id, value);
        if (early.size > 50) early.delete(early.keys().next().value ?? "");
      }
    };
    const changed = (message: MessageEvent<string>) => {
      const value = parse(message.data);
      if (!isSurfaceChanged(value)) return;
      void client.invalidateQueries({ predicate: (query) => query.queryKey.includes(value.surface_id) });
    };
    source.addEventListener("flow_ask", flow);
    source.addEventListener("flow_result", flow);
    source.addEventListener("surface_changed", changed);
    // A job's state, output or questions changed: its page and the job list read it again.
    source.addEventListener("job_changed", (message: MessageEvent<string>) => {
      const value = parse(message.data);
      if (!isObject(value) || typeof value.job_id !== "string") return;
      void client.invalidateQueries({ queryKey: ["job", value.job_id] });
      void client.invalidateQueries({ queryKey: ["jobs"] });
    });
    // A web render took up or accepted passages, or moved a chapter on: the books it renders show them. These come
    // twice a second, so an answer on its way is kept, or a slow connection would never see one arrive.
    source.addEventListener("live_changed", () => void client.invalidateQueries({ queryKey: ["live"] }, { cancelRefetch: false }));
    // After a gap the page fetches everything it shows again.
    source.addEventListener("resync", () => void client.invalidateQueries());
    return () => source.close();
  }, [client]);
}
