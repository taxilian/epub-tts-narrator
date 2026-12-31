// What a job's state means to the pages that show one.
import type { JobSummary } from "./api.gen";

const ENDED: readonly JobSummary["state"][] = ["finished", "failed", "stopped", "needs you"];

/** Whether its command still runs (or waits). */
export const isOpen = (job: Pick<JobSummary, "state">) => !ENDED.includes(job.state);

export function stateClass(state: JobSummary["state"]): string {
  return state === "failed" ? "fail" : state === "needs you" || state === "stopping" ? "warn" : "";
}

/** The question before a stop, where one is needed: cutting work off, or stopping what someone runs in a terminal. */
export function mayStop(job: Pick<JobSummary, "outside">, now: boolean): boolean {
  if (now) return window.confirm("Stop now? Work in progress is cut off; the next run goes on from what was saved.");
  return !job.outside || window.confirm("Stop the render running in a terminal? What is being made is finished and saved first.");
}

export const words = (error: unknown, otherwise: string) => (error instanceof Error ? error.message : otherwise);
