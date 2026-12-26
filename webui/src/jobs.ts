// What a job's state means to the pages that show one.
import type { JobSummary } from "./api.gen";

const ENDED: readonly JobSummary["state"][] = ["finished", "failed", "stopped", "needs you"];

/** Whether its command still runs (or waits). */
export const isOpen = (job: Pick<JobSummary, "state">) => !ENDED.includes(job.state);

export function stateClass(state: JobSummary["state"]): string {
  return state === "failed" ? "fail" : state === "needs you" || state === "stopping" ? "warn" : "";
}

export const words = (error: unknown, otherwise: string) => (error instanceof Error ? error.message : otherwise);
