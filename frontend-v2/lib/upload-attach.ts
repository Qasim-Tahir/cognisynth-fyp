// Logic for following a run this tab is not uploading: another tab's, a 429's, or one
// whose upload request dropped. Two sources talk about it: the live stream (the only one
// that can say the run finished) and a poll of GET /api/pipeline-status (which can only
// say whether the server is still running something).

import type { PipelineRun } from "@/hooks/use-pipeline-progress";

/** The poll's current belief, and how many questions in a row went unanswered. */
export interface PollState {
  running: boolean;
  misses: number;
}

export const INITIAL_POLL: PollState = { running: true, misses: 0 };

/** After this many unanswered polls in a row the page says it cannot reach the server. */
export const UNREACHABLE_AFTER = 3;

/** Folds one poll answer in. `null` (could not ask) never changes what the server said last. */
export function applyPoll(state: PollState, answer: boolean | null): PollState {
  if (answer === null) return { ...state, misses: state.misses + 1 };
  return { running: answer, misses: 0 };
}

export function pollUnreachable(state: PollState): boolean {
  return state.misses >= UNREACHABLE_AFTER;
}

/**
 * - `done` / `failed`: the stream said so (only the stream can say `done`);
 * - `unknown`: the server stopped running the job but the stream never gave a final state;
 * - `following`: still running as far as anyone knows.
 */
export type AttachOutcome = "following" | "done" | "failed" | "unknown";

export function attachOutcome(runStatus: PipelineRun["status"] | undefined, serverRunning: boolean): AttachOutcome {
  if (runStatus === "done") return "done";
  if (runStatus === "failed") return "failed";
  return serverRunning ? "following" : "unknown";
}

/** Once the stream has reported an end, asking the server again tells nothing new. */
export function shouldPoll(attached: boolean, runStatus: PipelineRun["status"] | undefined, serverRunning: boolean): boolean {
  return attached && serverRunning && runStatus !== "done" && runStatus !== "failed";
}
