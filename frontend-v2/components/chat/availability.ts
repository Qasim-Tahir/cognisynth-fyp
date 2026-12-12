// Whether the selected paper can be asked questions right now, and why not. Pure. The
// server answers chat for one saved run at a time (the one activated last, reported by
// GET /api/chat-status); everything else needs an explicit activation first.

import type { RunIdentity } from "@/lib/api";
import { sameRun } from "@/lib/run-selection";

/** GET /api/chat-status. */
export interface ChatStatus {
  paper: RunIdentity | null;
  busy: boolean;
}

export type StatusRead = { phase: "loading" } | { phase: "ready"; status: ChatStatus } | { phase: "error"; error: unknown };

export type Availability =
  | { kind: "none" }
  | { kind: "checking" }
  | { kind: "active" }
  /** A pipeline run holds the graph. */
  | { kind: "blocked"; reason: string }
  /** The server is switching papers right now. */
  | { kind: "busy"; reason: string }
  /** The status route didn't answer. */
  | { kind: "unknown"; error: unknown }
  | { kind: "inactive"; canActivate: boolean; blockReason: string | null; other: RunIdentity | null };

export const NO_VECTORS = "Saved vectors missing for this paper, so chat can't be activated.";
export const PIPELINE_BLOCK = "A paper is being processed. Chat is unavailable until it finishes.";
export const BUSY_BLOCK = "The server is switching papers. Chat is back in a moment.";

export function availability(input: {
  identity: RunIdentity | null;
  /** `paper.capabilities.retrieval`; undefined = unknown, treated as possible. */
  retrieval: boolean | undefined;
  pipelineRunning: boolean;
  read: StatusRead;
}): Availability {
  const { identity, retrieval, pipelineRunning, read } = input;
  if (!identity) return { kind: "none" };
  if (pipelineRunning) return { kind: "blocked", reason: PIPELINE_BLOCK };
  if (read.phase === "loading") return { kind: "checking" };
  if (read.phase === "error") return { kind: "unknown", error: read.error };
  if (read.status.busy) return { kind: "busy", reason: BUSY_BLOCK };
  if (sameRun(read.status.paper, identity)) return { kind: "active" };
  return {
    kind: "inactive",
    canActivate: retrieval !== false,
    blockReason: retrieval === false ? NO_VECTORS : null,
    other: read.status.paper,
  };
}

/** Why the composer is disabled, or null when it accepts a question. */
export function composerBlock(state: Availability, waiting: boolean): string | null {
  if (waiting) return "Waiting for the answer…";
  switch (state.kind) {
    case "active":
      return null;
    case "none":
      return "No paper is selected.";
    case "checking":
      return "Checking whether chat is active for this paper…";
    case "blocked":
    case "busy":
      return state.reason;
    case "unknown":
      return "Chat status could not be read, so questions are paused.";
    case "inactive":
      return state.canActivate ? "Activate chat for this paper to ask questions." : (state.blockReason ?? "Chat is not active.");
  }
}

/** Short label for the status chip beside the paper title. */
export function availabilityLabel(state: Availability): string {
  switch (state.kind) {
    case "active":
      return "Chat active";
    case "checking":
      return "Checking…";
    case "blocked":
      return "Processing";
    case "busy":
      return "Switching papers";
    case "unknown":
      return "Status unknown";
    case "inactive":
      return "Not active";
    case "none":
      return "No paper";
  }
}
