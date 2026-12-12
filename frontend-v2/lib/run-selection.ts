// Which saved run a tab shows when it opens. Pure, so the rules are unit-tested.

import type { RunIdentity, SavedPaper } from "./api";

/** One row of GET /api/runs `unavailable`: an attempt that can't be selected. */
export interface UnavailableRun {
  run_id: string;
  status: "running" | "failed" | "invalid" | string;
  original_filename?: string | null;
  started_at?: string | null;
  reason: string;
}

export interface RunLibrary {
  runs: SavedPaper[];
  unavailable: UnavailableRun[];
}

/** GET /api/runs `paper` of GET /api/paper-identity: the run the live pipeline wrote last. */
export interface LivePointer {
  run_id: string;
  paper_sha256: string;
  status: string;
}

export function sameRun(a: RunIdentity | null | undefined, b: RunIdentity | null | undefined): boolean {
  return !!a && !!b && a.run_id === b.run_id && a.paper_sha256 === b.paper_sha256;
}

export function findRun(runs: SavedPaper[], identity: RunIdentity | null | undefined): SavedPaper | null {
  return (identity && runs.find((r) => sameRun(r, identity))) || null;
}

/**
 * The run to open, in order of preference:
 * 1. an explicit request (a picker choice, or the run an upload just finished);
 * 2. what this tab (or, for a new tab, the browser) selected before;
 * 3. the run the live pipeline finished last;
 * 4. the newest run (GET /api/runs sorts complete research first, then newest).
 * Only runs in the library qualify, so a deleted or corrupt archive is never selected.
 */
export function chooseRun(
  runs: SavedPaper[],
  { requested, stored, live }: { requested?: RunIdentity | null; stored?: RunIdentity | null; live?: LivePointer | null },
): SavedPaper | null {
  return findRun(runs, requested) || findRun(runs, stored) || findRun(runs, live) || runs[0] || null;
}

/**
 * True when the live pipeline has produced a selectable run since this tab chose its
 * paper: the moment to offer "A new paper was processed".
 */
export function hasNewerLiveRun(
  runs: SavedPaper[],
  selected: RunIdentity | null,
  liveAtSelection: string | null,
  live: LivePointer | null,
): boolean {
  if (!live || live.run_id === liveAtSelection || sameRun(live, selected)) return false;
  return findRun(runs, live) !== null;
}
