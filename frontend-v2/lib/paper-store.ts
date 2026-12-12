// The selected paper for one tab, as a small store with no React in it, so its races are
// unit-tested. `PaperProvider` (context/paper-context.tsx) subscribes to it.
//
// Rules:
// - one load at a time wins: every load takes a generation token, and a load or re-check
//   that finishes after a newer load started is discarded;
// - a re-check (on focus, after a pipeline run) never runs while a load is pending, so it
//   can't cancel a run the user just picked;
// - artifact requests are pinned to the selected run; one that finishes, or fails, after
//   the selection changed raises StaleRunError instead of showing another paper's data.

import { ApiError, StaleRunError, apiUrl, type FetchOptions, type RunIdentity, type SavedPaper } from "./api";
import { chooseRun, findRun, hasNewerLiveRun, sameRun, type LivePointer, type RunLibrary, type UnavailableRun } from "./run-selection";

export type PaperStatus = "loading" | "empty" | "ready" | "error";

export interface PaperState {
  status: PaperStatus;
  /** Completed runs the server can serve, newest complete research first. */
  library: SavedPaper[];
  /** Attempts that can't be selected (running, failed, corrupt). */
  unavailable: UnavailableRun[];
  paper: SavedPaper | null;
  identity: RunIdentity | null;
  runId: string | null;
  markdown: string;
  summary: string;
  pipelineRunning: boolean;
  /** A run the live pipeline finished after this tab chose its paper (for the stale banner). */
  newerRun: SavedPaper | null;
  error: ApiError | null;
}

export const INITIAL_PAPER_STATE: PaperState = {
  status: "loading",
  library: [],
  unavailable: [],
  paper: null,
  identity: null,
  runId: null,
  markdown: "",
  summary: "",
  pipelineRunning: false,
  newerRun: null,
  error: null,
};

interface DemoResponse {
  paper: SavedPaper;
  markdown: string;
  summary: string;
}

export interface PaperStoreDeps {
  fetchJson: <T>(path: string, options?: FetchOptions) => Promise<T>;
  readSelected: () => RunIdentity | null;
  writeSelected: (identity: RunIdentity | null) => void;
}

function toApiError(error: unknown): ApiError {
  if (error instanceof ApiError) return error;
  return new ApiError(error instanceof Error ? error.message : "Could not load the paper.", 0);
}

export class PaperStore {
  private state: PaperState = INITIAL_PAPER_STATE;
  private readonly listeners = new Set<() => void>();
  private generation = 0;
  private pending = 0;
  /** The last load failed: the next re-check retries it. */
  private failed = false;
  /** What the last load asked for, so Retry retries the user's pick, not the previous paper. */
  private lastRequested: RunIdentity | null = null;
  /** The selectable live run when this tab chose its paper; a different one later is "newer". */
  private liveAtSelection: string | null = null;

  constructor(private readonly deps: PaperStoreDeps) {}

  getState = (): PaperState => this.state;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private set(next: PaperState): void {
    this.state = next;
    for (const listener of this.listeners) listener();
  }

  private async readLibrary(): Promise<{ runs: SavedPaper[]; unavailable: UnavailableRun[]; live: LivePointer | null; running: boolean }> {
    const [library, live, running] = await Promise.all([
      this.deps.fetchJson<RunLibrary>("/api/runs"),
      this.deps
        .fetchJson<{ paper: LivePointer | null }>("/api/paper-identity")
        .then((body) => body.paper)
        .catch(() => null), // an inconsistent live pointer only means "no live preference"
      this.deps
        .fetchJson<{ running: boolean }>("/api/pipeline-status")
        .then((body) => body.running === true)
        .catch(() => false),
    ]);
    return { runs: library.runs || [], unavailable: library.unavailable || [], live, running };
  }

  /** Loads the library and the requested (or default) run. */
  load = async (requested: RunIdentity | null = null): Promise<void> => {
    const token = ++this.generation;
    this.pending++;
    this.lastRequested = requested;
    try {
      const { runs, unavailable, live, running } = await this.readLibrary();
      if (token !== this.generation) return;
      const liveSelectable = findRun(runs, live) ? (live?.run_id ?? null) : null;
      const choice = chooseRun(runs, { requested, stored: this.deps.readSelected(), live });
      if (!choice) {
        this.failed = false;
        this.liveAtSelection = liveSelectable;
        this.set({ ...INITIAL_PAPER_STATE, status: "empty", library: runs, unavailable, pipelineRunning: running });
        return;
      }
      const demo = await this.deps.fetchJson<DemoResponse>(`/api/runs/${encodeURIComponent(choice.run_id)}/demo`, {
        identity: choice,
      });
      if (token !== this.generation) return;
      const identity = { run_id: demo.paper.run_id, paper_sha256: demo.paper.paper_sha256 };
      this.failed = false;
      this.lastRequested = identity;
      this.liveAtSelection = liveSelectable;
      this.deps.writeSelected(identity);
      this.set({
        status: "ready",
        library: runs,
        unavailable,
        // The library row carries presentation_profiles; the demo row is the validated one.
        paper: { ...choice, ...demo.paper },
        identity,
        runId: identity.run_id,
        markdown: demo.markdown || "",
        summary: demo.summary || "",
        pipelineRunning: running,
        newerRun: null,
        error: null,
      });
    } catch (error) {
      if (token !== this.generation) return;
      this.failed = true;
      this.set({ ...this.state, status: "error", newerRun: null, error: toApiError(error) });
    } finally {
      this.pending--;
    }
  };

  /**
   * A light check on focus and after pipeline runs. It never switches the paper by itself:
   * it retries a failed load, reselects when the selected archive vanished, loads the
   * first run once one exists, and otherwise only offers a newer run.
   */
  recheck = async (): Promise<void> => {
    if (this.pending > 0) return;
    if (this.failed) return this.load(this.lastRequested);
    const token = this.generation;
    let library;
    try {
      library = await this.readLibrary();
    } catch {
      return; // best effort; the page keeps what it has
    }
    if (token !== this.generation || this.pending > 0) return;
    const { runs, unavailable, live, running } = library;
    const { status, identity } = this.state;
    if ((status === "ready" && !findRun(runs, identity)) || (status === "empty" && runs.length > 0)) {
      return this.load(null);
    }
    const newer =
      status === "ready" && hasNewerLiveRun(runs, identity, this.liveAtSelection, live) ? findRun(runs, live) : null;
    this.set({ ...this.state, library: runs, unavailable, pipelineRunning: running, newerRun: newer });
  };

  /** While a pipeline runs: a cheap status poll; the full re-check only once it has finished. */
  pollPipeline = async (): Promise<void> => {
    let running = true;
    try {
      running = (await this.deps.fetchJson<{ running: boolean }>("/api/pipeline-status")).running === true;
    } catch {
      return;
    }
    if (!running) await this.recheck();
  };

  select = (identity: RunIdentity): Promise<void> => this.load(identity);

  /** Retry: the user's last pick if it failed, else the current paper. */
  refresh = (): Promise<void> => this.load(this.lastRequested ?? this.state.identity);

  dismissNewer = (): void => {
    if (this.state.newerRun) this.liveAtSelection = this.state.newerRun.run_id;
    this.set({ ...this.state, newerRun: null });
  };

  setPipelineRunning = (running: boolean): void => {
    if (this.state.pipelineRunning !== running) this.set({ ...this.state, pipelineRunning: running });
  };

  /** JSON from an artifact route, pinned to the selected run. */
  fetchRun = async <T>(path: string, init: FetchOptions = {}): Promise<T> => {
    const identity = this.state.status === "ready" ? this.state.identity : null;
    if (!identity) throw new ApiError("No paper is selected.", 409);
    try {
      const result = await this.deps.fetchJson<T>(path, { ...init, identity });
      if (!sameRun(this.state.identity, identity)) throw new StaleRunError();
      return result;
    } catch (error) {
      if (!sameRun(this.state.identity, identity)) throw new StaleRunError();
      throw error;
    }
  };

  /**
   * Absolute URL pinned to the selected run (images, PDF pages), or null while no run is
   * ready: an unpinned artifact URL would show whatever paper the pipeline wrote last.
   */
  runUrl = (path: string): string | null => {
    const identity = this.state.status === "ready" ? this.state.identity : null;
    return identity ? apiUrl(path, identity) : null;
  };
}
