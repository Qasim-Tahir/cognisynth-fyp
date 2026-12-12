// The in-flight upload, held outside React so leaving the upload page does not lose it.
// A pipeline run takes 13-20 minutes; the request promise lives here, and the page only
// subscribes (`useSyncExternalStore`). When the request resolves with a saved run it
// selects that run in the paper store, whichever page is open.
//
// One upload at a time: `start` while one is running is refused. How a request that did
// not return a run is read (GET /api/pipeline-status settles what the server is doing):
// - 429, server running something: not a failure of this upload; phase `busy`, and the
//   page follows the run in progress;
// - 429, server idle: it is busy with something else (chat activation), so `failed`
//   with "try again in a moment" and the page shows the form;
// - dropped connection (status 0), server running or not answering: phase `lost`. The run
//   probably continues, so the page follows the stream and only the stream says "done";
// - dropped connection, server idle: `failed` (the page may still find the stream says done);
// - anything else: `failed` with the server's {error, stage, detail}.

import { ApiError, apiFetch, errorFromBody, type RunIdentity } from "./api";
import { fetchPipelineRunning } from "./upload-status";

export type UploadPhase = "idle" | "uploading" | "done" | "failed" | "busy" | "lost";

export const BUSY_MESSAGE = "The server is busy; try again in a moment.";

/** What the pipeline route answers on failure: `{error, stage, detail}`. */
export interface UploadFailure {
  message: string;
  /** Pipeline stage id (`enrich`, `graph`, `summarize`), when the failure came from one. */
  stage: string | null;
  detail: string;
  /** HTTP status, or 0 when the server could not be reached. */
  status: number;
}

export interface UploadState {
  phase: UploadPhase;
  fileName: string | null;
  /** Browser clock, ms, when the request started. */
  startedAt: number | null;
  error: UploadFailure | null;
  /** The saved run the finished upload produced (null when the server sent no `paper`). */
  result: RunIdentity | null;
  /** Done, but the paper store did not end up showing `result` (the select failed). */
  selectFailed: boolean;
}

export const IDLE_UPLOAD_STATE: UploadState = {
  phase: "idle",
  fileName: null,
  startedAt: null,
  error: null,
  result: null,
  selectFailed: false,
};

/** What the controller needs from the paper store; the page passes it into `start`. */
export interface UploadDeps {
  select: (identity: RunIdentity) => Promise<void>;
  setPipelineRunning: (running: boolean) => void;
  /** The store's `runUrl`: it reads the store live, so it works after the page is gone. */
  runUrl?: (path: string) => string | null;
  /** Asks GET /api/pipeline-status: true, false, or null when it could not be asked. */
  probe?: () => Promise<boolean | null>;
}

/** `refused`: another upload was already running and nothing changed. */
export type StartOutcome = "refused" | UploadPhase;

/**
 * True when the store shows `identity` as its ready paper. `runUrl` is null unless the
 * store is ready, and carries the selected run in its query, so it answers both at once.
 */
export function isOpened(identity: RunIdentity, runUrl?: (path: string) => string | null): boolean {
  if (!runUrl) return true;
  const url = runUrl("/");
  if (!url) return false;
  try {
    const params = new URL(url).searchParams;
    return params.get("runId") === identity.run_id && params.get("paperSha256") === identity.paper_sha256;
  } catch {
    return false;
  }
}

async function readBody(res: Response): Promise<unknown> {
  const raw = await res.text();
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function identityOf(body: unknown): RunIdentity | null {
  const paper = body && typeof body === "object" ? (body as { paper?: unknown }).paper : null;
  if (!paper || typeof paper !== "object") return null;
  const { run_id, paper_sha256 } = paper as Partial<RunIdentity>;
  return typeof run_id === "string" && typeof paper_sha256 === "string" ? { run_id, paper_sha256 } : null;
}

function failureOf(error: unknown): UploadFailure {
  if (error instanceof ApiError) {
    return { message: error.message, stage: error.stage ?? null, detail: error.detail ?? "", status: error.status };
  }
  return { message: error instanceof Error ? error.message : "The upload failed.", stage: null, detail: "", status: 0 };
}

async function askRunning(deps: UploadDeps): Promise<boolean | null> {
  try {
    return await (deps.probe ?? (() => fetchPipelineRunning()))();
  } catch {
    return null;
  }
}

export class UploadController {
  private state: UploadState = IDLE_UPLOAD_STATE;
  private readonly listeners = new Set<() => void>();

  getState = (): UploadState => this.state;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private set(next: UploadState): void {
    this.state = next;
    for (const listener of this.listeners) listener();
  }

  /** Uploads `file`. Resolves when the request ends, whichever page is open by then. */
  start = async (file: File, deps: UploadDeps): Promise<StartOutcome> => {
    if (this.state.phase === "uploading") return "refused";
    this.set({ ...IDLE_UPLOAD_STATE, phase: "uploading", fileName: file.name, startedAt: Date.now() });
    deps.setPipelineRunning(true);
    try {
      const form = new FormData();
      form.append("pdf", file);
      const res = await apiFetch("/api/process-pdf", { method: "POST", body: form });
      const body = await readBody(res);
      if (!res.ok) throw errorFromBody(res.status, body);
      const identity = identityOf(body);
      deps.setPipelineRunning(false);
      // Select before reporting `done`, so a page that navigates on `done` finds the new
      // paper. The v1 pipeline sends no `paper`: there is nothing to select, and the page
      // tells the user to pick it from the switcher.
      let selectFailed = false;
      if (identity) {
        await deps.select(identity);
        selectFailed = !isOpened(identity, deps.runUrl);
      }
      this.set({ ...this.state, phase: "done", result: identity, selectFailed });
      return "done";
    } catch (error) {
      const failure = failureOf(error);
      if (failure.status === 429 || failure.status === 0) {
        const running = await askRunning(deps);
        if (failure.status === 429) {
          if (running === false) {
            deps.setPipelineRunning(false);
            this.set({ ...this.state, phase: "failed", error: { ...failure, message: BUSY_MESSAGE } });
            return "failed";
          }
          // Someone else's run holds the pipeline lock: keep the store's flag on.
          deps.setPipelineRunning(true);
          this.set({ ...this.state, phase: "busy", error: failure });
          return "busy";
        }
        if (running !== false) {
          deps.setPipelineRunning(true);
          this.set({ ...this.state, phase: "lost", error: failure });
          return "lost";
        }
      }
      deps.setPipelineRunning(false);
      this.set({ ...this.state, phase: "failed", error: failure });
      return "failed";
    }
  };

  /** Back to the form after `done`, `failed`, `busy` or `lost`. Does nothing while uploading. */
  reset = (): void => {
    if (this.state.phase === "uploading" || this.state.phase === "idle") return;
    this.set(IDLE_UPLOAD_STATE);
  };
}

/** The one controller of this tab (module scope, so it outlives any page). */
export const uploadController = new UploadController();
