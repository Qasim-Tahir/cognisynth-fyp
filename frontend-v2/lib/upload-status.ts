// Read-only questions the upload page asks the server before it shows the form.
// GET requests only: nothing here can start a pipeline run.

import { fetchJson, type RunIdentity } from "./api";

type Get = <T>(path: string) => Promise<T>;

const defaultGet: Get = (path) => fetchJson(path);

/**
 * True when server.js has a pipeline run in progress (started here or in another tab),
 * false when it says there is none, and null when it could not be asked. Callers must not
 * read null as "not running": a dropped connection says nothing about the run.
 */
export async function fetchPipelineRunning(get: Get = defaultGet): Promise<boolean | null> {
  try {
    const body = await get<{ running?: unknown }>("/api/pipeline-status");
    return typeof body?.running === "boolean" ? body.running : null;
  } catch {
    return null;
  }
}

/** The run the live pipeline wrote last, if it finished and its identity is consistent. */
export async function fetchLiveIdentity(get: Get = defaultGet): Promise<RunIdentity | null> {
  try {
    const body = await get<{ paper?: { run_id?: string; paper_sha256?: string; status?: string } | null }>(
      "/api/paper-identity",
    );
    const paper = body.paper;
    if (!paper?.run_id || !paper.paper_sha256) return null;
    if (paper.status !== "complete") return null;
    return { run_id: paper.run_id, paper_sha256: paper.paper_sha256 };
  } catch {
    return null;
  }
}
