import { describe, expect, it } from "vitest";

import { ApiError, StaleRunError, type FetchOptions, type RunIdentity, type SavedPaper } from "./api";
import { PaperStore } from "./paper-store";
import type { LivePointer } from "./run-selection";

const paper = (name: string): SavedPaper => ({
  run_id: `${name}-run`,
  paper_sha256: `${name}-sha`,
  status: "complete",
  title: `Paper ${name}`,
});
const A = paper("a");
const B = paper("b");
const C = paper("c");
const live = (p: SavedPaper, status = "complete"): LivePointer => ({ run_id: p.run_id, paper_sha256: p.paper_sha256, status });

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (error: unknown) => void;
}
function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** A fake server: a library, a live pointer, and optional hooks to hold or fail a request. */
class FakeServer {
  runs: SavedPaper[] = [A, B];
  live: LivePointer | null = null;
  running = false;
  down = false;
  holds = new Map<string, Deferred<void>>();
  failDemo = new Set<string>();
  calls: string[] = [];

  hold(path: string): Deferred<void> {
    const d = deferred<void>();
    this.holds.set(path, d);
    return d;
  }

  fetchJson = async <T>(path: string, options: FetchOptions = {}): Promise<T> => {
    this.calls.push(path);
    const held = this.holds.get(path);
    if (held) {
      this.holds.delete(path);
      await held.promise;
    }
    if (this.down) throw new ApiError("unreachable", 0);
    if (path === "/api/runs") return { runs: this.runs, unavailable: [] } as T;
    if (path === "/api/paper-identity") return { paper: this.live } as T;
    if (path === "/api/pipeline-status") return { running: this.running } as T;
    const demo = /^\/api\/runs\/([^/]+)\/demo$/.exec(path);
    if (demo) {
      const run = this.runs.find((r) => r.run_id === demo[1] && r.paper_sha256 === options.identity?.paper_sha256);
      if (!run || this.failDemo.has(run.run_id)) throw new ApiError("Saved run is missing or invalid.", 404);
      return { paper: run, markdown: `# ${run.title}`, summary: `summary of ${run.title}` } as T;
    }
    if (path.startsWith("/api/artifact")) return { identity: options.identity } as T;
    throw new ApiError(`no route ${path}`, 404);
  };
}

function setup(stored: RunIdentity | null = null) {
  const server = new FakeServer();
  let selected = stored;
  const store = new PaperStore({
    fetchJson: server.fetchJson,
    readSelected: () => selected,
    writeSelected: (identity) => {
      selected = identity;
    },
  });
  return { server, store, selected: () => selected };
}

describe("load", () => {
  it("selects the stored run and reads its summary and manuscript", async () => {
    const { store, selected } = setup(B);
    await store.load();
    const state = store.getState();
    expect(state.status).toBe("ready");
    expect(state.runId).toBe(B.run_id);
    expect(state.summary).toBe("summary of Paper b");
    expect(state.markdown).toBe("# Paper b");
    expect(selected()).toEqual({ run_id: B.run_id, paper_sha256: B.paper_sha256 });
  });

  it("is empty when the library is empty", async () => {
    const { server, store } = setup();
    server.runs = [];
    await store.load();
    expect(store.getState().status).toBe("empty");
  });

  it("lets the newest load win", async () => {
    const { server, store } = setup();
    const slow = server.hold(`/api/runs/${A.run_id}/demo`);
    const first = store.select(A);
    await Promise.resolve();
    await store.select(B);
    slow.resolve();
    await first;
    expect(store.getState().runId).toBe(B.run_id);
  });

  it("reports an unreachable server as an error", async () => {
    const { server, store } = setup();
    server.down = true;
    await store.load();
    expect(store.getState().status).toBe("error");
    expect(store.getState().error?.unreachable).toBe(true);
  });
});

describe("recheck", () => {
  it("does not cancel a pick that is still loading", async () => {
    const { server, store } = setup(A);
    await store.load();
    const held = server.hold(`/api/runs/${B.run_id}/demo`);
    const picking = store.select(B);
    server.runs = [B, C]; // A vanished meanwhile: a re-check would want to reselect
    await store.recheck();
    held.resolve();
    await picking;
    expect(store.getState().runId).toBe(B.run_id);
  });

  it("loads the first run once one exists", async () => {
    const { server, store } = setup();
    server.runs = [];
    await store.load();
    server.runs = [C];
    await store.recheck();
    expect(store.getState().status).toBe("ready");
    expect(store.getState().runId).toBe(C.run_id);
  });

  it("reselects when the selected archive disappeared", async () => {
    const { server, store } = setup(A);
    await store.load();
    server.runs = [B];
    await store.recheck();
    expect(store.getState().runId).toBe(B.run_id);
  });

  it("recovers from a failed load on the next focus, without a stale banner", async () => {
    const { server, store } = setup();
    server.down = true;
    await store.load();
    expect(store.getState().newerRun).toBeNull();
    server.down = false;
    server.live = live(B);
    await store.recheck();
    expect(store.getState().status).toBe("ready");
    expect(store.getState().newerRun).toBeNull();
  });

  it("offers a run the live pipeline finished after this tab chose", async () => {
    const { server, store } = setup(A);
    server.live = live(A);
    await store.load();
    server.runs = [C, A, B];
    server.live = live(C);
    await store.recheck();
    expect(store.getState().runId).toBe(A.run_id); // never switches by itself
    expect(store.getState().newerRun?.run_id).toBe(C.run_id);
    store.dismissNewer();
    await store.recheck();
    expect(store.getState().newerRun).toBeNull();
  });

  it("still offers a run that was running when this tab chose", async () => {
    const { server, store } = setup(A);
    server.live = live(C, "running"); // C is processing, not in the library yet
    await store.load();
    server.runs = [C, A, B];
    server.live = live(C);
    await store.recheck();
    expect(store.getState().newerRun?.run_id).toBe(C.run_id);
  });
});

describe("refresh", () => {
  it("retries the user's failed pick, not the previous paper", async () => {
    const { server, store } = setup(A);
    await store.load();
    server.failDemo.add(B.run_id);
    await store.select(B);
    expect(store.getState().status).toBe("error");
    server.failDemo.clear();
    await store.refresh();
    expect(store.getState().runId).toBe(B.run_id);
  });
});

describe("pollPipeline", () => {
  it("re-checks the library only once the pipeline has finished", async () => {
    const { server, store } = setup(A);
    await store.load();
    server.running = true;
    server.calls = [];
    await store.pollPipeline();
    expect(server.calls).toEqual(["/api/pipeline-status"]);
    server.running = false;
    await store.pollPipeline();
    expect(server.calls).toContain("/api/runs");
  });
});

describe("fetchRun and runUrl", () => {
  it("pin requests to the selected run", async () => {
    const { store } = setup(A);
    await store.load();
    await expect(store.fetchRun("/api/artifact")).resolves.toEqual({
      identity: { run_id: A.run_id, paper_sha256: A.paper_sha256 },
    });
    const url = new URL(store.runUrl("/api/paper.pdf") ?? "");
    expect(url.searchParams.get("runId")).toBe(A.run_id);
  });

  it("refuse to build unpinned URLs or requests before a run is ready", async () => {
    const { server, store } = setup();
    expect(store.runUrl("/api/figures")).toBeNull();
    await expect(store.fetchRun("/api/artifact")).rejects.toMatchObject({ status: 409 });
    server.down = true;
    await store.load();
    expect(store.runUrl("/api/figures")).toBeNull();
  });

  it("drop an answer that arrives after the selection changed", async () => {
    const { server, store } = setup(A);
    await store.load();
    const held = server.hold("/api/artifact");
    const request = store.fetchRun("/api/artifact");
    await store.select(B);
    held.resolve();
    await expect(request).rejects.toBeInstanceOf(StaleRunError);
  });

  it("turn a failure after the selection changed into StaleRunError too", async () => {
    const { server, store } = setup(A);
    await store.load();
    const held = server.hold("/api/missing");
    const request = store.fetchRun("/api/missing");
    await store.select(B);
    held.resolve();
    await expect(request).rejects.toBeInstanceOf(StaleRunError);
  });
});
